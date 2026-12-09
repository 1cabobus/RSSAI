import os
import re
import json
import time
import logging
from contextlib import asynccontextmanager

import feedparser
import trafilatura
from bs4 import BeautifulSoup
from openai import OpenAI
from feedgen.feed import FeedGenerator
from fastapi import FastAPI, Response, Request
from fastapi.responses import HTMLResponse, JSONResponse
from apscheduler.schedulers.background import BackgroundScheduler
import uvicorn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEEDS_DIR = os.path.join(BASE_DIR, "feeds")
CONFIG_FILE = os.path.join(BASE_DIR, "config.json")

DEFAULT_CONFIG = {
    "server": {
        "host": "0.0.0.0",
        "port": 8090,
        "public_url": "http://192.168.1.114:8090"
    },
    "llm": {
        "base_url": "http://192.168.1.164:8080/v1",
        "api_key": "not-needed",
        "model_name": "qwen3.8-flash-next-iq3_s",
        "temperature": 0.2,
        "max_tokens": 1000,
        "disable_thinking": True,
        "prompt": (
            "Перескажи главную суть этой статьи ровно ОДНИМ коротким, простым предложением (не длиннее 15–20 слов). "
            "Пиши простым языком, без сложных терминов, списков, кавычек и вводных слов вроде «В этой статье рассказывается»:"
        )
    },
    "schedule": {
        "runs_per_day": 4,
        "max_history_items": 50,
        "request_delay_sec": 2
    },
    "sources": [
        {
            "id": "habr",
            "name": "Хабр",
            "url": "https://habr.com/ru/rss/articles/?fl=ru",
            "enabled": True,
            "fetch_full_text": True,
            "limit": 10
        },
        {
            "id": "lenta",
            "name": "лента ру",
            "url": "https://lenta.ru/rss",
            "enabled": True,
            "fetch_full_text": True,
            "limit": 10
        }
    ]
}

os.makedirs(FEEDS_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(BASE_DIR, "service.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)

scheduler = BackgroundScheduler()


def load_config() -> dict:
    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return json.loads(json.dumps(DEFAULT_CONFIG))
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def get_source_paths(source_id: str) -> tuple[str, str]:
    folder = os.path.join(FEEDS_DIR, source_id)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "history.json"), os.path.join(folder, "feed.xml")


def extract_article_text(entry, fetch_full: bool) -> str:
    if fetch_full:
        downloaded = trafilatura.fetch_url(entry.link)
        extracted = trafilatura.extract(downloaded)
        if extracted:
            return extracted
        logging.warning(f"trafilatura не смогла извлечь текст, беру описание из RSS: {entry.link}")

    raw_summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
    if not raw_summary and hasattr(entry, "content"):
        raw_summary = entry.content[0].value
    return BeautifulSoup(raw_summary, "html.parser").get_text(separator="\n", strip=True)


def build_xml_bytes(articles: list, feed_title: str, feed_url: str, show_source_prefix: bool = False) -> bytes:
    fg = FeedGenerator()
    fg.id(feed_url)
    fg.title(feed_title)
    fg.link(href=feed_url, rel="self")
    fg.description("Краткие выжимки статей от локальной нейросети")
    fg.language("ru")

    for a in reversed(articles):
        fe = fg.add_entry()
        fe.id(a["link"])
        prefix = f"[{a['source_name']}] " if (show_source_prefix and a.get("source_name")) else ""
        fe.title(f"{prefix}{a['title']}")
        fe.link(href=a["link"])
        fe.description(f"<p>{a['summary']}</p><a href='{a['link']}'>Читать оригинал</a>")

    return fg.rss_str(pretty=True)


def update_articles_job():
    cfg = load_config()
    llm_cfg = cfg["llm"]
    sched_cfg = cfg["schedule"]
    public_url = cfg["server"]["public_url"].rstrip("/")
    max_items = int(sched_cfg.get("max_history_items", 50))

    client = OpenAI(base_url=llm_cfg["base_url"], api_key=llm_cfg["api_key"])
    all_articles_combined = []

    logging.info("Запуск проверки источников...")

    for src in cfg.get("sources", []):
        if not src.get("enabled", True):
            continue

        src_id = re.sub(r"[^a-zA-Z0-9_-]", "", src.get("id", "rss")) or "rss"
        src_name = src.get("name", src_id)
        limit = int(src.get("limit", 10))
        fetch_full = bool(src.get("fetch_full_text", True))

        hist_path, xml_path = get_source_paths(src_id)

        if os.path.exists(hist_path):
            with open(hist_path, "r", encoding="utf-8") as f:
                src_articles = json.load(f)
        else:
            src_articles = []

        seen_links = {a["link"] for a in src_articles}
        src_updated = False

        logging.info(f"Источник [{src_name}] ({src_id}): чтение {src['url']}")
        try:
            feed = feedparser.parse(src["url"])
        except Exception as e:
            logging.error(f"Ошибка чтения RSS {src['url']}: {e}")
            all_articles_combined.extend(src_articles)
            continue

        for entry in reversed(feed.entries[:limit]):
            if entry.link in seen_links:
                continue

            logging.info(f"[{src_name}] Обрабатываю: {entry.title}")
            try:
                text = extract_article_text(entry, fetch_full)
                if not text or len(text.strip()) < 50:
                    logging.warning(f"Слишком мало текста, пропуск: {entry.link}")
                    continue

                extra = {"chat_template_kwargs": {"enable_thinking": False}} if llm_cfg.get("disable_thinking", True) else {}

                resp = client.chat.completions.create(
                    model=llm_cfg["model_name"],
                    messages=[{
                        "role": "user",
                        "content": f"{llm_cfg['prompt']}\n\nЗаголовок: {entry.title}\n\nТекст:\n{text[:15000]}"
                    }],
                    temperature=float(llm_cfg.get("temperature", 0.2)),
                    max_tokens=int(llm_cfg.get("max_tokens", 1000)),
                    extra_body=extra
                )
                raw_text = resp.choices[0].message.content or ""
                summary = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

                if not summary:
                    logging.warning(f"Пустой ответ модели на {entry.link}")
                    continue

                src_articles.insert(0, {
                    "source_id": src_id,
                    "source_name": src_name,
                    "title": entry.title,
                    "link": entry.link,
                    "summary": summary,
                    "timestamp": time.time()
                })
                seen_links.add(entry.link)
                src_updated = True
                time.sleep(float(sched_cfg.get("request_delay_sec", 2)))
            except Exception as e:
                logging.error(f"Ошибка обработки {entry.link}: {e}")

        src_articles = src_articles[:max_items]
        all_articles_combined.extend(src_articles)

        if src_updated or not os.path.exists(xml_path):
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump(src_articles, f, ensure_ascii=False, indent=2)
            xml_bytes = build_xml_bytes(
                src_articles,
                f"AI RSS — {src_name}",
                f"{public_url}/{src_id}.xml",
                show_source_prefix=False
            )
            with open(xml_path, "wb") as f:
                f.write(xml_bytes)
            logging.info(f"[{src_name}] Сохранено в {xml_path}")

    all_articles_combined.sort(key=lambda x: x.get("timestamp", 0), reverse=True)
    all_articles_combined = all_articles_combined[:max_items]

    all_hist_path, all_xml_path = get_source_paths("all")
    with open(all_hist_path, "w", encoding="utf-8") as f:
        json.dump(all_articles_combined, f, ensure_ascii=False, indent=2)

    all_xml_bytes = build_xml_bytes(
        all_articles_combined,
        "AI RSS — Все выжимки",
        f"{public_url}/feed.xml",
        show_source_prefix=True
    )
    with open(all_xml_path, "wb") as f:
        f.write(all_xml_bytes)
    logging.info("Общая лента feeds/all/feed.xml обновлена.")


def reschedule_job(runs_per_day: int):
    scheduler.remove_all_jobs()
    hours_interval = 24.0 / max(1, int(runs_per_day))
    scheduler.add_job(update_articles_job, "interval", hours=hours_interval, id="rss_updater")
    logging.info(f"Расписание обновлено: {runs_per_day} раз(а) в день (каждые {hours_interval:.2f} ч.).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    is_first_run = not os.path.exists(CONFIG_FILE)
    cfg = load_config()
    if is_first_run:
        logging.info("Первый запуск: создан config.json.")
    reschedule_job(cfg["schedule"]["runs_per_day"])
    scheduler.start()
    yield
    scheduler.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/api/config")
def api_get_config():
    return JSONResponse(load_config())


@app.post("/api/config")
async def api_save_config(request: Request):
    new_cfg = await request.json()
    save_config(new_cfg)
    reschedule_job(new_cfg["schedule"]["runs_per_day"])
    return {"status": "ok", "message": "Настройки сохранены и применены"}


@app.get("/refresh")
@app.post("/refresh")
def force_refresh():
    update_articles_job()
    return {"status": "ok", "message": "Все источники проверены, папки и ленты обновлены"}


HTML_UI = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI RSS — Панель управления</title>
<style>
  :root {
    --bg-main: #0f1012;
    --bg-card: #16181c;
    --bg-input: #0c0d0f;
    --bg-hover: #1e2026;
    --border: #262930;
    --border-focus: #525866;
    --text-main: #eceef2;
    --text-muted: #8b919e;
    --accent: #e4e7ec;
    --accent-text: #0f1012;
    --danger: #e5484d;
  }

  * { box-sizing: border-box; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background-color: var(--bg-main);
    color: var(--text-main);
    margin: 0;
    padding: 32px 20px 100px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  .container { max-width: 1060px; margin: 0 auto; }

  .header { margin-bottom: 20px; }

  h1 {
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.02em;
    margin: 0;
  }

  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 22px;
    margin-bottom: 16px;
  }

  h2 {
    font-size: 15px;
    font-weight: 600;
    margin: 0 0 16px 0;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }

  .top-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 12px 18px;
    font-size: 13px;
  }

  .top-bar strong { color: var(--text-muted); font-weight: 500; }

  .sep { color: var(--border); }

  a.feed-link {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    color: var(--text-main);
    text-decoration: none;
    background: var(--bg-input);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 6px;
    transition: background-color 0.15s ease, border-color 0.15s ease;
  }

  a.feed-link:hover { background: var(--bg-hover); border-color: var(--border-focus); }

  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }

  @media (max-width: 720px) { .grid { grid-template-columns: 1fr; } }

  label {
    display: block;
    font-size: 12px;
    font-weight: 500;
    color: var(--text-muted);
    margin-bottom: 6px;
  }

  input[type="text"],
  input[type="number"],
  textarea {
    width: 100%;
    background: var(--bg-input);
    border: 1px solid var(--border);
    color: var(--text-main);
    padding: 9px 12px;
    border-radius: 7px;
    font-size: 13px;
    font-family: inherit;
    transition: border-color 0.15s ease;
    outline: none;
  }

  input[type="text"]:hover,
  input[type="number"]:hover,
  textarea:hover { border-color: #363a45; }

  input[type="text"]:focus,
  input[type="number"]:focus,
  textarea:focus { border-color: var(--border-focus); }

  textarea { resize: vertical; min-height: 80px; line-height: 1.5; }

  .switch-wrap {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    user-select: none;
    font-size: 13px;
    font-weight: 400;
    color: var(--text-main);
    margin: 0;
  }

  input[type="checkbox"] {
    appearance: none;
    -webkit-appearance: none;
    width: 34px;
    height: 18px;
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: 999px;
    position: relative;
    cursor: pointer;
    transition: all 0.2s ease;
    flex-shrink: 0;
    margin: 0;
  }

  input[type="checkbox"]::after {
    content: "";
    position: absolute;
    top: 2px;
    left: 2px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--text-muted);
    transition: all 0.2s ease;
  }

  input[type="checkbox"]:checked { background: var(--accent); border-color: var(--accent); }

  input[type="checkbox"]:checked::after { transform: translateX(16px); background: var(--accent-text); }

  .table-wrap { overflow-x: auto; }

  table { width: 100%; border-collapse: collapse; }

  th {
    text-align: left;
    padding: 8px 8px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }

  td { padding: 8px 6px; border-bottom: 1px solid var(--border); vertical-align: middle; }

  tbody tr:last-child td { border-bottom: none; }

  td input[type="text"],
  td input[type="number"] { padding: 7px 9px; font-size: 13px; }

  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--accent);
    color: var(--accent-text);
    border: 1px solid var(--accent);
    padding: 9px 16px;
    border-radius: 7px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: opacity 0.15s ease;
  }

  .btn:hover { opacity: 0.88; }

  .btn-green {
    background: var(--bg-hover);
    color: var(--text-main);
    border: 1px solid var(--border);
  }

  .btn-green:hover { background: #262932; border-color: var(--border-focus); opacity: 1; }

  .btn-gray {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text-main);
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 500;
  }

  .btn-gray:hover { background: var(--bg-hover); opacity: 1; }

  .btn-red {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text-muted);
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 500;
  }

  .btn-red:hover {
    border-color: var(--danger);
    color: var(--danger);
    background: rgba(229, 72, 77, 0.08);
    opacity: 1;
  }

  .actions {
    position: fixed;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%);
    width: calc(100% - 40px);
    max-width: 1060px;
    z-index: 50;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    padding: 12px 18px;
    background: rgba(22, 24, 28, 0.94);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 10px;
  }

  .status { font-size: 12px; color: var(--text-muted); margin-left: auto; }

  .status:empty { display: none; }
</style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>AI RSS — Конфигуратор</h1>
    </div>

    <div class="card top-bar">
      <strong>Общая лента по всем ресурсам:</strong>
      <a class="feed-link" href="/feed.xml" target="_blank" id="main_feed_link">/feed.xml</a>
      <span class="sep">|</span>
      <a class="feed-link" href="/api/config" target="_blank">Открыть config.json</a>
    </div>

    <div class="card">
      <h2>Нейросеть и промпт</h2>
      <div class="grid">
        <div><label>API URL</label><input type="text" id="llm_url"></div>
        <div><label>Имя модели</label><input type="text" id="llm_model"></div>
        <div><label>Температура (0.0 – 1.0)</label><input type="number" step="0.1" id="llm_temp"></div>
        <div><label>Макс. токенов</label><input type="number" id="llm_tokens"></div>
      </div>
      <div style="margin-top: 14px;">
        <label class="switch-wrap">
          <input type="checkbox" id="llm_no_think">
          <span>Отключать режим рассуждений (enable_thinking: false для Qwen 3)</span>
        </label>
      </div>
      <div style="margin-top: 14px;">
        <label>Промпт для пересказа</label>
        <textarea id="llm_prompt"></textarea>
      </div>
    </div>

    <div class="card">
      <h2>Расписание и лимиты</h2>
      <div class="grid">
        <div><label>Проверок в день (раз/сутки)</label><input type="number" id="sched_runs"></div>
        <div><label>Хранить статей в ленте</label><input type="number" id="sched_max"></div>
        <div><label>Пауза между запросами (сек)</label><input type="number" step="0.5" id="sched_delay"></div>
        <div><label>Публичный адрес сервера (для ссылок)</label><input type="text" id="srv_url"></div>
      </div>
    </div>

    <div class="card">
      <h2>Источники новостей</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Вкл</th>
              <th>ID (латиница)</th>
              <th>Название</th>
              <th>URL RSS-ленты</th>
              <th style="text-align:center">Полный текст</th>
              <th>Лимит</th>
              <th>Ссылка на XML</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="sources_body"></tbody>
        </table>
      </div>
      <div style="margin-top: 12px;">
        <button class="btn btn-gray" onclick="addSourceRow()">+ Добавить источник</button>
      </div>
    </div>
  </div>

  <div class="actions">
    <button class="btn" onclick="saveAll()">Сохранить настройки</button>
    <button class="btn btn-green" onclick="runRefresh()">Обновить ленту сейчас</button>
    <span class="status" id="status_msg"></span>
  </div>

<script>
let currentConfig = {};

async function loadAll() {
  const res = await fetch('/api/config');
  currentConfig = await res.json();

  document.getElementById('llm_url').value = currentConfig.llm.base_url;
  document.getElementById('llm_model').value = currentConfig.llm.model_name;
  document.getElementById('llm_temp').value = currentConfig.llm.temperature;
  document.getElementById('llm_tokens').value = currentConfig.llm.max_tokens;
  document.getElementById('llm_no_think').checked = currentConfig.llm.disable_thinking;
  document.getElementById('llm_prompt').value = currentConfig.llm.prompt;

  document.getElementById('sched_runs').value = currentConfig.schedule.runs_per_day;
  document.getElementById('sched_max').value = currentConfig.schedule.max_history_items;
  document.getElementById('sched_delay').value = currentConfig.schedule.request_delay_sec;
  document.getElementById('srv_url').value = currentConfig.server.public_url;

  const baseUrl = window.location.origin;
  const mainLink = document.getElementById('main_feed_link');
  mainLink.href = `${baseUrl}/feed.xml`;
  mainLink.textContent = `${baseUrl}/feed.xml`;

  const tbody = document.getElementById('sources_body');
  tbody.innerHTML = '';
  currentConfig.sources.forEach(s => addSourceRow(s));
}

function addSourceRow(s = {id: '', name: '', url: '', enabled: true, fetch_full_text: true, limit: 10}) {
  const tbody = document.getElementById('sources_body');
  const tr = document.createElement('tr');
  const baseUrl = window.location.origin;
  const linkHtml = s.id ? `<a class="feed-link" href="${baseUrl}/${s.id}.xml" target="_blank">/${s.id}.xml</a>` : '<span style="color:#8b919e;font-size:12px;">после сохр.</span>';
  tr.innerHTML = `
    <td><input type="checkbox" class="s-enabled" ${s.enabled ? 'checked' : ''}></td>
    <td><input type="text" class="s-id" value="${s.id}" placeholder="lenta" style="width:90px"></td>
    <td><input type="text" class="s-name" value="${s.name}" placeholder="Лента.ру" style="width:120px"></td>
    <td><input type="text" class="s-url" value="${s.url}" placeholder="https://.../rss" style="min-width:210px"></td>
    <td style="text-align:center"><input type="checkbox" class="s-full" ${s.fetch_full_text ? 'checked' : ''}></td>
    <td><input type="number" class="s-limit" value="${s.limit}" style="width:65px"></td>
    <td>${linkHtml}</td>
    <td style="text-align:right"><button class="btn btn-red" onclick="this.closest('tr').remove()">Удалить</button></td>
  `;
  tbody.appendChild(tr);
}

async function saveAll() {
  const rows = document.querySelectorAll('#sources_body tr');
  const sources = Array.from(rows).map(tr => ({
    enabled: tr.querySelector('.s-enabled').checked,
    id: tr.querySelector('.s-id').value.trim().replace(/[^a-zA-Z0-9_-]/g, '') || 'feed',
    name: tr.querySelector('.s-name').value.trim() || 'RSS',
    url: tr.querySelector('.s-url').value.trim(),
    fetch_full_text: tr.querySelector('.s-full').checked,
    limit: parseInt(tr.querySelector('.s-limit').value) || 10
  })).filter(s => s.url !== '');

  currentConfig.llm.base_url = document.getElementById('llm_url').value.trim();
  currentConfig.llm.model_name = document.getElementById('llm_model').value.trim();
  currentConfig.llm.temperature = parseFloat(document.getElementById('llm_temp').value);
  currentConfig.llm.max_tokens = parseInt(document.getElementById('llm_tokens').value);
  currentConfig.llm.disable_thinking = document.getElementById('llm_no_think').checked;
  currentConfig.llm.prompt = document.getElementById('llm_prompt').value;

  currentConfig.schedule.runs_per_day = parseInt(document.getElementById('sched_runs').value);
  currentConfig.schedule.max_history_items = parseInt(document.getElementById('sched_max').value);
  currentConfig.schedule.request_delay_sec = parseFloat(document.getElementById('sched_delay').value);
  currentConfig.server.public_url = document.getElementById('srv_url').value.trim();
  currentConfig.sources = sources;

  const msg = document.getElementById('status_msg');
  msg.textContent = 'Сохранение...';
  const res = await fetch('/api/config', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(currentConfig)
  });
  const data = await res.json();
  msg.textContent = data.message;
  loadAll();
}

async function runRefresh() {
  const msg = document.getElementById('status_msg');
  msg.textContent = 'Идет сбор и пересказ статей (ждите 30-90 сек)...';
  const res = await fetch('/refresh', { method: 'POST' });
  const data = await res.json();
  msg.textContent = data.message;
}

loadAll();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def web_ui():
    return HTML_UI


@app.get("/feed.xml")
def get_main_feed():
    _, all_xml = get_source_paths("all")
    if not os.path.exists(all_xml):
        return Response(content="Общая лента еще формируется...", status_code=503)
    with open(all_xml, "rb") as f:
        return Response(content=f.read(), media_type="application/xml; charset=utf-8")


@app.get("/feed/{source_id}.xml")
@app.get("/{source_id}.xml")
def get_source_feed(source_id: str):
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", source_id)
    _, xml_path = get_source_paths(clean_id)
    if not os.path.exists(xml_path):
        return Response(content=f"Лента '{clean_id}' еще не создана.", status_code=404)
    with open(xml_path, "rb") as f:
        return Response(content=f.read(), media_type="application/xml; charset=utf-8")


if __name__ == "__main__":
    cfg = load_config()
    uvicorn.run(app, host=cfg["server"]["host"], port=int(cfg["server"]["port"]))