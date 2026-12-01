# rag-agent — Python-агент над базой знаний rag-chat

Python-сервис, в котором LLM-агент с вызовом инструментов отвечает на вопросы по документам из базы знаний [rag-chat](https://github.com/Hakkee94/rag-chat). Агент сам решает, когда искать: получает вопрос, вызывает инструмент семантического поиска, получает фрагменты и формулирует ответ.

## Возможности

- загрузка индекса rag-chat с проверкой: битые записи и «висячие» чанки отбрасываются;
- векторный поиск по базе знаний: косинусная близость, top-K;
- цикл агента с вызовом инструментов `search` и `list_documents` через OpenAI-совместимый API;
- SSE-стриминг событий агента: `tool_call` → `tool_result` → `answer`;
- TTL-кэш эмбеддингов и структурные JSON-логи с таймингами;
- скрипт оценки качества поиска на наборе вопросов;
- 91 тест, ruff, CI на GitHub Actions.

## Технологии

- Python 3.12;
- FastAPI + SSE;
- httpx для OpenAI-совместимых API, локальный Ollama по умолчанию;
- [uv](https://docs.astral.sh/uv/) для управления окружением;
- pytest, ruff.

## Локальный запуск

Нужны uv и запущенный Ollama. Модель в `LLM_MODEL` должна поддерживать вызов инструментов. Для локальной работы лучше всего подходит `llama3.2:3b`: быстрая и без «размышлений». Reasoning-модели (qwen3, gemma4) тоже работают, но думают по несколько минут — для них поднимите `CHAT_TIMEOUT_MS`.

```bash
uv sync
ollama pull llama3.2:3b
ollama pull nomic-embed-text

LLM_MODEL=llama3.2:3b EMBED_MODEL=nomic-embed-text KB_INDEX_PATH=/путь/к/rag-chat/.rag-data/index.json \
  uv run uvicorn app.main:app --port 8000
```

Индекс `index.json` появляется в папке `.rag-data` проекта rag-chat после загрузки документов.

## Эндпоинты

| Эндпоинт | Что делает |
|---|---|
| `GET /api/health` | Статус: модель, число документов и фрагментов |
| `POST /api/chat` | Тело `{"question": "..."}` → SSE-поток: `tool_call` → `tool_result` → `answer`, в конце `data: [DONE]` |

Пример:

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question": "Во сколько закрывается кухня?"}'
```

## Переменные окружения

| Переменная | По умолчанию | Что делает |
|---|---|---|
| `KB_INDEX_PATH` | `.rag-data/index.json` | Путь к индексу rag-chat |
| `LLM_BASE` | `http://127.0.0.1:11434/v1` | Адрес OpenAI-совместимого API генерации |
| `LLM_MODEL` | — (обязательная) | Модель генерации с поддержкой вызова инструментов |
| `LLM_API_KEY` | пусто | Ключ API, локальному Ollama не нужен |
| `EMBED_BASE` | как `LLM_BASE` | Адрес API эмбеддингов |
| `EMBED_MODEL` | — (обязательная) | Модель эмбеддингов |
| `EMBED_API_KEY` | как `LLM_API_KEY` | Ключ API эмбеддингов |
| `AGENT_MAX_STEPS` | `6` | Лимит шагов агента |
| `CHAT_TIMEOUT_MS` | `120000` | Таймаут одного обращения к модели генерации |

## Кэш, логи и оценка качества

Кэш эмбеддингов (`app/cache.py`): повторный вопрос не ходит в Ollama, вектор берётся из TTL-кэша (10 минут, LRU-вытеснение). Статистика попаданий есть в `/api/health` — `embed_cache_hits` и `embed_cache_misses`.

Логи (`app/obs.py`): каждый шаг агента пишется в stderr одной JSON-строкой — старт, вызовы инструментов с длительностью и статусом, финал:

```json
{"ts": 1795900000.0, "kind": "tool_call", "name": "search_knowledge_base", "duration_ms": 812, "ok": true}
```

Оценка поиска (`app/eval.py`) идёт без LLM-judge. В `eval/cases.json` лежат вопросы с ожидаемыми документами, скрипт считает hit-rate — попал ли нужный документ в топ-K:

```bash
uv run python scripts/retrieval_eval.py
```

## Как устроен проект

- `app/config.py` — настройки из окружения с валидацией.
- `app/index.py` — загрузка индекса rag-chat: битые записи и «висячие» чанки отбрасываются.
- `app/search.py` — косинусная близость, top-K, форматирование результатов для модели.
- `app/embeddings.py` — эмбеддинг вопроса; сетевые ошибки превращаются в понятные сообщения.
- `app/agent.py` — цикл агента: разбор вызовов инструментов и их выполнение.
- `app/main.py` — FastAPI-приложение и SSE-эндпоинты.
- `app/cache.py` — TTL-кэш эмбеддингов.
- `app/obs.py` — структурные логи.
- `app/eval.py` — оценка качества поиска.
- `tests/` — 91 тест.

## Проверка проекта

Запустить тесты:

```bash
uv run pytest -q
```

Запустить линтер:

```bash
uv run ruff check .
```

Проверить форматирование:

```bash
uv run ruff format --check .
```

Все три проверки запускаются в CI на каждый коммит.

## Пример работы

Поток событий `/api/chat` на Ollama (llama3.2:3b), вопрос «Во сколько закрывается кухня и как забронировать переговорную?»:

```text
data: {"type":"tool_call","name":"search_knowledge_base","arguments":{"query":"кухня переговорная бронирование"}}
data: {"type":"tool_result","name":"search_knowledge_base","preview":"[1] Правила офиса.md (схожесть 81%) ..."}
data: {"type":"answer","text":"Кухня закрывается в 19:00. Бронирование переговорных — через внутренний календарь."}
data: [DONE]
```

Агент сам решил вызвать поиск, получил фрагменты и ответил со ссылкой на документ.

## Связанные проекты

- [rag-chat](https://github.com/Hakkee94/rag-chat) — RAG-чат на Next.js: база знаний, по которой ищет этот сервис.
- [rag-mcp](https://github.com/Hakkee94/rag-mcp) — та же база знаний как инструмент для MCP-клиентов.
- [telegram-chat](https://github.com/Hakkee94/telegram-chat) — веб-клиент Telegram с резюме переписки.

## Планы

- интеграция с rag-mcp и rag-chat, демо-материалы.
