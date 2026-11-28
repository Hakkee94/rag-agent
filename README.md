# rag-agent — Python-агент над базой знаний rag-chat

Третья часть связки портфолио: Python-сервис, в котором LLM-агент с вызовом инструментов отвечает на вопросы по документам из базы знаний [rag-chat](https://github.com/Hakkee94/rag-chat). Агент сам решает, когда искать: получает вопрос, вызывает инструмент семантического поиска, получает фрагменты и формулирует ответ.

## Стек

- Python 3.12, управление окружением через [uv](https://docs.astral.sh/uv/)
- FastAPI + SSE-стриминг (в разработке)
- httpx для OpenAI-совместимых API (локальный Ollama по умолчанию)
- pytest, ruff (линтер + форматтер), CI на GitHub Actions

## Статус

- [x] Итерация 1 — ядро: загрузка и валидация индекса rag-chat, векторный поиск, эмбеддинги; 48 тестов, ruff, CI
- [x] Итерация 2 — цикл агента: вызов инструментов (search, list_documents) через OpenAI-совместимый API
- [x] Итерация 3 — FastAPI: POST /api/chat со SSE-стримингом событий агента (tool_call → tool_result → answer), /api/health; проверено вживую на Ollama
- [x] Итерация 4 — LLMOps: TTL-кэш эмбеддингов, структурные JSON-логи с таймингами, retrieval-eval; 91 тест
- [ ] Итерация 5 — интеграция с rag-mcp/rag-chat, демо-материалы

## Запуск

Нужен uv и запущенный Ollama. Важно: `LLM_MODEL` должна поддерживать вызов инструментов. Рекомендация для локальной работы — `llama3.2:3b`: быстрая и не «размышляющая». Reasoning-модели (qwen3, gemma4) работают, но думают по несколько минут — поднимите `CHAT_TIMEOUT_MS`.

```bash
uv sync
ollama pull llama3.2:3b
ollama pull nomic-embed-text

LLM_MODEL=llama3.2:3b EMBED_MODEL=nomic-embed-text KB_INDEX_PATH=/путь/к/rag-chat/.rag-data/index.json \
  uv run uvicorn app.main:app --port 8000
```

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

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `KB_INDEX_PATH` | `.rag-data/index.json` | Путь к индексу rag-chat |
| `LLM_BASE` | `http://127.0.0.1:11434/v1` | Базовый адрес OpenAI-совместимого API генерации |
| `LLM_MODEL` | — (обязательна) | Модель генерации с поддержкой вызова инструментов |
| `LLM_API_KEY` | пусто | Ключ API (локальному Ollama не нужен) |
| `EMBED_BASE` | как `LLM_BASE` | Базовый адрес API эмбеддингов |
| `EMBED_MODEL` | — (обязательна) | Модель эмбеддингов |
| `EMBED_API_KEY` | как `LLM_API_KEY` | Ключ API эмбеддингов |
| `AGENT_MAX_STEPS` | `6` | Лимит шагов агента |
| `CHAT_TIMEOUT_MS` | `120000` | Таймаут одного обращения к модели генерации |

## LLMOps

**Кэш эмбеддингов** (`app/cache.py`): повторные запросы не бьют по Ollama — вектор берётся из TTL-кэша (10 минут, LRU-вытеснение). Статистика попаданий — в `/api/health` (`embed_cache_hits` / `embed_cache_misses`).

**Наблюдаемость** (`app/obs.py`): каждый шаг агента пишется структурной JSON-строкой в stderr — старт, вызовы инструментов с длительностью и статусом, финал:

```json
{"ts": 1795900000.0, "kind": "tool_call", "name": "search_knowledge_base", "duration_ms": 812, "ok": true}
```

**Оценка качества поиска** (`app/eval.py`): retrieval-eval без LLM-judge — набор вопросов из `eval/cases.json` с ожидаемыми документами, замеряется hit-rate (попал ли нужный документ в топ-K):

```bash
uv run python scripts/retrieval_eval.py
```

## Запуск тестов

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

## Пример работы

Реальный сеанс на Ollama (llama3.2:3b), вопрос «Во сколько закрывается кухня и как забронировать переговорную?» — поток событий `/api/chat`:

```text
data: {"type":"tool_call","name":"search_knowledge_base","arguments":{"query":"кухня переговорная бронирование"}}
data: {"type":"tool_result","name":"search_knowledge_base","preview":"[1] Правила офиса.md (схожесть 81%) ..."}
data: {"type":"answer","text":"Кухня закрывается в 19:00. Бронирование переговорных — через внутренний календарь."}
data: [DONE]
```

Агент сам решил вызвать поиск, получил фрагменты и ответил со ссылкой на документ.

## Экосистема проектов

Четыре связанных проекта одного портфолио:

| Проект | Роль |
|---|---|
| [rag-chat](https://github.com/Hakkee94/rag-chat) | RAG-чат: полный конвейер и веб-интерфейс |
| [rag-mcp](https://github.com/Hakkee94/rag-mcp) | База знаний как MCP-инструмент для Claude/ZCode |
| [rag-agent](https://github.com/Hakkee94/rag-agent) | Python-агент с вызовом инструментов (этот репозиторий) |
| [telegram-chat](https://github.com/Hakkee94/telegram-chat) | Telegram-клиент с AI-резюме переписки |

## Как устроено

- `app/config.py` — настройки из окружения с валидацией
- `app/index.py` — загрузка индекса rag-chat: битые записи и «висячие» чанки отбрасываются
- `app/search.py` — косинусная близость, top-K, форматирование результатов для модели
- `app/embeddings.py` — эмбеддинг вопроса; сетевые ошибки превращаются в понятные сообщения

Проект разрабатывается итерациями с зелёным CI — код пишет AI-агент, автор направляет и проверяет.
