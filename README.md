# rag-agent — Python-агент над базой знаний rag-chat

Третья часть связки портфолио: Python-сервис, в котором LLM-агент с вызовом инструментов отвечает на вопросы по документам из базы знаний [rag-chat](https://github.com/Hakkee94/rag-chat). Агент сам решает, когда искать: получает вопрос, вызывает инструмент семантического поиска, получает фрагменты и формулирует ответ.

## Стек

- Python 3.12, управление окружением через [uv](https://docs.astral.sh/uv/)
- FastAPI + SSE-стриминг (в разработке)
- httpx для OpenAI-совместимых API (локальный Ollama по умолчанию)
- pytest, ruff (линтер + форматтер), CI на GitHub Actions

## Статус

- [x] Итерация 1 — ядро: загрузка и валидация индекса rag-chat, векторный поиск, эмбеддинги; 48 тестов, ruff, CI
- [x] Итерация 2 — цикл агента: вызов инструментов (search, list_documents) через OpenAI-совместимый API; 59 тестов
- [x] Итерация 3 — FastAPI: POST /api/chat со SSE-стримингом событий агента (tool_call → tool_result → answer), /api/health
- [ ] Итерация 4 — README-демо, интеграция с rag-mcp/rag-chat

## Запуск

Нужен uv и запущенный Ollama. Важно: `LLM_MODEL` должна поддерживать вызов инструментов — например, `qwen3:4b` (gemma3 инструменты не поддерживает).

```bash
uv sync
ollama pull qwen3:4b
ollama pull nomic-embed-text

LLM_MODEL=qwen3:4b EMBED_MODEL=nomic-embed-text KB_INDEX_PATH=/путь/к/rag-chat/.rag-data/index.json \
  uv run uvicorn app.main:app --factory --port 8000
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

## Запуск тестов

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

## Как устроено

- `app/config.py` — настройки из окружения с валидацией
- `app/index.py` — загрузка индекса rag-chat: битые записи и «висячие» чанки отбрасываются
- `app/search.py` — косинусная близость, top-K, форматирование результатов для модели
- `app/embeddings.py` — эмбеддинг вопроса; сетевые ошибки превращаются в понятные сообщения

Проект разрабатывается итерациями с зелёным CI — код пишет AI-агент, автор направляет и проверяет.
