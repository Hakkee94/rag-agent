"""FastAPI-приложение: POST /api/chat со SSE-стримингом событий агента.

События потока (data: <json>\n\n, в конце data: [DONE]\n\n):
    {"type": "tool_call",   "name": ..., "arguments": {...}}
    {"type": "tool_result", "name": ..., "preview": str}
    {"type": "answer",      "text": str}
    {"error": str}          — сбой внутри потока
"""

import json
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.agent import AgentError, run_agent
from app.cache import TTLCache
from app.config import Settings
from app.index import IndexCorrupted, IndexNotFound, KnowledgeBase, load_knowledge_base

QUESTION_MAX_CHARS = 2000


def _same_origin(request: Request) -> bool:
    """Сравнивает Origin с адресом запроса, игнорируя стандартные порты."""
    origin = request.headers.get("origin")
    if not origin:
        return True
    url = request.url
    default_port = 443 if url.scheme == "https" else 80
    port = url.port or default_port
    expected = url.scheme + "://" + (url.hostname or "")
    if port != default_port:
        expected += f":{port}"
    return origin.rstrip("/") == expected


class ChatRequest(BaseModel):
    question: str


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings,
    knowledge_base: KnowledgeBase,
    client: httpx.AsyncClient,
    embed_cache: TTLCache | None = None,
) -> FastAPI:
    """Фабрика приложения: зависимости передаются явно, поэтому тестируется без сети."""

    cache = embed_cache if embed_cache is not None else TTLCache()
    app = FastAPI(title="rag-agent", version="0.1.0")

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "model": settings.llm_model,
            "docs": len(knowledge_base.docs),
            "chunks": len(knowledge_base.chunks),
            "embed_cache_hits": cache.hits,
            "embed_cache_misses": cache.misses,
        }

    @app.post("/api/chat")
    async def chat(request: Request, body: ChatRequest) -> StreamingResponse:
        if not _same_origin(request):
            return JSONResponse({"error": "Запрос с другого сайта запрещён."}, status_code=403)

        question = body.question.strip()
        if not question:
            return JSONResponse({"error": "Задайте вопрос."}, status_code=400)
        if len(question) > QUESTION_MAX_CHARS:
            return JSONResponse(
                {"error": f"Вопрос слишком длинный: лимит {QUESTION_MAX_CHARS} символов."},
                status_code=400,
            )

        async def event_stream() -> AsyncIterator[str]:
            try:
                async for event in run_agent(question, settings, knowledge_base, client, cache):
                    yield _sse(event)
            except AgentError as error:
                yield _sse({"error": str(error)})
            except RuntimeError as error:
                yield _sse({"error": f"Внутренняя ошибка агента: {error}"})
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def create_default_app() -> FastAPI:
    """Собирает приложение из переменных окружения (для uvicorn app.main:app)."""
    from app.config import ConfigError, load_settings

    try:
        settings = load_settings()
    except ConfigError as error:
        raise SystemExit(f"rag-agent: {error}") from error

    try:
        knowledge_base = load_knowledge_base(settings.index_path)
    except (IndexNotFound, IndexCorrupted) as error:
        # Сервис стартует и с пустой базой: инструменты сами сообщат клиенту.
        print(f"rag-agent: предупреждение — {error}")
        knowledge_base = KnowledgeBase(docs=(), chunks=())

    print(
        f"rag-agent: база {settings.index_path} "
        f"({len(knowledge_base.docs)} документов, "
        f"{len(knowledge_base.chunks)} фрагментов), "
        f"модель {settings.llm_model}"
    )
    return create_app(settings, knowledge_base, httpx.AsyncClient())


def __getattr__(name: str):
    """Ленивая сборка приложения из окружения.

    uvicorn запускается как `uvicorn app.main:app --factory`; ленивость нужна,
    чтобы импорт модуля (например, в тестах) не требовал переменных окружения.
    """
    if name == "app":
        return create_default_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
