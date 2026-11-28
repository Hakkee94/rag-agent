"""Цикл агента: LLM сама решает, когда вызвать инструменты поиска.

События, которые генерирует run_agent (в порядке появления):
    {"type": "tool_call",   "name": ..., "arguments": {...}}
    {"type": "tool_result", "name": ..., "preview": str}
    {"type": "answer",      "text": str}
"""

import json
import os
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

import httpx

from app.cache import TTLCache
from app.config import Settings
from app.embeddings import aembed_query
from app.index import KnowledgeBase
from app.obs import log_event
from app.search import format_matches, search_top_k

# Таймаут генерации. Reasoning-моделям и холодной загрузке локальных моделей
# нужно время — поднимите CHAT_TIMEOUT_MS, если первый токен не успевает.
_raw_timeout = os.environ.get("CHAT_TIMEOUT_MS", "")
CHAT_TIMEOUT_SECONDS = float(_raw_timeout) / 1000 if _raw_timeout.isdigit() else 120.0

SYSTEM_PROMPT = (
    "Ты агент, который отвечает на вопросы по документам пользователя. "
    "У тебя есть инструменты семантического поиска по его базе знаний. "
    "Если для ответа нужны факты из документов — вызови search_knowledge_base; "
    "можно вызывать несколько раз с разными запросами. "
    "Отвечай на русском языке, кратко и по делу, указывай имена документов. "
    "Если инструментов недостаточно или поиск ничего не дал — так и скажи."
)

TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Семантический поиск по документам пользователя: возвращает ближайшие "
                "по смыслу фрагменты с именами документов и процентом схожести."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Поисковый запрос на естественном языке",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Сколько фрагментов вернуть (1-20), по умолчанию 5",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "Список документов в базе знаний: имена и число фрагментов.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict


class AgentError(RuntimeError):
    """Модель генерации недоступна или вернула некорректный ответ."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


async def run_agent(
    question: str,
    settings: Settings,
    knowledge_base: KnowledgeBase,
    client: httpx.AsyncClient,
    embed_cache: TTLCache | None = None,
) -> AsyncIterator[dict]:
    """Задаёт вопрос модели и выполняет её вызовы инструментов до финального ответа."""
    started = time.perf_counter()
    log_event("agent_start", question=question)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_runs = 0

    for _ in range(settings.max_steps):
        message = await _chat(messages, settings, client, tools=TOOL_SPECS)
        tool_calls = _parse_tool_calls(message)

        if not tool_calls:
            answer = (message.get("content") or "").strip() or "Модель не вернула ответ."
            log_event(
                "agent_done",
                steps=tool_runs + 1,
                seconds=round(time.perf_counter() - started, 2),
                answer=answer,
            )
            yield {"type": "answer", "text": answer}
            return

        messages.append(
            {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": message.get("tool_calls") or [],
            }
        )
        for call in tool_calls:
            yield {"type": "tool_call", "name": call.name, "arguments": call.arguments}
            call_started = time.perf_counter()
            result = await _execute_tool(call, settings, knowledge_base, client, embed_cache)
            tool_runs += 1
            log_event(
                "tool_call",
                name=call.name,
                duration_ms=round((time.perf_counter() - call_started) * 1000),
                ok=not result.startswith("Ошибка вызова"),
                result=result,
            )
            preview = result if len(result) <= 300 else f"{result[:300]}…"
            yield {"type": "tool_result", "name": call.name, "preview": preview}
            messages.append({"role": "tool", "tool_call_id": call.call_id, "content": result})

    # Лимит шагов исчерпан: последний запрос без инструментов вынуждает ответ.
    message = await _chat(messages, settings, client, tools=None)
    answer = (message.get("content") or "").strip() or "Модель не вернула ответ."
    log_event("agent_done", steps=settings.max_steps, answer=answer)
    yield {"type": "answer", "text": answer}


async def _chat(
    messages: Sequence[dict],
    settings: Settings,
    client: httpx.AsyncClient,
    tools: list[dict] | None,
) -> dict:
    body: dict = {
        "model": settings.llm_model,
        "messages": list(messages),
        "stream": False,
        "temperature": 0.2,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    try:
        response = await client.post(
            f"{settings.llm_base}/chat/completions",
            json=body,
            headers=_auth_headers(settings.llm_api_key),
            timeout=CHAT_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise AgentError(
            "Модель генерации не ответила вовремя. Проверьте LLM_BASE.", 504
        ) from error
    except httpx.HTTPError as error:
        raise AgentError(
            f"Модель генерации недоступна по адресу {settings.llm_base}. Запущен ли Ollama?"
        ) from error

    if response.status_code != 200:
        status = 502 if response.status_code >= 500 else response.status_code
        raise AgentError(_upstream_error(response.status_code), status)

    try:
        payload = response.json()
        choice = payload["choices"][0]
        message = choice["message"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise AgentError("Модель генерации вернула неожиданный формат ответа.") from error

    if not isinstance(message, dict):
        raise AgentError("Модель генерации вернула неожиданный формат ответа.")
    return message


def _parse_tool_calls(message: dict) -> list[ToolCall]:
    """Извлекает вызовы инструментов; arguments приходит JSON-строкой."""
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []

    calls: list[ToolCall] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        call_id = item.get("id") or ""
        function = item.get("function") or {}
        name = function.get("name") or ""
        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments or "{}")
            except json.JSONDecodeError:
                # Битый JSON нельзя молча выбросить: у assistant-сообщения есть
                # tool_call id, и протокол требует ответ по каждому вызову.
                # Пустые аргументы дадут модели внятную ошибку вызова.
                arguments = {}
        else:
            arguments = raw_arguments
        if not isinstance(name, str) or not name or not isinstance(arguments, dict):
            continue
        calls.append(ToolCall(call_id=call_id, name=name, arguments=arguments))
    return calls


async def _execute_tool(
    call: ToolCall,
    settings: Settings,
    knowledge_base: KnowledgeBase,
    client: httpx.AsyncClient,
    embed_cache: TTLCache | None = None,
) -> str:
    if call.name == "search_knowledge_base":
        return await _tool_search(call.arguments, settings, knowledge_base, client, embed_cache)
    if call.name == "list_documents":
        if not knowledge_base.docs:
            return "База знаний пуста: документы ещё не проиндексированы."
        return "\n".join(f"{doc.name} — {doc.chunk_count} фрагм." for doc in knowledge_base.docs)
    available = "search_knowledge_base, list_documents"
    return f"Инструмент {call.name!r} не поддерживается. Доступны: {available}."


async def _tool_search(
    arguments: dict,
    settings: Settings,
    knowledge_base: KnowledgeBase,
    client: httpx.AsyncClient,
    embed_cache: TTLCache | None = None,
) -> str:
    if not knowledge_base.chunks:
        return "База знаний пуста: документы ещё не проиндексированы."

    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return "Ошибка вызова: передай непустую строку в поле query."
    if len(query) > 2000:
        return "Ошибка вызова: query длиннее 2000 символов."

    limit = arguments.get("limit", 5)
    if type(limit) is not int or not 1 <= limit <= 20:
        return "Ошибка вызова: limit должен быть целым числом от 1 до 20."

    normalized = query.strip().lower()
    if embed_cache is not None:
        cached = embed_cache.get(normalized)
        if isinstance(cached, list):
            matches = search_top_k(knowledge_base, cached, limit)
            return format_matches(matches)

    try:
        query_vector = await aembed_query(normalized, settings, client)
    except RuntimeError as error:
        return f"Поиск недоступен: {error}"

    if embed_cache is not None:
        embed_cache.set(normalized, query_vector)
    matches = search_top_k(knowledge_base, query_vector, limit)
    return format_matches(matches)


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _upstream_error(status: int) -> str:
    messages = {
        400: "Модель генерации отклонила запрос. Проверьте LLM_MODEL.",
        401: "Ключ модели генерации отклонён. Проверьте LLM_API_KEY.",
        404: "Модель генерации не найдена. Проверьте LLM_MODEL и LLM_BASE.",
        429: "Слишком много запросов к модели. Подождите немного.",
    }
    return messages.get(status, f"Сервис генерации недоступен (HTTP {status}).")
