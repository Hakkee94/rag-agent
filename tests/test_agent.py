import json

import httpx
import pytest

from app.agent import AgentError, run_agent
from app.config import Settings
from app.index import Chunk, Document, KnowledgeBase

LOCAL = "http://127.0.0.1:11434/v1"
SETTINGS = Settings(
    index_path="index.json",
    llm_base=LOCAL,
    llm_model="qwen3:4b",
    llm_api_key="",
    embed_base=LOCAL,
    embed_model="nomic-embed-text",
    embed_api_key="",
    max_steps=3,
)

KB = KnowledgeBase(
    docs=(Document("d1", "Шпаргалка по RAG", 1, 1),),
    chunks=(Chunk("d1:0", "d1", "Эмбеддинги превращают текст в векторы чисел", (1.0, 0.0)),),
)


def _assistant(content: str, tool_calls: list | None = None) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}]
    }


def _embed_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0], "index": 0}]})


def _client(chat_responses: list[dict], captured: list | None = None) -> httpx.AsyncClient:
    """Мок-клиент: /embeddings отвечает вектором, /chat/completions — по очереди."""
    counter = {"n": 0}

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return _embed_handler(request)
        if captured is not None:
            captured.append(json.loads(request.content))
        response = chat_responses[min(counter["n"], len(chat_responses) - 1)]
        counter["n"] += 1
        return httpx.Response(200, json=response)

    return httpx.AsyncClient(transport=httpx.MockTransport(route))


def _client_raw(handler: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _collect(question: str, client: httpx.AsyncClient) -> list[dict]:
    return [event async for event in run_agent(question, SETTINGS, KB, client)]


async def test_direct_answer_without_tools():
    captured: list = []
    client = _client([_assistant("Ответ без поиска")], captured)
    events = await _collect("привет", client)

    assert events == [{"type": "answer", "text": "Ответ без поиска"}]
    body = captured[0]
    assert body["model"] == "qwen3:4b"
    assert body["tools"][0]["function"]["name"] == "search_knowledge_base"
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["content"] == "привет"


async def test_tool_call_loop_feeds_results_back():
    captured: list = []
    responses = [
        _assistant(
            "Ищу в документах",
            [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge_base",
                        "arguments": json.dumps({"query": "что такое эмбеддинги"}),
                    },
                }
            ],
        ),
        _assistant("Эмбеддинги — это векторы [Шпаргалка по RAG]"),
    ]
    client = _client(responses, captured)
    events = await _collect("что такое эмбеддинги?", client)

    assert [event["type"] for event in events] == ["tool_call", "tool_result", "answer"]
    assert events[0]["name"] == "search_knowledge_base"
    assert events[0]["arguments"] == {"query": "что такое эмбеддинги"}
    assert "[1] Шпаргалка по RAG (схожесть 100%)" in events[1]["preview"]
    assert events[2]["text"].startswith("Эмбеддинги")

    # Второй запрос содержит ответ ассистента с tool_calls и результат инструмента
    second = captured[1]
    assert second["messages"][2]["role"] == "assistant"
    assert second["messages"][2]["tool_calls"][0]["id"] == "call-1"
    expected = "[1] Шпаргалка по RAG (схожесть 100%)\nЭмбеддинги превращают текст в векторы чисел"
    assert second["messages"][3] == {"role": "tool", "tool_call_id": "call-1", "content": expected}


async def test_list_documents_tool():
    responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "list_documents", "arguments": "{}"},
                }
            ],
        ),
        _assistant("В базе один документ"),
    ]
    client = _client(responses)
    events = await _collect("какие документы есть?", client)

    assert events[1]["preview"] == "Шпаргалка по RAG — 1 фрагм."
    assert events[2]["text"] == "В базе один документ"


async def test_unknown_tool_is_reported_to_the_model():
    responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "delete_everything", "arguments": "{}"},
                }
            ],
        ),
        _assistant("Не буду это делать"),
    ]
    client = _client(responses)
    events = await _collect("удали всё", client)

    assert events[1]["preview"].startswith("Инструмент 'delete_everything' не поддерживается")
    assert events[2]["text"] == "Не буду это делать"


async def test_bad_arguments_are_reported_not_crashing():
    responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_knowledge_base", "arguments": "not json"},
                }
            ],
        ),
        _assistant("Уточните запрос"),
    ]
    client = _client(responses)
    events = await _collect("вопрос", client)

    preview = events[1]["preview"]
    assert preview.startswith("Инструмент") or preview.startswith("Ошибка вызова")


async def test_invalid_query_is_reported_to_the_model():
    responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_knowledge_base", "arguments": "{}"},
                }
            ],
        ),
        _assistant("Нужен запрос"),
    ]
    client = _client(responses)
    events = await _collect("вопрос", client)

    assert events[1]["preview"] == "Ошибка вызова: передай непустую строку в поле query."


async def test_empty_knowledge_base_is_reported():
    empty = KnowledgeBase(docs=KB.docs, chunks=())
    responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge_base",
                        "arguments": json.dumps({"query": "x"}),
                    },
                }
            ],
        ),
        _assistant("База пуста"),
    ]
    client = _client(responses)
    events = [event async for event in run_agent("вопрос", SETTINGS, empty, client)]
    assert events[1]["preview"] == "База знаний пуста: документы ещё не проиндексированы."


async def test_max_steps_force_a_final_answer_without_tools():
    captured: list = []
    endless = _assistant(
        "",
        [
            {
                "id": "c",
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "arguments": json.dumps({"query": "x"}),
                },
            }
        ],
    )
    client = _client([endless] * 10, captured)
    events = await _collect("вопрос", client)

    assert events[-1]["type"] == "answer"
    assert len(captured) == SETTINGS.max_steps + 1, "один дополнительный запрос без инструментов"
    assert "tools" not in captured[-1], "финальный запрос идёт без инструментов"


async def test_search_errors_reach_the_model_as_text():
    def chat_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_assistant(
                "",
                [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "search_knowledge_base",
                            "arguments": json.dumps({"query": "x"}),
                        },
                    }
                ],
            ),
        )

    def broken_embed_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    def router(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return broken_embed_handler(request)
        return chat_handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(router))
    events = await _collect("вопрос", client)
    assert events[1]["preview"].startswith("Поиск недоступен: Эмбеддинг-сервис недоступен")


async def test_upstream_chat_errors_are_readable():
    client = _client_raw(lambda request: httpx.Response(401, text="no"))
    with pytest.raises(AgentError, match="LLM_API_KEY") as info:
        await _collect("вопрос", client)
    assert info.value.status == 401


async def test_chat_timeout_is_wrapped():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client = _client_raw(handler)
    with pytest.raises(AgentError, match="не ответила вовремя") as info:
        await _collect("вопрос", client)
    assert info.value.status == 504
