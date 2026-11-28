import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.index import Chunk, Document, KnowledgeBase
from app.main import create_app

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


def _mock_client(chat_responses: list[dict]) -> httpx.AsyncClient:
    counter = {"n": 0}

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0], "index": 0}]})
        response = chat_responses[min(counter["n"], len(chat_responses) - 1)]
        counter["n"] += 1
        return httpx.Response(200, json=response)

    return httpx.AsyncClient(transport=httpx.MockTransport(route))


def _events(raw: str) -> list[dict]:
    events = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        events.append(json.loads(line[5:]))
    return events


def test_health_reports_the_base():
    client = TestClient(create_app(SETTINGS, KB, _mock_client([])))
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "qwen3:4b",
        "docs": 1,
        "chunks": 1,
        "embed_cache_hits": 0,
        "embed_cache_misses": 0,
    }


def test_rejects_foreign_origins():
    client = TestClient(create_app(SETTINGS, KB, _mock_client([])))
    response = client.post(
        "/api/chat", json={"question": "привет"}, headers={"origin": "http://evil.example"}
    )
    assert response.status_code == 403


@pytest.mark.parametrize("question", ["", "   "])
def test_rejects_empty_questions(question):
    client = TestClient(create_app(SETTINGS, KB, _mock_client([])))
    response = client.post("/api/chat", json={"question": question})
    assert response.status_code == 400
    assert response.json()["error"] == "Задайте вопрос."


def test_rejects_overlong_questions():
    client = TestClient(create_app(SETTINGS, KB, _mock_client([])))
    response = client.post("/api/chat", json={"question": "в" * 2001})
    assert response.status_code == 400
    assert "лимит" in response.json()["error"]


def test_streams_a_direct_answer():
    client = TestClient(create_app(SETTINGS, KB, _mock_client([_assistant("Ответ без поиска")])))
    response = client.post("/api/chat", json={"question": "привет"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text
    assert _events(response.text) == [{"type": "answer", "text": "Ответ без поиска"}]


def test_streams_tool_events_in_order():
    chat_responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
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
    client = TestClient(create_app(SETTINGS, KB, _mock_client(chat_responses)))
    response = client.post("/api/chat", json={"question": "что такое эмбеддинги?"})

    events = _events(response.text)
    assert [event["type"] for event in events] == ["tool_call", "tool_result", "answer"]
    assert events[1]["preview"].startswith("[1] Шпаргалка по RAG")
    assert response.text.rstrip().endswith("data: [DONE]")


def test_stream_error_event_when_the_model_fails():
    failing = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(401, text="no"))
    )
    client = TestClient(create_app(SETTINGS, KB, failing))
    response = client.post("/api/chat", json={"question": "привет"})

    assert response.status_code == 200, "ошибка модели уходит событием внутрь потока"
    events = _events(response.text)
    assert any("LLM_API_KEY" in event.get("error", "") for event in events)
