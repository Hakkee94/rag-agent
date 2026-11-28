import json

import httpx

from app.agent import run_agent
from app.cache import TTLCache
from app.config import Settings
from app.index import Chunk, Document, KnowledgeBase
from app.obs import reset_sink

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


def _mock_client(chat_responses: list[dict], embed_calls: list) -> httpx.AsyncClient:
    counter = {"n": 0}

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            embed_calls.append(json.loads(request.content))
            return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0], "index": 0}]})
        response = chat_responses[min(counter["n"], len(chat_responses) - 1)]
        counter["n"] += 1
        return httpx.Response(200, json=response)

    return httpx.AsyncClient(transport=httpx.MockTransport(route))


def _tool_call_response() -> dict:
    return _assistant(
        "",
        [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "arguments": '{"query": "Что такое эмбеддинги?"}',
                },
            }
        ],
    )


async def test_embedding_cache_skips_the_second_call():
    embed_calls: list = []
    tool_call = _tool_call_response()
    client = _mock_client([tool_call, _assistant("Ответ с кэшем")], embed_calls)
    cache = TTLCache()

    events = [event async for event in run_agent("вопрос", SETTINGS, KB, client, embed_cache=cache)]
    assert events[-1]["text"] == "Ответ с кэшем"
    assert len(embed_calls) == 1, "first search embeds the question"
    assert (cache.hits, cache.misses) == (0, 1)

    # Второй прогон со свежим клиентом: тот же tool_call, но эмбеддинг из кэша
    second_client = _mock_client([_tool_call_response(), _assistant("Ответ 2")], embed_calls)
    events = [
        event async for event in run_agent("вопрос", SETTINGS, KB, second_client, embed_cache=cache)
    ]
    assert events[-1]["text"] == "Ответ 2"
    assert len(embed_calls) == 1, "second identical search is served from the cache"
    assert (cache.hits, cache.misses) == (1, 1)
    assert (cache.hits, cache.misses) == (1, 1)


async def test_agent_logs_structured_events(capsys):
    reset_sink()
    client = _mock_client([_assistant("Готово")], [])
    events = [event async for event in run_agent("привет", SETTINGS, KB, client)]
    assert events[-1]["type"] == "answer"

    stderr = capsys.readouterr().err
    records = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
    kinds = [record["kind"] for record in records]
    assert kinds[0] == "agent_start"
    assert kinds[-1] == "agent_done"
    assert records[-1]["steps"] == 1
    assert records[-1]["answer"] == "Готово"


async def test_tool_call_logging_includes_duration(capsys):
    reset_sink()
    chat_responses = [
        _assistant(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge_base",
                        "arguments": '{"query": "эмбеддинги"}',
                    },
                }
            ],
        ),
        _assistant("Нашёл"),
    ]
    client = _mock_client(chat_responses, [])
    events = [event async for event in run_agent("вопрос", SETTINGS, KB, client)]
    assert events[-1]["type"] == "answer"

    stderr = capsys.readouterr().err
    records = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
    tool_records = [record for record in records if record["kind"] == "tool_call"]
    assert len(tool_records) == 1
    assert tool_records[0]["name"] == "search_knowledge_base"
    assert isinstance(tool_records[0]["duration_ms"], int)
    assert tool_records[0]["ok"] is True
    assert len(tool_records[0]["result"]) <= 121, "results are truncated in logs"


async def test_error_events_are_marked_not_ok(capsys):
    reset_sink()
    chat_responses = [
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
        _assistant("Ответ всё равно"),
    ]
    client = _mock_client(chat_responses, [])
    events = [event async for event in run_agent("вопрос", SETTINGS, KB, client)]
    assert events[-1]["type"] == "answer"

    stderr = capsys.readouterr().err
    records = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
    tool_records = [record for record in records if record["kind"] == "tool_call"]
    assert tool_records[0]["ok"] is False
    assert tool_records[0]["result"].startswith("Ошибка вызова")
