import json
from dataclasses import replace

import httpx
import pytest

from app.config import Settings
from app.embeddings import EmbedError, embed_query

LOCAL = "http://127.0.0.1:11434/v1"
SETTINGS = Settings(
    index_path="index.json",
    llm_base=LOCAL,
    llm_model="gemma3:4b",
    llm_api_key="",
    embed_base=LOCAL,
    embed_model="nomic-embed-text",
    embed_api_key="",
    max_steps=6,
)


def _client(handler: object) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_posts_model_and_input_and_returns_the_vector():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}]})

    assert embed_query("что такое rag", SETTINGS, _client(handler)) == [0.1, 0.2, 0.3]
    assert captured == {
        "url": f"{LOCAL}/embeddings",
        "body": {"model": "nomic-embed-text", "input": ["что такое rag"]},
        "auth": None,
    }


def test_sends_bearer_token_when_key_is_set():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": [{"embedding": [1]}]})

    embed_query("x", replace(SETTINGS, embed_api_key="secret"), _client(handler))
    assert captured["auth"] == "Bearer secret"


@pytest.mark.parametrize(
    ("status", "expected_status", "fragment"),
    [
        (401, 401, "EMBED_API_KEY"),
        (404, 404, "EMBED_MODEL"),
        (429, 429, "Подождите"),
        (500, 502, "недоступен"),
    ],
)
def test_maps_upstream_errors(status, expected_status, fragment):
    client = _client(lambda request: httpx.Response(status, text="nope"))
    with pytest.raises(EmbedError, match=fragment) as info:
        embed_query("x", SETTINGS, client)
    assert info.value.status == expected_status


@pytest.mark.parametrize(
    "payload",
    [
        {"data": []},
        {"data": [{"embedding": ["x"]}]},
        {"data": [{"embedding": []}]},
        {"data": [{"embedding": [True]}]},
        {"unexpected": True},
    ],
)
def test_rejects_malformed_embeddings(payload):
    client = _client(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(EmbedError, match="неожиданный формат"):
        embed_query("x", SETTINGS, client)


def test_rejects_nan_embeddings_from_raw_json():
    # Python читает литерал NaN как float("nan") — валидатор обязан его отбросить.
    raw = '{"data": [{"embedding": [NaN, 0]}]}'
    client = _client(
        lambda request: httpx.Response(200, text=raw, headers={"content-type": "application/json"})
    )
    with pytest.raises(EmbedError, match="неожиданный формат"):
        embed_query("x", SETTINGS, client)


def test_wraps_network_failures():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("fetch failed", request=request)

    with pytest.raises(EmbedError, match="недоступен по адресу") as info:
        embed_query("x", SETTINGS, _client(handler))
    assert info.value.status == 502


def test_wraps_timeouts():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(EmbedError, match="не ответил вовремя") as info:
        embed_query("x", SETTINGS, _client(handler))
    assert info.value.status == 504
