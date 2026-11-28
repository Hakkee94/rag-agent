import pytest

from app.config import ConfigError, load_settings

LOCAL = "http://127.0.0.1:11434/v1"


def test_requires_both_models():
    with pytest.raises(ConfigError, match="LLM_MODEL и EMBED_MODEL"):
        load_settings({})
    with pytest.raises(ConfigError):
        load_settings({"LLM_MODEL": "gemma3:4b"})
    with pytest.raises(ConfigError):
        load_settings({"EMBED_MODEL": "nomic-embed-text"})


def test_defaults_to_local_ollama():
    settings = load_settings({"LLM_MODEL": "gemma3:4b", "EMBED_MODEL": "nomic-embed-text"})
    assert settings.llm_base == LOCAL
    assert settings.embed_base == LOCAL
    assert settings.llm_api_key == ""
    assert settings.embed_api_key == ""
    assert settings.max_steps == 6
    assert settings.index_path == ".rag-data/index.json"


def test_custom_bases_keys_and_limits():
    settings = load_settings(
        {
            "LLM_BASE": "https://api.example.com/v1/",
            "LLM_API_KEY": "key",
            "LLM_MODEL": "m",
            "EMBED_MODEL": "e",
            "EMBED_BASE": "http://127.0.0.1:11434/v1/",
            "EMBED_API_KEY": "ek",
            "KB_INDEX_PATH": "/tmp/index.json",
            "AGENT_MAX_STEPS": "3",
        }
    )
    assert settings.llm_base == "https://api.example.com/v1", "trailing slash is stripped"
    assert settings.embed_base == "http://127.0.0.1:11434/v1"
    assert settings.llm_api_key == "key"
    assert settings.embed_api_key == "ek"
    assert settings.index_path == "/tmp/index.json"
    assert settings.max_steps == 3


def test_embed_key_falls_back_to_llm_key():
    settings = load_settings({"LLM_API_KEY": "key", "LLM_MODEL": "m", "EMBED_MODEL": "e"})
    assert settings.embed_api_key == "key"


@pytest.mark.parametrize("name", ["LLM_BASE", "EMBED_BASE"])
@pytest.mark.parametrize("base", ["not a url", "javascript:alert(1)", "ftp://host"])
def test_rejects_non_http_bases(name, base):
    with pytest.raises(ConfigError, match=name):
        load_settings({"LLM_MODEL": "m", "EMBED_MODEL": "e", name: base})


@pytest.mark.parametrize("value", ["abc", "0", "-1", ""])
def test_rejects_bad_max_steps(value):
    with pytest.raises(ConfigError, match="AGENT_MAX_STEPS"):
        load_settings({"LLM_MODEL": "m", "EMBED_MODEL": "e", "AGENT_MAX_STEPS": value})
