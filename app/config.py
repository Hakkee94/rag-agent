"""Настройки из переменных окружения.

KB_INDEX_PATH — путь к индексу rag-chat (.rag-data/index.json);
LLM_BASE      — базовый адрес OpenAI-совместимого API генерации;
LLM_MODEL     — модель генерации с поддержкой вызова инструментов;
LLM_API_KEY   — ключ API генерации (локальному Ollama не нужен);
EMBED_BASE    — базовый адрес API эмбеддингов;
EMBED_MODEL   — модель эмбеддингов;
EMBED_API_KEY — ключ API эмбеддингов;
AGENT_MAX_STEPS — лимит шагов агента (по умолчанию 6).
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlparse

DEFAULT_LOCAL_BASE = "http://127.0.0.1:11434/v1"
DEFAULT_INDEX_PATH = ".rag-data/index.json"
DEFAULT_MAX_STEPS = 6


class ConfigError(ValueError):
    """Настройки неполны или некорректны."""


@dataclass(frozen=True)
class Settings:
    index_path: str
    llm_base: str
    llm_model: str
    llm_api_key: str
    embed_base: str
    embed_model: str
    embed_api_key: str
    max_steps: int


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    source = os.environ if env is None else env
    llm_model = source.get("LLM_MODEL", "").strip()
    embed_model = source.get("EMBED_MODEL", "").strip()
    if not llm_model or not embed_model:
        raise ConfigError("Задайте переменные окружения LLM_MODEL и EMBED_MODEL.")

    llm_base = _normalize_base(source.get("LLM_BASE") or DEFAULT_LOCAL_BASE, "LLM_BASE")
    embed_raw = source.get("EMBED_BASE") or source.get("LLM_BASE") or DEFAULT_LOCAL_BASE
    embed_base = _normalize_base(embed_raw, "EMBED_BASE")

    raw_steps = source.get("AGENT_MAX_STEPS", str(DEFAULT_MAX_STEPS))
    try:
        max_steps = int(raw_steps)
    except ValueError as error:
        raise ConfigError(
            f"AGENT_MAX_STEPS должен быть целым числом, получено: {raw_steps}."
        ) from error
    if max_steps < 1:
        raise ConfigError("AGENT_MAX_STEPS должен быть не меньше 1.")

    return Settings(
        index_path=source.get("KB_INDEX_PATH") or DEFAULT_INDEX_PATH,
        llm_base=llm_base,
        llm_model=llm_model,
        llm_api_key=source.get("LLM_API_KEY", ""),
        embed_base=embed_base,
        embed_model=embed_model,
        embed_api_key=source.get("EMBED_API_KEY") or source.get("LLM_API_KEY", ""),
        max_steps=max_steps,
    )


def _normalize_base(base: str, name: str) -> str:
    candidate = base.strip().rstrip("/")
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError(f"{name} должен быть http(s)-адресом, получено: {base!r}.")
    return candidate
