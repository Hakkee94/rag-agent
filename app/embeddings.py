"""Эмбеддинг вопроса через OpenAI-совместимый API."""

import contextlib
import math

import httpx

from app.config import Settings

EMBED_TIMEOUT_SECONDS = 60.0


class EmbedError(RuntimeError):
    """Эмбеддинг-сервис недоступен или вернул некорректный ответ."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


async def aembed_query(
    text: str,
    settings: Settings,
    client: httpx.AsyncClient,
) -> list[float]:
    """Асинхронный вариант для агента; валидация ответа та же."""
    try:
        response = await client.post(
            f"{settings.embed_base}/embeddings",
            json={"model": settings.embed_model, "input": [text]},
            headers=_auth_headers(settings.embed_api_key),
            timeout=EMBED_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as error:
        raise EmbedError(
            "Эмбеддинг-сервис не ответил вовремя. Проверьте EMBED_BASE.", 504
        ) from error
    except httpx.HTTPError as error:
        # Сетевые ошибки (сервер не запущен, DNS) — самое частое на практике.
        raise EmbedError(
            f"Эмбеддинг-сервис недоступен по адресу {settings.embed_base}. Запущен ли Ollama?"
        ) from error

    if response.status_code != 200:
        status = 502 if response.status_code >= 500 else response.status_code
        raise EmbedError(_upstream_error(response.status_code), status)
    return _extract_embedding(response)


def embed_query(
    text: str,
    settings: Settings,
    client: httpx.Client | None = None,
) -> list[float]:
    """Возвращает вектор вопроса. Свой клиент передаётся в тестах."""
    with contextlib.ExitStack() as stack:
        http = client or stack.enter_context(httpx.Client())
        try:
            response = http.post(
                f"{settings.embed_base}/embeddings",
                json={"model": settings.embed_model, "input": [text]},
                headers=_auth_headers(settings.embed_api_key),
                timeout=EMBED_TIMEOUT_SECONDS,
            )
        except httpx.TimeoutException as error:
            raise EmbedError(
                "Эмбеддинг-сервис не ответил вовремя. Проверьте EMBED_BASE.", 504
            ) from error
        except httpx.HTTPError as error:
            # Сетевые ошибки (сервер не запущен, DNS) — самое частое на практике.
            raise EmbedError(
                f"Эмбеддинг-сервис недоступен по адресу {settings.embed_base}. Запущен ли Ollama?"
            ) from error

    if response.status_code != 200:
        status = 502 if response.status_code >= 500 else response.status_code
        raise EmbedError(_upstream_error(response.status_code), status)
    return _extract_embedding(response)


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _extract_embedding(response: httpx.Response) -> list[float]:
    bad_format = EmbedError("Модель эмбеддингов вернула неожиданный формат ответа.")
    try:
        payload = response.json()
    except ValueError as error:
        raise bad_format from error

    data = payload.get("data") if isinstance(payload, dict) else None
    first = data[0] if isinstance(data, list) and data else None
    embedding: object = first.get("embedding") if isinstance(first, dict) else None
    valid = (
        isinstance(embedding, list)
        and bool(embedding)
        and all(
            type(component) in (int, float) and math.isfinite(component) for component in embedding
        )
    )
    if not valid:
        raise bad_format
    return [float(component) for component in embedding]


def _upstream_error(status: int) -> str:
    messages = {
        400: "Модель эмбеддингов отклонила запрос. Проверьте EMBED_MODEL.",
        401: "Ключ эмбеддинг-модели отклонён. Проверьте EMBED_API_KEY.",
        404: "Модель эмбеддингов не найдена. Проверьте EMBED_MODEL и EMBED_BASE.",
        429: "Слишком много запросов к эмбеддинг-модели. Подождите немного.",
    }
    return messages.get(status, f"Эмбеддинг-сервис недоступен (HTTP {status}).")
