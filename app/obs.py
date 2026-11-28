"""Структурные логи агента: одна JSON-строка на событие в stderr.

Формат стабилен и удобно парсится: {"ts": ..., "kind": ..., поля события}.
Логируются укороченные тексты — полные результаты не пишутся.
"""

import json
import sys
import time
from collections.abc import Callable


def _default_sink(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


_SINK: Callable[[str], None] = _default_sink
MAX_LOG_TEXT = 120


def set_sink(sink: Callable[[str], None]) -> None:
    """Подменяет приёмник логов (используется в тестах)."""
    global _SINK
    _SINK = sink


def reset_sink() -> None:
    set_sink(_default_sink)


def log_event(kind: str, **fields: object) -> None:
    record: dict[str, object] = {"ts": round(time.time(), 3), "kind": kind}
    for key, value in fields.items():
        if isinstance(value, str) and len(value) > MAX_LOG_TEXT:
            value = value[:MAX_LOG_TEXT] + "…"
        record[key] = value
    _SINK(json.dumps(record, ensure_ascii=False))
