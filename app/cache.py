"""Простой TTL-кэш в памяти: для эмбеддингов повторных запросов."""

import time
from collections import OrderedDict


class TTLCache:
    """Ключ -> значение с временем жизни и лимитом размера.

    Просроченные записи удаляются при чтении; при переполнении вытесняется
    самая старая по использованию запись (LRU).
    """

    def __init__(self, ttl_seconds: float = 600.0, max_size: int = 256) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds должен быть положительным.")
        if max_size < 1:
            raise ValueError("max_size должен быть не меньше 1.")
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._entries: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> object | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        stored_at, value = entry
        if time.monotonic() - stored_at > self._ttl:
            del self._entries[key]
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key: str, value: object) -> None:
        self._entries[key] = (time.monotonic(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_size:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
