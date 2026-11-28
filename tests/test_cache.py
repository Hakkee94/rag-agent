import pytest

from app.cache import TTLCache


def test_set_get_and_miss():
    cache = TTLCache()
    assert cache.get("missing") is None
    cache.set("key", "value")
    assert cache.get("key") == "value"
    assert (cache.hits, cache.misses) == (1, 1)


def test_expired_entry_is_dropped_on_read():
    cache = TTLCache(ttl_seconds=0.01)
    cache.set("key", "value")
    import time

    time.sleep(0.02)
    assert cache.get("key") is None
    assert len(cache) == 0, "expired entry is evicted"


def test_max_size_evicts_the_oldest():
    cache = TTLCache(max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    assert len(cache) == 2
    assert cache.get("a") is None, "oldest entry evicted"
    assert cache.get("c") == 3


def test_recently_used_entry_survives_eviction():
    cache = TTLCache(max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a"), "touch a"
    cache.set("c", 3)
    assert cache.get("a") == 1, "touched entry is not evicted"
    assert cache.get("b") is None


@pytest.mark.parametrize(
    ("ttl", "max_size"),
    [(0, 4), (-1, 4), (10, 0), (10, -2)],
)
def test_rejects_bad_construction(ttl, max_size):
    with pytest.raises(ValueError):
        TTLCache(ttl_seconds=ttl, max_size=max_size)


def test_clear_empties_the_cache():
    cache = TTLCache()
    cache.set("a", 1)
    cache.clear()
    assert cache.get("a") is None
    assert len(cache) == 0
