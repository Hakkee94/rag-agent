import pytest

from app.index import Chunk, Document, KnowledgeBase
from app.search import (
    EMPTY_RESULT,
    cosine_similarity,
    format_matches,
    search_top_k,
)

KNOWLEDGE_BASE = KnowledgeBase(
    docs=(Document("d1", "Отчёт", 2, 1), Document("d2", "Инструкция", 1, 2)),
    chunks=(
        Chunk("d1:0", "d1", "текст отчёта", (1.0, 0.0)),
        Chunk("d1:1", "d1", "хвост отчёта", (0.9, 0.1)),
        Chunk("d2:0", "d2", "текст инструкции", (0.0, 1.0)),
    ),
)


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == 1
    assert cosine_similarity([1, 0], [0, 1]) == 0
    assert cosine_similarity([1, 0], [-1, 0]) == -1
    assert cosine_similarity([0, 0], [1, 0]) == 0


def test_cosine_similarity_rejects_different_dimensions():
    with pytest.raises(ValueError, match="Размерность"):
        cosine_similarity([1], [1, 0])


def test_orders_by_similarity_and_resolves_doc_names():
    hits = search_top_k(KNOWLEDGE_BASE, [1, 0], 2)
    assert [hit.chunk_id for hit in hits] == ["d1:0", "d1:1"]
    assert hits[0].doc_name == "Отчёт"
    assert hits[0].score > hits[1].score


def test_limit_is_bounded():
    assert len(search_top_k(KNOWLEDGE_BASE, [1, 0])) == 3, "default limit covers the whole base"
    assert len(search_top_k(KNOWLEDGE_BASE, [1, 0], 999)) == 3
    assert len(search_top_k(KNOWLEDGE_BASE, [1, 0], 0)) == 1, "limit below 1 is raised to 1"


@pytest.mark.parametrize("limit", ["2", 2.0, True, None])
def test_limit_must_be_an_int(limit):
    with pytest.raises(ValueError, match="limit"):
        search_top_k(KNOWLEDGE_BASE, [1, 0], limit)


def test_falls_back_to_doc_id_when_meta_is_missing():
    orphan = KnowledgeBase(docs=(), chunks=KNOWLEDGE_BASE.chunks)
    assert search_top_k(orphan, [1, 0], 1)[0].doc_name == "d1"


def test_format_matches():
    text = format_matches(search_top_k(KNOWLEDGE_BASE, [1, 0], 1))
    assert text == "[1] Отчёт (схожесть 100%)\nтекст отчёта"
    assert format_matches([]) == EMPTY_RESULT
