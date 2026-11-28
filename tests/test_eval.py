import json

import pytest

from app.eval import (
    CaseResult,
    EvalCase,
    EvalReport,
    format_report,
    parse_cases,
    score_retrieval,
)
from app.index import Chunk, Document, KnowledgeBase

KB = KnowledgeBase(
    docs=(Document("d1", "Правила офиса.md", 2, 1), Document("d2", "Шпаргалка по RAG.md", 1, 2)),
    chunks=(
        Chunk("d1:0", "d1", "Кухня закрывается в 19:00", (1.0, 0.0)),
        Chunk("d1:1", "d1", "Животные по пятницам", (0.9, 0.1)),
        Chunk("d2:0", "d2", "Эмбеддинги — векторы", (0.0, 1.0)),
    ),
)

CASES = [
    EvalCase("Во сколько закрывается кухня?", "Правила офиса"),
    EvalCase("Что такое эмбеддинги?", "Шпаргалка по RAG"),
]


def _fake_embed(direction: str):
    async def embed(question: str) -> list[float]:
        return [1.0, 0.0] if direction in question.lower() else [0.0, 1.0]

    return embed


async def test_scores_hits_and_misses():
    report = await score_retrieval(
        KB,
        [EvalCase("кухня", "Правила офиса"), EvalCase("кухня", "Несуществующий документ")],
        _fake_embed("кухня"),
    )
    assert [case.hit for case in report.results] == [True, False]
    assert report.results[0].best_rank == 1
    assert report.hit_rate == 0.5


async def test_hit_in_top_k_counts_even_if_not_first():
    report = await score_retrieval(
        KB,
        [EvalCase("кухня и эмбеддинги", "Шпаргалка по RAG")],
        _fake_embed("кухня"),
        limit=3,
    )
    assert report.results[0].hit is True
    assert report.results[0].best_rank == 3, "the RAG chunk is third among the whole base"


async def test_doc_name_match_is_case_insensitive():
    report = await score_retrieval(KB, [EvalCase("кухня", "ПРАВИЛА ОФИСА")], _fake_embed("кухня"))
    assert report.results[0].hit is True


def test_parse_cases_valid_json():
    raw = json.dumps([{"question": "в1", "expected_doc": "doc1"}], ensure_ascii=False)
    assert parse_cases(raw) == (EvalCase("в1", "doc1"),)


@pytest.mark.parametrize(
    "raw",
    ["{}", "[]", '[{"question": ""}]', '[{"question": "в"}]', '[{"expected_doc": "д"}]', '["x"]'],
)
def test_parse_cases_rejects_broken_sets(raw):
    with pytest.raises(ValueError):
        parse_cases(raw)


def test_format_report_is_markdown_table():
    report = EvalReport(
        results=(
            CaseResult("в1", "doc1", True, 1, 81),
            CaseResult("в2", "doc2", False, 0, 0),
        )
    )
    text = format_report(report)
    assert text.startswith("question | expected | hit | rank | score")
    assert "✅ | 1 | 81%" in text
    assert "❌ | - | -" in text
    assert text.endswith("hit-rate: 50% (2 вопроса)")
