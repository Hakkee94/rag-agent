"""Векторный поиск по индексу: косинусная близость и top-K."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.index import KnowledgeBase

DEFAULT_LIMIT = 5
MAX_LIMIT = 20
EMPTY_RESULT = "Ничего не найдено: в базе знаний нет подходящих фрагментов."


@dataclass(frozen=True)
class SearchMatch:
    doc_name: str
    chunk_id: str
    text: str
    score: float


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Косинусная близость двух векторов; нулевой вектор даёт 0."""
    if len(a) != len(b):
        raise ValueError(f"Размерность векторов не совпадает: {len(a)} и {len(b)}.")
    dot = norm_a = norm_b = 0.0
    for left, right in zip(a, b, strict=True):
        dot += left * right
        norm_a += left * left
        norm_b += right * right
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def search_top_k(
    knowledge_base: KnowledgeBase,
    query_vector: Sequence[float],
    limit: int = DEFAULT_LIMIT,
) -> list[SearchMatch]:
    if type(limit) is not int:
        raise ValueError(f"limit должен быть целым числом, получено: {limit!r}.")
    bounded = max(1, min(limit, MAX_LIMIT))
    names = {doc.id: doc.name for doc in knowledge_base.docs}
    matches = [
        SearchMatch(
            doc_name=names.get(chunk.doc_id, chunk.doc_id),
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=cosine_similarity(query_vector, chunk.vector),
        )
        for chunk in knowledge_base.chunks
    ]
    matches.sort(key=lambda match: match.score, reverse=True)
    return matches[:bounded]


def format_matches(matches: Sequence[SearchMatch]) -> str:
    """Собирает результаты в текст для модели: нумерованные фрагменты."""
    if not matches:
        return EMPTY_RESULT
    return "\n\n".join(
        f"[{number}] {match.doc_name} (схожесть {round(match.score * 100)}%)\n{match.text.strip()}"
        for number, match in enumerate(matches, start=1)
    )
