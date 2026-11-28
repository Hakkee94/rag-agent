"""Оценка качества поиска (retrieval eval) по набору вопросов.

Набор — список кейсов: вопрос и подстрока имени документа, которая должна
оказаться в топ-K результатов. Замер без LLM-judge: проверяем только ретривер.
"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from app.index import KnowledgeBase
from app.search import search_top_k


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_doc: str


@dataclass(frozen=True)
class CaseResult:
    question: str
    expected_doc: str
    hit: bool
    best_rank: int
    best_score: int


@dataclass(frozen=True)
class EvalReport:
    results: tuple[CaseResult, ...]

    @property
    def hit_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for case in self.results if case.hit) / len(self.results)


def parse_cases(raw: str) -> tuple[EvalCase, ...]:
    """Читает JSON-набор: [{"question": ..., "expected_doc": ...}, ...]."""
    import json

    value = json.loads(raw)
    if not isinstance(value, list):
        raise ValueError("Набор должен быть JSON-массивом.")
    cases: list[EvalCase] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Каждый кейс должен быть объектом.")
        question = item.get("question")
        expected = item.get("expected_doc")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("У кейса должно быть непустое поле question.")
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError("У кейса должно быть непустое поле expected_doc.")
        cases.append(EvalCase(question=question.strip(), expected_doc=expected.strip()))
    if not cases:
        raise ValueError("Набор пуст.")
    return tuple(cases)


async def score_retrieval(
    knowledge_base: KnowledgeBase,
    cases: Sequence[EvalCase],
    embed_question: Callable[[str], Awaitable[list[float]]],
    limit: int = 5,
) -> EvalReport:
    """Прогоняет кейсы через ретривер и отмечает попадание ожидаемого документа."""
    results: list[CaseResult] = []
    for case in cases:
        vector = await embed_question(case.question)
        matches = search_top_k(knowledge_base, vector, limit)
        best_rank = 0
        best_score = 0
        for position, match in enumerate(matches, start=1):
            if case.expected_doc.lower() in match.doc_name.lower():
                if best_rank == 0:
                    best_rank = position
                best_score = max(best_score, round(match.score * 100))
        results.append(
            CaseResult(
                question=case.question,
                expected_doc=case.expected_doc,
                hit=best_rank > 0,
                best_rank=best_rank,
                best_score=best_score,
            )
        )
    return EvalReport(results=tuple(results))


def _plural_ru(count: int, one: str, few: str, many: str) -> str:
    remainder = count % 100
    if 11 <= remainder <= 14:
        return many
    if remainder % 10 == 1:
        return one
    if 2 <= remainder % 10 <= 4:
        return few
    return many


def format_report(report: EvalReport) -> str:
    lines = ["question | expected | hit | rank | score", "--- | --- | --- | --- | ---"]
    for case in report.results:
        rank = str(case.best_rank) if case.best_rank else "-"
        score = f"{case.best_score}%" if case.best_score else "-"
        mark = "✅" if case.hit else "❌"
        lines.append(f"{case.question} | {case.expected_doc} | {mark} | {rank} | {score}")
    lines.append("")
    total = len(report.results)
    plural = _plural_ru(total, "вопрос", "вопроса", "вопросов")
    lines.append(f"hit-rate: {round(report.hit_rate * 100)}% ({total} {plural})")
    return "\n".join(lines)
