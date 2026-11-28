"""Скрипт retrieval-eval: прогоняет набор вопросов через ретривер и печатает отчёт.

    uv run python scripts/retrieval_eval.py [--min-hit-rate N]

Набор кейсов — eval/cases.json: [{"question": ..., "expected_doc": ...}, ...].
Нужен запущенный Ollama (эмбеддинг каждого вопроса).
"""

import argparse
import asyncio
import sys
from pathlib import Path

import httpx

# Запуск из scripts/: добавляем корень проекта, чтобы импортировался пакет app.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ConfigError, load_settings  # noqa: E402
from app.embeddings import aembed_query  # noqa: E402
from app.eval import format_report, parse_cases, score_retrieval  # noqa: E402
from app.index import load_knowledge_base  # noqa: E402

CASES_PATH = Path(__file__).resolve().parent.parent / "eval" / "cases.json"


async def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval-eval агента")
    parser.add_argument(
        "--min-hit-rate", type=int, default=0, help="минимальный hit-rate в %% для кода 0"
    )
    args = parser.parse_args()

    try:
        settings = load_settings()
        knowledge_base = load_knowledge_base(settings.index_path)
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print(f"rag-agent: {error}")
        return 2

    cases = parse_cases(CASES_PATH.read_text(encoding="utf-8"))
    embed_calls = {"n": 0}

    async def embed_question(question: str) -> list[float]:
        async with httpx.AsyncClient() as client:
            embed_calls["n"] += 1
            return await aembed_query(question, settings, client)

    report = await score_retrieval(knowledge_base, cases, embed_question)
    print(format_report(report))
    print(f"эмбеддинг-вызовов: {embed_calls['n']}")

    passed = round(report.hit_rate * 100) >= args.min_hit_rate
    if not passed:
        print(f"\nhit-rate ниже порога {args.min_hit_rate}%")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
