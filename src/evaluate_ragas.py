from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .common import RECORDS_PATH, SCORES_PATH, read_jsonl


METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
)


def _fingerprint(record: dict[str, Any], model: str) -> str:
    relevant = {
        key: record.get(key)
        for key in ("id", "question", "response", "retrieved_contexts", "reference")
    }
    relevant["judge_model"] = model
    relevant["metrics"] = METRIC_NAMES
    serialized = json.dumps(relevant, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _load_scores(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError(f"Unexpected score file structure in {path}")
    return {row["id"]: row for row in data["cases"] if isinstance(row, dict) and "id" in row}


def _save_scores(path: Path, model: str, cases: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "judge_model": model,
        "metrics": list(METRIC_NAMES),
        "cases": list(cases.values()),
    }
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cached_metric_result(
    name: str,
    previous: dict[str, Any] | None,
    fingerprint: str,
    force: bool,
) -> tuple[bool, float | None, str | None]:
    if force or not previous or previous.get("input_fingerprint") != fingerprint:
        return False, None, None
    previous_score = previous.get("scores", {}).get(name)
    if isinstance(previous_score, (int, float)):
        return True, float(previous_score), None
    previous_error = previous.get("errors", {}).get(name)
    if isinstance(previous_error, str) and previous_error.startswith("Not scored:"):
        return True, None, previous_error
    return False, None, None


async def _evaluate(
    records: list[dict[str, Any]],
    model: str,
    api_base_url: str,
    api_key: str,
    embedding_model: str,
    workers: int,
    force: bool,
    scores_path: Path,
) -> None:
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
            FactualCorrectness,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Evaluation dependencies are missing. Install them with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    client = AsyncOpenAI(api_key=api_key, base_url=api_base_url, timeout=120, max_retries=1)
    llm = llm_factory(model, client=client)
    embeddings = embedding_factory("openai", model=embedding_model, client=client)
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "factual_correctness": FactualCorrectness(llm=llm),
    }
    semaphore = asyncio.Semaphore(workers)
    cached = _load_scores(scores_path)

    for record in records:
        if record.get("expected_behavior") != "answer" or not record.get("reference"):
            continue
        key = _fingerprint(record, model)
        previous = cached.get(record["id"])

        scores: dict[str, float | None] = {}
        errors: dict[str, str] = {}

        async def score_metric(name: str, metric: Any) -> None:
            is_cached, cached_score, cached_error = _cached_metric_result(
                name, previous, key, force
            )
            if is_cached:
                scores[name] = cached_score
                if cached_error:
                    errors[name] = cached_error
                return

            if name in ("faithfulness", "context_precision", "context_recall") and not record.get(
                "retrieved_contexts"
            ):
                scores[name] = None
                errors[name] = "Not scored: the retrieval endpoint returned no parsable context chunks."
                return
            if name == "faithfulness":
                arguments = {
                    "user_input": record["question"],
                    "response": record.get("response", ""),
                    "retrieved_contexts": record.get("retrieved_contexts", []),
                }
            elif name == "answer_relevancy":
                arguments = {
                    "user_input": record["question"],
                    "response": record.get("response", ""),
                }
            elif name in ("context_precision", "context_recall"):
                arguments = {
                    "user_input": record["question"],
                    "reference": record["reference"],
                    "retrieved_contexts": record.get("retrieved_contexts", []),
                }
            else:
                arguments = {
                    "response": record.get("response", ""),
                    "reference": record["reference"],
                }

            try:
                async with semaphore:
                    result = await metric.ascore(**arguments)
                scores[name] = float(result.value) if result.value is not None else None
            except Exception as exc:
                scores[name] = None
                errors[name] = f"{type(exc).__name__}: {exc}"

        await asyncio.gather(*(score_metric(name, metric) for name, metric in metrics.items()))
        cached[record["id"]] = {
            "id": record["id"],
            "question_type": record.get("question_type"),
            "difficulty": record.get("difficulty"),
            "input_fingerprint": key,
            "scores": scores,
            "errors": errors,
        }
        _save_scores(scores_path, model, cached)
        print(f"Scored {record['id']}: {scores}")

    await client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cached Ragas metrics over captured API records.")
    parser.add_argument("--model", choices=("small", "large"), default="large")
    parser.add_argument("--workers", type=int, default=4, help="Maximum concurrent judge calls (1-4).")
    parser.add_argument("--force", action="store_true", help="Recompute scores even if cached.")
    parser.add_argument("--records", type=Path, default=RECORDS_PATH)
    parser.add_argument("--scores", type=Path, default=SCORES_PATH)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")
    load_dotenv()
    model_var = "JUDGE_MODEL_LARGE" if args.model == "large" else "JUDGE_MODEL_SMALL"
    api_base_url = os.getenv("JUDGE_API_BASE_URL", "").strip()
    api_key = os.getenv("JUDGE_API_KEY", "").strip()
    model = os.getenv(model_var, "").strip()
    embedding_model = os.getenv("JUDGE_EMBEDDING_MODEL", "").strip()
    if not all((api_base_url, api_key, model, embedding_model)):
        parser.error(
            "Set JUDGE_API_BASE_URL, JUDGE_API_KEY, the selected judge model ID, "
            "and JUDGE_EMBEDDING_MODEL in .env or the environment."
        )
    records = read_jsonl(args.records)
    if not records:
        parser.error(f"No captured records found at {args.records}. Run capture.py first.")
    asyncio.run(
        _evaluate(
            records=records,
            model=model,
            api_base_url=api_base_url,
            api_key=api_key,
            embedding_model=embedding_model,
            workers=args.workers,
            force=args.force,
            scores_path=args.scores,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
