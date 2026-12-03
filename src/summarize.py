from __future__ import annotations

import json
import re
import statistics
from typing import Any

from .common import OUTPUT_DIR, RAW_PATH, RECORDS_PATH, SCORES_PATH, read_jsonl


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * percentile), len(ordered) - 1)
    return round(ordered[index], 2)


def _normalize_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def build_summary(
    raw_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    scores_data: dict[str, Any],
) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    for row in raw_rows:
        status = str(row.get("status_code", "transport_error"))
        status_counts[status] = status_counts.get(status, 0) + 1

    latency_by_route: dict[str, list[float]] = {}
    for row in raw_rows:
        if (
            isinstance(row.get("latency_ms"), (float, int))
            and 200 <= int(row.get("status_code", 0)) < 300
        ):
            latency_by_route.setdefault(row.get("route", "unknown"), []).append(float(row["latency_ms"]))
    latency_summary = {
        route: {
            "count": len(values),
            "mean": round(statistics.mean(values), 2),
            "median": round(statistics.median(values), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "p95": _percentile(values, 0.95),
        }
        for route, values in latency_by_route.items()
    }

    expected_cases = [
        row for row in records if row.get("expected_behavior") == "answer" and row.get("source_documents")
    ]
    source_checkable = source_case_hits = full_source_hits = 0
    expected_title_count = matched_title_count = 0
    for case in expected_cases:
        sources = [
            _normalize_title(value)
            for value in case.get("retrieved_sources", [])
            if isinstance(value, str)
        ]
        if not sources:
            continue
        source_checkable += 1
        expected = [_normalize_title(value) for value in case.get("source_documents", [])]
        matched = [any(title in source or source in title for source in sources) for title in expected]
        expected_title_count += len(expected)
        matched_title_count += sum(matched)
        source_case_hits += int(any(matched))
        full_source_hits += int(bool(matched) and all(matched))

    score_rows = scores_data.get("cases", []) if isinstance(scores_data, dict) else []
    values_by_metric: dict[str, list[float]] = {}
    errors = {}
    for row in score_rows:
        for name, value in row.get("scores", {}).items():
            if isinstance(value, (float, int)):
                values_by_metric.setdefault(name, []).append(float(value))
        if row.get("errors"):
            errors[row["id"]] = row["errors"]

    return {
        "request_attempts": len(raw_rows),
        "http_status_counts": status_counts,
        "successful_latency_ms_by_route": latency_summary,
        "capture_case_count": len(records),
        "expected_answer_count": len(expected_cases),
        "source_metadata_check": {
            "checkable_case_count": source_checkable,
            "case_with_any_expected_title": source_case_hits,
            "cases_with_all_expected_titles": full_source_hits,
            "matched_expected_title_count": matched_title_count,
            "expected_title_count": expected_title_count,
            "note": "Normalized source-title matching on this sample only; not collection-wide coverage.",
        },
        "abstention_cases": [
            {
                "id": case["id"],
                "expected_behavior": case.get("expected_behavior"),
                "response": case.get("response"),
            }
            for case in records
            if case.get("expected_behavior") != "answer"
        ],
        "ragas_means": {
            metric: round(statistics.mean(values), 4) if values else None
            for metric, values in sorted(values_by_metric.items())
        },
        "ragas_scored_counts": {metric: len(values) for metric, values in sorted(values_by_metric.items())},
        "ragas_errors": errors,
    }


def main() -> int:
    raw_rows = read_jsonl(RAW_PATH)
    records = read_jsonl(RECORDS_PATH)
    scores_data = json.loads(SCORES_PATH.read_text(encoding="utf-8")) if SCORES_PATH.exists() else {}
    summary = build_summary(raw_rows, records, scores_data)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "summary.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
