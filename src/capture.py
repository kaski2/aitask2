from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from .common import (
    OUTPUT_DIR,
    RAW_PATH,
    RECORDS_PATH,
    append_jsonl,
    extract_answer,
    extract_contexts,
    load_testset,
    read_jsonl,
)


MAX_TOTAL_ATTEMPTS = 900
RETRYABLE_STATUSES = {429, 502}


def _payload_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _request_payload(route: str, question: str) -> dict[str, Any]:
    if route == "context":
        return {"query": question}
    return {"messages": [{"role": "user", "content": question}]}


def _call(
    *,
    case_id: str,
    route: str,
    payload: dict[str, Any],
    base_url: str,
    api_key: str,
    timeout: float,
    raw_path: Path,
    total_budget: int,
) -> tuple[int, float, Any, str | None, int]:
    endpoint = "context" if route == "context" else "chat/completions"
    url = f"{base_url.rstrip('/')}/v1/{endpoint}"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    request_hash = _payload_hash(payload)
    attempts_used = 0

    for retry_index in range(3):
        if len(read_jsonl(raw_path)) >= total_budget:
            raise RuntimeError(f"Request budget exhausted ({total_budget} attempts).")
        attempts_used += 1
        started = time.perf_counter()
        status_code = 0
        body_text = ""
        error = None
        response = None
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            status_code = response.status_code
            body_text = response.text
        except requests.RequestException as exc:
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        append_jsonl(
            raw_path,
            {
                "case_id": case_id,
                "route": route,
                "request_hash": request_hash,
                "request": payload,
                "attempt": retry_index + 1,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "status_code": status_code,
                "latency_ms": latency_ms,
                "response_body": body_text,
                "transport_error": error,
            },
        )

        if status_code in RETRYABLE_STATUSES and retry_index < 2:
            time.sleep(5 * (retry_index + 1))
            continue
        if error:
            return status_code, latency_ms, None, error, attempts_used
        try:
            parsed = response.json() if response is not None else None
        except ValueError as exc:
            return status_code, latency_ms, None, f"Invalid JSON response: {exc}", attempts_used
        if status_code == 401:
            return (
                status_code,
                latency_ms,
                parsed,
                "HTTP 401 Unauthorized. Verify RAG_API_KEY is the exact endpoint key, "
                "without a 'Bearer ' prefix, and check for an overriding environment variable.",
                attempts_used,
            )
        if status_code == 403:
            return (
                status_code,
                latency_ms,
                parsed,
                "HTTP 403 Forbidden. Check the endpoint credentials and route permissions.",
                attempts_used,
            )
        if status_code < 200 or status_code >= 300:
            return status_code, latency_ms, parsed, f"HTTP {status_code}; see saved raw response.", attempts_used
        return status_code, latency_ms, parsed, None, attempts_used
    raise AssertionError("Retry loop exited unexpectedly")


def _completed_route_keys(raw_rows: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    return {
        (row["case_id"], row["route"], row["request_hash"])
        for row in raw_rows
        if 200 <= row.get("status_code", 0) < 300
        and not row.get("transport_error")
        and row.get("response_body")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture and cache LiteratureExplorer API responses.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--request-budget", type=int, default=200, help="Maximum 900 total HTTP attempts.")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--testset", type=Path, default=None)
    args = parser.parse_args()
    if not 1 <= args.request_budget <= MAX_TOTAL_ATTEMPTS:
        parser.error(f"--request-budget must be between 1 and {MAX_TOTAL_ATTEMPTS}")
    if args.timeout <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("--timeout must be positive and --limit must be at least 1")

    load_dotenv()
    base_url = os.getenv("RAG_API_BASE_URL", "").strip()
    api_key = os.getenv("RAG_API_KEY", "").strip()
    if not base_url or not api_key:
        parser.error("Set RAG_API_BASE_URL and RAG_API_KEY in .env or the environment.")
    testset = load_testset(args.testset) if args.testset else load_testset()
    if args.limit is not None:
        testset = testset[: args.limit]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_rows = read_jsonl(RAW_PATH)
    complete = _completed_route_keys(raw_rows)
    attempts = len(raw_rows)
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in raw_rows:
        parsed = None
        error = row.get("transport_error")
        if not error and row.get("response_body"):
            try:
                parsed = json.loads(row["response_body"])
            except json.JSONDecodeError as exc:
                error = f"Invalid cached JSON response: {exc}"
        latest[(row["case_id"], row["route"])] = {
            "status_code": row.get("status_code"),
            "latency_ms": row.get("latency_ms"),
            "payload": parsed,
            "error": error,
        }

    for case in testset:
        for route in ("context", "chat"):
            payload = _request_payload(route, case["question"])
            key = (case["id"], route, _payload_hash(payload))
            if key in complete:
                continue
            if attempts >= args.request_budget:
                raise RuntimeError(f"Request budget exhausted ({attempts}/{args.request_budget}).")
            status, latency_ms, parsed, error, used = _call(
                case_id=case["id"],
                route=route,
                payload=payload,
                base_url=base_url,
                api_key=api_key,
                timeout=args.timeout,
                raw_path=RAW_PATH,
                total_budget=args.request_budget,
            )
            attempts += used
            latest[(case["id"], route)] = {
                "status_code": status,
                "latency_ms": latency_ms,
                "payload": parsed,
                "error": error,
            }
            if status < 200 or status >= 300 or error:
                print(f"{case['id']} {route}: HTTP {status}; {error or 'request failed'}", file=sys.stderr)
                if status in (401, 403):
                    raise RuntimeError("Stopped after authentication failure; the attempt is cached.")

    records = []
    for case in testset:
        context_result = latest.get((case["id"], "context"), {})
        chat_result = latest.get((case["id"], "chat"), {})
        retrieved_contexts, retrieved_sources = extract_contexts(context_result.get("payload"))
        try:
            answer = extract_answer(chat_result.get("payload"))
            answer_parse_error = None
        except ValueError as exc:
            answer, answer_parse_error = "", str(exc)
        records.append(
            {
                **case,
                "response": answer,
                "retrieved_contexts": retrieved_contexts,
                "retrieved_sources": retrieved_sources,
                "context_status_code": context_result.get("status_code"),
                "chat_status_code": chat_result.get("status_code"),
                "context_latency_ms": context_result.get("latency_ms"),
                "chat_latency_ms": chat_result.get("latency_ms"),
                "context_error": context_result.get("error"),
                "chat_error": chat_result.get("error"),
                "answer_parse_error": answer_parse_error,
            }
        )
    with RECORDS_PATH.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} records from {attempts} total request attempts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
