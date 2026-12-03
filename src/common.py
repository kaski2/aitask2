from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TESTSET_PATH = ROOT / "data" / "testset.json"
OUTPUT_DIR = ROOT / "outputs"
RAW_PATH = OUTPUT_DIR / "raw_responses.jsonl"
RECORDS_PATH = OUTPUT_DIR / "evaluation_records.jsonl"
SCORES_PATH = OUTPUT_DIR / "ragas_scores.json"


def load_testset(path: Path = TESTSET_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    ids = [row.get("id") for row in data]
    if any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise ValueError("Every test case must have a non-empty string id")
    if len(ids) != len(set(ids)):
        raise ValueError("Test case ids must be unique")
    return data


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at {path}:{line_number}")
        rows.append(row)
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _source_values(item: dict[str, Any]) -> list[str]:
    sources: list[str] = []
    for key in ("source", "file_name", "filename", "title", "document_id", "uri"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            sources.append(value.strip())
    metadata = item.get("metadata")
    if isinstance(metadata, dict):
        sources.extend(_source_values(metadata))
    return sources


def _item_text(item: dict[str, Any]) -> str | None:
    for key in ("page_content", "content", "text", "chunk", "document"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            nested = _item_text(value)
            if nested:
                return nested
    return None


def extract_contexts(payload: Any) -> tuple[list[str], list[str]]:
    if isinstance(payload, str):
        return ([payload.strip()], []) if payload.strip() else ([], [])
    if isinstance(payload, list):
        texts: list[str] = []
        sources: list[str] = []
        for item in payload:
            if isinstance(item, str) and item.strip():
                texts.append(item.strip())
            elif isinstance(item, dict):
                text = _item_text(item)
                if text:
                    texts.append(text)
                    sources.extend(_source_values(item))
                else:
                    nested_texts, nested_sources = extract_contexts(item)
                    texts.extend(nested_texts)
                    sources.extend(nested_sources)
        return texts, list(dict.fromkeys(sources))
    if isinstance(payload, dict):
        for key in ("contexts", "context", "chunks", "documents", "results", "retrieval"):
            if key in payload:
                texts, sources = extract_contexts(payload[key])
                if texts:
                    return texts, sources
        if isinstance(payload.get("data"), (list, dict)):
            return extract_contexts(payload["data"])
    return [], []


def extract_answer(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Chat completion response must be a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Chat completion response has no choices[0]")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Chat completion response has no string choices[0].message.content")
    return message["content"]
