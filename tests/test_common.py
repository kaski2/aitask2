from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.capture import _call
from src.common import extract_answer, extract_contexts, load_testset
from src.evaluate_ragas import _cached_metric_result
from src.summarize import build_summary


class EvaluationTests(unittest.TestCase):
    def test_extract_contexts_and_sources(self) -> None:
        contexts, sources = extract_contexts(
            {"contexts": [{"content": "Relevant chunk", "metadata": {"source": "paper.pdf"}}]}
        )
        self.assertEqual(contexts, ["Relevant chunk"])
        self.assertEqual(sources, ["paper.pdf"])

    def test_extract_plain_context_list_and_chat_answer(self) -> None:
        self.assertEqual(extract_contexts({"context": ["one", "two"]}), (["one", "two"], []))
        self.assertEqual(
            extract_answer({"choices": [{"message": {"content": "Answer"}}]}),
            "Answer",
        )

    def test_extract_answer_rejects_non_chat_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "no choices"):
            extract_answer({"message": "not OpenAI compatible"})

    def test_testset_has_unique_ids_and_expected_references(self) -> None:
        cases = load_testset()
        self.assertEqual(len(cases), 16)
        answer_cases = [case for case in cases if case["expected_behavior"] == "answer"]
        abstention_cases = [case for case in cases if case["expected_behavior"] != "answer"]
        self.assertEqual(len(answer_cases), 13)
        self.assertEqual(len(abstention_cases), 3)
        self.assertTrue(all(case["reference"] and case["source_documents"] for case in answer_cases))
        self.assertTrue(all(case["reference"] is None for case in abstention_cases))

    def test_cache_reuses_success_and_retries_failed_metric(self) -> None:
        previous = {
            "input_fingerprint": "same",
            "scores": {"answer_relevancy": 0.93, "faithfulness": None},
            "errors": {"faithfulness": "InternalServerError"},
        }
        self.assertEqual(_cached_metric_result("answer_relevancy", previous, "same", False), (True, 0.93, None))
        self.assertEqual(_cached_metric_result("faithfulness", previous, "same", False), (False, None, None))

    def test_summary_separates_latency_and_matches_titles_punctuation_insensitively(self) -> None:
        summary = build_summary(
            raw_rows=[
                {"status_code": 200, "latency_ms": 100, "route": "context"},
                {"status_code": 502, "latency_ms": 50, "route": "context"},
            ],
            records=[
                {
                    "id": "answer",
                    "expected_behavior": "answer",
                    "source_documents": ["ReAct: Synergizing Reasoning and Acting"],
                    "retrieved_sources": ["017 - ReAct Synergizing Reasoning and Acting.pdf"],
                },
                {"id": "abstain", "expected_behavior": "abstain", "response": "I don't know."},
            ],
            scores_data={"cases": [{"id": "answer", "scores": {"faithfulness": 0.75}, "errors": {}}]},
        )
        self.assertEqual(summary["successful_latency_ms_by_route"]["context"]["count"], 1)
        self.assertEqual(summary["source_metadata_check"]["case_with_any_expected_title"], 1)
        self.assertEqual(summary["abstention_cases"][0]["id"], "abstain")
        self.assertEqual(summary["ragas_means"]["faithfulness"], 0.75)

    @patch("src.capture.requests.post")
    def test_401_guidance_does_not_expose_key(self, mock_post) -> None:
        class FakeResponse:
            status_code = 401
            text = '{"detail":"Unauthorized"}'

            @staticmethod
            def json():
                return {"detail": "Unauthorized"}

        mock_post.return_value = FakeResponse()
        with tempfile.TemporaryDirectory() as temporary_directory:
            status, _, _, error, attempts = _call(
                case_id="auth-check",
                route="context",
                payload={"query": "test"},
                base_url="https://example.invalid",
                api_key="do-not-print-this",
                timeout=1,
                raw_path=Path(temporary_directory) / "raw.jsonl",
                total_budget=1,
            )
        self.assertEqual((status, attempts), (401, 1))
        self.assertIn("RAG_API_KEY", error)
        self.assertNotIn("do-not-print-this", error)


if __name__ == "__main__":
    unittest.main()
