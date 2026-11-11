from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import model_quality_benchmark as benchmark


class ModelQualityBenchmarkTests(unittest.TestCase):
    def test_all_models_excludes_agpl_model_by_default(self) -> None:
        args = benchmark.build_parser().parse_args(["--all-models"])
        with patch.dict("os.environ", {}, clear=True):
            ocr_agents, layout_models = benchmark._requested_models(args, "advanced")
        self.assertIn("easyocr", ocr_agents)
        self.assertNotIn("doclayout_yolo", layout_models)

    def test_all_models_includes_agpl_model_after_opt_in(self) -> None:
        args = benchmark.build_parser().parse_args(["--all-models"])
        with patch.dict(
            "os.environ", {"UNSTRUCTURED_ENABLE_AGPL_MODELS": "true"}, clear=True
        ):
            _ocr_agents, layout_models = benchmark._requested_models(args, "advanced")
        self.assertIn("doclayout_yolo", layout_models)

    def test_all_models_excludes_advanced_layout_models_for_basic(self) -> None:
        args = benchmark.build_parser().parse_args(["--all-models"])
        _ocr_agents, layout_models = benchmark._requested_models(args, "basic")
        self.assertNotIn("doclayout_yolo", layout_models)

    def test_quality_gate_fails_below_configured_accuracy(self) -> None:
        result = {
            "name": "tesseract",
            "status": "ok",
            "mean_character_accuracy": 0.75,
            "mean_word_accuracy": 0.70,
            "median_inference_seconds": 0.1,
            "cases": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ocr-cases.json").write_text(
                json.dumps({"schema_version": 1, "cases": []}), encoding="utf-8"
            )
            output = root / "report.json"
            markdown = root / "report.md"
            with patch.object(benchmark, "benchmark_ocr_agent", return_value=result):
                exit_code = benchmark.main(
                    [
                        "--suite",
                        "ocr",
                        "--profile",
                        "basic",
                        "--ocr-agents",
                        "tesseract",
                        "--manifest-dir",
                        str(root),
                        "--output",
                        str(output),
                        "--markdown-output",
                        str(markdown),
                        "--min-ocr-character-accuracy",
                        "0.80",
                    ]
                )

            self.assertEqual(exit_code, 1)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["quality_gate_failures"]), 1)
            self.assertIn("below", markdown.read_text(encoding="utf-8"))

    def test_continue_on_error_keeps_failure_but_returns_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ocr-cases.json").write_text(
                json.dumps({"schema_version": 1, "cases": []}), encoding="utf-8"
            )
            with patch.object(
                benchmark,
                "benchmark_ocr_agent",
                side_effect=RuntimeError("model failed"),
            ):
                exit_code = benchmark.main(
                    [
                        "--suite",
                        "ocr",
                        "--profile",
                        "basic",
                        "--ocr-agents",
                        "tesseract",
                        "--manifest-dir",
                        str(root),
                        "--output",
                        str(root / "report.json"),
                        "--markdown-output",
                        str(root / "report.md"),
                        "--continue-on-error",
                    ]
                )
            self.assertEqual(exit_code, 0)
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["ocr"][0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
