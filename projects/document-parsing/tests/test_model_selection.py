from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

from unstructured_dev.model_selection import (
    OCR_MODELS,
    configure_upstream_environment,
    partition_pdf,
    select_models,
)


class ModelSelectionTests(unittest.TestCase):
    def test_auto_disables_models_for_slim(self) -> None:
        selection = select_models(profile="slim", environment={})
        self.assertIsNone(selection.ocr_model)
        self.assertIsNone(selection.layout_model)

    def test_auto_uses_reproducible_basic_defaults(self) -> None:
        selection = select_models(profile="basic", environment={})
        self.assertEqual(selection.ocr_model, "tesseract")
        self.assertEqual(selection.ocr_agent, OCR_MODELS["tesseract"])
        self.assertEqual(selection.layout_model, "yolox")

    def test_paddle_requires_advanced(self) -> None:
        with self.assertRaisesRegex(ValueError, "advanced"):
            select_models(profile="basic", ocr_model="paddle", layout_model="yolox")

    def test_easyocr_requires_advanced(self) -> None:
        with self.assertRaisesRegex(ValueError, "advanced"):
            select_models(profile="basic", ocr_model="easyocr", layout_model="yolox")

    def test_easyocr_maps_to_custom_agent(self) -> None:
        selection = select_models(
            profile="advanced", ocr_model="easyocr", layout_model="yolox"
        )
        self.assertEqual(selection.ocr_agent, OCR_MODELS["easyocr"])

    def test_slim_rejects_explicit_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "slim"):
            select_models(profile="slim", ocr_model="tesseract", layout_model="none")

    def test_unknown_layout_model_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown layout"):
            select_models(
                profile="advanced", ocr_model="tesseract", layout_model="made-up"
            )

    def test_doclayout_yolo_requires_advanced(self) -> None:
        with self.assertRaisesRegex(ValueError, "advanced"):
            select_models(
                profile="basic",
                ocr_model="tesseract",
                layout_model="doclayout_yolo",
            )

    def test_doclayout_yolo_requires_explicit_agpl_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "disabled by default"):
            select_models(
                profile="advanced",
                ocr_model="tesseract",
                layout_model="doclayout_yolo",
                environment={},
            )

    def test_configure_registers_custom_layout_model(self) -> None:
        selection = select_models(
            profile="advanced",
            ocr_model="tesseract",
            layout_model="doclayout_yolo",
            environment={"UNSTRUCTURED_ENABLE_AGPL_MODELS": "true"},
        )
        registrar = Mock()
        module = types.SimpleNamespace(register_doclayout_yolo=registrar)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                "unstructured_dev.model_selection.importlib.import_module",
                return_value=module,
            ),
        ):
            configure_upstream_environment(selection)
            self.assertEqual(
                os.environ["UNSTRUCTURED_DEFAULT_MODEL_NAME"], "doclayout_yolo"
            )

        registrar.assert_called_once_with()

    def test_configure_maps_friendly_values_to_upstream(self) -> None:
        selection = select_models(
            profile="advanced",
            ocr_model="paddle",
            layout_model="yolox_tiny",
            machine="x86_64",
            system="Linux",
        )
        with patch.dict(os.environ, {}, clear=True):
            configure_upstream_environment(selection)
            self.assertEqual(os.environ["OCR_AGENT"], OCR_MODELS["paddle"])
            self.assertEqual(
                os.environ["UNSTRUCTURED_DEFAULT_MODEL_NAME"], "yolox_tiny"
            )

    def test_paddle_rejects_linux_arm64(self) -> None:
        with self.assertRaisesRegex(ValueError, "aarch64 wheel"):
            select_models(
                profile="advanced",
                ocr_model="paddle",
                layout_model="yolox",
                machine="aarch64",
                system="Linux",
            )

    def test_partition_wrapper_routes_both_hidden_and_public_arguments(self) -> None:
        captured: dict[str, object] = {}

        def fake_partition_pdf(*args: object, **kwargs: object) -> dict[str, object]:
            captured.update(kwargs)
            return captured

        unstructured = types.ModuleType("unstructured")
        partition = types.ModuleType("unstructured.partition")
        pdf = types.ModuleType("unstructured.partition.pdf")
        pdf.partition_pdf = fake_partition_pdf  # type: ignore[attr-defined]
        modules = {
            "unstructured": unstructured,
            "unstructured.partition": partition,
            "unstructured.partition.pdf": pdf,
        }
        environment = {
            "UNSTRUCTURED_PROFILE": "basic",
            "UNSTRUCTURED_OCR_MODEL": "tesseract",
            "UNSTRUCTURED_LAYOUT_MODEL": "yolox_tiny",
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, environment, clear=True),
        ):
            result = partition_pdf(filename="sample.pdf", strategy="hi_res")

        self.assertIs(result, captured)
        self.assertEqual(captured["ocr_agent"], OCR_MODELS["tesseract"])
        self.assertEqual(captured["table_ocr_agent"], OCR_MODELS["tesseract"])
        self.assertEqual(captured["hi_res_model_name"], "yolox_tiny")


if __name__ == "__main__":
    unittest.main()
