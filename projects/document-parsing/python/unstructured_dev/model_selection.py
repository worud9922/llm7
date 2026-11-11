"""Validated OCR and layout-model selection for the development container."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

OCR_MODELS = {
    "tesseract": (
        "unstructured.partition.utils.ocr_models.tesseract_ocr.OCRAgentTesseract"
    ),
    "paddle": "unstructured.partition.utils.ocr_models.paddle_ocr.OCRAgentPaddle",
    "easyocr": "unstructured_dev.ocr_models.easyocr.OCRAgentEasyOCR",
    "google": (
        "unstructured.partition.utils.ocr_models.google_vision_ocr.OCRAgentGoogleVision"
    ),
}

BUILTIN_LAYOUT_MODELS = (
    "yolox",
    "yolox_tiny",
    "yolox_quantized",
    "detectron2_onnx",
    "detectron2_quantized",
    "detectron2_mask_rcnn",
)

CUSTOM_LAYOUT_REGISTRARS = {
    "doclayout_yolo": (
        "unstructured_dev.layout_models.doclayout_yolo",
        "register_doclayout_yolo",
    ),
}

AGPL_LAYOUT_MODELS = tuple(CUSTOM_LAYOUT_REGISTRARS)
LAYOUT_MODELS = (*BUILTIN_LAYOUT_MODELS, *CUSTOM_LAYOUT_REGISTRARS)

PROFILES = ("slim", "basic", "advanced")
TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
FALSE_VALUES = frozenset({"", "0", "false", "no", "off"})


@dataclass(frozen=True)
class ModelSelection:
    profile: str
    ocr_model: str | None
    ocr_agent: str | None
    layout_model: str | None


def agpl_models_enabled(environment: Mapping[str, str] | None = None) -> bool:
    """Return whether the caller explicitly accepted AGPL model installation."""

    env = os.environ if environment is None else environment
    value = env.get("UNSTRUCTURED_ENABLE_AGPL_MODELS", "false").strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ValueError("UNSTRUCTURED_ENABLE_AGPL_MODELS must be true or false.")


def _selected_value(
    explicit: str | None,
    environment: Mapping[str, str],
    name: str,
) -> str:
    value = explicit if explicit is not None else environment.get(name, "auto")
    return value.strip().lower() or "auto"


def select_models(
    *,
    profile: str | None = None,
    ocr_model: str | None = None,
    layout_model: str | None = None,
    environment: Mapping[str, str] | None = None,
    machine: str | None = None,
    system: str | None = None,
) -> ModelSelection:
    """Resolve aliases and reject model/profile combinations that cannot run."""

    env = os.environ if environment is None else environment
    selected_profile = (profile or env.get("UNSTRUCTURED_PROFILE", "advanced")).lower()
    if selected_profile not in PROFILES:
        raise ValueError(
            f"Unknown profile {selected_profile!r}; choose {', '.join(PROFILES)}."
        )

    selected_ocr = _selected_value(ocr_model, env, "UNSTRUCTURED_OCR_MODEL")
    selected_layout = _selected_value(layout_model, env, "UNSTRUCTURED_LAYOUT_MODEL")

    if selected_ocr == "auto":
        selected_ocr = "none" if selected_profile == "slim" else "tesseract"
    if selected_layout == "auto":
        selected_layout = "none" if selected_profile == "slim" else "yolox"

    if selected_ocr not in {*OCR_MODELS, "none"}:
        raise ValueError(
            f"Unknown OCR model {selected_ocr!r}; choose auto, none, "
            f"{', '.join(OCR_MODELS)}."
        )
    if selected_layout not in {*LAYOUT_MODELS, "none"}:
        raise ValueError(
            f"Unknown layout model {selected_layout!r}; choose auto, none, "
            f"{', '.join(LAYOUT_MODELS)}."
        )

    if selected_profile == "slim" and (
        selected_ocr != "none" or selected_layout != "none"
    ):
        raise ValueError("The slim profile does not install OCR or layout models.")
    if selected_ocr == "paddle" and selected_profile != "advanced":
        raise ValueError("PaddleOCR requires the advanced profile.")
    if selected_ocr == "easyocr" and selected_profile != "advanced":
        raise ValueError("EasyOCR requires the advanced profile.")
    if selected_layout in CUSTOM_LAYOUT_REGISTRARS and selected_profile != "advanced":
        raise ValueError("DocLayout-YOLO requires the advanced profile.")
    if selected_layout in AGPL_LAYOUT_MODELS and not agpl_models_enabled(env):
        raise ValueError(
            "DocLayout-YOLO is an AGPL model and is disabled by default. "
            "Rebuild with UNSTRUCTURED_ENABLE_AGPL_MODELS=true to opt in."
        )
    selected_machine = (machine or platform.machine()).lower()
    selected_system = (system or platform.system()).lower()
    if (
        selected_ocr == "paddle"
        and selected_system == "linux"
        and selected_machine in {"aarch64", "arm64"}
    ):
        raise ValueError(
            "PaddleOCR is unavailable on Linux ARM64 because the pinned "
            "paddlepaddle>=3.3 runtime has no aarch64 wheel."
        )
    return ModelSelection(
        profile=selected_profile,
        ocr_model=None if selected_ocr == "none" else selected_ocr,
        ocr_agent=None if selected_ocr == "none" else OCR_MODELS[selected_ocr],
        layout_model=None if selected_layout == "none" else selected_layout,
    )


def configure_upstream_environment(selection: ModelSelection) -> None:
    """Map friendly selector names to the variables understood by upstream."""

    if selection.ocr_agent:
        os.environ["OCR_AGENT"] = selection.ocr_agent
    else:
        os.environ.pop("OCR_AGENT", None)
    if selection.layout_model:
        if registrar := CUSTOM_LAYOUT_REGISTRARS.get(selection.layout_model):
            module_name, function_name = registrar
            getattr(importlib.import_module(module_name), function_name)()
        os.environ["UNSTRUCTURED_DEFAULT_MODEL_NAME"] = selection.layout_model
    else:
        os.environ.pop("UNSTRUCTURED_DEFAULT_MODEL_NAME", None)


def partition_pdf(*args: Any, **kwargs: Any) -> Any:
    """Call upstream partition_pdf with the validated global model selection.

    Upstream OCR-only uses ``OCR_AGENT`` while hi-res accepts ``ocr_agent`` as a
    hidden keyword argument. This wrapper configures both paths consistently.
    """

    profile = kwargs.pop("profile", None)
    ocr_model = kwargs.pop("ocr_model", None)
    layout_model = kwargs.pop("layout_model", None)
    selection = select_models(
        profile=profile,
        ocr_model=ocr_model,
        layout_model=layout_model,
    )
    if selection.profile == "slim":
        raise ValueError("PDF partitioning requires the basic or advanced profile.")

    configure_upstream_environment(selection)
    if selection.ocr_agent:
        kwargs.setdefault("ocr_agent", selection.ocr_agent)
        kwargs.setdefault("table_ocr_agent", selection.ocr_agent)
    if selection.layout_model:
        kwargs.setdefault("hi_res_model_name", selection.layout_model)

    from unstructured.partition.pdf import partition_pdf as upstream_partition_pdf

    return upstream_partition_pdf(*args, **kwargs)


def selection_dict(selection: ModelSelection) -> dict[str, str | None]:
    return asdict(selection)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--ocr-model")
    parser.add_argument("--layout-model")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print every supported selector value instead of the active selection.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_models:
        print(
            json.dumps(
                {
                    "ocr_models": list(OCR_MODELS),
                    "layout_models": list(LAYOUT_MODELS),
                    "agpl_opt_in_layout_models": list(AGPL_LAYOUT_MODELS),
                    "agpl_models_enabled": agpl_models_enabled(),
                    "profiles": list(PROFILES),
                },
                indent=2,
            )
        )
        return 0
    try:
        selection = select_models(
            profile=args.profile,
            ocr_model=args.ocr_model,
            layout_model=args.layout_model,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(selection_dict(selection), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
