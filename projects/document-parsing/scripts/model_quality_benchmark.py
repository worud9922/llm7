#!/usr/bin/env python3
"""Compare OCR agents and layout-detection models with reproducible metrics."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_PYTHON = REPOSITORY_ROOT / "python"
if REPOSITORY_PYTHON.is_dir():
    sys.path.insert(0, str(REPOSITORY_PYTHON))

from unstructured_dev.model_selection import (  # noqa: E402
    BUILTIN_LAYOUT_MODELS,
    LAYOUT_MODELS,
    OCR_MODELS,
    PROFILES,
    agpl_models_enabled,
    configure_upstream_environment,
    select_models,
)
from unstructured_dev.quality_metrics import evaluate_layout, evaluate_ocr  # noqa: E402

PADDLE_LANGUAGES = {"eng": "en", "kor": "korean"}
GOOGLE_LANGUAGES = {"eng": "en", "kor": "ko"}
EASYOCR_LANGUAGES = {"eng": "en", "kor": "ko"}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _csv_values(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def _manifest_directory(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    installed = Path("/opt/unstructured-dev/benchmarks/model-quality")
    if installed.is_dir():
        return installed
    return REPOSITORY_ROOT / "benchmarks/model-quality"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if value.get("schema_version") != 1:
        raise ValueError(f"Unsupported benchmark schema in {path}.")
    return value


def _font(size: int, *, bold: bool):
    from PIL import ImageFont

    names = (
        ["/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf"]
    )
    names.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ]
    )
    for name in names:
        if Path(name).is_file():
            return ImageFont.truetype(name, size=size)
    return ImageFont.load_default()


def render_layout_fixture(manifest: dict[str, Any]):
    """Render a deterministic document image and return image plus ground truth."""

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (manifest["width"], manifest["height"]), "white")
    draw = ImageDraw.Draw(image)
    ground_truth = []
    for block in manifest["blocks"]:
        x1, y1, x2, y2 = block["bbox"]
        font = _font(block["font_size"], bold=block["bold"])
        if block["kind"] == "table":
            rows = block["rows"]
            row_height = (y2 - y1) / len(rows)
            column_width = (x2 - x1) / len(rows[0])
            for row_index in range(len(rows) + 1):
                y = round(y1 + row_index * row_height)
                draw.line((x1, y, x2, y), fill="black", width=3)
            for column_index in range(len(rows[0]) + 1):
                x = round(x1 + column_index * column_width)
                draw.line((x, y1, x, y2), fill="black", width=3)
            for row_index, row in enumerate(rows):
                row_font = _font(block["font_size"], bold=row_index == 0)
                for column_index, cell in enumerate(row):
                    draw.text(
                        (
                            x1 + column_index * column_width + 14,
                            y1 + row_index * row_height + 22,
                        ),
                        cell,
                        fill="black",
                        font=row_font,
                    )
        else:
            line_height = block["font_size"] + 15
            for line_index, line in enumerate(block["lines"]):
                draw.text(
                    (x1, y1 + line_index * line_height),
                    line,
                    fill="black",
                    font=font,
                )
        ground_truth.append(
            {"id": block["id"], "type": block["type"], "bbox": block["bbox"]}
        )
    return image, ground_truth


def _prediction_type(value: Any) -> str:
    if hasattr(value, "value"):
        value = value.value
    return str(value)


def normalize_predictions(output: Any, confidence: float) -> list[dict[str, Any]]:
    if hasattr(output, "as_list"):
        elements = output.as_list()
    else:
        elements = list(output)
    predictions = []
    for element in elements:
        bbox = getattr(element, "bbox", None)
        element_type = getattr(element, "type", None)
        probability = getattr(element, "prob", None)
        if bbox is None or element_type is None:
            continue
        if probability is not None and float(probability) < confidence:
            continue
        predictions.append(
            {
                "type": _prediction_type(element_type),
                "bbox": [
                    float(bbox.x1),
                    float(bbox.y1),
                    float(bbox.x2),
                    float(bbox.y2),
                ],
                "confidence": None if probability is None else float(probability),
            }
        )
    return predictions


def benchmark_layout_model(
    model_name: str,
    *,
    image: Any,
    ground_truth: list[dict[str, Any]],
    runs: int,
    confidence: float,
    iou_threshold: float,
) -> dict[str, Any]:
    import gc

    from unstructured_inference.models import base

    try:
        setup_started = time.perf_counter()
        model = base.get_model(model_name)
        setup_seconds = time.perf_counter() - setup_started
        inference_seconds = []
        predictions = []
        for _ in range(runs):
            started = time.perf_counter()
            output = model.predict(image.copy())
            inference_seconds.append(time.perf_counter() - started)
            predictions = normalize_predictions(output, confidence)
        metrics = evaluate_layout(
            ground_truth, predictions, iou_threshold=iou_threshold
        )
        return {
            "name": model_name,
            "status": "ok",
            "setup_seconds": setup_seconds,
            "inference_seconds": inference_seconds,
            "median_inference_seconds": statistics.median(inference_seconds),
            "confidence_threshold": confidence,
            "metrics": metrics,
            "predictions": predictions,
        }
    finally:
        model_cache = getattr(base.models, "models", base.models)
        model_cache.pop(model_name, None)
        if "model" in locals():
            del model
        gc.collect()


def _ocr_language(agent_name: str, language: str) -> str:
    if agent_name == "paddle":
        return PADDLE_LANGUAGES.get(language, "en")
    if agent_name == "google":
        return GOOGLE_LANGUAGES.get(language, language)
    if agent_name == "easyocr":
        return EASYOCR_LANGUAGES.get(language, language)
    return language


def render_ocr_fixture(lines: Sequence[str]):
    """Render newly authored fictional text without external source images."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1400, 280), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((35, 35 + 80 * index), line, fill="black", font=_font(32, bold=False))
    return image


def benchmark_ocr_agent(
    agent_name: str,
    *,
    cases: Iterable[dict[str, Any]],
    source_directory: Path,
    runs: int,
) -> dict[str, Any]:
    from PIL import Image
    from unstructured.partition.utils.ocr_models.ocr_interface import OCRAgent

    results = []
    for case in cases:
        if "synthetic_lines" in case:
            image = render_ocr_fixture(case["synthetic_lines"])
        else:
            source = source_directory / case["source"]
            if not source.is_file():
                raise FileNotFoundError(source)
            with Image.open(source) as original:
                image = original.convert("RGB").crop(tuple(case["crop"]))
        language = _ocr_language(agent_name, case["language"])
        setup_started = time.perf_counter()
        agent = OCRAgent.get_instance(OCR_MODELS[agent_name], language)
        setup_seconds = time.perf_counter() - setup_started
        inference_seconds = []
        hypothesis = ""
        for _ in range(runs):
            started = time.perf_counter()
            hypothesis = agent.get_text_from_image(image)
            inference_seconds.append(time.perf_counter() - started)
        results.append(
            {
                "case": case["id"],
                "language": case["language"],
                "agent_language": language,
                "status": "ok",
                "setup_seconds": setup_seconds,
                "inference_seconds": inference_seconds,
                "median_inference_seconds": statistics.median(inference_seconds),
                "metrics": evaluate_ocr(case["reference"], hypothesis),
                "hypothesis": hypothesis,
            }
        )
    return {
        "name": agent_name,
        "status": "ok",
        "mean_character_accuracy": statistics.mean(
            result["metrics"]["character_accuracy"] for result in results
        ),
        "mean_word_accuracy": statistics.mean(
            result["metrics"]["word_accuracy"] for result in results
        ),
        "median_inference_seconds": statistics.median(
            result["median_inference_seconds"] for result in results
        ),
        "cases": results,
    }


def _error_result(name: str, error: Exception) -> dict[str, str]:
    return {
        "name": name,
        "status": "error",
        "error": f"{type(error).__name__}: {error}",
    }


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# OCR and Layout Model Quality Benchmark",
        "",
        f"- Created: {report['created_at']}",
        f"- Profile: `{report['environment']['profile']}`",
        f"- Runs per case: {report['configuration']['runs']}",
        "",
    ]
    if report["ocr"]:
        lines.extend(
            [
                "## OCR ranking",
                "",
                "| Rank | Agent | Character accuracy | Word accuracy | Median inference | Status |",
                "|---:|---|---:|---:|---:|---|",
            ]
        )
        successful = sorted(
            (item for item in report["ocr"] if item["status"] == "ok"),
            key=lambda item: item["mean_character_accuracy"],
            reverse=True,
        )
        failed = [item for item in report["ocr"] if item["status"] != "ok"]
        for rank, item in enumerate(successful, start=1):
            lines.append(
                f"| {rank} | `{item['name']}` | "
                f"{_percent(item['mean_character_accuracy'])} | "
                f"{_percent(item['mean_word_accuracy'])} | "
                f"{item['median_inference_seconds']:.3f}s | ok |"
            )
        for item in failed:
            lines.append(f"| - | `{item['name']}` | - | - | - | {item['error']} |")
        lines.append("")
    if report["layout"]:
        lines.extend(
            [
                "## Layout ranking",
                "",
                "| Rank | Model | F1 | Precision | Recall | Mean matched IoU | Median inference | Status |",
                "|---:|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        successful = sorted(
            (item for item in report["layout"] if item["status"] == "ok"),
            key=lambda item: item["metrics"]["f1"],
            reverse=True,
        )
        failed = [item for item in report["layout"] if item["status"] != "ok"]
        for rank, item in enumerate(successful, start=1):
            metrics = item["metrics"]
            lines.append(
                f"| {rank} | `{item['name']}` | {_percent(metrics['f1'])} | "
                f"{_percent(metrics['precision'])} | {_percent(metrics['recall'])} | "
                f"{_percent(metrics['mean_matched_iou'])} | "
                f"{item['median_inference_seconds']:.3f}s | ok |"
            )
        for item in failed:
            lines.append(
                f"| - | `{item['name']}` | - | - | - | - | - | {item['error']} |"
            )
        lines.append("")
    if report["quality_gate_failures"]:
        lines.extend(["## Quality gate failures", ""])
        lines.extend(f"- {failure}" for failure in report["quality_gate_failures"])
        lines.append("")
    lines.extend(
        [
            "## Methodology and limits",
            "",
            "OCR quality uses normalized CER/WER against a newly authored synthetic English fixture by default. User-supplied manifests can define additional languages and image crops. Layout quality uses strict same-class greedy matching and F1 at the configured IoU threshold on a deterministic synthetic report. The layout score is useful for regression and relative comparison, but it is not COCO mAP and does not replace evaluation on production documents.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("ocr", "layout", "all"), default="all")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument(
        "--ocr-agents",
        default=os.getenv("UNSTRUCTURED_OCR_MODEL", "tesseract"),
        help="Comma-separated tesseract, easyocr, paddle, or google values.",
    )
    parser.add_argument(
        "--layout-models",
        default=os.getenv("UNSTRUCTURED_LAYOUT_MODEL", "yolox"),
        help="Comma-separated layout model names.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Benchmark every model supported by the selected profile.",
    )
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Permit first-use Hugging Face, EasyOCR, or Paddle model downloads.",
    )
    parser.add_argument(
        "--include-external-services",
        action="store_true",
        help="Permit credentialed Google Vision API calls.",
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--min-ocr-character-accuracy", type=float, default=0.0)
    parser.add_argument("--min-layout-f1", type=float, default=0.0)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/unstructured-model-quality/report.json"),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("/tmp/unstructured-model-quality/report.md"),
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Return success while retaining requested model failures in the report.",
    )
    parser.add_argument("--list-models", action="store_true")
    return parser


def _requested_models(args: argparse.Namespace, profile: str):
    if args.all_models:
        ocr_agents = [] if profile == "slim" else ["tesseract"]
        if profile == "advanced":
            ocr_agents.extend(["easyocr", "paddle"])
        if args.include_external_services:
            ocr_agents.append("google")
        if profile == "slim":
            layout_models = []
        elif profile == "advanced" and agpl_models_enabled():
            layout_models = list(LAYOUT_MODELS)
        else:
            layout_models = list(BUILTIN_LAYOUT_MODELS)
    else:
        ocr_agents = _csv_values(args.ocr_agents)
        layout_models = _csv_values(args.layout_models)
        if ocr_agents == ["auto"]:
            ocr_agents = [] if profile == "slim" else ["tesseract"]
        elif ocr_agents == ["none"]:
            ocr_agents = []
        if layout_models == ["auto"]:
            layout_models = [] if profile == "slim" else ["yolox"]
        elif layout_models == ["none"]:
            layout_models = []
    if args.suite == "ocr":
        layout_models = []
    elif args.suite == "layout":
        ocr_agents = []
    return ocr_agents, layout_models


def _validate_arguments(args: argparse.Namespace) -> None:
    if args.runs < 1:
        raise ValueError("--runs must be at least 1.")
    if not 0 <= args.confidence <= 1:
        raise ValueError("--confidence must be between 0 and 1.")
    if not 0 < args.iou_threshold <= 1:
        raise ValueError("--iou-threshold must be greater than 0 and at most 1.")
    if not 0 <= args.min_ocr_character_accuracy <= 1:
        raise ValueError("--min-ocr-character-accuracy must be between 0 and 1.")
    if not 0 <= args.min_layout_f1 <= 1:
        raise ValueError("--min-layout-f1 must be between 0 and 1.")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_models:
        print(
            json.dumps(
                {"ocr_agents": list(OCR_MODELS), "layout_models": list(LAYOUT_MODELS)},
                indent=2,
            )
        )
        return 0
    try:
        _validate_arguments(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    profile = args.profile or os.getenv("UNSTRUCTURED_PROFILE", "advanced")
    source_directory = args.source_dir or Path(
        os.getenv("UNSTRUCTURED_SOURCE_DIR", "/workspace/unstructured")
    )
    manifest_directory = _manifest_directory(args.manifest_dir)
    ocr_agents, layout_models = _requested_models(args, profile)

    if not args.allow_downloads:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("EASYOCR_DOWNLOAD_ENABLED", "0")
    else:
        os.environ["EASYOCR_DOWNLOAD_ENABLED"] = "1"

    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "profile": profile,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "unstructured": _package_version("unstructured"),
            "unstructured_inference": _package_version("unstructured-inference"),
            "easyocr": _package_version("easyocr"),
        },
        "configuration": {
            "runs": args.runs,
            "confidence": args.confidence,
            "iou_threshold": args.iou_threshold,
            "min_ocr_character_accuracy": args.min_ocr_character_accuracy,
            "min_layout_f1": args.min_layout_f1,
            "allow_downloads": args.allow_downloads,
            "include_external_services": args.include_external_services,
            "ocr_agents": ocr_agents,
            "layout_models": layout_models,
        },
        "ocr": [],
        "layout": [],
        "quality_gate_failures": [],
    }

    ocr_manifest = (
        _read_json(manifest_directory / "ocr-cases.json") if ocr_agents else None
    )
    if layout_models:
        layout_manifest = _read_json(manifest_directory / "layout-synthetic.json")
        image, ground_truth = render_layout_fixture(layout_manifest)
    else:
        image, ground_truth = None, []

    for agent_name in ocr_agents:
        try:
            assert ocr_manifest is not None
            select_models(profile=profile, ocr_model=agent_name, layout_model="none")
            if agent_name == "google" and not args.include_external_services:
                raise ValueError("Google Vision requires --include-external-services.")
            if agent_name in {"easyocr", "paddle"} and not args.allow_downloads:
                raise ValueError(
                    f"{agent_name} requires --allow-downloads on first use."
                )
            report["ocr"].append(
                benchmark_ocr_agent(
                    agent_name,
                    cases=ocr_manifest["cases"],
                    source_directory=source_directory,
                    runs=args.runs,
                )
            )
        except Exception as error:  # retain per-model failures in benchmark output
            report["ocr"].append(_error_result(agent_name, error))

    for model_name in layout_models:
        try:
            selection = select_models(
                profile=profile, ocr_model="none", layout_model=model_name
            )
            configure_upstream_environment(selection)
            report["layout"].append(
                benchmark_layout_model(
                    model_name,
                    image=image,
                    ground_truth=ground_truth,
                    runs=args.runs,
                    confidence=args.confidence,
                    iou_threshold=args.iou_threshold,
                )
            )
        except Exception as error:  # retain per-model failures in benchmark output
            report["layout"].append(_error_result(model_name, error))

    for item in report["ocr"]:
        if (
            item["status"] == "ok"
            and item["mean_character_accuracy"] < args.min_ocr_character_accuracy
        ):
            report["quality_gate_failures"].append(
                f"OCR {item['name']} character accuracy "
                f"{item['mean_character_accuracy']:.4f} is below "
                f"{args.min_ocr_character_accuracy:.4f}."
            )
    for item in report["layout"]:
        if item["status"] == "ok" and item["metrics"]["f1"] < args.min_layout_f1:
            report["quality_gate_failures"].append(
                f"Layout {item['name']} F1 {item['metrics']['f1']:.4f} is below "
                f"{args.min_layout_f1:.4f}."
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"JSON report: {args.output}")
    print(f"Markdown report: {args.markdown_output}")

    failures = [
        item
        for suite_name in ("ocr", "layout")
        for item in report[suite_name]
        if item["status"] != "ok"
    ]
    gate_failed = bool(report["quality_gate_failures"])
    return 0 if args.continue_on_error or (not failures and not gate_failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
