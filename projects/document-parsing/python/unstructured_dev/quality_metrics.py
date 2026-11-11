"""Dependency-free metrics used by the OCR and layout benchmark."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any, Iterable, Sequence


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Return Levenshtein distance using memory linear in hypothesis length."""

    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_value in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_value in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1]
                    + (reference_value != hypothesis_value),
                )
            )
        previous = current
    return previous[-1]


def evaluate_ocr(reference: str, hypothesis: str) -> dict[str, float | int]:
    normalized_reference = normalize_text(reference)
    normalized_hypothesis = normalize_text(hypothesis)
    reference_words = normalized_reference.split()
    hypothesis_words = normalized_hypothesis.split()
    character_errors = edit_distance(normalized_reference, normalized_hypothesis)
    word_errors = edit_distance(reference_words, hypothesis_words)
    character_count = max(len(normalized_reference), 1)
    word_count = max(len(reference_words), 1)
    character_error_rate = character_errors / character_count
    word_error_rate = word_errors / word_count
    return {
        "reference_characters": len(normalized_reference),
        "reference_words": len(reference_words),
        "character_errors": character_errors,
        "word_errors": word_errors,
        "character_error_rate": character_error_rate,
        "word_error_rate": word_error_rate,
        "character_accuracy": max(0.0, 1.0 - character_error_rate),
        "word_accuracy": max(0.0, 1.0 - word_error_rate),
    }


def intersection_over_union(first: Sequence[float], second: Sequence[float]) -> float:
    first_x1, first_y1, first_x2, first_y2 = first
    second_x1, second_y1, second_x2, second_y2 = second
    intersection_width = max(0.0, min(first_x2, second_x2) - max(first_x1, second_x1))
    intersection_height = max(0.0, min(first_y2, second_y2) - max(first_y1, second_y1))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first_x2 - first_x1) * max(0.0, first_y2 - first_y1)
    second_area = max(0.0, second_x2 - second_x1) * max(0.0, second_y2 - second_y1)
    union = first_area + second_area - intersection
    return 0.0 if union <= 0 else intersection / union


def normalize_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def evaluate_layout(
    ground_truth: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Greedily match same-class boxes and return strict F1 at an IoU threshold."""

    truth = list(ground_truth)
    predicted = list(predictions)
    candidates = []
    for truth_index, truth_item in enumerate(truth):
        for prediction_index, prediction in enumerate(predicted):
            if normalize_label(str(truth_item["type"])) != normalize_label(
                str(prediction["type"])
            ):
                continue
            iou = intersection_over_union(truth_item["bbox"], prediction["bbox"])
            if iou >= iou_threshold:
                candidates.append((iou, truth_index, prediction_index))

    matched_truth: set[int] = set()
    matched_predictions: set[int] = set()
    matches = []
    for iou, truth_index, prediction_index in sorted(candidates, reverse=True):
        if truth_index in matched_truth or prediction_index in matched_predictions:
            continue
        matched_truth.add(truth_index)
        matched_predictions.add(prediction_index)
        matches.append(
            {
                "ground_truth_id": truth[truth_index].get("id", str(truth_index)),
                "prediction_index": prediction_index,
                "type": truth[truth_index]["type"],
                "iou": iou,
            }
        )

    true_positives = len(matches)
    false_positives = len(predicted) - true_positives
    false_negatives = len(truth) - true_positives
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    class_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"ground_truth": 0, "predicted": 0, "matched": 0}
    )
    for item in truth:
        class_counts[str(item["type"])]["ground_truth"] += 1
    for item in predicted:
        class_counts[str(item["type"])]["predicted"] += 1
    for match in matches:
        class_counts[str(match["type"])]["matched"] += 1

    return {
        "iou_threshold": iou_threshold,
        "ground_truth_boxes": len(truth),
        "predicted_boxes": len(predicted),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": (
            sum(match["iou"] for match in matches) / true_positives
            if true_positives
            else 0.0
        ),
        "matches": matches,
        "classes": dict(sorted(class_counts.items())),
    }
