from __future__ import annotations

import unittest

from unstructured_dev.quality_metrics import (
    edit_distance,
    evaluate_layout,
    evaluate_ocr,
    intersection_over_union,
    normalize_text,
)


class QualityMetricTests(unittest.TestCase):
    def test_normalize_text_is_unicode_and_whitespace_stable(self) -> None:
        self.assertEqual(normalize_text("Ａ  Test\n문장"), "a test 문장")

    def test_edit_distance(self) -> None:
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance([], []), 0)

    def test_exact_ocr_result_has_perfect_accuracy(self) -> None:
        metrics = evaluate_ocr("Hello 세계", "hello\n세계")
        self.assertEqual(metrics["character_error_rate"], 0)
        self.assertEqual(metrics["word_error_rate"], 0)
        self.assertEqual(metrics["character_accuracy"], 1)

    def test_ocr_deletion_is_counted(self) -> None:
        metrics = evaluate_ocr("one two three", "one three")
        self.assertEqual(metrics["word_errors"], 1)
        self.assertAlmostEqual(metrics["word_error_rate"], 1 / 3)

    def test_iou(self) -> None:
        self.assertEqual(intersection_over_union([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(intersection_over_union([0, 0, 2, 2], [3, 3, 4, 4]), 0)
        self.assertAlmostEqual(
            intersection_over_union([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3
        )

    def test_layout_requires_same_class_and_sufficient_overlap(self) -> None:
        truth = [
            {"id": "title", "type": "Title", "bbox": [0, 0, 100, 50]},
            {"id": "table", "type": "Table", "bbox": [0, 60, 100, 160]},
        ]
        predictions = [
            {"type": "Title", "bbox": [0, 0, 100, 50]},
            {"type": "Text", "bbox": [0, 60, 100, 160]},
        ]
        metrics = evaluate_layout(truth, predictions, iou_threshold=0.5)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
