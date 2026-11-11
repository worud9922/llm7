"""DocLayout-YOLO adapter for unstructured-inference."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np

from unstructured_inference.constants import ElementType
from unstructured_inference.inference.layoutelement import LayoutElements
from unstructured_inference.models.unstructuredmodel import (
    UnstructuredObjectDetectionModel,
)

from unstructured_dev.sources import AdditionalSource

if TYPE_CHECKING:
    from PIL import Image as PILImage


MODEL_NAME = "doclayout_yolo"
MODEL_REPOSITORY = "juliozhao/DocLayout-YOLO-DocStructBench"
MODEL_FILENAME = "doclayout_yolo_docstructbench_imgsz1024.pt"
MODEL_REVISION = "8c3299a30b8ff29a1503c4431b035b93220f7b11"

DOCLAYOUT_LABEL_MAP = {
    0: ElementType.TITLE,
    1: ElementType.TEXT,
    3: ElementType.PICTURE,
    4: ElementType.CAPTION,
    5: ElementType.TABLE,
    6: ElementType.CAPTION,
    7: ElementType.FOOTNOTE,
    8: ElementType.FORMULA,
    9: ElementType.CAPTION,
}
ABANDON_CLASS_ID = 2


def _as_numpy(value: Any, *, dtype: type) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


class UnstructuredDocLayoutYoloModel(UnstructuredObjectDetectionModel):
    """Object-detection wrapper for the DocStructBench checkpoint."""

    def initialize(
        self,
        *,
        repo_id: str,
        filename: str,
        revision: str,
        image_size: int = 1024,
        confidence: float = 0.2,
    ) -> None:
        import torch
        from doclayout_yolo import YOLOv10
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        self.model = YOLOv10(model_path)
        self.image_size = image_size
        self.confidence = confidence
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def predict(self, image: PILImage.Image) -> LayoutElements:
        super().predict(image)
        import torch

        with torch.inference_mode():
            results = self.model.predict(
                np.asarray(image.convert("RGB")),
                imgsz=self.image_size,
                conf=self.confidence,
                device=self.device,
                verbose=False,
            )

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return LayoutElements(
                element_coords=np.empty((0, 4), dtype=float),
                element_probs=np.empty((0,), dtype=float),
                element_class_ids=np.empty((0,), dtype=int),
                element_class_id_map=DOCLAYOUT_LABEL_MAP,
                sources=np.empty((0,), dtype=object),
            )

        coordinates = _as_numpy(boxes.xyxy, dtype=float)
        probabilities = _as_numpy(boxes.conf, dtype=float)
        class_ids = _as_numpy(boxes.cls, dtype=int)
        keep = class_ids != ABANDON_CLASS_ID
        coordinates = coordinates[keep]
        probabilities = probabilities[keep]
        class_ids = class_ids[keep]
        order = np.argsort(coordinates[:, 1])

        return LayoutElements(
            element_coords=coordinates[order],
            element_probs=probabilities[order],
            element_class_ids=class_ids[order],
            element_class_id_map=DOCLAYOUT_LABEL_MAP,
            sources=np.asarray(
                [AdditionalSource.DOCLAYOUT_YOLO] * len(order), dtype=object
            ),
        )


def register_doclayout_yolo() -> None:
    """Register the pinned model with unstructured-inference once per process."""

    from unstructured_inference.models import base

    if MODEL_NAME in base.model_config_map:
        return
    base.register_new_model(
        {
            MODEL_NAME: {
                "repo_id": os.getenv("DOCLAYOUT_YOLO_REPOSITORY", MODEL_REPOSITORY),
                "filename": os.getenv("DOCLAYOUT_YOLO_FILENAME", MODEL_FILENAME),
                "revision": os.getenv("DOCLAYOUT_YOLO_REVISION", MODEL_REVISION),
                "image_size": int(os.getenv("DOCLAYOUT_YOLO_IMAGE_SIZE", "1024")),
                "confidence": float(os.getenv("DOCLAYOUT_YOLO_CONFIDENCE", "0.2")),
            }
        },
        UnstructuredDocLayoutYoloModel,
    )
