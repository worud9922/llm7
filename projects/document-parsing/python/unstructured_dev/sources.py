"""Metadata source values for container-provided model adapters."""

from enum import Enum


class AdditionalSource(Enum):
    OCR_EASYOCR = "ocr_easyocr"
    DOCLAYOUT_YOLO = "doclayout_yolo"
