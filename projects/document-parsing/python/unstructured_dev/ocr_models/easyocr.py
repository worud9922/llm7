"""EasyOCR adapter for Unstructured's OCRAgent interface."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import numpy as np

from unstructured.documents.elements import ElementType
from unstructured.partition.utils.ocr_models.ocr_interface import OCRAgent

from unstructured_dev.sources import AdditionalSource

if TYPE_CHECKING:
    from PIL import Image as PILImage
    from unstructured_inference.inference.elements import TextRegions
    from unstructured_inference.inference.layoutelement import LayoutElements


TESSERACT_TO_EASYOCR_LANGUAGE = {
    "ara": "ar",
    "ces": "cs",
    "chi_sim": "ch_sim",
    "chi_tra": "ch_tra",
    "deu": "de",
    "eng": "en",
    "fra": "fr",
    "hin": "hi",
    "ita": "it",
    "jpn": "ja",
    "kor": "ko",
    "nld": "nl",
    "pol": "pl",
    "por": "pt",
    "rus": "ru",
    "spa": "es",
    "tha": "th",
    "tur": "tr",
    "ukr": "uk",
    "vie": "vi",
}


def easyocr_languages(language: str | None) -> list[str]:
    """Convert Unstructured/Tesseract language strings to EasyOCR codes."""

    tokens = [
        token.strip().lower()
        for token in re.split(r"[+,]", language or "eng")
        if token.strip()
    ]
    converted = [TESSERACT_TO_EASYOCR_LANGUAGE.get(token, token) for token in tokens]
    return list(dict.fromkeys(converted))


def _downloads_enabled() -> bool:
    return os.getenv("EASYOCR_DOWNLOAD_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }


class OCRAgentEasyOCR(OCRAgent):
    """OCR service implementation backed by EasyOCR 1.7.2."""

    def __init__(self, language: str = "eng") -> None:
        import easyocr
        import torch
        from easyocr.config import all_lang_list

        languages = easyocr_languages(language)
        unsupported = sorted(set(languages) - set(all_lang_list))
        if unsupported:
            raise ValueError(
                "EasyOCR does not support these language codes: "
                f"{', '.join(unsupported)}. Pass EasyOCR codes directly or add a mapping "
                "to TESSERACT_TO_EASYOCR_LANGUAGE."
            )
        self.agent = easyocr.Reader(
            languages,
            gpu=torch.cuda.is_available(),
            download_enabled=_downloads_enabled(),
            verbose=False,
        )

    def is_text_sorted(self) -> bool:
        return False

    def get_text_from_image(self, image: PILImage.Image) -> str:
        return "\n\n".join(self.get_layout_from_image(image).texts)

    def get_layout_from_image(self, image: PILImage.Image) -> TextRegions:
        from unstructured_inference.inference.elements import TextRegion, TextRegions

        regions = []
        for polygon, text, _confidence in self.agent.readtext(
            np.asarray(image), detail=1, paragraph=False
        ):
            cleaned_text = str(text).strip()
            if not cleaned_text:
                continue
            x_values = [float(point[0]) for point in polygon]
            y_values = [float(point[1]) for point in polygon]
            regions.append(
                TextRegion.from_coords(
                    min(x_values),
                    min(y_values),
                    max(x_values),
                    max(y_values),
                    text=cleaned_text,
                    source=AdditionalSource.OCR_EASYOCR,
                )
            )
        return TextRegions.from_list(regions)

    def get_layout_elements_from_image(self, image: PILImage.Image) -> LayoutElements:
        from unstructured_inference.inference.layoutelement import LayoutElements

        regions = self.get_layout_from_image(image)
        return LayoutElements(
            element_coords=regions.element_coords,
            texts=regions.texts,
            sources=regions.sources,
            element_class_ids=np.zeros(regions.texts.shape),
            element_class_id_map={0: ElementType.UNCATEGORIZED_TEXT},
        )
