from __future__ import annotations

import logging
import re

import fitz

from models import ExtractedFigure, ParsedDocument, TextBlock
from storage.file_store import FileStore

logger = logging.getLogger(__name__)
_CAPTION = re.compile(r"\b(figure|chart|diagram)\b", re.IGNORECASE)


class ImageExtractor:
    def __init__(self, file_store: FileStore):
        self.files = file_store

    def extract(self, pdf_path, document_id: str, parsed: ParsedDocument) -> list[ExtractedFigure]:
        figures: list[ExtractedFigure] = []
        document = fitz.open(pdf_path)
        try:
            serial = 0
            for page, parsed_page in zip(document, parsed.pages):
                occupied: list[tuple[float, float, float, float]] = []
                for info in page.get_images(full=True):
                    xref = info[0]
                    try:
                        rects = page.get_image_rects(xref)
                    except Exception:
                        continue
                    for rect in rects:
                        bbox = _clamp(
                            (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                            parsed_page.width,
                            parsed_page.height,
                        )
                        if bbox is None or _overlaps_any(bbox, occupied, 0.6):
                            continue
                        serial += 1
                        path = self._save_crop(page, document_id, parsed_page.page_number, serial, bbox)
                        nearby = _nearby_text(parsed_page.blocks, bbox[1])
                        figures.append(
                            _figure(parsed_page.page_number, bbox, path, "", nearby, "image")
                        )
                        occupied.append(bbox)
                for block in parsed_page.blocks:
                    if not _CAPTION.search(block.text):
                        continue
                    y0 = block.bbox[3]
                    bbox = _clamp(
                        (36.0, y0, parsed_page.width - 36.0, min(parsed_page.height - 36.0, y0 + 260.0)),
                        parsed_page.width,
                        parsed_page.height,
                    )
                    if bbox is None or _overlaps_any(bbox, occupied, 0.5):
                        continue
                    serial += 1
                    path = self._save_crop(page, document_id, parsed_page.page_number, serial, bbox)
                    nearby = _nearby_text(parsed_page.blocks, block.bbox[1])
                    figures.append(
                        _figure(
                            parsed_page.page_number,
                            bbox,
                            path,
                            block.text.strip(),
                            nearby,
                            _figure_type(block.text),
                        )
                    )
                    occupied.append(bbox)
        finally:
            document.close()
        logger.info("Extracted %s figures", len(figures))
        return figures

    def _save_crop(self, page, document_id: str, page_number: int, index: int, bbox) -> str:
        path = self.files.figure_crop_path(document_id, page_number, index)
        pixmap = page.get_pixmap(dpi=120, clip=fitz.Rect(*bbox), alpha=False)
        pixmap.save(path)
        return self.files.rel(path)


def _figure(page_number, bbox, image_path, caption, nearby, figure_type) -> ExtractedFigure:
    return ExtractedFigure(
        page_number=page_number,
        bbox=bbox,
        image_path=image_path,
        caption=caption,
        nearby_text=nearby,
        figure_type=figure_type,
    )


def _figure_type(caption: str) -> str:
    lowered = caption.lower()
    if "chart" in lowered or "trend" in lowered:
        return "chart"
    if "diagram" in lowered:
        return "diagram"
    return "figure"


def _nearby_text(blocks: list[TextBlock], top: float) -> str:
    parts = [block.text.strip() for block in blocks if not block.is_heading and block.bbox[1] >= top - 2]
    return " ".join(part for part in parts if part)[:800]


def _clamp(bbox, width: float, height: float):
    x0, y0, x1, y1 = bbox
    x0 = max(0.0, min(width - 1, x0))
    y0 = max(0.0, min(height - 1, y0))
    x1 = max(0.0, min(width, x1))
    y1 = max(0.0, min(height, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return (x0, y0, x1, y1)


def _overlaps_any(bbox, others, threshold: float) -> bool:
    return any(_iou(bbox, other) >= threshold for other in others)


def _iou(left, right) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    area_left = max(1.0, (left[2] - left[0]) * (left[3] - left[1]))
    area_right = max(1.0, (right[2] - right[0]) * (right[3] - right[1]))
    return intersection / (area_left + area_right - intersection)
