from __future__ import annotations

import logging
from dataclasses import dataclass

from models import ParsedDocument, TextBlock

logger = logging.getLogger(__name__)


@dataclass
class OCROutcome:
    text: str
    confidence: float | None
    engine: str


class OCRProcessor:
    def apply(self, parsed: ParsedDocument) -> ParsedDocument:
        for page in parsed.pages:
            if not page.is_scanned:
                continue
            outcome = recognize(page.image_path and _abs_hint(page.image_path))
            # image_path is relative; the caller passes an absolute path via recognize_page.
        return parsed

    def apply_with_paths(self, parsed: ParsedDocument, resolve) -> ParsedDocument:
        for page in parsed.pages:
            if not page.is_scanned:
                page.ocr_engine = None
                page.ocr_confidence = None
                continue
            image_path = resolve(page.image_path)
            outcome = recognize(str(image_path) if image_path else "")
            page.ocr_engine = outcome.engine
            page.ocr_confidence = outcome.confidence
            if outcome.text.strip():
                page.blocks = [
                    TextBlock(
                        block_id=f"p{page.page_number}-ocr",
                        page_number=page.page_number,
                        text=outcome.text.strip(),
                        bbox=(0.0, 0.0, page.width, page.height),
                        font_size=12.0,
                        ocr_confidence=outcome.confidence,
                    )
                ]
        return parsed


def _abs_hint(path: str) -> str:
    return path


def recognize(image_path: str) -> OCROutcome:
    if not image_path:
        return OCROutcome(text="", confidence=None, engine="none")
    paddle = _paddle_ocr(image_path)
    if paddle is not None:
        return paddle
    tesseract = _tesseract_ocr(image_path)
    if tesseract is not None:
        return tesseract
    return OCROutcome(text="", confidence=None, engine="none")


def _paddle_ocr(image_path: str) -> OCROutcome | None:
    try:
        from paddleocr import PaddleOCR
    except Exception:
        return None
    try:
        engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        result = engine.ocr(image_path, cls=True)
    except Exception as exc:
        logger.info("PaddleOCR failed (%s).", exc)
        return OCROutcome(text="", confidence=None, engine="paddleocr")
    lines: list[str] = []
    confidences: list[float] = []
    for page in result or []:
        for item in page or []:
            if len(item) < 2:
                continue
            text, score = item[1][0], item[1][1]
            if text:
                lines.append(str(text))
                confidences.append(float(score))
    confidence = sum(confidences) / len(confidences) if confidences else None
    return OCROutcome(text="\n".join(lines), confidence=confidence, engine="paddleocr")


def _tesseract_ocr(image_path: str) -> OCROutcome | None:
    try:
        import pytesseract
        from PIL import Image
    except Exception:
        return None
    try:
        data = pytesseract.image_to_data(Image.open(image_path), output_type=pytesseract.Output.DICT)
    except Exception as exc:
        logger.info("Tesseract OCR failed (%s).", exc)
        return OCROutcome(text="", confidence=None, engine="tesseract")
    words = []
    confidences = []
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        cleaned = (text or "").strip()
        try:
            conf_value = float(conf)
        except (TypeError, ValueError):
            conf_value = -1
        if cleaned and conf_value >= 0:
            words.append(cleaned)
            confidences.append(conf_value / 100.0)
    confidence = sum(confidences) / len(confidences) if confidences else None
    return OCROutcome(text=" ".join(words), confidence=confidence, engine="tesseract")
