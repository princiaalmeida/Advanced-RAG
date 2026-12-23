from __future__ import annotations

import logging

import fitz

from errors import IngestionError
from models import ParsedDocument, ParsedPage, TextBlock
from storage.file_store import FileStore

logger = logging.getLogger(__name__)
SCANNED_TEXT_THRESHOLD = 25


class PDFParser:
    def __init__(self, file_store: FileStore):
        self.files = file_store

    def parse(self, pdf_path, document_id: str) -> ParsedDocument:
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise IngestionError(f"Could not open the PDF: {exc}") from exc
        try:
            if document.needs_pass:
                raise IngestionError("Encrypted PDFs are not supported.")
            if document.page_count == 0:
                raise IngestionError("The PDF has no pages.")
            pages: list[ParsedPage] = []
            for index, page in enumerate(document, start=1):
                image_path = self.files.page_image_path(document_id, index)
                pixmap = page.get_pixmap(dpi=110, alpha=False)
                pixmap.save(image_path)
                native = page.get_text("text") or ""
                blocks = _text_blocks(page, index)
                pages.append(
                    ParsedPage(
                        page_number=index,
                        width=float(page.rect.width),
                        height=float(page.rect.height),
                        image_path=self.files.rel(image_path),
                        is_scanned=len(native.strip()) < SCANNED_TEXT_THRESHOLD,
                        native_text_length=len(native.strip()),
                        blocks=blocks,
                    )
                )
            metadata = document.metadata or {}
            title = (metadata.get("title") or "").strip()
            return ParsedDocument(title=title, page_count=document.page_count, pages=pages)
        finally:
            document.close()


def _text_blocks(page, page_number: int) -> list[TextBlock]:
    data = page.get_text("dict")
    blocks: list[TextBlock] = []
    for block_index, block in enumerate(data.get("blocks", []), start=1):
        if block.get("type") != 0:
            continue
        lines: list[str] = []
        sizes: list[float] = []
        for line in block.get("lines", []):
            pieces = []
            for span in line.get("spans", []):
                pieces.append(span.get("text", ""))
                sizes.append(float(span.get("size") or 0))
            line_text = "".join(pieces).strip()
            if line_text:
                lines.append(line_text)
        text = "\n".join(lines).strip()
        if not text:
            continue
        bbox = tuple(float(value) for value in block["bbox"])
        font_size = sum(sizes) / len(sizes) if sizes else 11.0
        blocks.append(
            TextBlock(
                block_id=f"p{page_number}-b{block_index}",
                page_number=page_number,
                text=text,
                bbox=bbox,  # type: ignore[arg-type]
                font_size=font_size,
            )
        )
    blocks.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
    logger.debug("Page %s produced %s text blocks", page_number, len(blocks))
    return blocks
