from __future__ import annotations

import logging

from models import ParsedDocument

logger = logging.getLogger(__name__)


class LayoutDetector:
    def mark_headings(self, parsed: ParsedDocument) -> None:
        for page in parsed.pages:
            sizes = [block.font_size for block in page.blocks]
            if not sizes:
                continue
            median = sorted(sizes)[len(sizes) // 2]
            for block in page.blocks:
                words = block.text.split()
                block.is_heading = (
                    block.font_size >= median + 3
                    and 0 < len(words) <= 10
                    and len(block.text) <= 80
                    and "\n" not in block.text
                )

    def docling_markdown(self, pdf_path, enabled: bool) -> str | None:
        if not enabled:
            return None
        try:
            from docling.document_converter import DocumentConverter

            result = DocumentConverter().convert(str(pdf_path))
            markdown = result.document.export_to_markdown()
            logger.info("Docling exported markdown for %s", pdf_path)
            return markdown
        except Exception as exc:
            logger.info("Docling was not used (%s).", exc)
            return None
