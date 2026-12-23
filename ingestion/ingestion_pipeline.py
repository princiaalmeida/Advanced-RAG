from __future__ import annotations

from ingestion.chunking import Chunker
from ingestion.image_extractor import ImageExtractor
from ingestion.layout_detector import LayoutDetector
from ingestion.ocr_processor import OCRProcessor
from ingestion.pdf_parser import PDFParser
from ingestion.table_extractor import TableExtractor
from ingestion.vision_analyzer import VisionAnalyzer
from storage.file_store import FileStore


class IngestionPipeline:
    def __init__(self, settings, file_store: FileStore, vision_client=None):
        self.settings = settings
        self.files = file_store
        self.parser = PDFParser(file_store)
        self.ocr = OCRProcessor()
        self.layout = LayoutDetector()
        self.tables = TableExtractor(use_camelot=settings.use_camelot)
        self.images = ImageExtractor(file_store)
        self.vision = VisionAnalyzer(client=vision_client, resolve=file_store.abs)
        self.chunker = Chunker()

    def run(self, document_id: str, pdf_path):
        parsed = self.parser.parse(pdf_path, document_id)
        parsed = self.ocr.apply_with_paths(parsed, self.files.abs)
        self.layout.mark_headings(parsed)
        docling_markdown = self.layout.docling_markdown(pdf_path, self.settings.use_docling)
        tables = self.tables.extract(pdf_path, parsed)
        figures = self.vision.analyze(self.images.extract(pdf_path, document_id, parsed))
        chunks = self.chunker.build(document_id, parsed, tables, figures)
        if docling_markdown and not any(chunk.chunk_type == "text" for chunk in chunks):
            from models import Chunk

            chunks.insert(
                0,
                Chunk(
                    document_id=document_id,
                    chunk_id=f"{document_id}-docling-text-1",
                    chunk_type="text",
                    page_number=1,
                    section="Document",
                    content=docling_markdown[:4000],
                    parent_id=None,
                    source_region={"bbox": [], "image_path": parsed.pages[0].image_path if parsed.pages else None},
                    metadata={"source": "docling"},
                ),
            )
        page_notes = [
            {
                "page_number": page.page_number,
                "scanned": page.is_scanned,
                "native_text_length": page.native_text_length,
                "ocr_engine": page.ocr_engine,
                "ocr_confidence": page.ocr_confidence,
            }
            for page in parsed.pages
        ]
        summary = {"title": parsed.title, "page_count": parsed.page_count, "pages": page_notes}
        return chunks, summary
