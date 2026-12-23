from __future__ import annotations

import logging
import re

import fitz

from models import ExtractedTable, ParsedDocument, TextBlock

logger = logging.getLogger(__name__)
_NUMBER = re.compile(r"^\$?\d[\d,]*(?:\.\d+)?%?$")


class TableExtractor:
    def __init__(self, use_camelot: bool = False):
        self.use_camelot = use_camelot

    def extract(self, pdf_path, parsed: ParsedDocument) -> list[ExtractedTable]:
        tables = self._from_pymupdf(pdf_path, parsed)
        if not tables and self.use_camelot:
            tables = self._from_camelot(pdf_path, parsed)
        covered_pages = {table.page_number for table in tables}
        for page in parsed.pages:
            if page.page_number in covered_pages:
                continue
            tables.extend(self._from_aligned_blocks(page))
        logger.info("Extracted %s tables", len(tables))
        return tables

    def _from_pymupdf(self, pdf_path, parsed: ParsedDocument) -> list[ExtractedTable]:
        tables: list[ExtractedTable] = []
        document = fitz.open(pdf_path)
        try:
            for page_number, page in enumerate(document, start=1):
                parsed_page = parsed.pages[page_number - 1]
                try:
                    finder = page.find_tables()
                except Exception as exc:
                    logger.info("Table detection failed on page %s (%s).", page_number, exc)
                    continue
                found = list(getattr(finder, "tables", finder))
                for table in found:
                    raw_rows = table.extract() or []
                    rows = _clean_rows(raw_rows)
                    if len(rows) < 2:
                        continue
                    bbox = tuple(float(value) for value in table.bbox)
                    title_block = _title_above(parsed_page.blocks, bbox)
                    block_ids = _blocks_inside(parsed_page.blocks, bbox)
                    if title_block and title_block.block_id not in block_ids:
                        block_ids.append(title_block.block_id)
                    tables.append(
                        ExtractedTable(
                            page_number=page_number,
                            rows=rows,
                            bbox=bbox,  # type: ignore[arg-type]
                            title=title_block.text if title_block else "",
                            block_ids=block_ids,
                        )
                    )
        finally:
            document.close()
        return _dedupe_tables(tables)

    def _from_camelot(self, pdf_path, parsed: ParsedDocument) -> list[ExtractedTable]:
        try:
            import camelot
        except Exception as exc:
            logger.info("Camelot is not available (%s).", exc)
            return []
        try:
            found = camelot.read_pdf(str(pdf_path), pages="all", flavor="lattice")
        except Exception as exc:
            logger.info("Camelot failed (%s).", exc)
            return []
        tables: list[ExtractedTable] = []
        for item in found:
            rows = _clean_rows(item.df.values.tolist())
            if len(rows) < 2:
                continue
            page_number = int(item.page)
            parsed_page = parsed.pages[page_number - 1]
            bbox = (0.0, 0.0, parsed_page.width, parsed_page.height)
            tables.append(
                ExtractedTable(
                    page_number=page_number,
                    rows=rows,
                    bbox=bbox,
                    title="",
                    block_ids=[block.block_id for block in parsed_page.blocks],
                )
            )
        return tables

    def _from_aligned_blocks(self, page) -> list[ExtractedTable]:
        clusters = _cluster_rows(page.blocks)
        groups: list[list[list[TextBlock]]] = []
        current: list[list[TextBlock]] = []
        for cluster in clusters:
            if _looks_like_table_row(cluster):
                current.append(cluster)
            elif current:
                if len(current) >= 2:
                    groups.append(current)
                current = []
        if len(current) >= 2:
            groups.append(current)
        tables: list[ExtractedTable] = []
        for group in groups:
            width = max(len(row) for row in group)
            rows = [[block.text.strip() for block in row] + [""] * (width - len(row)) for row in group]
            member_blocks = [block for row in group for block in row]
            bbox = _union([block.bbox for block in member_blocks])
            title_block = _title_above(page.blocks, bbox)
            block_ids = [block.block_id for block in member_blocks]
            if title_block:
                block_ids.append(title_block.block_id)
            tables.append(
                ExtractedTable(
                    page_number=page.page_number,
                    rows=rows,
                    bbox=bbox,
                    title=title_block.text if title_block else "",
                    block_ids=block_ids,
                )
            )
        return tables


def _clean_rows(raw_rows) -> list[list[str]]:
    rows = []
    for row in raw_rows:
        cells = ["" if cell is None else str(cell).strip() for cell in row]
        if any(cells):
            rows.append(cells)
    return rows


def _looks_like_table_row(blocks: list[TextBlock]) -> bool:
    if len(blocks) < 2 or len(blocks) > 6:
        return False
    texts = [block.text.strip() for block in blocks]
    if any(len(text) > 40 or "\n" in text for text in texts):
        return False
    return any(_NUMBER.match(text.replace(" ", "")) for text in texts) or all(len(text.split()) <= 3 for text in texts)


def _cluster_rows(blocks: list[TextBlock]) -> list[list[TextBlock]]:
    ordered = sorted(blocks, key=lambda block: (block.bbox[1], block.bbox[0]))
    clusters: list[list[TextBlock]] = []
    for block in ordered:
        if block.is_heading:
            continue
        if not clusters or abs(block.bbox[1] - clusters[-1][0].bbox[1]) > 8:
            clusters.append([block])
        else:
            clusters[-1].append(block)
    for cluster in clusters:
        cluster.sort(key=lambda block: block.bbox[0])
    return clusters


def _title_above(blocks: list[TextBlock], bbox: tuple[float, float, float, float]) -> TextBlock | None:
    best: TextBlock | None = None
    best_gap = 9999.0
    for block in blocks:
        if block.is_heading or len(block.text) > 80:
            continue
        gap = bbox[1] - block.bbox[3]
        if -2 <= gap <= 40 and gap < best_gap:
            best = block
            best_gap = gap
    return best


def _blocks_inside(blocks: list[TextBlock], bbox: tuple[float, float, float, float]) -> list[str]:
    found = []
    for block in blocks:
        if _coverage(block.bbox, bbox) >= 0.5:
            found.append(block.block_id)
    return found


def _coverage(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if area <= 0:
        return 0.0
    x0 = max(inner[0], outer[0])
    y0 = max(inner[1], outer[1])
    x1 = min(inner[2], outer[2])
    y1 = min(inner[3], outer[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return ((x1 - x0) * (y1 - y0)) / area


def _union(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _dedupe_tables(tables: list[ExtractedTable]) -> list[ExtractedTable]:
    kept: list[ExtractedTable] = []
    for table in tables:
        if any(table.page_number == existing.page_number and _same_box(table.bbox, existing.bbox) for existing in kept):
            continue
        kept.append(table)
    return kept


def _same_box(left, right, tolerance: float = 3.0) -> bool:
    return all(abs(a - b) < tolerance for a, b in zip(left, right))
