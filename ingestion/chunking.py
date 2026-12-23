from __future__ import annotations

import re

from models import Chunk, ExtractedFigure, ExtractedTable, ParsedDocument

_MAX_TEXT_CHARS = 900


class Chunker:
    def build(
        self,
        document_id: str,
        parsed: ParsedDocument,
        tables: list[ExtractedTable],
        figures: list[ExtractedFigure],
    ) -> list[Chunk]:
        consumed = {block_id for table in tables for block_id in table.block_ids}
        page_units = {}
        for page in parsed.pages:
            blob = " ".join(block.text for block in page.blocks).lower()
            if "usd" in blob:
                page_units[page.page_number] = "USD"
            elif "eur" in blob:
                page_units[page.page_number] = "EUR"
        tables_by_page: dict[int, list[ExtractedTable]] = {}
        figures_by_page: dict[int, list[ExtractedFigure]] = {}
        for table in tables:
            tables_by_page.setdefault(table.page_number, []).append(table)
        for figure in figures:
            figures_by_page.setdefault(figure.page_number, []).append(figure)

        children: list[Chunk] = []
        counters = {"text": 0, "table": 0, "figure": 0}
        section = "Document"
        buffer: list = []
        buffer_page: int | None = None

        def flush() -> None:
            nonlocal buffer, buffer_page
            if not buffer:
                return
            text = "\n".join(block.text.strip() for block in buffer).strip()
            if text:
                counters["text"] += 1
                page_number = buffer[0].page_number
                confidences = [block.ocr_confidence for block in buffer if block.ocr_confidence is not None]
                children.append(
                    _chunk(
                        document_id,
                        f"{document_id}-p{page_number}-text-{counters['text']}",
                        "text",
                        page_number,
                        section,
                        f"Section: {section}\n{text}",
                        _union_region(buffer, parsed),
                        {"ocr_confidence": min(confidences) if confidences else None},
                    )
                )
            buffer = []
            buffer_page = None

        for page in parsed.pages:
            events = []
            for block in page.blocks:
                if block.block_id in consumed:
                    continue
                events.append((block.bbox[1], block.bbox[0], 0, "block", block))
            for table in tables_by_page.get(page.page_number, []):
                events.append((table.bbox[1], table.bbox[0], 1, "table", table))
            for figure in figures_by_page.get(page.page_number, []):
                events.append((figure.bbox[1], figure.bbox[0], 2, "figure", figure))
            for _y, _x, _order, kind, payload in sorted(events, key=lambda item: (item[0], item[1], item[2])):
                if kind == "block" and payload.is_heading:
                    flush()
                    section = " ".join(payload.text.split())
                    continue
                if kind == "block":
                    if buffer and (buffer_page != payload.page_number or _buffered_length(buffer) > _MAX_TEXT_CHARS):
                        flush()
                    buffer.append(payload)
                    buffer_page = payload.page_number
                    continue
                flush()
                if kind == "table":
                    counters["table"] += 1
                    children.append(_table_chunk(document_id, counters["table"], section, payload, page, page_units))
                else:
                    counters["figure"] += 1
                    children.append(_figure_chunk(document_id, counters["figure"], section, payload))
        flush()
        return children + _parent_chunks(document_id, children)


def _buffered_length(blocks) -> int:
    return sum(len(block.text) for block in blocks)


def _union_region(blocks, parsed: ParsedDocument) -> dict:
    page = parsed.pages[blocks[0].page_number - 1]
    bbox = [
        round(min(block.bbox[0] for block in blocks), 2),
        round(min(block.bbox[1] for block in blocks), 2),
        round(max(block.bbox[2] for block in blocks), 2),
        round(max(block.bbox[3] for block in blocks), 2),
    ]
    return {"bbox": bbox, "image_path": page.image_path}


def _table_chunk(document_id: str, number: int, section: str, table: ExtractedTable, page, page_units: dict) -> Chunk:
    lines = []
    if table.title:
        lines.append(table.title)
    units = page_units.get(table.page_number)
    if units:
        lines.append(f"Units: {units}")
    lines.extend(" | ".join(cell.strip() for cell in row) for row in table.rows)
    content = f"Section: {section}\n" + "\n".join(lines)
    metadata = {"title": table.title, "row_count": len(table.rows)}
    if units:
        metadata["units"] = units
    return _chunk(
        document_id,
        f"{document_id}-p{table.page_number}-table-{number}",
        "table",
        table.page_number,
        section,
        content,
        {"bbox": [round(value, 2) for value in table.bbox], "image_path": page.image_path},
        metadata,
    )


def _figure_chunk(document_id: str, number: int, section: str, figure: ExtractedFigure) -> Chunk:
    content = (
        f"Section: {section}\n"
        f"Caption: {figure.caption or '(none)'}\n"
        f"Visual description: {figure.description}"
    )
    return _chunk(
        document_id,
        f"{document_id}-p{figure.page_number}-figure-{number}",
        "figure",
        figure.page_number,
        section,
        content,
        {"bbox": [round(value, 2) for value in figure.bbox], "image_path": figure.image_path},
        {
            "figure_type": figure.figure_type,
            "uncertainty": figure.uncertainty,
            "description_source": figure.description_source,
        },
    )


def _chunk(document_id, chunk_id, chunk_type, page_number, section, content, region, metadata) -> Chunk:
    return Chunk(
        document_id=document_id,
        chunk_id=chunk_id,
        chunk_type=chunk_type,
        page_number=page_number,
        section=section,
        content=content,
        parent_id=None,
        source_region=region,
        metadata=metadata,
    )


def _parent_chunks(document_id: str, children: list[Chunk]) -> list[Chunk]:
    grouped: dict[str, list[Chunk]] = {}
    for child in children:
        grouped.setdefault(child.section, []).append(child)
    parents: list[Chunk] = []
    used: set[str] = set()
    for section, kids in grouped.items():
        base = f"{document_id}-parent-{_slug(section)}"
        parent_id = base
        suffix = 2
        while parent_id in used:
            parent_id = f"{base}-{suffix}"
            suffix += 1
        used.add(parent_id)
        pages = [kid.page_number for kid in kids]
        body = "\n\n".join(kid.content for kid in kids)[:4000]
        for kid in kids:
            kid.parent_id = parent_id
        parents.append(
            Chunk(
                document_id=document_id,
                chunk_id=parent_id,
                chunk_type="parent",
                page_number=min(pages),
                section=section,
                content=f"Section: {section}\n{body}",
                parent_id=None,
                source_region={"bbox": kids[0].source_region.get("bbox", []), "image_path": kids[0].source_region.get("image_path")},
                metadata={"page_range": [min(pages), max(pages)], "child_ids": [kid.chunk_id for kid in kids]},
            )
        )
    return parents


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "section"
