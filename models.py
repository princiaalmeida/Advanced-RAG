from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TextBlock:
    block_id: str
    page_number: int
    text: str
    bbox: tuple[float, float, float, float]
    font_size: float
    is_heading: bool = False
    ocr_confidence: float | None = None


@dataclass
class ParsedPage:
    page_number: int
    width: float
    height: float
    image_path: str
    is_scanned: bool
    native_text_length: int
    blocks: list[TextBlock]
    ocr_confidence: float | None = None
    ocr_engine: str | None = None


@dataclass
class ParsedDocument:
    title: str
    page_count: int
    pages: list[ParsedPage]


@dataclass
class ExtractedTable:
    page_number: int
    rows: list[list[str]]
    bbox: tuple[float, float, float, float]
    title: str
    block_ids: list[str] = field(default_factory=list)


@dataclass
class ExtractedFigure:
    page_number: int
    bbox: tuple[float, float, float, float]
    image_path: str
    caption: str
    nearby_text: str
    figure_type: str
    description: str = ""
    uncertainty: float = 1.0
    description_source: str = "document_text"


@dataclass
class Chunk:
    document_id: str
    chunk_id: str
    chunk_type: str
    page_number: int
    section: str
    content: str
    parent_id: str | None
    source_region: dict
    metadata: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    channel: str


@dataclass
class EvidenceItem:
    chunk_id: str
    document_id: str
    page_number: int
    chunk_type: str
    section: str
    content: str
    score: float
    image_path: str | None
    bbox: list[float]


@dataclass
class BuiltContext:
    items: list[EvidenceItem]
    prompt_text: str
    conflicts: list[str]
    route: str


@dataclass
class IngestResult:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    already_indexed: bool
    pages: list[dict]
    chunk_types: dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AskResult:
    question: str
    answer: str
    route: str
    iterations: int
    sufficient: bool
    generation_mode: str
    citations: list[dict]
    validation: dict
    evidence: list[dict]
    retrieved_ids: list[str]
    subquestions: list[str]
    conflicts: list[str]
    document_id: str | None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def empty(question: str, answer: str) -> "AskResult":
        return AskResult(
            question=question,
            answer=answer,
            route="none",
            iterations=0,
            sufficient=False,
            generation_mode="none",
            citations=[],
            validation={"ok": True, "issues": []},
            evidence=[],
            retrieved_ids=[],
            subquestions=[],
            conflicts=[],
            document_id=None,
        )
