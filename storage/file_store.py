from __future__ import annotations

import json
from pathlib import Path


class FileStore:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir.resolve()
        self.data_dir = self.base_dir / "data"
        self.uploads = self.data_dir / "uploads"
        self.page_images = self.data_dir / "page_images"
        self.figure_crops = self.data_dir / "figure_crops"
        self.extracted = self.data_dir / "extracted"
        self.indexes = self.data_dir / "indexes"
        for directory in (
            self.uploads,
            self.page_images,
            self.figure_crops,
            self.extracted,
            self.indexes,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.base_dir).as_posix()

    def abs(self, stored: str | None) -> Path | None:
        if not stored:
            return None
        path = Path(stored)
        if path.is_absolute():
            return path
        return self.base_dir / path

    def save_upload(self, document_id: str, data: bytes) -> Path:
        path = self.uploads / f"{document_id}.pdf"
        path.write_bytes(data)
        return path

    def page_image_path(self, document_id: str, page_number: int) -> Path:
        directory = self.page_images / document_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"page_{page_number}.png"

    def figure_crop_path(self, document_id: str, page_number: int, index: int) -> Path:
        directory = self.figure_crops / document_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"page_{page_number}_figure_{index}.png"

    def dump_json(self, document_id: str, payload: object) -> Path:
        path = self.extracted / f"{document_id}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
