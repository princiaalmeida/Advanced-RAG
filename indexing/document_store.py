from __future__ import annotations

import json
from datetime import datetime, timezone

from models import Chunk
from storage.metadata_store import MetadataStore


class DocumentStore:
    def __init__(self, metadata: MetadataStore):
        self.metadata = metadata

    def get_document_by_sha(self, sha256: str) -> dict | None:
        with self.metadata.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return _document_row(row) if row else None

    def get_document(self, document_id: str) -> dict | None:
        with self.metadata.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        return _document_row(row) if row else None

    def list_documents(self) -> list[dict]:
        with self.metadata.connection() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at").fetchall()
        return [_document_row(row) for row in rows]

    def count_documents(self) -> int:
        with self.metadata.connection() as conn:
            return int(conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"])

    def count_chunks(self, document_id: str) -> int:
        with self.metadata.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return int(row["n"])

    def upsert_document(self, document_id: str, filename: str, sha256: str, page_count: int, metadata: dict) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(metadata)
        with self.metadata.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (document_id, filename, sha256, page_count, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    filename = excluded.filename,
                    sha256 = excluded.sha256,
                    page_count = excluded.page_count,
                    metadata_json = excluded.metadata_json
                """,
                (document_id, filename, sha256, page_count, created_at, payload),
            )

    def replace_chunks(self, document_id: str, chunks: list[Chunk]) -> None:
        with self.metadata.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, chunk_type, page_number, section, content,
                    parent_id, source_region_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.chunk_type,
                        chunk.page_number,
                        chunk.section,
                        chunk.content,
                        chunk.parent_id,
                        json.dumps(chunk.source_region),
                        json.dumps(chunk.metadata),
                    )
                    for chunk in chunks
                ],
            )

    def searchable_chunks(self, document_id: str | None = None) -> list[Chunk]:
        return self._fetch_chunks(document_id=document_id, searchable_only=True)

    def get_chunks(self, document_id: str | None = None) -> list[Chunk]:
        return self._fetch_chunks(document_id=document_id, searchable_only=False)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with self.metadata.connection() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return _chunk_row(row) if row else None

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self.metadata.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        return {row["chunk_id"]: _chunk_row(row) for row in rows}

    def _fetch_chunks(self, document_id: str | None, searchable_only: bool) -> list[Chunk]:
        clauses = []
        params: list[object] = []
        if document_id:
            clauses.append("document_id = ?")
            params.append(document_id)
        if searchable_only:
            clauses.append("chunk_type != 'parent'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.metadata.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks {where} ORDER BY page_number, chunk_id",
                params,
            ).fetchall()
        return [_chunk_row(row) for row in rows]


def _document_row(row: sqlite3_row) -> dict:
    return {
        "document_id": row["document_id"],
        "filename": row["filename"],
        "sha256": row["sha256"],
        "page_count": row["page_count"],
        "created_at": row["created_at"],
        "metadata": json.loads(row["metadata_json"]),
    }


def _chunk_row(row) -> Chunk:
    return Chunk(
        document_id=row["document_id"],
        chunk_id=row["chunk_id"],
        chunk_type=row["chunk_type"],
        page_number=row["page_number"],
        section=row["section"],
        content=row["content"],
        parent_id=row["parent_id"],
        source_region=json.loads(row["source_region_json"]),
        metadata=json.loads(row["metadata_json"]),
    )


sqlite3_row = object
