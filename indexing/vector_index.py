from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import numpy as np

from models import Chunk

logger = logging.getLogger(__name__)


class LocalVectorIndex:
    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ids: list[str] = []
        self.document_ids: list[str] = []
        self.chunk_types: list[str] = []
        self.matrix: np.ndarray | None = None
        self.dim: int | None = None
        self.embedder_name: str | None = None
        self._load()

    def matches(self, chunks: list[Chunk], embedder_name: str, dim: int) -> bool:
        if not chunks:
            return not self.ids
        return (
            self.embedder_name == embedder_name
            and self.dim == dim
            and self.ids == [chunk.chunk_id for chunk in chunks]
        )

    def replace_all(self, chunks: list[Chunk], matrix: np.ndarray, embedder_name: str, dim: int) -> None:
        self.ids = [chunk.chunk_id for chunk in chunks]
        self.document_ids = [chunk.document_id for chunk in chunks]
        self.chunk_types = [chunk.chunk_type for chunk in chunks]
        self.embedder_name = embedder_name
        self.dim = dim
        vectors = np.asarray(matrix, dtype=np.float32)
        if vectors.size == 0:
            vectors = np.zeros((0, dim), dtype=np.float32)
        self.matrix = vectors
        self._save()

    def search(
        self,
        vector: np.ndarray,
        k: int,
        document_id: str | None = None,
        chunk_type: str | None = None,
    ) -> list[tuple[str, float]]:
        if self.matrix is None or not self.ids or self.matrix.size == 0:
            return []
        query = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        query = query / norm
        scores = self.matrix @ query
        order = np.argsort(-scores)
        hits: list[tuple[str, float]] = []
        for index in order.tolist():
            if document_id and self.document_ids[index] != document_id:
                continue
            if chunk_type and self.chunk_types[index] != chunk_type:
                continue
            hits.append((self.ids[index], float(scores[index])))
            if len(hits) >= k:
                break
        return hits

    def _save(self) -> None:
        np.save(self.directory / "vectors.npy", self.matrix)
        payload = {
            "ids": self.ids,
            "document_ids": self.document_ids,
            "chunk_types": self.chunk_types,
            "dim": self.dim,
            "embedder_name": self.embedder_name,
        }
        (self.directory / "meta.json").write_text(json.dumps(payload), encoding="utf-8")

    def _load(self) -> None:
        meta_path = self.directory / "meta.json"
        vector_path = self.directory / "vectors.npy"
        if not meta_path.exists() or not vector_path.exists():
            return
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        self.ids = payload["ids"]
        self.document_ids = payload["document_ids"]
        self.chunk_types = payload["chunk_types"]
        self.dim = payload.get("dim")
        self.embedder_name = payload.get("embedder_name")
        self.matrix = np.load(vector_path)


class QdrantVectorIndex:
    """Optional Qdrant backend. Used only when VECTOR_BACKEND=qdrant."""

    def __init__(self, url: str, collection: str):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url)
        self.collection = collection
        self.ids: list[str] = []
        self.dim: int | None = None
        self.embedder_name: str | None = None

    def matches(self, chunks: list[Chunk], embedder_name: str, dim: int) -> bool:
        return self.ids == [chunk.chunk_id for chunk in chunks] and self.embedder_name == embedder_name and self.dim == dim

    def replace_all(self, chunks: list[Chunk], matrix: np.ndarray, embedder_name: str, dim: int) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        points = []
        for chunk, vector in zip(chunks, np.asarray(matrix, dtype=np.float32)):
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "chunk_type": chunk.chunk_type,
                    },
                )
            )
        if points:
            self.client.upsert(collection_name=self.collection, points=points)
        self.ids = [chunk.chunk_id for chunk in chunks]
        self.dim = dim
        self.embedder_name = embedder_name

    def search(
        self,
        vector: np.ndarray,
        k: int,
        document_id: str | None = None,
        chunk_type: str | None = None,
    ) -> list[tuple[str, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        must = []
        if document_id:
            must.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))
        if chunk_type:
            must.append(FieldCondition(key="chunk_type", match=MatchValue(value=chunk_type)))
        query_filter = Filter(must=must) if must else None
        response = self.client.query_points(
            collection_name=self.collection,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            limit=k,
            query_filter=query_filter,
        )
        return [(point.payload["chunk_id"], float(point.score)) for point in response.points]


def build_vector_index(vector_backend: str, index_dir: Path, qdrant_url: str | None, collection: str):
    if vector_backend == "qdrant":
        if not qdrant_url:
            raise RuntimeError("VECTOR_BACKEND=qdrant requires QDRANT_URL.")
        logger.info("Using Qdrant at %s", qdrant_url)
        return QdrantVectorIndex(qdrant_url, collection)
    return LocalVectorIndex(index_dir)
