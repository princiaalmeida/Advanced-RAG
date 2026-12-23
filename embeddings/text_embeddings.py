from __future__ import annotations

import hashlib
import logging

import numpy as np

from textutil import tokenize

logger = logging.getLogger(__name__)


class HashEmbedder:
    """Token-hashing embedder used when a neural model is not installed."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._one(text) for text in texts])

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = f"sbert:{model_name}"
        probe = self.model.encode(["dimension probe"], normalize_embeddings=True)
        self.dim = int(np.asarray(probe).shape[-1])

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


def build_text_embedder(backend: str, model_name: str, dim: int):
    if backend in {"auto", "sbert", "sentence-transformers"}:
        try:
            embedder = SentenceTransformerEmbedder(model_name)
            logger.info("Using text embedder %s", embedder.name)
            return embedder
        except Exception as exc:
            if backend in {"sbert", "sentence-transformers"}:
                raise RuntimeError(
                    "Sentence Transformers was requested but could not be loaded. "
                    "Install sentence-transformers or set EMBEDDING_BACKEND=hash."
                ) from exc
            logger.info("Sentence Transformers is not available (%s). Using hashing embeddings.", exc)
    embedder = HashEmbedder(dim)
    logger.info("Using text embedder %s", embedder.name)
    return embedder
