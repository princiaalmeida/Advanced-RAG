from __future__ import annotations

import numpy as np

from config import Settings
from embeddings.image_embeddings import ImageEmbedder
from embeddings.text_embeddings import build_text_embedder


class EmbeddingManager:
    def __init__(self, settings: Settings):
        self.text = build_text_embedder(settings.embedding_backend, settings.embedding_model, settings.embedding_dim)
        self.image = ImageEmbedder()

    @property
    def name(self) -> str:
        return self.text.name

    @property
    def dim(self) -> int:
        return self.text.dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self.text.embed(texts)
