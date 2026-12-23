from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


class ImageEmbedder:
    """Optional CLIP image embedder. Text search over figure descriptions is the default path."""

    def __init__(self):
        self.model = None
        self.name = "unavailable"
        enabled = os.environ.get("ENABLE_IMAGE_EMBEDDINGS", "").strip().lower() in {"1", "true", "yes", "on"}
        if not enabled:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer("clip-ViT-B-32")
            self.name = "clip-ViT-B-32"
        except Exception as exc:
            logger.info("Image embeddings are not available (%s).", exc)

    @property
    def available(self) -> bool:
        return self.model is not None

    def embed_image(self, path: str):
        if self.model is None:
            return None
        from PIL import Image

        vector = self.model.encode(Image.open(path), normalize_embeddings=True)
        return vector
