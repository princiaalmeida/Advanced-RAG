from __future__ import annotations

import logging

from models import ScoredChunk
from textutil import term_coverage

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, settings=None, cross_encoder=None):
        self.cross_encoder = cross_encoder
        if self.cross_encoder is None and settings is not None and settings.use_cross_encoder:
            self.cross_encoder = _load_cross_encoder(settings.cross_encoder_model)

    def rerank(self, query: str, chunks, rrf_scores: list[float], route: str) -> list[ScoredChunk]:
        if not chunks:
            return []
        lexical = [term_coverage(query, chunk.content) for chunk in chunks]
        if self.cross_encoder is not None:
            pairs = [(query, chunk.content[:2000]) for chunk in chunks]
            raw = [float(score) for score in self.cross_encoder.predict(pairs)]
            base = _unit(raw)
        else:
            base = [0.55 * norm + 0.45 * lex for norm, lex in zip(_unit(rrf_scores), lexical)]
        scored: list[ScoredChunk] = []
        for chunk, score, lex in zip(chunks, base, lexical):
            boost = _type_boost(route, chunk.chunk_type)
            scored.append(ScoredChunk(chunk=chunk, score=float(score + boost + 0.05 * lex), channel="hybrid"))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored


def _type_boost(route: str, chunk_type: str) -> float:
    if route in {"numeric", "comparison", "multi_hop", "factual"} and chunk_type == "table":
        return 0.12
    if route == "chart" and chunk_type == "figure":
        return 0.15
    if route == "summary" and chunk_type == "text":
        return 0.05
    return 0.0


def _unit(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high - low < 1e-9:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def _load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder %s", model_name)
        return CrossEncoder(model_name)
    except Exception as exc:
        logger.info("Cross-encoder is not available (%s). Using lexical reranking.", exc)
        return None
