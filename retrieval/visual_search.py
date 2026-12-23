from __future__ import annotations

from retrieval.fusion import reciprocal_rank_fusion


class VisualSearch:
    """Search figure chunks by their text descriptions and keyword overlap."""

    def __init__(self, vector_search, keyword_search, rrf_k: int = 60):
        self.vector_search = vector_search
        self.keyword_search = keyword_search
        self.rrf_k = rrf_k

    def search(self, query: str, k: int, document_id: str | None = None):
        dense = self.vector_search.search(query, k, document_id=document_id, chunk_type="figure")
        sparse = self.keyword_search.search(query, k, document_id=document_id, chunk_type="figure")
        fused = reciprocal_rank_fusion(
            [[chunk_id for chunk_id, _score in dense], [chunk_id for chunk_id, _score in sparse]],
            k=self.rrf_k,
        )
        return fused[:k]
