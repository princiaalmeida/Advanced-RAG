from __future__ import annotations

from retrieval.fusion import reciprocal_rank_fusion
from retrieval.keyword_search import KeywordSearch
from retrieval.reranker import Reranker
from retrieval.vector_search import VectorSearch
from retrieval.visual_search import VisualSearch


class HybridSearch:
    def __init__(self, store, vector_index, keyword_index, embedder, settings):
        self.store = store
        self.settings = settings
        self.vector_search = VectorSearch(vector_index, embedder)
        self.keyword_search = KeywordSearch(keyword_index)
        self.visual_search = VisualSearch(self.vector_search, self.keyword_search, settings.rrf_k)
        self.reranker = Reranker(settings)

    def search(self, query: str, route: str, document_id: str | None = None):
        k = self.settings.retrieval_candidates
        dense = self.vector_search.search(query, k, document_id=document_id)
        sparse = self.keyword_search.search(query, k, document_id=document_id)
        ranked_lists = [
            [chunk_id for chunk_id, _score in dense],
            [chunk_id for chunk_id, _score in sparse],
        ]
        if route == "chart":
            visual = self.visual_search.search(query, k, document_id=document_id)
            ranked_lists.append([chunk_id for chunk_id, _score in visual])
        fused = reciprocal_rank_fusion(ranked_lists, k=self.settings.rrf_k)[:k]
        loaded = self.store.get_chunks_by_ids([chunk_id for chunk_id, _score in fused])
        chunks = []
        scores = []
        for chunk_id, score in fused:
            chunk = loaded.get(chunk_id)
            if chunk is not None:
                chunks.append(chunk)
                scores.append(score)
        return self.reranker.rerank(query, chunks, scores, route)
