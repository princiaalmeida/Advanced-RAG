from __future__ import annotations


class VectorSearch:
    def __init__(self, index, embedder):
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int, document_id: str | None = None, chunk_type: str | None = None):
        vector = self.embedder.embed_texts([query])[0]
        return self.index.search(vector, k, document_id=document_id, chunk_type=chunk_type)
