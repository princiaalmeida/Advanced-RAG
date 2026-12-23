from __future__ import annotations


class KeywordSearch:
    def __init__(self, index):
        self.index = index

    def search(self, query: str, k: int, document_id: str | None = None, chunk_type: str | None = None):
        return self.index.search(query, k=k, document_id=document_id, chunk_type=chunk_type)
