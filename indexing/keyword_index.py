from __future__ import annotations

import math

from models import Chunk
from textutil import tokenize


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / self.doc_count) if self.doc_count else 0.0
        document_frequency: dict[str, int] = {}
        for doc in corpus:
            for token in set(doc):
                document_frequency[token] = document_frequency.get(token, 0) + 1
        self.idf = {
            token: math.log(1 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for token, freq in document_frequency.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.doc_count
        if not self.doc_count:
            return scores
        for index, doc in enumerate(self.corpus):
            if not doc:
                continue
            frequencies: dict[str, int] = {}
            for token in doc:
                frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            for token in query_tokens:
                freq = frequencies.get(token)
                if not freq:
                    continue
                denominator = freq + self.k1 * (1 - self.b + self.b * self.doc_len[index] / (self.avgdl or 1))
                score += self.idf.get(token, 0.0) * (freq * (self.k1 + 1)) / (denominator or 1)
            scores[index] = score
        return scores


class KeywordIndex:
    def __init__(self):
        self.chunk_ids: list[str] = []
        self._entries: list[Chunk] = []
        self._bm25: BM25 | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self._entries = list(chunks)
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        self._bm25 = BM25([tokenize(chunk.content) for chunk in chunks])

    def search(
        self,
        query: str,
        k: int = 20,
        document_id: str | None = None,
        chunk_type: str | None = None,
    ) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        hits: list[tuple[str, float]] = []
        for index in order:
            if scores[index] <= 0:
                break
            chunk = self._entries[index]
            if document_id and chunk.document_id != document_id:
                continue
            if chunk_type and chunk.chunk_type != chunk_type:
                continue
            hits.append((chunk.chunk_id, float(scores[index])))
            if len(hits) >= k:
                break
        return hits
