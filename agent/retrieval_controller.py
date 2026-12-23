from __future__ import annotations


class RetrievalController:
    """Bounded retrieval planner: retries with supplied query variants when evidence is weak."""
    def __init__(self, max_iterations: int = 3, min_evidence: int = 2):
        self.max_iterations = max(1, int(max_iterations))
        self.min_evidence = max(1, int(min_evidence))

    def plan(self, question: str, rewritten: str, broadened: str, subquestions: list[str]) -> list[str]:
        candidates = [question, rewritten, broadened, *subquestions]
        unique = list(dict.fromkeys(q.strip() for q in candidates if q and q.strip()))
        return unique[: self.max_iterations]

    def is_sufficient(self, retrieved_ids: list[str]) -> bool:
        return len(set(retrieved_ids)) >= self.min_evidence
