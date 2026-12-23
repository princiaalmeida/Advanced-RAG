from __future__ import annotations


class QueryRouter:
    def classify(self, question: str) -> str:
        text = " ".join(question.lower().split())
        if any(phrase in text for phrase in ("compare ", "versus", " vs ", "vs.", "difference between")):
            return "comparison"
        if any(word in text for word in ("chart", "graph", "trend", "diagram", "figure")):
            return "chart"
        if text.startswith("summar") or "summary" in text or "overview" in text:
            return "summary"
        if any(phrase in text for phrase in ("how does", "relate", "relationship", "why ")):
            return "multi_hop"
        if any(phrase in text for phrase in ("how much", "how many", "net income", "gross income", "total expenses", "revenue", "amount", "total")):
            return "numeric"
        return "factual"
