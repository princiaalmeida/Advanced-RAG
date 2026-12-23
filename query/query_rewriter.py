from __future__ import annotations

SYNONYMS = {
    "net income": ["profit", "earnings"],
    "expenses": ["costs", "expenditure"],
    "income": ["revenue", "earnings"],
    "chart": ["graph", "figure", "trend"],
    "trend": ["chart", "graph"],
}


class QueryRewriter:
    def rewrite(self, question: str) -> str:
        return " ".join(question.strip().split()).rstrip("?")

    def broaden(self, question: str) -> str:
        lowered = question.lower()
        extras: list[str] = []
        for key, synonyms in SYNONYMS.items():
            if key in lowered:
                for synonym in synonyms:
                    if synonym not in lowered and synonym not in extras:
                        extras.append(synonym)
        if not extras:
            return question
        return f"{question} {' '.join(extras)}"
