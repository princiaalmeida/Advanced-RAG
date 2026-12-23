from __future__ import annotations

import re

_COMPARE = re.compile(r"compare\s+(.+?)\s+and\s+(.+?)\??$", re.IGNORECASE)
_METRIC = re.compile(r"\b(net income|gross income|total expenses|revenue)\b", re.IGNORECASE)


class QueryDecomposer:
    def decompose(self, question: str, route: str) -> list[str]:
        cleaned = " ".join(question.strip().split())
        if route == "comparison":
            match = _COMPARE.search(cleaned)
            if match:
                left = match.group(1).strip(" .")
                right = match.group(2).strip(" .?")
                return [f"What is {left}?", f"What is {right}?"]
        if route == "multi_hop":
            parts = [cleaned]
            for metric in _METRIC.findall(cleaned):
                follow_up = f"What is {metric}?"
                if follow_up.lower() not in cleaned.lower():
                    parts.append(follow_up)
            return _unique(parts)
        return [cleaned]


def _unique(items: list[str]) -> list[str]:
    seen = set()
    ordered = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(item)
    return ordered
