from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "from", "by",
    "with", "about", "into", "over", "after", "before", "at", "as", "is", "are",
    "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "what", "which", "who", "whom", "whose", "when", "where", "why",
    "how", "does", "do", "did", "can", "could", "should", "would", "will",
    "shall", "may", "might", "than", "then", "not", "no", "yes", "if", "but",
    "their", "his", "her", "our", "your", "they", "them", "he", "she", "we",
    "you", "i", "me", "my", "company", "reported", "report", "please", "show",
    "across", "other", "relate", "related", "relationship", "between", "using",
    "only", "during", "within", "displayed",
}

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    lowered = text.lower().replace(",", "")
    tokens = _TOKEN.findall(lowered)
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def term_coverage(query: str, content: str) -> float:
    terms = tokenize(query)
    if not terms:
        return 0.0
    present = set(tokenize(content))
    matched = sum(1 for term in terms if term in present)
    return matched / len(terms)
