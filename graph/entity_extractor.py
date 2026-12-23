from __future__ import annotations

import re
from collections import Counter

# Lightweight, dependency-free extraction intended for a document-level prototype.
# Every entity mention retains the chunk/page that supplied its evidence.
_COMMON_CAPITALIZED = {"the", "this", "that", "these", "those", "what", "when", "where", "which", "how", "figure", "table", "section", "page"}

_FINANCIAL_TERMS = {
    "revenue", "gross income", "gross profit", "net income", "net profit",
    "total expenses", "expenses", "tax", "assets", "liabilities", "equity",
    "cash flow", "operating income", "profit", "loss", "employees",
}


def extract_entities(text: str) -> list[str]:
    found: list[str] = []
    lowered = text.lower()
    for term in sorted(_FINANCIAL_TERMS, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered):
            found.append(term.title())
    # Acronyms and capitalized multi-word names; avoid sentence-initial generic words.
    for match in re.finditer(r"\b(?:[A-Z][A-Z0-9&.-]{1,}|[A-Z][a-z]+(?:\s+(?:of|and|the|[A-Z][a-z]+)){1,3})\b", text):
        value = " ".join(match.group(0).split()).strip(" .,:;()[]")
        if len(value) > 1 and value.casefold() not in _COMMON_CAPITALIZED:
            found.append(value)
    # Dates/years and monetary/numeric labels are useful graph nodes for reports.
    for match in re.finditer(r"\b(?:19|20)\d{2}\b", text):
        found.append(match.group(0))
    counts = Counter(found)
    return sorted(counts, key=lambda x: (-counts[x], x.casefold()))


def extract_chunk_entities(chunk) -> list[dict]:
    return [
        {"name": name, "chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
         "page_number": chunk.page_number, "section": chunk.section}
        for name in extract_entities(chunk.content)
    ]
