from __future__ import annotations

import re


class GraphRetriever:
    """Retrieve evidence-linked chunks through entity matches and graph neighbours."""
    def __init__(self, document_store, graph: dict):
        self.store = document_store
        self.graph = graph or {"nodes": [], "edges": []}

    def search(self, query: str, k: int = 10, document_id: str | None = None) -> list[tuple[str, float]]:
        q = query.casefold()
        terms = {t for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]*", q) if len(t) > 2}
        matched: dict[str, float] = {}
        matched_nodes: set[str] = set()
        for node in self.graph.get("nodes", []):
            name = node.get("name", "")
            n = name.casefold()
            if n and (n in q or (len(n.split()) == 1 and n in terms)):
                matched_nodes.add(node.get("id", n))
                for ev in node.get("mentions", []):
                    if document_id is None or ev.get("document_id") == document_id:
                        cid = ev.get("chunk_id")
                        if cid:
                            matched[cid] = max(matched.get(cid, 0.0), 1.0 + 0.1 * len(name.split()))
        # One-hop expansion allows related entities to contribute evidence.
        for edge in self.graph.get("edges", []):
            if edge.get("source") in matched_nodes or edge.get("target") in matched_nodes:
                for ev in edge.get("evidence", []):
                    if document_id is None or ev.get("document_id") == document_id:
                        cid = ev.get("chunk_id")
                        if cid:
                            matched[cid] = max(matched.get(cid, 0.0), 0.75)
        return sorted(matched.items(), key=lambda x: x[1], reverse=True)[:k]
