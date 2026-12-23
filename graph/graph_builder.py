from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from graph.entity_extractor import extract_chunk_entities


def build_document_graph(chunks: list, output_path: str | Path | None = None) -> dict:
    """Build an evidence-linked co-occurrence knowledge graph from document chunks."""
    nodes: dict[str, dict] = {}
    edges: dict[tuple[str, str], dict] = {}
    for chunk in chunks:
        mentions = extract_chunk_entities(chunk)
        names = list(dict.fromkeys(m["name"] for m in mentions))
        for mention in mentions:
            key = mention["name"].casefold()
            node = nodes.setdefault(key, {"id": key, "name": mention["name"], "mentions": []})
            evidence = {"chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                        "page_number": chunk.page_number, "section": chunk.section}
            if evidence not in node["mentions"]:
                node["mentions"].append(evidence)
        # Co-occurrence edges are explicitly labelled as such, not asserted as causal facts.
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                a, b = sorted((left.casefold(), right.casefold()))
                edge = edges.setdefault((a, b), {"source": a, "target": b,
                    "relation": "co_occurs_in_chunk", "evidence": []})
                evidence = {"chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                            "page_number": chunk.page_number, "section": chunk.section}
                if evidence not in edge["evidence"]:
                    edge["evidence"].append(evidence)
        # Add explicit relation candidates for common textual patterns.
        sentences = re.split(r"(?<=[.!?;])\s+", chunk.content)
        for sentence in sentences:
            sentence_entities = [n for n in names if n.casefold() in sentence.casefold()]
            if len(sentence_entities) >= 2:
                for i, left in enumerate(sentence_entities):
                    for right in sentence_entities[i + 1:]:
                        a, b = sorted((left.casefold(), right.casefold()))
                        edge = edges.setdefault((a, b), {"source": a, "target": b,
                            "relation": "mentioned_together", "evidence": []})
                        evidence = {"chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                                    "page_number": chunk.page_number, "section": chunk.section,
                                    "excerpt": sentence[:500]}
                        if evidence not in edge["evidence"]:
                            edge["evidence"].append(evidence)
    graph = {"version": 1, "nodes": list(nodes.values()), "edges": list(edges.values())}
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph
