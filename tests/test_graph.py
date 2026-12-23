from types import SimpleNamespace

from graph.graph_builder import build_document_graph
from graph.graph_retriever import GraphRetriever


def test_graph_build_and_evidence_retrieval():
    chunks = [
        SimpleNamespace(
            document_id="doc-1", chunk_id="chunk-1", page_number=2,
            section="Financial Results",
            content="Acme Corporation reported revenue of $10 million in 2025. Net income increased.",
        )
    ]
    graph = build_document_graph(chunks)
    assert graph["nodes"]
    assert graph["edges"]
    assert all(edge["evidence"][0]["chunk_id"] == "chunk-1" for edge in graph["edges"])

    hits = GraphRetriever(object(), graph).search("Acme revenue 2025", document_id="doc-1")
    assert hits
    assert hits[0][0] == "chunk-1"
