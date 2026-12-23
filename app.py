from __future__ import annotations

import hashlib
import json

import streamlit as st

from config import Settings
from storage.file_store import FileStore
from storage.metadata_store import MetadataStore
from indexing.document_store import DocumentStore
from indexing.keyword_index import KeywordIndex
from indexing.vector_index import build_vector_index
from embeddings.embedding_manager import EmbeddingManager
from ingestion.ingestion_pipeline import IngestionPipeline
from query.query_router import QueryRouter
from query.query_rewriter import QueryRewriter
from query.query_decomposer import QueryDecomposer
from retrieval.hybrid_search import HybridSearch
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import Reranker
from models import EvidenceItem
from generation.answer_generator import AnswerGenerator
from graph.graph_builder import build_document_graph
from graph.graph_retriever import GraphRetriever
from agent.retrieval_controller import RetrievalController


st.set_page_config(page_title="Advanced RAG | Document Intelligence", page_icon="🧠", layout="wide")
st.title("🧠 Advanced RAG — Document Intelligence")
st.caption("Multimodal ingestion · hybrid retrieval · GraphRAG · bounded agentic retrieval · grounded answers")


@st.cache_resource
def initialize_system():
    settings = Settings.from_env()
    file_store = FileStore(settings.base_dir)
    metadata = MetadataStore(file_store.data_dir / "metadata.sqlite3")
    document_store = DocumentStore(metadata)
    embedder = EmbeddingManager(settings)
    vector_index = build_vector_index(
        settings.vector_backend, file_store.indexes / "vectors",
        settings.qdrant_url, settings.qdrant_collection,
    )
    return settings, file_store, metadata, document_store, embedder, vector_index


try:
    settings, file_store, metadata, document_store, embedder, vector_index = initialize_system()
except Exception as exc:
    st.error(f"Application initialization failed: {exc}")
    st.stop()

router = QueryRouter()
rewriter = QueryRewriter()
decomposer = QueryDecomposer()
agent_controller = RetrievalController(settings.max_agent_iterations)
answer_generator = AnswerGenerator(settings)

with st.sidebar:
    st.header("Pipeline configuration")
    st.write(f"**Embeddings:** `{embedder.name}`")
    st.write(f"**Vector store:** `{settings.vector_backend}`")
    st.write(f"**Retrieval:** Dense + BM25")
    st.write(f"**Fusion:** Reciprocal Rank Fusion (k={settings.rrf_k})")
    st.write(f"**Reranking:** {'Cross-encoder' if settings.use_cross_encoder else 'Hybrid score + lexical relevance'}")
    st.write(f"**GraphRAG:** {'Enabled' if settings.enable_graph else 'Disabled'}")
    st.write(f"**Agent loop:** bounded · max {settings.max_agent_iterations} retrieval variants")
    st.write(f"**Answer generation:** {'Gemini LLM' if settings.gemini_api_key else ('Anthropic LLM' if settings.anthropic_api_key else 'Evidence-only extractive fallback')}")
    st.caption("Optional services activate only when configured in .env.")

st.header("1 · Upload and ingest")
uploaded_file = st.file_uploader("Choose a PDF document", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    if len(pdf_bytes) > settings.max_upload_mb * 1024 * 1024:
        st.error(f"File exceeds the {settings.max_upload_mb} MB upload limit.")
        st.stop()
    if not pdf_bytes.startswith(b"%PDF"):
        st.error("The selected file is not a valid PDF.")
        st.stop()

    sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    document_id = sha256[:16]
    st.success(f"Ready: {uploaded_file.name}")

    if st.button("⚡ Run advanced ingestion", type="primary", use_container_width=True):
        try:
            with st.spinner("Parsing pages, detecting layout, extracting tables and figures, and building indexes..."):
                pdf_path = file_store.save_upload(document_id, pdf_bytes)
                pipeline = IngestionPipeline(settings, file_store)
                chunks, summary = pipeline.run(document_id, pdf_path)
                if not chunks:
                    st.warning("No searchable content was extracted from this PDF.")
                    st.stop()

                document_store.upsert_document(
                    document_id=document_id, filename=uploaded_file.name,
                    sha256=sha256, page_count=summary["page_count"],
                    metadata={"title": summary["title"]},
                )
                document_store.replace_chunks(document_id, chunks)
                graph_path = file_store.indexes / "graphs" / f"{document_id}.json"
                graph_data = build_document_graph(chunks, graph_path) if settings.enable_graph else {"nodes": [], "edges": []}
                metadata.log_run(document_id, "success", '{"message":"Advanced ingestion completed"}')

                all_chunks = document_store.searchable_chunks()
                keyword_index = KeywordIndex()
                keyword_index.build(all_chunks)
                if not vector_index.matches(all_chunks, embedder.name, embedder.dim):
                    vectors = embedder.embed_texts([chunk.content for chunk in all_chunks])
                    vector_index.replace_all(all_chunks, vectors, embedder.name, embedder.dim)

                st.session_state.update({
                    "document_id": document_id,
                    "filename": uploaded_file.name,
                    "summary": summary,
                    "chunks": chunks,
                    "keyword_index": keyword_index,
                    "graph_data": graph_data,
                })
            st.success("Ingestion and indexing completed.")
        except Exception as exc:
            st.exception(exc)

if "document_id" in st.session_state:
    st.divider()
    st.header("2 · Ingestion results")
    summary = st.session_state["summary"]
    chunks = st.session_state["chunks"]
    counts = {}
    for chunk in chunks:
        counts[chunk.chunk_type] = counts.get(chunk.chunk_type, 0) + 1
    cols = st.columns(4)
    cols[0].metric("Pages", summary["page_count"])
    cols[1].metric("Total chunks", len(chunks))
    cols[2].metric("Text chunks", counts.get("text", 0))
    cols[3].metric("Tables + figures", counts.get("table", 0) + counts.get("figure", 0))
    graph_data = st.session_state.get("graph_data", {"nodes": [], "edges": []})
    st.caption(f"Knowledge graph: {len(graph_data.get('nodes', []))} entities · {len(graph_data.get('edges', []))} evidence-linked relationships")
    if graph_data.get("nodes"):
        with st.expander("Inspect extracted knowledge graph"):
            st.write("Relationships are document co-occurrences, each linked to its source chunks and pages; they are not automatically causal claims.")
            st.json({"entities": graph_data.get("nodes", [])[:40], "relationships": graph_data.get("edges", [])[:60]})
    st.caption(f"Document: {st.session_state['filename']}")
    st.subheader("Extracted chunks")
    for index, chunk in enumerate(chunks, start=1):
        with st.expander(f"Chunk {index} · {chunk.chunk_type} · Page {chunk.page_number}"):
            st.write(chunk.content)
            st.caption(f"Section: {chunk.section} · Chunk ID: {chunk.chunk_id}")

    st.divider()
    st.header("3 · Advanced question answering")
    question = st.text_input("Ask a question about the indexed PDF", placeholder="e.g. Compare gross income and net income")
    if st.button("🔎 Retrieve and answer", use_container_width=True):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Routing query, retrieving candidates, fusing rankings and reranking evidence..."):
                    doc_id = st.session_state["document_id"]
                    all_chunks = document_store.searchable_chunks(document_id=doc_id)
                    keyword_index = KeywordIndex()
                    keyword_index.build(all_chunks)
                    hybrid = HybridSearch(document_store, vector_index, keyword_index, embedder, settings)

                    route = router.classify(question)
                    rewritten = rewriter.rewrite(question)
                    broadened = rewriter.broaden(rewritten)
                    subquestions = decomposer.decompose(question, route)
                    retrieval_queries = agent_controller.plan(question, rewritten, broadened, subquestions)

                    per_query_results = []
                    for query in retrieval_queries:
                        results = hybrid.search(query=query, route=route, document_id=doc_id)
                        per_query_results.append([item.chunk.chunk_id for item in results])

                    graph_path = file_store.indexes / "graphs" / f"{doc_id}.json"
                    graph_data = st.session_state.get("graph_data")
                    if graph_data is None and graph_path.exists():
                        graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
                    graph_hits = GraphRetriever(document_store, graph_data or {}).search(
                        question, k=settings.retrieval_candidates, document_id=doc_id
                    ) if settings.enable_graph else []
                    if graph_hits:
                        per_query_results.append([chunk_id for chunk_id, _score in graph_hits])
                    fused = reciprocal_rank_fusion(per_query_results, k=settings.rrf_k)[:settings.retrieval_candidates]
                    fused_ids = [chunk_id for chunk_id, _ in fused]
                    loaded = document_store.get_chunks_by_ids(fused_ids)
                    fused_chunks = [loaded[cid] for cid in fused_ids if cid in loaded]
                    fused_scores = [score for cid, score in fused if cid in loaded]
                    reranked = Reranker(settings).rerank(question, fused_chunks, fused_scores, route)
                    final_results = reranked[:settings.final_k]

                    evidence = [
                        EvidenceItem(
                            chunk_id=item.chunk.chunk_id,
                            document_id=item.chunk.document_id,
                            page_number=item.chunk.page_number,
                            chunk_type=item.chunk.chunk_type,
                            section=item.chunk.section,
                            content=item.chunk.content,
                            score=float(item.score),
                            image_path=item.chunk.source_region.get("image_path"),
                            bbox=item.chunk.source_region.get("bbox", []),
                        )
                        for item in final_results
                    ]
                    generated = answer_generator.generate(question, evidence, route)

                st.subheader("Answer")
                st.write(generated.answer)
                st.caption(f"Query route: {route} · Generation: {generated.mode}")

                with st.expander("Retrieval trace", expanded=True):
                    st.write(f"**Original query:** {question}")
                    st.write(f"**Normalized query:** {rewritten}")
                    st.write(f"**Expanded query:** {broadened}")
                    st.write(f"**Sub-queries:** {subquestions}")
                    st.write(f"**Retrieval variants:** {retrieval_queries}")
                    st.write("**Stages:** Dense retrieval + BM25 → RRF → reranking → grounded answer generation")

                st.subheader("Retrieved evidence and citations")
                for rank, item in enumerate(final_results, start=1):
                    with st.expander(f"[{rank}] Page {item.chunk.page_number} · {item.chunk.chunk_type} · {item.score:.4f}", expanded=(rank == 1)):
                        st.write(item.chunk.content)
                        st.caption(f"Citation: {st.session_state['filename']} · Page {item.chunk.page_number} · {item.chunk.chunk_id}")
                        image_path = item.chunk.source_region.get("image_path")
                        if image_path:
                            resolved = file_store.abs(image_path)
                            if resolved and resolved.exists() and item.chunk.chunk_type == "figure":
                                st.image(str(resolved), caption=f"Source page {item.chunk.page_number}", use_container_width=True)
            except Exception as exc:
                st.exception(exc)
else:
    st.info("Upload a PDF and run advanced ingestion to begin.")

st.divider()
st.caption("Advanced Multimodal RAG prototype · Graph relationships are extracted as evidence-linked co-occurrences; inspect citations before relying on inferred relationships. Configure an LLM in .env for natural-language synthesis; otherwise the app uses an extractive fallback.")
