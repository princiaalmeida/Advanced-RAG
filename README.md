# Advanced Multimodal RAG — Document Intelligence

A local Streamlit prototype for PDF ingestion, hybrid retrieval, evidence-linked document graphs, and grounded question answering. The architecture follows the supplied Advanced Multimodal RAG blueprint: ingestion/indexing and online question answering are separate logical pipelines.

## Implemented in this version

- PDF parsing with PyMuPDF, page rendering, OCR fallback when Tesseract is available, and layout/heading detection.
- Table extraction and figure cropping/description chunks, with page and bounding-box provenance.
- Structure-aware text/table/figure chunks and parent-section chunks.
- Sentence-Transformer embeddings when installed/configured; deterministic hashing embeddings as a lightweight fallback.
- Local cosine vector index; optional Qdrant backend.
- BM25 keyword retrieval and dense retrieval, combined with Reciprocal Rank Fusion.
- Optional CrossEncoder reranking; hybrid/lexical fallback when it is unavailable.
- Query routing, rewriting, synonym expansion and rule-based decomposition.
- **GraphRAG prototype:** extracts candidate entities, builds a document-level co-occurrence graph, stores source chunk/page references on nodes and edges, and contributes graph-linked evidence to the retrieval fusion stage.
- Bounded deterministic retrieval planning with a configurable maximum number of query variants.
- Grounded Gemini answer generation when configured (Anthropic remains optional); evidence-only extractive fallback otherwise.
- Retrieval trace, extracted chunk inspection, graph inspection and source-page evidence panels.
- Retrieval metrics: Recall@K, MRR and nDCG@K.

## Important GraphRAG limitation

The graph extractor is deliberately dependency-free and heuristic. Its relationships currently mean that two candidate entities co-occur in the same chunk/sentence; they are **not** verified semantic, causal or directional relationships. Every graph link retains its source chunk/page so the user can inspect the underlying evidence. For research-grade GraphRAG, replace or augment the heuristic extractor with validated LLM-based entity/relation extraction and an explicit relation schema, then evaluate graph retrieval on labelled multi-hop questions.

## Other known limitations

- Figure retrieval currently searches text descriptions of extracted figures. The image embedding module is not yet wired into a separate visual vector index.
- Query routing and decomposition are rule-based. The retrieval controller is bounded and deterministic, not an autonomous LLM agent.
- Citation panels identify retrieved source chunks/pages. The project does not claim that citation presence alone proves factual correctness.
- The included evaluation functions need a manually labelled benchmark question set before they can report meaningful project quality.
- This is a local prototype, not a production deployment.

## Setup (macOS / Conda, Python 3.11)

```bash
conda create -n advanced-rag python=3.11 -y
conda activate advanced-rag
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
cp .env.example .env
python -m streamlit run app.py
```

Use `python -m pip` and `python -m streamlit` so installation and execution use the same Python interpreter. The core requirements pin PyMuPDF below version 2 to prefer compatible macOS wheels.

## Optional integrations

```bash
python -m pip install -r requirements-optional.txt
```

- `GEMINI_API_KEY` enables grounded Gemini answer synthesis; set `GEMINI_MODEL` to a model available to your AI Studio free tier. Gemini is preferred when both provider keys are set.
- `ANTHROPIC_API_KEY` is an optional alternative if Gemini is not configured.
- `USE_CROSS_ENCODER=true` enables CrossEncoder reranking (downloads the configured model on first use).
- `VECTOR_BACKEND=qdrant` and `QDRANT_URL` enable Qdrant.
- OCR requires the Tesseract executable to be installed separately.
- Docling is kept separate because of its larger dependency tree:

```bash
python -m pip install -r requirements-docling.txt
```

Only enable optional components in `.env` after installing their dependencies.

## Data and privacy

Uploaded PDFs, extracted page images, indexes, SQLite metadata and generated graph JSON are stored under `data/`. This source archive intentionally excludes runtime uploads and generated indexes. Do not commit `.env` or confidential documents to version control.

## Suggested evaluation

Create a fixed set of questions with expected answers and supporting chunk IDs. Include exact lookups, numerical/table questions, figure interpretation, cross-section comparisons, multi-hop questions and unanswerable questions. Compare dense-only, BM25, hybrid, hybrid+reranking and hybrid+graph retrieval using the same questions. The reference architecture recommends Recall@K, Precision@K, MRR, nDCG, faithfulness, context precision/recall, latency and cost.
# Advanced-RAG
