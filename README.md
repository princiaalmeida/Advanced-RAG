# Advanced Multimodal RAG — Document Intelligence

An advanced document intelligence system that combines **Retrieval-Augmented Generation (RAG), hybrid search, document structure analysis, and GraphRAG** to enable grounded question answering over PDF documents.

The system processes documents through separate ingestion and question-answering pipelines, preserving document structure and source-level evidence to support accurate retrieval and traceable responses.

## Key Features

### 1. Multimodal Document Ingestion
- PDF parsing using PyMuPDF.
- Page rendering and OCR fallback using Tesseract.
- Layout detection and heading identification.
- Table extraction and figure cropping.
- Figure descriptions with page and bounding-box provenance.
- Structure-aware chunking for text, tables, figures, and parent sections.

### 2. Hybrid Retrieval
- Dense retrieval using Sentence Transformers.
- BM25-based keyword retrieval.
- Reciprocal Rank Fusion (RRF) to combine retrieval results.
- Optional CrossEncoder-based reranking.
- Local cosine similarity vector search.
- Optional Qdrant vector database integration.

### 3. GraphRAG Integration
- Candidate entity extraction from document chunks.
- Document-level entity co-occurrence graph construction.
- Chunk-level and page-level provenance for graph nodes and edges.
- Graph-linked evidence integrated into the retrieval fusion pipeline.

### 4. Intelligent Query Processing
- Query routing based on question type.
- Query rewriting and synonym expansion.
- Rule-based query decomposition.
- Bounded retrieval planning with configurable query variants.

### 5. Grounded Answer Generation
- Gemini-powered answer generation when configured.
- Optional Anthropic integration.
- Evidence-only extractive fallback when an LLM provider is unavailable.
- Source-linked answers with retrieved chunk and page references.

### 6. Evaluation and Observability
- Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)
- Retrieval trace inspection.
- Extracted chunk and document graph inspection.
- Source-page evidence visualization through Streamlit.

## System Architecture

The application separates document ingestion and indexing from online question answering.

**Document Ingestion Pipeline**

PDF Upload → PDF Parsing → Layout Detection → OCR / Table / Figure Extraction → Structure-Aware Chunking → Embedding Generation → Vector & Keyword Indexing → Document Graph Construction

**Question Answering Pipeline**

User Query → Query Processing → Query Routing & Decomposition → Hybrid Retrieval → Reciprocal Rank Fusion → Optional Reranking → Graph-Linked Evidence Fusion → Grounded Answer Generation → Source Citations

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Frontend | Streamlit |
| PDF Processing | PyMuPDF |
| OCR | Tesseract |
| Embeddings | Sentence Transformers |
| Vector Search | Local Cosine Similarity, Optional Qdrant |
| Keyword Search | BM25 |
| Retrieval Fusion | Reciprocal Rank Fusion |
| Reranking | CrossEncoder |
| Knowledge Graph | Document-Level Entity Co-occurrence Graph |
| LLM Integration | Google Gemini, Optional Anthropic |
| Storage | SQLite, JSON, NumPy |
| Evaluation | Recall@K, MRR, nDCG@K |
