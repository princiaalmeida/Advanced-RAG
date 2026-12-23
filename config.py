from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


@dataclass
class Settings:
    base_dir: Path
    embedding_backend: str = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    vector_backend: str = "local"
    qdrant_url: str | None = None
    qdrant_collection: str = "multimodal_rag"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.8-flash"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-5"
    max_upload_mb: int = 25
    retrieval_candidates: int = 20
    final_k: int = 8
    rrf_k: int = 60
    max_agent_iterations: int = 3
    enable_graph: bool = True
    use_cross_encoder: bool = False
    cross_encoder_model: str = "BAAI/bge-reranker-base"
    use_docling: bool = False
    use_camelot: bool = False

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "Settings":
        root = (base_dir or PROJECT_ROOT).resolve()
        _load_env_file(root / ".env")
        qdrant_url = os.environ.get("QDRANT_URL", "").strip() or None
        gemini_api_key = (os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip() or None)
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or None
        return cls(
            base_dir=root,
            embedding_backend=os.environ.get("EMBEDDING_BACKEND", "auto").strip().lower(),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
            embedding_dim=_int_env("EMBEDDING_DIM", 384),
            vector_backend=os.environ.get("VECTOR_BACKEND", "local").strip().lower(),
            qdrant_url=qdrant_url,
            qdrant_collection=os.environ.get("QDRANT_COLLECTION", "multimodal_rag").strip(),
            gemini_api_key=gemini_api_key,
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip(),
            anthropic_api_key=api_key,
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5").strip(),
            max_upload_mb=_int_env("MAX_UPLOAD_MB", 25),
            retrieval_candidates=_int_env("RETRIEVAL_CANDIDATES", 20),
            final_k=_int_env("FINAL_K", 8),
            rrf_k=_int_env("RRF_K", 60),
            max_agent_iterations=_int_env("MAX_AGENT_ITERATIONS", 3),
            enable_graph=_bool_env("ENABLE_GRAPH", True),
            use_cross_encoder=_bool_env("USE_CROSS_ENCODER", False),
            cross_encoder_model=os.environ.get("CROSS_ENCODER_MODEL", "BAAI/bge-reranker-base").strip(),
            use_docling=_bool_env("USE_DOCLING", False),
            use_camelot=_bool_env("USE_CAMELOT", False),
        )
