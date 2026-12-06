#!/usr/bin/env python3
"""
Shared RAG primitives (no UI): constants, device/index loading, and vector retrieval.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

INDEX_DIR = PROJECT_ROOT / "index"
ABSTAIN_TEXT = "I could not find reliable evidence in the corpus."

# Cache loaded (faiss_index, meta_rows, embedder) per index directory path.
_INDEX_CACHE: dict[str, tuple[Any, list[dict[str, Any]], Any]] = {}


def get_embed_model_name() -> str:
    return (os.getenv("EMBED_MODEL") or "BAAI/bge-m3").strip()


def get_llm_model_name() -> str:
    return (os.getenv("LLM_MODEL") or "").strip()


def resolve_embed_device(device_spec: Optional[str] = None) -> tuple[str, str]:
    """Resolve EMBED_DEVICE (auto | cpu | cuda) and return (device, torch_version)."""
    import torch

    spec = (device_spec if device_spec is not None else (os.getenv("EMBED_DEVICE") or "auto")).strip().lower()
    if spec not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported EMBED_DEVICE={spec!r}. Use auto, cpu, or cuda.")
    if spec == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("EMBED_DEVICE=cuda was requested, but torch.cuda.is_available() is False.")
        device = "cuda"
    else:
        device = "cpu"
    return device, str(torch.__version__)


def _load_embedder(model_name: str):
    """Load SentenceTransformer in fp32 on the resolved device."""
    from sentence_transformers import SentenceTransformer

    device, torch_ver = resolve_embed_device()
    _ = torch_ver
    # Keep fp32 (no half precision) for consistent embeddings across CPU/CUDA.
    return SentenceTransformer(model_name, device=device)


def load_index(
    index_dir: Optional[Path] = None,
    force_reload: bool = False,
    embedder: Optional[Any] = None,
) -> tuple[Any, list[dict[str, Any]], Any]:
    """Lazily load and cache (faiss_index, meta_rows, embedder)."""
    import faiss

    target_dir = (Path(index_dir) if index_dir is not None else INDEX_DIR).resolve()
    cache_key = str(target_dir)
    if not force_reload and embedder is None and cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    faiss_path = target_dir / "faiss.index"
    meta_path = target_dir / "chunks_meta.jsonl"
    info_path = target_dir / "index_info.json"

    if not faiss_path.exists() or not meta_path.exists() or not info_path.exists():
        raise FileNotFoundError(
            f"Index files missing in {target_dir}. Run `python build_index.py` first (run python build_index.py first)."
        )

    info = json.loads(info_path.read_text(encoding="utf-8"))
    expected_model = get_embed_model_name()
    built_model = info.get("embed_model")
    if built_model != expected_model:
        raise RuntimeError(
            f"Index embed model mismatch: index was built with {built_model!r}, "
            f"but EMBED_MODEL is {expected_model!r}. Run `python build_index.py --force`."
        )

    faiss_index = faiss.read_index(str(faiss_path))
    meta_rows: list[dict[str, Any]] = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                meta_rows.append(json.loads(line))

    loaded_embedder = embedder if embedder is not None else _load_embedder(expected_model)
    result = (faiss_index, meta_rows, loaded_embedder)
    if embedder is None:
        _INDEX_CACHE[cache_key] = result
    return result


def _encode_query(embedder: Any, question: str) -> np.ndarray:
    if hasattr(embedder, "encode"):
        vec = embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)
    elif isinstance(embedder, Callable):
        vec = embedder([question])
    else:
        raise TypeError("Embedder must expose .encode(...) or be callable.")
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-12)
    return np.ascontiguousarray(arr, dtype=np.float32)


def vector_retrieve(
    question: str,
    top_k: int = 5,
    index_dir: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Retrieve top_k evidence items sorted by cosine similarity score descending."""
    faiss_index, meta_rows, embedder = load_index(index_dir=index_dir)
    if not meta_rows or top_k <= 0:
        return []
    k = min(int(top_k), len(meta_rows))
    q_vec = _encode_query(embedder, question)
    scores, indices = faiss_index.search(q_vec, k)

    evidence: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(meta_rows):
            continue
        row = meta_rows[int(idx)]
        evidence.append(
            {
                "id": row["chunk_id"],
                "type": "text",
                "text": row["text"],
                "score": float(score),
                "source": {
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "url": row.get("url"),
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                    "publisher": row.get("publisher"),
                },
            }
        )
    evidence.sort(key=lambda item: item["score"], reverse=True)
    return evidence
