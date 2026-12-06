#!/usr/bin/env python3
"""
Build a FAISS IndexFlatIP vector index from chunks/all_chunks.jsonl.

Usage:
  python build_index.py [--force]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv
import numpy as np

from rag_core import get_embed_model_name, resolve_embed_device

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "chunks" / "all_chunks.jsonl"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "index"

# NOTE: First run downloads the embedding model (~2 GB for BAAI/bge-m3).
# To use a smaller model, set EMBED_MODEL in .env before building.


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_kept_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    rows: list[dict[str, Any]] = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("license_status") == "restricted":
                continue
            rows.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "publisher": chunk.get("publisher"),
                    "url": chunk.get("url"),
                    "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"),
                    "license_status": chunk.get("license_status"),
                    "text": chunk["text"],
                }
            )
    return rows


def _normalize_embeddings(arr: np.ndarray) -> np.ndarray:
    vecs = np.asarray(arr, dtype=np.float32)
    if vecs.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {vecs.shape}")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)
    return np.ascontiguousarray(vecs, dtype=np.float32)


def build_index(
    chunks_path: Optional[Path] = None,
    index_dir: Optional[Path] = None,
    embed_model: Optional[str] = None,
    force: bool = False,
    embed_fn: Optional[Callable[[list[str]], Any]] = None,
) -> dict[str, Any]:
    """Build or reuse the FAISS index and metadata files; returns index_info dict."""
    import faiss

    c_path = Path(chunks_path) if chunks_path is not None else DEFAULT_CHUNKS_PATH
    i_dir = Path(index_dir) if index_dir is not None else DEFAULT_INDEX_DIR
    model_name = (embed_model if embed_model is not None else get_embed_model_name()).strip()

    if embed_fn is None:
        device, torch_ver = resolve_embed_device()
        print(f"[build_index] device={device} torch={torch_ver} embed_model={model_name}")
    else:
        device = "custom"
        print(f"[build_index] device=custom embed_model={model_name}")

    chunks_hash = _sha256_file(c_path)
    faiss_path = i_dir / "faiss.index"
    meta_path = i_dir / "chunks_meta.jsonl"
    info_path = i_dir / "index_info.json"

    if not force and faiss_path.exists() and meta_path.exists() and info_path.exists():
        existing = json.loads(info_path.read_text(encoding="utf-8"))
        if existing.get("all_chunks_sha256") == chunks_hash and existing.get("embed_model") == model_name:
            print("index up to date")
            return existing

    meta_rows = _load_kept_chunks(c_path)
    if not meta_rows:
        raise RuntimeError(f"No non-restricted chunks found in {c_path}.")

    texts = [r["text"] for r in meta_rows]
    if embed_fn is not None:
        raw_vecs = embed_fn(texts)
    else:
        from sentence_transformers import SentenceTransformer

        # Keep fp32 (no half precision) so embeddings remain consistent across devices.
        st_model = SentenceTransformer(model_name, device=device)
        raw_vecs = st_model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    embeddings = _normalize_embeddings(np.asarray(raw_vecs, dtype=np.float32))
    dim = int(embeddings.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    i_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_path))

    with open(meta_path, "w", encoding="utf-8") as mf:
        for row in meta_rows:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    info = {
        "embed_model": model_name,
        "dimension": dim,
        "num_chunks": len(meta_rows),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "all_chunks_sha256": chunks_hash,
    }
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build_index] saved {len(meta_rows)} vectors (dim={dim}) to {i_dir}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FAISS IndexFlatIP from chunks/all_chunks.jsonl.")
    ap.add_argument("--force", action="store_true", help="Rebuild index even if already up to date.")
    args = ap.parse_args()
    build_index(force=args.force)


if __name__ == "__main__":
    main()
