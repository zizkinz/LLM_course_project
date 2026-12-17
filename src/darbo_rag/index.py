from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import settings
from .documents import Chunk, build_chunks, load_chunks, save_chunks
from .embeddings import encode_passages


def build_and_save_index(
    pdf_path: Path,
    max_chars: int = 1500,
    overlap_chars: int = 150,
    batch_size: int = 32,
    device: str | None = None,
    output_dir: Path | None = None,
    corpus_version: str | None = None,
    edition_metadata: dict | None = None,
) -> dict:
    """Build article-aware chunks and normalized embeddings from a Labour Code PDF."""
    chunks = build_chunks(pdf_path, max_chars=max_chars, overlap_chars=overlap_chars)
    embeddings = encode_passages(
        [chunk.text for chunk in chunks], batch_size=batch_size, device=device
    )

    index_dir = output_dir or settings.processed_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    manifest_path = index_dir / "manifest.json"
    save_chunks(chunks, chunks_path)
    np.save(embeddings_path, embeddings)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_pdf": str(pdf_path.resolve()),
        "source_file": pdf_path.name,
        "corpus_version": corpus_version or settings.corpus_version,
        "embedding_model": settings.embedding_model,
        "chunk_count": len(chunks),
        "embedding_dimensions": int(embeddings.shape[1]),
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
    }
    if edition_metadata:
        manifest["edition"] = edition_metadata
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_index(index_dir: Path | None = None) -> tuple[list[Chunk], np.ndarray, dict]:
    index_dir = index_dir or settings.processed_dir
    chunks_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    manifest_path = index_dir / "manifest.json"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks not found in {index_dir}. Run the ingest command first.")
    chunks = load_chunks(chunks_path)
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Embeddings not found in {index_dir}. Run the ingest command first.")
    embeddings = np.load(embeddings_path)
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Index mismatch: {len(chunks)} chunks but {len(embeddings)} vectors. Rebuild the index."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest and manifest.get("embedding_model") != settings.embedding_model:
        raise ValueError(
            "The configured embedding model differs from the model used to build the index. "
            "Restore the original EMBEDDING_MODEL setting or rebuild the index."
        )
    return chunks, embeddings.astype(np.float32, copy=False), manifest
