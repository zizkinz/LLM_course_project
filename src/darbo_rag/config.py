from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    raw_editions_dir: Path = PROJECT_ROOT / "data" / "raw" / "editions"
    processed_editions_dir: Path = PROJECT_ROOT / "data" / "processed" / "editions"
    editions_registry_path: Path = PROJECT_ROOT / "data" / "editions.json"
    default_pdf: Path = PROJECT_ROOT / "data" / "raw" / "darbo_kodeksas.pdf"
    chunks_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    embeddings_path: Path = PROJECT_ROOT / "data" / "processed" / "embeddings.npy"
    manifest_path: Path = PROJECT_ROOT / "data" / "processed" / "manifest.json"
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3:4b")
    corpus_version: str = os.getenv("CORPUS_VERSION", "unspecified")
    device: str = os.getenv("DEVICE", "auto")


settings = Settings()
