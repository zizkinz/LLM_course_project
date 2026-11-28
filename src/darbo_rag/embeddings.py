from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import settings


def resolve_device(device: str | None = None) -> str:
    requested = (device or settings.device).lower()
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str | None = None, device: str | None = None) -> SentenceTransformer:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: python -m pip install -e ."
        ) from exc
    name = model_name or settings.embedding_model
    return SentenceTransformer(name, device=resolve_device(device))


def encode_passages(
    texts: list[str],
    model_name: str | None = None,
    device: str | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    model = get_embedding_model(model_name, device)
    # E5 models are trained with these task prefixes, including for non-English text.
    prefixed = [f"passage: {text}" for text in texts]
    vectors = model.encode(
        prefixed,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def encode_query(
    query: str,
    model_name: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    model = get_embedding_model(model_name, device)
    vector = model.encode(
        [f"query: {query}"],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vector[0], dtype=np.float32)
