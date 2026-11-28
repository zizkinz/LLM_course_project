from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .documents import Chunk
from .embeddings import encode_query


TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Simple Unicode tokenizer; preserves Lithuanian letters and numeric article references."""
    return TOKEN_RE.findall(text.casefold())


class BM25Index:
    """Small in-memory Okapi BM25 implementation for this single-document corpus."""

    def __init__(self, tokenized_documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.documents = tokenized_documents
        self.k1 = k1
        self.b = b
        self.document_lengths = [len(document) for document in tokenized_documents]
        self.average_document_length = (
            sum(self.document_lengths) / len(self.document_lengths) if self.document_lengths else 0.0
        )
        self.term_frequencies = [Counter(document) for document in tokenized_documents]
        document_frequency: Counter[str] = Counter()
        for document in tokenized_documents:
            document_frequency.update(set(document))

        document_count = len(tokenized_documents)
        self.idf = {
            term: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.documents), dtype=np.float32)
        if not self.documents or self.average_document_length <= 0:
            return scores
        for document_index, frequencies in enumerate(self.term_frequencies):
            document_length = self.document_lengths[document_index]
            length_normalizer = self.k1 * (
                1.0 - self.b + self.b * document_length / self.average_document_length
            )
            score = 0.0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                idf = self.idf.get(token, 0.0)
                score += idf * (frequency * (self.k1 + 1.0)) / (frequency + length_normalizer)
            scores[document_index] = score
        return scores


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    method: str
    dense_score: float | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk/vector count mismatch.")
        self.chunks = chunks
        # Ensure vectors are unit-normalized so dot product equals cosine similarity.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.embeddings = embeddings / np.maximum(norms, 1e-12)
        tokenized_corpus = [tokenize(f"{c.article_id} {c.article_title} {c.text}") for c in chunks]
        self.bm25 = BM25Index(tokenized_corpus)

    def _dense_ranking(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        query_vector = encode_query(query)
        scores = self.embeddings @ query_vector
        order = np.argsort(-scores)
        return order, scores

    def _bm25_ranking(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        order = np.argsort(-scores)
        return order, scores

    def search(self, query: str, top_k: int = 5, method: str = "hybrid", rrf_k: int = 60) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        method = method.lower()
        if method not in {"semantic", "hybrid"}:
            raise ValueError("method must be 'semantic' or 'hybrid'.")

        dense_order, dense_scores = self._dense_ranking(query)
        if method == "semantic":
            selected = dense_order[:top_k]
            return [
                SearchResult(
                    chunk=self.chunks[int(index)],
                    score=float(dense_scores[index]),
                    method="semantic",
                    dense_score=float(dense_scores[index]),
                    dense_rank=rank,
                )
                for rank, index in enumerate(selected, start=1)
            ]

        bm25_order, bm25_scores = self._bm25_ranking(query)
        dense_rank = {int(index): rank for rank, index in enumerate(dense_order, start=1)}
        bm25_rank = {int(index): rank for rank, index in enumerate(bm25_order, start=1)}

        # Reciprocal Rank Fusion combines rank positions, avoiding incomparable raw score scales.
        rrf_scores: dict[int, float] = {}
        for index, rank in dense_rank.items():
            rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (rrf_k + rank)
        for index, rank in bm25_rank.items():
            rrf_scores[index] = rrf_scores.get(index, 0.0) + 1.0 / (rrf_k + rank)

        selected = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
        return [
            SearchResult(
                chunk=self.chunks[index],
                score=float(rrf_scores[index]),
                method="hybrid",
                dense_score=float(dense_scores[index]),
                bm25_score=float(bm25_scores[index]),
                dense_rank=dense_rank[index],
                bm25_rank=bm25_rank[index],
            )
            for index in selected
        ]
