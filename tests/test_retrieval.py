from types import SimpleNamespace

import numpy as np

from darbo_rag.documents import Chunk
from darbo_rag.retrieval import BM25Index, Retriever, tokenize


def make_chunk(article_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"c-{article_id}",
        article_id=article_id,
        article_title=f"Article {article_id}",
        paragraph_id="1",
        text=text,
        page_start=1,
        page_end=1,
        source_file="test.pdf",
    )


def test_tokenizer_preserves_lithuanian_words_and_numbers():
    assert tokenize("Darbo sutartis: 58 straipsnis") == ["darbo", "sutartis", "58", "straipsnis"]


def test_bm25_prefers_document_with_exact_terms():
    documents = [
        tokenize("darbo sutarties nutraukimas darbuotojo iniciatyva"),
        tokenize("kasmetinės atostogos ir poilsio laikas"),
    ]
    index = BM25Index(documents)
    scores = index.get_scores(tokenize("darbo sutarties"))
    assert scores[0] > scores[1]


def test_semantic_retrieval_uses_cosine_ranking(monkeypatch):
    chunks = [
        make_chunk("1", "Darbo sutarties sudarymas"),
        make_chunk("2", "Kasmetinės atostogos"),
    ]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    monkeypatch.setattr("darbo_rag.retrieval.encode_query", lambda query: np.asarray([1.0, 0.0]))
    retriever = Retriever(chunks, vectors)

    results = retriever.search("darbo sutartis", top_k=1, method="semantic")

    assert results[0].chunk.article_id == "1"
    assert results[0].dense_score == 1.0
