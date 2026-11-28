import json

import pytest

from darbo_rag.evaluation import load_questions, score_retrieval


def test_score_retrieval_uses_article_level_ranking():
    metrics = score_retrieval(["128", "126", "57", "38", "54"], ["126"], 5)
    assert metrics["precision_at_k"] == pytest.approx(0.2)
    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr_at_k"] == pytest.approx(0.5)
    assert metrics["hit_at_k"] == pytest.approx(1.0)


def test_load_questions_rejects_answerable_case_without_gold_label(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "Q1",
                "split": "dev",
                "question": "Klausimas?",
                "answerable": True,
                "expected_article_ids": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="human-verified expected_article_ids"):
        load_questions(path)


def test_load_questions_accepts_unanswerable_case_without_gold_label(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "Q1",
                "split": "test",
                "question": "Kiek man liko atostogų?",
                "answerable": False,
                "expected_article_ids": [],
            }
        ),
        encoding="utf-8",
    )
    questions = load_questions(path)
    assert len(questions) == 1
    assert questions[0]["answerable"] is False
