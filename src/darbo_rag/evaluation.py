from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .generation import generate_answer
from .retrieval import Retriever


VALID_SPLITS = {"dev", "test"}


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load JSONL evaluation questions and validate their gold labels.

    Answerable questions must have one or more human-verified gold article IDs.
    Unanswerable questions must have an empty gold article list.
    """
    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")

    questions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc

            if not item.get("id") or not item.get("question"):
                raise ValueError(f"Line {line_number}: each case must have 'id' and 'question'.")

            question_id = str(item["id"])
            if question_id in seen_ids:
                raise ValueError(f"Line {line_number}: duplicate question id {question_id!r}.")
            seen_ids.add(question_id)

            split = item.get("split", "test")
            if split not in VALID_SPLITS:
                raise ValueError(
                    f"Line {line_number}: split must be one of {sorted(VALID_SPLITS)}, got {split!r}."
                )
            item["split"] = split

            answerable = item.get("answerable", True)
            if not isinstance(answerable, bool):
                raise ValueError(f"Line {line_number}: 'answerable' must be a boolean.")
            item["answerable"] = answerable

            gold = item.get("expected_article_ids", [])
            if not isinstance(gold, list):
                raise ValueError(f"Line {line_number}: 'expected_article_ids' must be a list.")
            gold = [str(value) for value in gold]
            item["expected_article_ids"] = gold

            if answerable and not gold:
                raise ValueError(
                    f"Line {line_number} ({question_id}): answerable questions need at least one "
                    "human-verified expected_article_ids label."
                )
            if not answerable and gold:
                raise ValueError(
                    f"Line {line_number} ({question_id}): unanswerable questions must have "
                    "an empty expected_article_ids list."
                )
            questions.append(item)

    if not questions:
        raise ValueError(f"No evaluation questions found in {path}.")
    return questions


def _unique_article_ids(results) -> list[str]:
    """Return article IDs in first-retrieved order, removing paragraph duplicates."""
    seen: set[str] = set()
    ordered: list[str] = []
    for result in results:
        article_id = str(result.chunk.article_id)
        if article_id not in seen:
            seen.add(article_id)
            ordered.append(article_id)
    return ordered


def score_retrieval(
    ranked_article_ids: list[str], gold_article_ids: list[str], k: int
) -> dict[str, float]:
    """Calculate article-level Precision@k, Recall@k, MRR@k and Hit@k."""
    gold = {str(item) for item in gold_article_ids}
    ranked = [str(item) for item in ranked_article_ids[:k]]
    if not gold:
        return {
            "precision_at_k": float("nan"),
            "recall_at_k": float("nan"),
            "mrr_at_k": float("nan"),
            "hit_at_k": float("nan"),
        }

    relevant = [article_id for article_id in ranked if article_id in gold]
    first_rank = next(
        (rank for rank, article_id in enumerate(ranked, start=1) if article_id in gold),
        None,
    )
    denominator = min(k, len(ranked))
    precision = len(set(relevant)) / denominator if denominator else 0.0
    return {
        "precision_at_k": precision,
        "recall_at_k": len(set(relevant)) / len(gold),
        "mrr_at_k": 1.0 / first_rank if first_rank else 0.0,
        "hit_at_k": 1.0 if relevant else 0.0,
    }


def run_evaluation(
    retriever: Retriever,
    questions: list[dict[str, Any]],
    output_dir: Path,
    top_k: int = 5,
    generate_answers: bool = False,
) -> dict[str, Any]:
    """Compare semantic and hybrid retrieval on the same question set.

    Metrics are computed over the top-k unique article IDs, not top-k paragraph
    chunks. Answer generation still receives the top-k retrieved chunks.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not questions:
        raise ValueError("No questions selected for evaluation.")

    output_dir.mkdir(parents=True, exist_ok=True)
    methods = ["semantic", "hybrid"]
    metric_rows: list[dict[str, Any]] = []
    answer_records: list[dict[str, Any]] = []
    grouped_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for question in questions:
        for method in methods:
            # Retrieve the full ranking so we can deduplicate by article before
            # taking the top-k article-level results.
            all_results = retriever.search(
                question["question"],
                top_k=len(retriever.chunks),
                method=method,
            )
            ranked_article_ids = _unique_article_ids(all_results)
            ranked_top_k_articles = ranked_article_ids[:top_k]

            # Generation uses the top-k paragraph chunks, matching the normal RAG path.
            context_results = all_results[:top_k]
            gold = [str(value) for value in question["expected_article_ids"]]
            is_answerable = question["answerable"]

            row: dict[str, Any] = {
                "question_id": question["id"],
                "split": question.get("split", "test"),
                "topic": question.get("topic", ""),
                "question": question["question"],
                "method": method,
                "answerable": is_answerable,
                "gold_article_ids": ";".join(gold),
                "ranked_article_ids_top_k": ";".join(ranked_top_k_articles),
                "retrieved_unique_article_count": len(ranked_article_ids),
                "top_chunk_ids": ";".join(result.chunk.chunk_id for result in context_results),
            }

            if is_answerable:
                metrics = score_retrieval(ranked_article_ids, gold, top_k)
                for metric_name, metric_value in metrics.items():
                    row[metric_name] = metric_value
                    grouped_metrics[method][metric_name].append(metric_value)
            else:
                # Unanswerable cases are assessed through answer abstention, not retrieval recall.
                for metric_name in (
                    "precision_at_k",
                    "recall_at_k",
                    "mrr_at_k",
                    "hit_at_k",
                ):
                    row[metric_name] = ""

            metric_rows.append(row)

            if generate_answers:
                answer = generate_answer(question["question"], context_results)
                answer_records.append(
                    {
                        "question_id": question["id"],
                        "split": question.get("split", "test"),
                        "topic": question.get("topic", ""),
                        "question": question["question"],
                        "method": method,
                        "answerable": is_answerable,
                        "gold_article_ids": gold,
                        "answer": answer,
                        "sources": [
                            {
                                "article_id": result.chunk.article_id,
                                "article_title": result.chunk.article_title,
                                "paragraph_id": result.chunk.paragraph_id,
                                "chunk_id": result.chunk.chunk_id,
                            }
                            for result in context_results
                        ],
                    }
                )

    metrics_path = output_dir / "retrieval_metrics.csv"
    fieldnames = list(metric_rows[0].keys())
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)

    answerable_count = sum(bool(question["answerable"]) for question in questions)
    unanswerable_count = len(questions) - answerable_count
    summary: dict[str, Any] = {
        "top_k": top_k,
        "question_count": len(questions),
        "answerable_question_count": answerable_count,
        "unanswerable_question_count": unanswerable_count,
        "metric_unit": "unique_articles",
        "methods": {},
    }
    for method in methods:
        summary["methods"][method] = {
            name: (mean(values) if values else None)
            for name, values in grouped_metrics[method].items()
        }
        summary["methods"][method]["n_labeled_answerable_questions"] = len(
            grouped_metrics[method].get("recall_at_k", [])
        )

    summary_path = output_dir / "retrieval_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if generate_answers:
        answers_path = output_dir / "generated_answers.jsonl"
        with answers_path.open("w", encoding="utf-8") as file:
            for record in answer_records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        scoring_path = output_dir / "manual_answer_scoring.csv"
        with scoring_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "question_id",
                    "method",
                    "factual_correctness_0_2",
                    "source_support_0_2",
                    "citation_accuracy_0_2",
                    "abstention_0_1",
                    "error_type",
                    "notes",
                ]
            )
            for record in answer_records:
                writer.writerow([record["question_id"], record["method"], "", "", "", "", "", ""])

    return summary
