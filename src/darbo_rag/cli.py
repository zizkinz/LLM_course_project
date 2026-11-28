from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import settings
from .documents import load_chunks
from .evaluation import load_questions, run_evaluation
from .generation import generate_answer
from .index import build_and_save_index, load_index
from .retrieval import Retriever


def _print_sources(results) -> None:
    print("\nŠALTINIAI")
    print("-" * 72)
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        paragraph = f", {chunk.paragraph_id} dalis" if chunk.paragraph_id else ""
        pages = f", PDF p. {chunk.page_start}" if chunk.page_start else ""
        print(f"[{number}] {chunk.article_id} straipsnis – {chunk.article_title}{paragraph}{pages}")


def command_ingest(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf).expanduser().resolve() if args.pdf else settings.default_pdf
    manifest = build_and_save_index(
        pdf_path=pdf_path,
        max_chars=args.max_chars,
        overlap_chars=args.overlap,
        batch_size=args.batch_size,
        device=args.device,
    )
    print("Index created successfully:")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def command_ask(args: argparse.Namespace) -> None:
    chunks, embeddings, manifest = load_index()
    retriever = Retriever(chunks, embeddings)
    results = retriever.search(args.question, top_k=args.top_k, method=args.method)
    answer = generate_answer(args.question, results)
    print("\nATSAKYMAS")
    print("=" * 72)
    print(answer)
    _print_sources(results)
    if manifest.get("corpus_version"):
        print(f"\nDokumento versija: {manifest.get('corpus_version')}")
    print("Pastaba: tai informacinis įrankis, o ne individuali teisinė konsultacija.")


def command_search(args: argparse.Namespace) -> None:
    chunks, embeddings, _ = load_index()
    retriever = Retriever(chunks, embeddings)
    results = retriever.search(args.question, top_k=args.top_k, method=args.method)
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        print(f"\n[{number}] {chunk.article_id} straipsnis – {chunk.article_title}")
        print(f"Chunk: {chunk.chunk_id} | score: {result.score:.5f}")
        print(chunk.text[:1200])


def command_evaluate(args: argparse.Namespace) -> None:
    chunks, embeddings, _ = load_index()
    retriever = Retriever(chunks, embeddings)
    all_questions = load_questions(Path(args.questions).expanduser().resolve())
    if args.split == "all":
        questions = all_questions
    else:
        questions = [question for question in all_questions if question.get("split") == args.split]
    if not questions:
        raise ValueError(f"No questions found for split {args.split!r}.")
    output_dir = Path(args.output).expanduser().resolve() / args.split
    summary = run_evaluation(
        retriever=retriever,
        questions=questions,
        output_dir=output_dir,
        top_k=args.top_k,
        generate_answers=args.generate_answers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nFiles saved to: {output_dir}")



def command_check_labels(args: argparse.Namespace) -> None:
    """Check that every proposed gold article ID exists in the locally indexed PDF."""
    questions = load_questions(Path(args.questions).expanduser().resolve())
    chunks = load_chunks(settings.chunks_path)
    article_titles: dict[str, str] = {}
    for chunk in chunks:
        article_titles.setdefault(str(chunk.article_id), chunk.article_title)

    gold_ids = sorted(
        {
            str(article_id)
            for question in questions
            if question["answerable"]
            for article_id in question["expected_article_ids"]
        },
        key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value),
    )
    missing = [article_id for article_id in gold_ids if article_id not in article_titles]

    print(f"Questions loaded: {len(questions)}")
    print(f"Unique proposed gold articles: {len(gold_ids)}")
    print("\nARTICLE LABELS")
    print("-" * 72)
    for article_id in gold_ids:
        status = "MISSING FROM INDEX" if article_id in missing else article_titles[article_id]
        print(f"{article_id} straipsnis – {status}")

    if missing:
        raise ValueError(
            "Some gold article IDs are not present in the local index: " + ", ".join(missing)
        )
    print("\nAll proposed gold article IDs exist in the local index.")
    print("This checks article presence only; manually verify that each article is sufficient to answer its question.")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="darbo-rag",
        description="RAG assistant for the Lithuanian Labour Code",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Extract legal chunks and build the embedding index")
    ingest.add_argument("--pdf", default=None, help="Path to the Labour Code PDF")
    ingest.add_argument("--max-chars", type=int, default=1500, help="Maximum characters per chunk")
    ingest.add_argument("--overlap", type=int, default=150, help="Overlap for long chunk splits")
    ingest.add_argument("--batch-size", type=int, default=32)
    ingest.add_argument("--device", default=None, help="auto, cpu, mps, or cuda")
    ingest.set_defaults(func=command_ingest)

    ask = subparsers.add_parser("ask", help="Ask a question and generate a grounded answer")
    ask.add_argument("question", help="Question in Lithuanian or another supported language")
    ask.add_argument("--method", choices=["semantic", "hybrid"], default="hybrid")
    ask.add_argument("--top-k", type=int, default=5)
    ask.set_defaults(func=command_ask)

    search = subparsers.add_parser("search", help="Inspect retrieved passages without answer generation")
    search.add_argument("question")
    search.add_argument("--method", choices=["semantic", "hybrid"], default="hybrid")
    search.add_argument("--top-k", type=int, default=5)
    search.set_defaults(func=command_search)

    evaluate = subparsers.add_parser("evaluate", help="Compare semantic and hybrid retrieval")
    evaluate.add_argument("--questions", default=str(settings.project_root / "evaluation" / "questions.jsonl"))
    evaluate.add_argument("--output", default=str(settings.project_root / "evaluation" / "results"))
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.add_argument("--split", choices=["dev", "test", "all"], default="test", help="Question split to evaluate (default: test)")
    evaluate.add_argument(
        "--generate-answers",
        action="store_true",
        help="Also generate answers for both retrieval methods (uses Ollama and takes longer)",
    )
    evaluate.set_defaults(func=command_evaluate)

    check_labels = subparsers.add_parser(
        "check-labels", help="Check that proposed gold article IDs exist in the local index"
    )
    check_labels.add_argument(
        "--questions", default=str(settings.project_root / "evaluation" / "questions.jsonl")
    )
    check_labels.set_defaults(func=command_check_labels)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
