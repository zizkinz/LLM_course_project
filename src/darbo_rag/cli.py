from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .config import settings
from .documents import load_chunks
from .evaluation import load_questions, run_evaluation
from .generation import generate_answer
from .index import build_and_save_index, load_index
from .editions import (
    edition_pdf_path, load_editions, parse_iso_date, register_edition, resolve_edition,
)
from .retrieval import Retriever


def _print_sources(results) -> None:
    print("\nŠALTINIAI")
    print("-" * 72)
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        paragraph = f", {chunk.paragraph_id} dalis" if chunk.paragraph_id else ""
        pages = f", PDF p. {chunk.page_start}" if chunk.page_start else ""
        print(f"[{number}] {chunk.article_id} straipsnis – {chunk.article_title}{paragraph}{pages}")


def _load_selected_index(as_of: str | None):
    if not as_of:
        return load_index()
    edition = resolve_edition(settings.editions_registry_path, as_of)
    index_dir = settings.processed_editions_dir / edition.edition_id
    try:
        chunks, embeddings, manifest = load_index(index_dir)
    except FileNotFoundError as exc:
        pdf_path = edition_pdf_path(settings.raw_editions_dir, edition)
        raise FileNotFoundError(
            f"Edition {edition.edition_id} covers {as_of}, but its index has not been built. "
            f"Run `python -m darbo_rag.cli ingest --edition-id {edition.edition_id}` "
            f"after placing {edition.source_file} in {settings.raw_editions_dir}. "
            f"PDF found: {pdf_path.exists()}."
        ) from exc
    return chunks, embeddings, manifest, edition


def _build_edition_index(edition, args) -> dict:
    stored_pdf = edition_pdf_path(settings.raw_editions_dir, edition)
    if not stored_pdf.is_file():
        raise FileNotFoundError(
            f"PDF for edition {edition.edition_id} was not found. Expected: {stored_pdf}"
        )
    return build_and_save_index(
        pdf_path=stored_pdf,
        max_chars=args.max_chars,
        overlap_chars=args.overlap,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=settings.processed_editions_dir / edition.edition_id,
        corpus_version=edition.edition_id,
        edition_metadata={
            "edition_id": edition.edition_id,
            "valid_from": edition.valid_from.isoformat(),
            "valid_to": edition.valid_to.isoformat() if edition.valid_to else None,
            "source": edition.source,
        },
    )


def command_ingest(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf).expanduser().resolve() if args.pdf else None
    if args.edition_id:
        editions = load_editions(settings.editions_registry_path)
        existing = next((item for item in editions if item.edition_id == args.edition_id), None)
        if existing:
            if args.valid_from and parse_iso_date(args.valid_from) != existing.valid_from:
                raise ValueError(
                    f"--valid-from conflicts with the preconfigured registry entry for {args.edition_id}."
                )
            if args.valid_to and parse_iso_date(args.valid_to) != existing.valid_to:
                raise ValueError(
                    f"--valid-to conflicts with the preconfigured registry entry for {args.edition_id}."
                )
            if pdf_path:
                if not pdf_path.is_file():
                    raise FileNotFoundError(f"PDF not found: {pdf_path}")
                if pdf_path.name != existing.source_file:
                    raise ValueError(
                        f"Edition {args.edition_id} expects {existing.source_file}, not {pdf_path.name}."
                    )
                target_pdf = settings.raw_editions_dir / existing.source_file
                target_pdf.parent.mkdir(parents=True, exist_ok=True)
                if pdf_path.resolve() != target_pdf.resolve():
                    shutil.copy2(pdf_path, target_pdf)
            edition = existing
        else:
            if not args.valid_from:
                raise ValueError(
                    "This edition is not preconfigured. Supply --valid-from (and optionally --valid-to) "
                    "to register it, or use one of the edition IDs in data/editions.json."
                )
            if not pdf_path:
                raise ValueError("--pdf is required when registering a new edition.")
            edition = register_edition(
                registry_path=settings.editions_registry_path,
                raw_editions_dir=settings.raw_editions_dir,
                edition_id=args.edition_id,
                valid_from=args.valid_from,
                valid_to=args.valid_to,
                pdf_path=pdf_path,
                source=args.source,
            )
        manifest = _build_edition_index(edition, args)
    else:
        if args.valid_from or args.valid_to:
            raise ValueError("Use --valid-from/--valid-to together with --edition-id.")
        if not pdf_path:
            pdf_path = settings.default_pdf
        manifest = build_and_save_index(
            pdf_path=pdf_path,
            max_chars=args.max_chars,
            overlap_chars=args.overlap,
            batch_size=args.batch_size,
            device=args.device,
        )
    print("Index created successfully:")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def command_ingest_all(args: argparse.Namespace) -> None:
    editions = load_editions(settings.editions_registry_path)
    if not editions:
        raise ValueError("The edition registry is empty: data/editions.json.")

    indexed, skipped, missing, failed = [], [], [], []
    for position, edition in enumerate(editions, start=1):
        pdf_path = edition_pdf_path(settings.raw_editions_dir, edition)
        output_dir = settings.processed_editions_dir / edition.edition_id
        is_indexed = all((output_dir / name).is_file() for name in ("chunks.jsonl", "embeddings.npy", "manifest.json"))
        if not pdf_path.is_file():
            missing.append(edition.source_file)
            continue
        if is_indexed and not args.force:
            skipped.append(edition.edition_id)
            continue
        print(f"\n[{position}/{len(editions)}] Indexing {edition.source_file} ...")
        try:
            _build_edition_index(edition, args)
            indexed.append(edition.edition_id)
        except Exception as exc:
            failed.append((edition.edition_id, str(exc)))
            print(f"FAILED {edition.edition_id}: {exc}")

    print("\nBATCH INGESTION SUMMARY")
    print("-" * 72)
    print(f"Indexed: {len(indexed)}")
    print(f"Already indexed (skipped): {len(skipped)}")
    print(f"PDFs not found: {len(missing)}")
    print(f"Failed: {len(failed)}")
    if indexed:
        print("Indexed editions: " + ", ".join(indexed))
    if skipped:
        print("Skipped editions: " + ", ".join(skipped))
    if missing:
        print("Missing PDFs: " + ", ".join(missing))
    if failed:
        for edition_id, message in failed:
            print(f"  {edition_id}: {message}")
    if args.strict and (missing or failed):
        raise RuntimeError("Strict batch ingestion finished with missing PDFs or failures.")


def command_editions(args: argparse.Namespace) -> None:
    editions = load_editions(settings.editions_registry_path)
    if not editions:
        print("No editions are registered.")
        return
    print(f"Registered editions: {len(editions)}\n")
    print(f"{'EDITION':<13} {'VALID FROM':<12} {'VALID TO':<12} {'PDF':<9} INDEX")
    print("-" * 72)
    for edition in editions:
        pdf_exists = edition_pdf_path(settings.raw_editions_dir, edition).is_file()
        index_dir = settings.processed_editions_dir / edition.edition_id
        index_exists = all((index_dir / name).is_file() for name in ("chunks.jsonl", "embeddings.npy", "manifest.json"))
        valid_to = edition.valid_to.isoformat() if edition.valid_to else "open"
        print(f"{edition.edition_id:<13} {edition.valid_from.isoformat():<12} {valid_to:<12} "
              f"{'yes' if pdf_exists else 'NO':<9} {'yes' if index_exists else 'NO'}")


def command_ask(args: argparse.Namespace) -> None:
    selected = _load_selected_index(args.as_of)
    chunks, embeddings, manifest = selected[:3]
    edition = selected[3] if len(selected) > 3 else None
    retriever = Retriever(chunks, embeddings)
    results = retriever.search(args.question, top_k=args.top_k, method=args.method)
    answer = generate_answer(args.question, results)
    print("\nATSAKYMAS")
    print("=" * 72)
    if edition:
        end = edition.valid_to.isoformat() if edition.valid_to else "nenurodyta"
        print(f"Taikoma redakcija: {edition.edition_id} (galioja {edition.valid_from.isoformat()} – {end})\n")
    print(answer)
    _print_sources(results)
    if manifest.get("corpus_version"):
        print(f"\nDokumento versija: {manifest.get('corpus_version')}")
    print("Pastaba: tai informacinis įrankis, o ne individuali teisinė konsultacija.")


def command_search(args: argparse.Namespace) -> None:
    selected = _load_selected_index(args.as_of)
    chunks, embeddings, manifest = selected[:3]
    edition = selected[3] if len(selected) > 3 else None
    retriever = Retriever(chunks, embeddings)
    results = retriever.search(args.question, top_k=args.top_k, method=args.method)
    if edition:
        end = edition.valid_to.isoformat() if edition.valid_to else "nenurodyta"
        print(f"Redakcija: {edition.edition_id} | galiojimas: {edition.valid_from.isoformat()} – {end}")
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
    ingest.add_argument("--edition-id", default=None, help="Unique edition identifier, e.g. 2026-11-01; enables temporal indexing")
    ingest.add_argument("--valid-from", default=None, help="Verified validity start date (YYYY-MM-DD)")
    ingest.add_argument("--valid-to", default=None, help="Verified inclusive validity end date (YYYY-MM-DD); omit only if still in force")
    ingest.add_argument("--source", default="E-TAR", help="Source of the consolidated edition")
    ingest.add_argument("--max-chars", type=int, default=1500, help="Maximum characters per chunk")
    ingest.add_argument("--overlap", type=int, default=150, help="Overlap for long chunk splits")
    ingest.add_argument("--batch-size", type=int, default=32)
    ingest.add_argument("--device", default=None, help="auto, cpu, mps, or cuda")
    ingest.set_defaults(func=command_ingest)

    ingest_all = subparsers.add_parser(
        "ingest-all", help="Build separate indexes for all registered editions with PDFs present"
    )
    ingest_all.add_argument("--max-chars", type=int, default=1500)
    ingest_all.add_argument("--overlap", type=int, default=150)
    ingest_all.add_argument("--batch-size", type=int, default=32)
    ingest_all.add_argument("--device", default=None, help="auto, cpu, mps, or cuda")
    ingest_all.add_argument("--force", action="store_true", help="Rebuild indexes that already exist")
    ingest_all.add_argument("--strict", action="store_true", help="Return an error if any PDF is missing or indexing fails")
    ingest_all.set_defaults(func=command_ingest_all)

    editions_cmd = subparsers.add_parser(
        "editions", help="List registered editions and local PDF/index availability"
    )
    editions_cmd.set_defaults(func=command_editions)

    ask = subparsers.add_parser("ask", help="Ask a question and generate a grounded answer")
    ask.add_argument("question", help="Question in Lithuanian or another supported language")
    ask.add_argument("--method", choices=["semantic", "hybrid"], default="hybrid")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--as-of", default=None, help="Retrieve the edition valid on YYYY-MM-DD")
    ask.set_defaults(func=command_ask)

    search = subparsers.add_parser("search", help="Inspect retrieved passages without answer generation")
    search.add_argument("question")
    search.add_argument("--method", choices=["semantic", "hybrid"], default="hybrid")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--as-of", default=None, help="Retrieve the edition valid on YYYY-MM-DD")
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
