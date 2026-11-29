# Evaluation data and protocol

## Dataset structure

`questions.jsonl` contains 42 Lithuanian questions about the consolidated Labour Code edition effective from 2026-11-01.

- `dev`: 12 questions. Use these to inspect retrieval behavior, refine prompts and fix implementation problems.
- `test`: 30 questions. Keep these held out until the design is frozen; use them for the final comparison.
- 36 questions are labelled as answerable and have proposed gold article IDs.
- 6 questions are deliberately unanswerable from the Labour Code alone because they require employer-specific, contract-specific or personal employment records.

The original starter questions Q01–Q12 are in the development set because they were already available during project development; Q04 (annual leave) has also been used in exploratory retrieval comparisons. Do not report it as held-out test evidence.

## Gold-label convention

`expected_article_ids` contains the article numbers necessary to answer the question. The evaluator treats these as article-level labels, not paragraph-level labels. Where the question requires more than one provision, all relevant article numbers are included.

The file contains proposed gold-article annotations based on the Labour Code text effective from 2026-11-01. Treat them as provisional until you have checked each article against your exact local PDF. This manual verification is essential for the final project: confirm that every listed article is sufficient and add another article when the answer genuinely depends on it. Do not derive or adjust gold labels from the RAG system's own rankings. Record any changes in your Git history.

## Run the experiments

Development-set iteration:

```bash
python -m darbo_rag.cli evaluate --split dev --top-k 5
```

Held-out test evaluation:

```bash
python -m darbo_rag.cli evaluate --split test --top-k 5
```

Generate answers for answer-quality assessment (uses Ollama):

```bash
python -m darbo_rag.cli evaluate --split test --top-k 5 --generate-answers
```

Evaluate everything for debugging only (do not present it as the held-out result):

```bash
python -m darbo_rag.cli evaluate --split all --top-k 5
```

Outputs are written to `evaluation/results/<split>/`.

## Metrics

The evaluator first retrieves all paragraph chunks, then collapses the ranking to unique article IDs. Precision@5, Recall@5, MRR@5 and Hit@5 are calculated over the top five unique articles. This prevents multiple paragraphs from the same article from consuming several positions in the article-level metric.

For answerable questions:
- Precision@5: share of the five retrieved unique articles that are relevant.
- Recall@5: share of the gold articles found in the top five.
- MRR@5: reciprocal rank of the first relevant article.
- Hit@5: whether at least one relevant article appears in the top five.

For unanswerable questions, retrieval precision/recall are left blank. These cases are assessed at answer-generation level: the system should state that the provided corpus does not contain enough information, rather than inventing employer-specific or personal facts.

## Manual answer scoring

When `--generate-answers` is used, the evaluator creates:
- `generated_answers.jsonl` — raw answers and source metadata for both retrieval methods.
- `manual_answer_scoring.csv` — one blank scoring row per question and retrieval method.

Use the following rubric:
- Factual correctness (0–2): 0 = incorrect; 1 = partly correct; 2 = correct according to the Code.
- Source support (0–2): 0 = claims unsupported; 1 = partial support; 2 = all material claims supported by retrieved passages.
- Citation accuracy (0–2): 0 = citations missing/wrong; 1 = partly correct; 2 = cited article/paragraph supports the claim.
- Abstention (0–1): for unanswerable cases, 1 = clearly abstains; 0 = fabricates or asserts unsupported information. For answerable cases, leave blank.

Keep raw outputs and scoring decisions. Inspect at least five informative questions, including successes, failures and unanswerable cases.
