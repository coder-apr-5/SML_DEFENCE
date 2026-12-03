# Test Set Labelling Notes (test_100.jsonl)

- **Total items:** 84 (60 Task 1 acronym/term expansion + 24 Task 2 faithful summarisation)
- **Contamination filter:** Verified 0 8-gram token overlap between test inputs and training items.
- **Task 1 labels:** Exact expansion + one-line meaning; `ambiguous_civilian: true` marks terms with common non-defence meanings.
- **Task 2 labels:** Reference summaries strictly <= 120 words and grounded only in `source_passage`.
