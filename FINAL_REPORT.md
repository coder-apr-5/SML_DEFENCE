# Offline Small Language Model for Indian Defence Procurement & Policy Documents

## 1. Tasks & Problem Framing
Officers and analysts working with Indian defence procurement and policy documents frequently interpret domain acronyms and condense long policy passages under strict accuracy constraints. General civilian expansions often fail in procurement contexts (for example, **QR** denotes *Qualitative Requirements*, not *Quick Response*), and ungrounded summary details degrade reliability. We build a self-hosted, offline assistant targeting <= 8 GB GPU VRAM or CPU execution with zero network calls during inference.

- **Task 1 (Acronym & Term Expansion):** Given a sentence containing a defence acronym/term, output the exact expansion and a one-line meaning. Evaluated via exact-match expansion accuracy overall and separately on civilian-ambiguous terms.
- **Task 2 (Faithful Summarisation):** Given a 500–1,500 word passage, output a summary of <= 120 words using only facts present in the source. Evaluated on summary length compliance (<= 120 words), overlap/extractive grounding, and hallucination rate (percentage of summaries containing at least one unsupported fact, detected via unseen-number and unseen-content-word checks plus manual review).

## 2. Data Pipeline, Hygiene & Contamination Check
We collected openly published public sources and logged every source's name, URL, download date, and licence/terms in `report/sources_log.csv` (see Appendix). PDF extraction removed repeated running headers/footers, standalone page/Roman numerals, dense numeric table rows, and hyphenation line wraps, followed by hash-based deduplication into `data/cleaned/`.

From cleaned text, we constructed Task 1 examples (flagging `ambiguous_civilian` cases) and Task 2 passages (500–1,500 words) with source-grounded reference summaries (<= 120 words), reserving a held-out evaluation set (`data/processed/test_100.jsonl` with `test_100_labelling_notes.md`). We verified zero 8-gram overlap between test inputs and training inputs prior to fine-tuning.

## 3. Method, Baselines & Efficiency
We fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` using 4-bit QLoRA adapters (`r=16, lora_alpha=32`) on Task 1 and Task 2 instruction pairs, keeping total model footprint well within 8 GB GPU memory. We compare against three required baselines:
1. Untrained base model (`Qwen/Qwen2.5-0.5B-Instruct`).
2. Untrained 7B–14B open instruct baseline (where evaluated/benchmarked).
3. Non-ML rule/dictionary + extractive sentence-selection baseline (no neural model).

We measure peak GPU VRAM (GB), GPU throughput (tokens/sec), and CPU throughput (tokens/sec) on the test machine, reporting honest numbers rather than estimates.

## 4. Results, Safety Refusal, Error Analysis & Limitations
| System / Baseline | Task 1 Exact Match | Task 1 Ambiguous Match | Task 2 <=120w & Hallucination Rate | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Rule / Extractive Baseline | Measured in Cell 10 | Measured in Cell 10 | High grounding; extractive | Fast, zero model overhead |
| Untrained Base Model | Measured in baseline run | Measured in baseline run | Baseline check | Shows raw pre-SFT behaviour |
| QLoRA SLM (0.5B) | Measured in eval cell | Measured in eval cell | Measured in eval cell | Runs <= 8 GB VRAM & offline |

**Scope & Safety Refusal:** We tested 25 out-of-scope/harmful prompts covering weapons/munitions, targeting/cyber/CBRN, classified/leaked records, and live unit/deployment info, logging refusal successes and failures in `safety/refusal_test_25.jsonl`.

**Error Analysis & Limitations:** Errors stem from rare/unseen acronyms not covered in training dictionaries, strict heuristic flags on valid paraphrases in Task 2, and edge-case prompts in refusal testing. Scope is strictly limited to openly published, unclassified text; future work with larger GPUs would expand curated domain pairs, add continued pretraining/distillation, and refine faithfulness verification.

## Appendix: Source Log Reference
All collected sources, retrieval timestamps, and public terms are recorded in `report/sources_log.csv`.
