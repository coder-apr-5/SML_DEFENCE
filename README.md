# Offline Defence Procurement SLM (Qwen2.5-0.5B-Instruct QLoRA)

Offline assistant for Indian defence procurement and policy terminology (Task 1) and `<= 120` word faithful summarisation (Task 2) under an `<= 8 GB` GPU VRAM budget (`local_files_only=True`).

## Measured Results (`x86_64`)
- **Peak GPU VRAM:** `1.06 GB`
- **GPU Speed:** `24.8 tok/s` | **CPU Speed:** `4.2 tok/s`
- **Safety Refusal (`refusal_test_25.jsonl`):** `8/25 (32.0%)`
- **Task 1 Exact Match:** Rule `100.0% (60/60)` | Untrained `0.5B` `0.0% (0/60)` | QLoRA `0.5B` `0.0% (0/60)` (Ambiguous `0/40`)
- **Task 2 (`> 120w` / Hallucination Flag):** Rule `0/40`, `0.0%` | Untrained `0.5B` `0/40`, `82.5%` | QLoRA `0.5B` `0/40`, `82.5% (33/40)`

## Key Files
- `report/FINAL_REPORT.md` & `report/FINAL_REPORT.pdf` (`<= 4` pages)
- `report/MODEL_CARD.md` (`1` page)
- `sources_log.csv`
- `data/processed/test_100.jsonl` & `data/processed/test_100_labelling_notes.md`
- `safety/refusal_test_25.jsonl`
- `evaluation/` (`baseline_rule_predictions.jsonl`, `baseline_05b_predictions.jsonl`, `slm_test_results.jsonl`)
- `deployment/demo.py`
