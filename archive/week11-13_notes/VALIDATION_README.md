# Weeks 12-13 — Validation Package

## What to open first
- **Validation_Matrix.xlsx** — the primary deliverable (18 test rows across data, reports, models, UI, end-to-end).
- **Validation_Memo.docx / .pdf** — 2–3 page memo: supported/unsupported claims, failures, walkthroughs, suitability verdict.
- **Week12-13_Video_Scripts.docx** — scripts for the 7-minute demo and the 12-minute matrix walkthrough.

## Evidence folder (`evidence/`)
- `validation_evidence.json` — machine-readable results every matrix row cites.
- `evaluation_results.json` — model evaluation (split, baselines, subgroups) from Week 11.
- `user_test_log.md` — task-based UI test record.

## Reproduce the validation
```bash
pip install -r requirements.txt
python evaluate_models.py     # model evaluation (writes evaluation_results.json)
python validate_app.py        # data + report + model-robustness tests (writes evidence/validation_evidence.json)
python code/validate.py       # 22 data-integrity checks
streamlit run app.py          # the application
```
Fixed seeds make all results reproducible.

## Traceability
`week10_submission_snapshot/` preserves the earlier submission. The top-level application is the
Week 11 version; Weeks 12-13 added validation only — no code changes were required, and the memo lists
the prioritized changes that validation findings call for.

## Headline results
Data: 0 structural violations; synthetic vs. real cancellation within 1 pp. Reports: displayed values
reconcile exactly (diff 0.000). Cancellation model: test AUC 0.877 (95% CI 0.871–0.884) vs 0.685 rule;
stable on an alternate seed (0.876). Occupancy model: FAILS out-of-time stability (val R² 0.57 → test 0.18) —
documented with corrective actions. Status tally: 13 pass, 4 partial, 1 fail.
