# Hotel DSS — Week 11 primary + teammate Week 12–13 integration

## Merge policy
- Your **Week 11 ZIP is the master version**. All original project files (except environment caches, .git metadata, macOS metadata, and the platform-dependent `cloudflared` binary) are retained unchanged.
- **No pre-existing application, model, or data file is overwritten** by the teammate version. Conflicting teammate versions live under `teammate_versions/conflicting/`.
- Teammate's entirely new files are added to the project root, including `validate_app.py`, `evaluate_models.py`, `evidence/` and supporting deliverables.
- The **previously integrated 33-row matrix** is placed at project root as `Hotel_DSS_Integrated_Validation_Matrix.xlsx`. The original Week 11 and teammate matrices are preserved separately.
- Teammate's Week 10 snapshot is retained under `teammate_versions/week10_submission_snapshot/`.

## Key conflicts and interpretation
1. **app.py**: Week 11 primary has 1,550 source lines vs teammate's 895. Primary adds demand-aware Monte Carlo overbooking, future booking / demand forecast, and other Week 11 features; **preserve primary**.
2. **overbooking.py**: Primary returns explicit `feasible` true/false for the recommended policy, while the teammate version does not; **preserve primary**.
3. **cancellation_model.pkl** and **occupancy_model.pkl**: different binary model artifacts. Teammate's `evaluation_results.json` and matrix metrics could correspond to teammate's models, not primary's; do **not assume equivalent performance** until reevaluated on the primary models.
4. **wk10_screens.py**: distinct versions; preserve primary because it works with primary `app.py`; teammate alternative saved separately.
5. **README.txt** and **SETUP.md**: differing instructions; preserve primary. Teammate guide `VALIDATION_README.md` can be followed for *their* validation process, but not presumed to validate the primary app directly.
6. Teammate **Validation_Memo.docx** counts 18 tests (13 Pass, 4 Partial, 1 Fail), while integrated matrix contains 33 source test records (18 Pass, 14 Partial, 1 Fail), not deduplicated. Memo must be updated if claiming to cover all integrated records. It also credits a split of work and includes an instruction to update the names/split; verify before submitting.
7. **TEST-10 occupancy stability FAIL** (validation R2~0.57, latest test R2~0.18) remains an open risk. **TEST-09** is partial (MAE ~0.105 vs seasonal baseline ~0.129). These refer to the teammate evaluation unless reproduced against primary app/model files.
8. Teammate data and oracle files match the primary ZIP where shared; no data replacement is needed.
9. `validate_app.py` and `evaluate_models.py` are supplied as teammate validation tools, **not automatically confirmed to reproduce** against the retained primary models. Run separately and review outputs before making claims about the merged application.

## Counts / retention
- Primary retained files: 161
- Non-conflicting teammate additions at root: 14
- Conflicting teammate alternatives isolated: 7
- Identical overlapping files: 28
- Integrated matrix: 33 source test records, **not 33 unique tests**. Reconcile crosswalk and criteria before final submission.

## What to review before submission
- Execute the UI and validation scripts against this merged primary application; collect new evidence in a separate run directory (do not overwrite teammate's evidence).
- Reconcile the original tests against TEST-01–TEST-18; clarify version and criteria in the validation memo.
- Determine whether teammate's trained model files can be safely used with primary code (feature and preprocessing compatibility); do not exchange them blindly.
- Update `Validation_Memo.docx` to describe both versions/33 records accurately and resolve attribution after actual teammate agreement.

## File inventory
### Added teammate files
- `README.md`
- `VALIDATION_README.md`
- `Validation_Matrix.xlsx`
- `Validation_Memo.docx`
- `Week11_Evaluation_Report.docx`
- `Week11_Evaluation_Report.pdf`
- `Week11_Video_Script.docx`
- `Week12-13_Video_Scripts.docx`
- `evaluate_models.py`
- `evaluation_results.json`
- `evidence/evaluation_results.json`
- `evidence/user_test_log.md`
- `evidence/validation_evidence.json`
- `validate_app.py`

### Differing files, retained as primary + teammate alternatives
- `README.txt`
- `SETUP.md`
- `app.py`
- `cancellation_model.pkl`
- `occupancy_model.pkl`
- `overbooking.py`
- `wk10_screens.py`
