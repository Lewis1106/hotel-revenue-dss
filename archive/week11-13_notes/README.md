# Hotel Revenue Decision Support System — Week 11

A Streamlit decision-support app that helps a hotel revenue manager predict **booking
cancellations** and **nightly occupancy**, explain each prediction (SHAP), and run
what-if scenarios. Built on a validated synthetic dataset calibrated to the public
Antonio, de Almeida & Nunes (2019) hotel-booking data.

## What's new in Week 11
- **Model evaluation** (`evaluate_models.py`): chronological train/validation/test split,
  baseline comparison, error analysis, and one improvement per model.
  - Cancellation: Gradient Boosting, **test ROC-AUC ≈ 0.88** (vs. 0.69 deposit-only rule).
  - Occupancy: Gradient Boosting, **test MAE ≈ 0.11** (beats a seasonal-average baseline).
- **Stronger app**: plain-language performance panel, changeable-vs-fixed input markers,
  input validation + month/season consistency checks, side-by-side baseline-vs-scenario
  comparison, and updated auto-summaries (association, not causation).
- **User testing** documented in the evaluation report, with resulting UI changes.
- `week10_submission_snapshot/` keeps the Week 10 version for traceability.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the sidebar → **Predictive Models & What-If**. Full details in `SETUP.md`.

## Rebuild the models (optional)
```bash
python evaluate_models.py     # re-runs evaluation, retrains final models, writes evaluation_results.json
```

## Documents
- `Week11_Evaluation_Report.docx` — evaluation design, results, improvements, user testing, limitations.
- `Week11_Video_Script.docx` — 7-minute demo script.
- `week10_submission_snapshot/` — the prior (Week 10) submission.

## Demo video
_Add your link here:_ **[7-minute demo video](PASTE_YOUR_LINK)**

## Data
All data in `data/` is fully synthetic (no confidential or restricted files), so everything
needed to run the app is included.
