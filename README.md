# Hotel Revenue Management & Overbooking Decision-Support System

A Streamlit decision-support prototype that helps a hotel revenue manager decide **how many reservations to accept for a future night**, given that some guests will cancel. The manager sets the acceptable walk risk and the cost assumptions; the system scores every booking's cancellation risk, runs a Monte Carlo simulation, and recommends the lowest-cost booking limit that stays within that risk.

*Master's Research Project (AA 5960), MS in Analytics, Saint Louis University, Fall 2026. Group 11: Chao-Ting Chueh and Bilal Syed.*

📄 **Final report:** [`docs/final_report/Final_Report_Group11.pdf`](docs/final_report/Final_Report_Group11.pdf) (APA 7, with the editable [`.docx`](docs/final_report/Final_Report_Group11.docx))

![Hotel overview dashboard](validation/screenshots/T-013/T-013_Resort_Hotel_Overview.png)

---

## The business problem

A confirmed reservation is not a guaranteed arrival. In the public hotel-demand data used for calibration, about 37% of bookings were cancelled. Hotels therefore overbook, which creates two costs:

- **Empty rooms (spoilage):** overbook too little and rooms that could have been sold stay empty.
- **Walked guests:** overbook too much and a guest with a confirmed reservation must be relocated to another hotel.

Independent hotels often use a fixed rule of thumb. This prototype makes the trade-off visible night by night and lets the manager decide how much walk risk to accept.

## What the dashboard does

| Screen | What the manager sees and controls |
|---|---|
| **Hotel Overview** | Room capacity, total bookings, cancellation rate, mean booking ADR, and the monthly occupancy trend. |
| **Overbooking Decision Support** | Pick a hotel and stay night. See every booking's predicted cancellation risk and the expected arrivals. Set ADR, contribution margin (40–90%), walk cost (1–5 × ADR) and the **maximum acceptable walk risk (0–20%, default 5%)**. Get the recommended number of additional bookings, the authorized booking limit, cost and walk-risk curves, and comparisons with no overbooking and a fixed +5 buffer. An experimental **30-day-ahead view** starts from the bookings on the books at day −30 and a forecast of new bookings still to come. |
| **Predictive Models & What-If** | Choose the cancellation or occupancy KPI, see test results against baselines and SHAP feature importance, change inputs, save **Scenario A and Scenario B**, compare them side by side, and read an automatic plain-language summary. |

![What-if comparison screen](validation/screenshots/T-008/T-008_Baseline_Comparison.png)

## Key results

| Area | Result |
|---|---|
| **Synthetic data** | 60,000 synthetic bookings (resort 156 rooms, city 102 rooms) calibrated to 119,390 real bookings. **30 of 30** integrity and fidelity checks pass; e.g., resort cancellation rate 28.0% vs. a real target of 27.8%. |
| **Cancellation model** | Gradient boosting, test ROC-AUC **.876** and Brier score **.125** vs. .500 and .230 for the historical-rate baseline (10,274 test bookings). Expected arrivals on the dashboard matched realized occupancy within 1.4 points on average across 10 sampled nights. |
| **30-day new-booking forecast** | Test MAE **5.2 bookings** vs. 7.0 for the hotel-average baseline (*R*² = .499); under-predicts very busy nights. |
| **Occupancy forecast (calendar only)** | Test MAE 11.4 points (*R*² = .076) vs. 15.7 for the baseline; 7.6 points (*R*² = .353) after excluding 17 incomplete September 2017 nights. Used as context only. |
| **Overbooking engine** | Resort, Aug 13, 2016: with a 5% walk-risk limit the engine recommends 25 more bookings (walk risk 4.9%, expected cost $607 vs. $1,857 without overbooking). Tightening to 1% gives 20 bookings and $833. In the high-demand stress test the walk-risk limit, not the walk-cost setting, drove the recommendation; results were stable across five random seeds. |

**Limitations.** All data is synthetic and cost settings are illustrative. The booking population for a night is retrospective, cancellations are simulated independently, multi-night stays are not optimized jointly, and the 30-day-ahead view is experimental. User tests show the screens are understandable but were not run with practicing hotel revenue managers. The system is a classroom prototype, not a tool for live bookings. See the final report for the full discussion.

## Contributions

**Chao-Ting Chueh:** research question and business problem; decision requirements and process design; synthetic data generator and data validation; predictive models; overbooking decision logic and Monte Carlo engines; dashboard design; stress and sensitivity testing; final report.

**Bilal Syed:** user-interface validation; facilitation of user testing; validation memo; demonstration videos; the original Week 10 repository ([BilalSyed22/Hotel-DSS-Week10](https://github.com/BilalSyed22/Hotel-DSS-Week10)).

See [`docs/team/Group_11_Team_Contributions.docx`](docs/team/Group_11_Team_Contributions.docx).

## Tech stack

Python (pandas, NumPy, scikit-learn, SHAP), SQLite / SQL, Streamlit and Plotly, gradient boosting, Monte Carlo simulation, chronological train/validation/test evaluation.

## Run it

Live app (teammate's deployment): https://hotel-dss-week10-2g5phramo8hfc7zxtgpnqg.streamlit.app/

Locally (Python 3.13; scikit-learn must match `requirements.txt` for the saved models to load):

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional reproduction:

```bash
python code/generate.py                       # regenerate the synthetic database (fixed seed)
python code/validate.py                       # 30 data checks
python pipeline/train_models_wk11.py          # cancellation and occupancy models
python pipeline/build_nightly_demand_wk11.py  # 30-day-ahead demand data
python pipeline/train_nightly_demand_wk11.py  # nightly new-booking model
python pipeline/stress_test_demand_wk11.py    # stress test, sensitivity, seed robustness
```

Training scripts overwrite the files in `models/`; back them up first if you want to keep the submitted versions.

## Repository structure

```
├── app.py                     Streamlit app (entry point): Hotel Overview + Overbooking Decision Support
├── wk10_screens.py            Predictive Models & What-If screen (SHAP, Scenario A vs. B)
├── overbooking.py             Monte Carlo engine for the current bookings on a night
├── demand_aware.py            Monte Carlo engine for the 30-day-ahead view (Poisson demand)
├── requirements.txt
├── models/                    Saved models used by the app + evaluation results
├── data/
│   ├── raw/                   Public hotel-demand data (H1 resort, H2 city)
│   ├── final/                 Synthetic database (hotel_dss.db) and CSV tables
│   ├── derived/               30-day booking-pace and nightly-demand files
│   └── oracle/                Ground-truth parameters used by the generator
├── code/                      Synthetic data generator, schema, data checks
├── pipeline/                  Model training, evaluation, and stress-test scripts
├── docs/
│   ├── Group_11_Final_Submission.zip   Complete final submission package, as submitted
│   ├── final_report/          Final report (PDF + DOCX)
│   ├── requirements/          Decision requirements, acceptance criteria, end-to-end walkthroughs
│   ├── validation_memo/       Validation memos and the Week 12–13 validation report
│   ├── team/                  Group contribution statement
│   ├── weekly_reports/        Weeks 9–11 reports
│   └── video_scripts/         Demonstration video scripts
├── validation/
│   ├── matrix/                Validation matrices (Week 12–13, full 32-test, pass-only summary)
│   ├── tests/                 Test scripts (T001–T016)
│   ├── evidence/              Test outputs, user-testing records, test reruns, dashboard PDF exports
│   ├── screenshots/           UI evidence
│   └── final_evaluation/      Supplementary analyses (T017–T022), not part of the dashboard
└── archive/                   Earlier versions, teammate versions, and submission-package notes
```

## Data source

Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49. https://doi.org/10.1016/j.dib.2018.11.126. The data used by the application is fully synthetic and contains no guest information.
