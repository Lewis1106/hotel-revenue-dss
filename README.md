# Hotel Revenue Management & Overbooking Decision-Support System

A decision-support prototype that helps a hotel revenue manager decide **how many rooms to overbook each night**, **which reservations are likely to cancel**, and **how full the hotel is likely to be**. It combines a validated synthetic booking database, machine-learning models, Monte Carlo simulation, and an interactive Streamlit dashboard.

*Master's Research Project (AA-5960), MS in Analytics, Saint Louis University, Fall 2026 (Group 11: Chao-Ting Chueh and Bilal Syed)*

![Hotel overview dashboard](validation/screenshots/T-013/T-013_City_Hotel_Overview.png)

---

## The business problem

Hotels lose money in two ways when guests cancel or don't show up:

- **Empty rooms (spoilage):** a room that could have been sold goes unused.
- **Walked guests:** if the hotel overbooks too much, a guest with a confirmed reservation has to be relocated, which costs money and goodwill.

Revenue managers usually set overbooking levels with rules of thumb. This project gives them a data-driven way to balance both risks and to see the reasoning behind each recommendation.

## What the system does

| Decision | How the system supports it |
|---|---|
| **Nightly overbooking level:** how many extra rooms to sell | Cost-and-risk optimization: chooses the buffer that minimizes the expected cost of empty rooms plus walked guests, with walk risk capped at 5%. Monte Carlo simulation shows the range of outcomes. |
| **Cancellation follow-up:** which bookings need a confirmation call | Gradient Boosting classifier that scores each reservation's cancellation probability, with SHAP explanations of the main drivers. |
| **Occupancy outlook:** how full will future nights be | Occupancy forecast that uses calendar features and 30-day booking pace (rooms already on the books). |
| **What-if analysis** | Users change inputs such as lead time, deposit type, or price and compare the scenario against a fixed baseline. Inputs are marked as changeable or fixed. |

![What-if comparison screen](validation/screenshots/T-008/T-008_Baseline_Comparison.png)

## Key results

| Area | Result |
|---|---|
| **Synthetic data** | 60,000 synthetic reservations for a resort and a city hotel, calibrated to 119,390 real bookings from a published hotel-demand dataset. **30 of 30 automated integrity and fidelity checks pass.** For example, the synthetic resort cancellation rate is 28.0% against a real-data target of 27.8%. |
| **Cancellation model** | Test ROC-AUC **0.877** (95% CI 0.871–0.884), compared with 0.685 for a deposit-type rule of thumb. |
| **Occupancy forecast** | Adding 30-day booking pace cut forecast error from **7.81 to 4.57 percentage points** (MAE) and raised R² from 0.404 to **0.777** under the same chronological test. |
| **Overbooking policy replay** | 318 hotel-nights replayed under four policies. The risk-constrained DSS cut proxy cost **40% versus no overbooking** ($631K vs $1.05M) and had **no walk-event nights**. A simple cancellation-rate formula was slightly cheaper ($610K) but walked guests on 8 nights. |
| **Validation** | 40 documented test claims (18 pass, 21 partial pass, 1 fail), all traceable to evidence files and scripts in this repository. |

**Honest limitations.** All results come from a simulated environment. Hotel capacity and walk costs are assumptions, booking pace was reconstructed retrospectively, and pricing recommendations are rule-based, not validated price optimization. The system is a working classroom prototype, not ready for unattended operational use. The full discussion is in [`docs/Final_Validation_Report.docx`](docs/Final_Validation_Report.docx).

## My contributions (Chao-Ting Chueh)

- Defined the research question and business problem, and designed the decision process and enterprise requirements
- Built the Python synthetic data generator and the data cleaning and validation pipeline
- Designed and implemented the overbooking decision logic (cost-and-risk optimization and Monte Carlo simulation)
- Designed the dashboard and user interface
- Wrote the research report, and presented and demonstrated the results

**Teammate (Bilal Syed):** report and UI validation, the user test with a proxy revenue manager, the resulting UI changes, the validation memo, and the demonstration videos. The original Week 10 repository was created on his GitHub account.

## Tech stack

**Python** (pandas, NumPy, scikit-learn, SHAP), **SQLite / SQL** (star-schema database), **Streamlit and Plotly** (dashboard), **SciPy** (simulation and policy replay), Gradient Boosting, Monte Carlo simulation, and chronological train/validation/test evaluation.

## Run it

Requires Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard has three screens: **Hotel Overview**, **Overbooking Decision Support**, and **Predictive Models & What-If**. All data needed to run the app is included.

Optional reproduction steps:

```bash
python code/generate.py                  # regenerate the synthetic database (fixed seed)
python code/validate.py                  # 30 data-integrity checks -> validation/evidence/data_quality/
python pipeline/evaluate_models.py       # re-evaluate the cancellation and occupancy models
python validation/final_evaluation/T020_overbooking_strategy_comparison/overbooking_strategy_compare.py
```

Every script finds its files relative to the repository, so you can run it from any folder.

## Repository structure

```
├── app.py                  Streamlit app (entry point)
├── overbooking.py          Risk-constrained overbooking optimization
├── demand_aware.py         Demand-aware Monte Carlo overbooking buffer
├── wk10_screens.py         Predictive models & what-if screen (SHAP)
├── models/                 Trained model files + evaluation results
├── data/
│   ├── raw/                Public hotel-demand dataset (H1 resort, H2 city)
│   ├── final/              Synthetic star-schema database (SQLite + CSV)
│   ├── derived/            Booking-pace and nightly-demand features
│   └── oracle/             Ground-truth parameters used by the generator
├── code/                   Synthetic data generator, schema, and integrity checks
├── pipeline/               Model training, evaluation, and stress-test scripts
├── validation/
│   ├── tests/              Test scripts (T001–T016)
│   ├── final_evaluation/   Final formal evaluations (T017–T022)
│   ├── evidence/           Test outputs, logs, and the user-test record
│   └── screenshots/        UI evidence
├── docs/                   Final report, validation memo, requirements, weekly reports
└── archive/                Earlier versions and course notes, kept for traceability
```

## Data source

The real reference data comes from Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126. The data used by the application is fully synthetic, so it contains no guest information.
