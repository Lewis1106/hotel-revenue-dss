# Occupancy model boundary sensitivity retest (REQ-02-T09)

## Method

Reproduced `evaluate_models.py` KPI2 gradient boosting with the original 60/20/20 chronologically row-sorted split (961/321/321), validation-based selection of the cyclical-month improved model, and retraining once on the original train+validation set. The exact original test metrics were reproduced. Original model pickle was **not** used due to incompatible scikit-learn versions (trained 1.9.1 vs available 1.8.0).

## Results (MAE/RMSE in percentage points)

| Test sample | N | Model MAE | Model RMSE | Model R² | Monthly baseline MAE | Constant baseline MAE |
|---|---:|---:|---:|---:|---:|---:|
| Full original | 321 | 10.5334 | 17.2747 | 0.1755 | 12.8717 | 16.1190 |
| Restricted through Aug 31, 2017 | 304 | 7.8608 | 9.9518 | 0.3926 | 10.2129 | 14.2905 |
| Excluded Sep 1–10 | 17 | 58.3254 | 62.1592 | -7.6427 | — | — |

The **17 hotel-nights** were selected after identifying a possible right-edge truncation in booking arrivals. This analysis quantifies the impact and does **not** meet the original generalization acceptance criterion: validation R²=0.5716 vs full holdout R²=0.1755 (difference=0.3962); even restricted holdout R²=0.3926 (difference=0.1790) remains >0.15. Keep `REQ-02-T03` as **Fail**, and record `REQ-02-T09` as **Partial pass** for a diagnostic sensitivity test.

The revised metrics apply to the `evaluate_models.py` model's 321-row holdout. They do **not** replace the separate 239-row Week 11 `REQ-02-T08` evaluation and its 222-row post-hoc boundary adjustment. Different test cohorts and pipelines can give different values.

## Evidence files

- `T017_Occupancy_Test_Predictions.csv` contains each original holdout hotel-night, predicted/actual occupancy, error, baseline and exclusion indicator.
- `T017_Occupancy_Retest_Results.json` contains exact unrounded scores, date spans, caveats and excluded dates.
- `retest_occupancy.py` (in parent folder) is the runnable reproduction script.

## Remaining work

Pre-specify a complete-date cutoff, rebuild complete target observations, then conduct a truly new chronological evaluation. Validate low-occupancy nights and investigate the known 2017 end-of-data boundary. Test under the environment/version used for model deployment.
