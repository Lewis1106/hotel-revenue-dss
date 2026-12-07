# Independent verification of TEST-19–TEST-32

Source: uploaded primary Week 11 files. No user-facing Streamlit browser session or outside-group participant was run.

## TEST-19: Partial pass

1603 hotel-night rows; 2 hotels; duplicate keys=0; internal date gaps={1: 0, 2: 0}; this is historical stay-night data, not 30 consecutive future dates.

Limitations: Coverage of every intended future forecast date is not established; dataset is historical and selected dates are used for retrospective 30-day snapshots.

## TEST-20: Pass

Saved model test MAE=5.219 bookings vs training-hotel-mean baseline MAE=6.955; n=222; by hotel {'1': 5.331, '2': 5.107}

Limitations: Test dates 2017-05-13–2017-08-31; loaded saved model, no retraining. This is synthetic-data evaluation only.

## TEST-21: Fail

Joined 1586 rows; on-books mismatch=1584; future-bookings mismatch=1584; 17 demand rows unmatched.

Limitations: The two supplied Week 11 forecast CSVs disagree on most shared hotel-dates; they may encode different definitions or pipeline versions. Do not assert these are interchangeable without source-level reconciliation. UI output not independently observed.

## TEST-22: Partial pass

Source inspection: get_nightly_demand_inputs returns None for absent/ambiguous hotel-date; app.py displays warning for None; boundary UI interaction not executed.

Limitations: Unsupported-date guard is present; no observed Streamlit browser test.

## TEST-23: Pass

Normal recommendation k=15, feasible=True, walk risk=0.0000; impossible strict case feasible=False, k=0; negative demand rejected=True; fixed seed 42, 2000 simulations.

Limitations: This tests risk-cap selection and infeasibility flag under synthetic scenarios; simulation assumptions remain unvalidated.

## TEST-24: Partial pass

k=5 expected total cost=$1586.2350; independent empty*105+walked*300=$1586.2350; difference=$0.0000000000.

Limitations: Reconciles simulation engine arithmetic; does not verify Streamlit displayed table.

## TEST-25: Partial pass

Code inspection: financial inputs constrained (ADR ≥$1; margin 40–90%; walk cost 1–5× ADR; walk risk 0–20%); all limit definitions present=True.

Limitations: Actual UI interaction at min/max and unsupported inputs not observed.

## TEST-26: Not tested

No documented outside-group task specific to demand-aware policy comparison on verified final application version.

Limitations: Existing participant log must be checked for this precise task; screenshots cannot prove participant understanding.

## TEST-27: Partial pass

Programmatic trace: normal predicted demand=8, k=15, feasible=True; strict scenario k=0, feasible=False.

Limitations: Simulation component tested; full UI→user interpretation→proposed action walkthrough not observed.

## TEST-28: Partial pass

Independent SQLite booking KPIs: [{'hotel_id': 1, 'hotel': 'Resort Hotel', 'capacity': 156, 'bookings': 26000, 'cancel_rate': np.float64(27.969), 'mean_booking_adr': np.float64(102.207)}, {'hotel_id': 2, 'hotel': 'City Hotel', 'capacity': 102, 'bookings': 34000, 'cancel_rate': np.float64(42.109), 'mean_booking_adr': np.float64(111.0427)}].

Limitations: Matches previously transcribed dashboard figures to displayed rounding, but no pixel-level/UI run comparison in this execution.

## TEST-29: Partial pass

Independent monthly mean occupancy calculated: [{'hotel_id': 1, 'month': '2015-07', 'occupancy_rate': 72.767}, {'hotel_id': 1, 'month': '2015-08', 'occupancy_rate': 85.629}, {'hotel_id': 1, 'month': '2015-09', 'occupancy_rate': 69.124}, {'hotel_id': 1, 'month': '2015-10', 'occupancy_rate': 70.74}]; no-data month has zero matching rows.

Limitations: Chart code uses resample(MS).mean(); chart boundary/invalid UI display not executed.

## TEST-30: Not tested

Source inspection confirms sidebar hotel selector and hotel_id filtering; no independent participant completed two-hotel comparison during this rerun.

Limitations: Screenshots show both hotel views but not task completion.

## TEST-31: Partial pass

Generator code and config present; raw H1/H2 files present=True; config keys=['master_seed', 'date_start', 'date_end', 'capacity_percentile', 'snapshot_offsets_days', 'walk_cost_multiplier_low', 'walk_cost_multiplier_high', 'contribution_margin_pct', 'hotels']; source calibrated to H1/H2, so same-source benchmark is not independent.

Limitations: Full variable dictionary, license/privacy review and independent realism reference not verified.

## TEST-32: Partial pass

Primary model SHA256 prefixes: {'cancellation_model_wk11.pkl': 'f715ec7f66dbb496', 'occupancy_model_wk11.pkl': '8ac3814d705c7e23', 'nightly_demand_model_wk11.pkl': 'e18326151afebba0'}; saved demand model evaluated separately in TEST-20.

Limitations: No complete feature-timing/leakage, drift, uncertainty, and subgroup audit across every model in this rerun.

