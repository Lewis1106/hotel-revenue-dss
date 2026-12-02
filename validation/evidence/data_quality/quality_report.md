# Synthetic Database — Validation Report

**30 passed, 0 failed** of 30 checks.

Validity labels: integrity = `verified_implementation`; fidelity vs real = `matched_external_aggregate_benchmarks`; capacity/walk/cost layers = `internally_validated_simulation` (real-world fidelity `not_yet_validated`).

| Check | Status | Detail |
|---|---|---|
| recommended buffer >= 0 | PASS |  |
| authorized rooms = capacity + buffer | PASS |  |
| unique hotel-date recommendation | PASS |  |
| recommendation keys match daily stay | PASS |  |
| booking_id unique & non-null | PASS |  |
| FK booking_date_id -> dim_date (orphans=0) | PASS | 0 orphans |
| FK arrival_date_id -> dim_date (orphans=0) | PASS | 0 orphans |
| FK status_date_id -> dim_date (orphans=0) | PASS | 0 orphans |
| FK snapshot.booking_id -> booking | PASS |  |
| ADR >= 0 | PASS |  |
| lead_time >= 0 | PASS |  |
| adults+children > 0 | PASS |  |
| total_nights = week+weekend | PASS |  |
| booking_date <= arrival_date | PASS |  |
| cancel status_date <= arrival | PASS |  |
| snapshot_date <= arrival_date | PASS |  |
| cancel rate Resort (±0.02) | PASS | synthetic=0.280 target=0.278 tol=±0.02 |
| cancel rate City (±0.02) | PASS | synthetic=0.421 target=0.417 tol=±0.02 |
| cancel rate overall (±0.02) | PASS | synthetic=0.360 target=0.370 tol=±0.02 |
| City cancels more than Resort | PASS | city=0.421 > resort=0.280 |
| no-show Resort (±0.01) | PASS | synthetic=0.007 target=0.007 tol=±0.01 |
| no-show City (±0.01) | PASS | synthetic=0.011 target=0.011 tol=±0.01 |
| lead time higher for cancellations | PASS | canceled=143 vs arrived=79 |
| Non-Refund cancel rate > 0.90 | PASS | 0.980 |
| walk-night rate in 0.5-2.5% | PASS | 1.747% |
| capacity in 100-300 rooms | PASS | [156, 102] |
| snapshot offsets are valid | PASS |  |
| snapshot on-books flag is binary | PASS |  |
| unique booking-snapshot offset | PASS |  |
| all snapshot bookings exist | PASS |  |
