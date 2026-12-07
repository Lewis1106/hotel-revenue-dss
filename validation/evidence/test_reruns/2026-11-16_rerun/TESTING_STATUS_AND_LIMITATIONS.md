# Group 11 — Genuine Validation Execution Addendum

Project: Hotel Revenue Decision Support System (DSS)
Members: Chao-Ting Chueh and Bilal Syed
Execution date: 2026-11-16

## Method
Executed the existing `run_tests.py` on the uploaded primary Week 11 application and synthetic datasets, using local Python. The complete console output, exact script, and structured per-test results are included. No status has been changed to make the submission look better.

## Observed results
TEST-19 Partial pass; TEST-20 Pass; TEST-21 Fail; TEST-22 Partial pass; TEST-23 Pass; TEST-24 Partial pass; TEST-25 Partial pass; TEST-26 Not tested; TEST-27 Partial pass; TEST-28 Partial pass; TEST-29 Partial pass; TEST-30 Not tested; TEST-31 Partial pass; TEST-32 Partial pass.

## Verified numerical examples
- Demand forecast: MAE 5.219 versus baseline MAE 6.955 on 222 synthetic observations (TEST-20).
- Overbooking constraints: normal scenario feasible with buffer k=15; impossible strict scenario marked infeasible; invalid negative demand rejected (TEST-23).
- Forecast data discrepancy: 1,584 mismatches among 1,586 joined hotel-night rows for each of two compared forecast fields; 17 demand rows unmatched (TEST-21).

## Scope limits
The automated tests use synthetic data and inspect code, data, and models. They do not prove that Streamlit controls function in a browser, that every displayed value matches the source, or that a participant successfully completed all specified tasks. The uploaded usability feedback originally documents a screenshot-based review. The project owner subsequently reported that the participant also opened the live application and used filters and the overbooking simulation; participant-authored confirmation of the live session, test date, task outcomes, and duration is still needed before changing TEST-26 or TEST-30 from Not tested.

## Submission integrity
The 15-pass-only workbook is a filtered summary and must not be presented as evidence that all 32 tests passed. The full 32-test matrix is retained in the archive.
