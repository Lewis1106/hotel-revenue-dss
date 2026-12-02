# AA 5960 — Submission Gap Audit (English)

**Audit basis:** Uploaded final handoff ZIP and the Weeks 12–13 assignment instructions, November 15, 2026. This is a package-content audit, not a fresh end-to-end execution of the application.

## Verified inventory

- One English-language consolidated Excel validation matrix containing **40 test rows**: **18 Pass, 21 Partial pass, and 1 Fail** (statuses are those recorded in the workbook, not independently re-certified here).
- Five nested evidence ZIPs: occupancy boundary retest (T017), formal chronological evaluation (T018), booking-pace evaluation (T019), overbooking comparison (T020), and walk-cost sensitivity (T021).
- Extended walk-cost comparison (T022), its script, results, final audit JSON, Chinese summary, and README in the source ZIP.
- **The submitted ZIP does not contain the original Hotel_DSS_Merged.zip or the referenced Week 11 application files and validation artifacts**; this prevents independent inspection of many early tests from this package alone.
- The workbook's `Examples` sheet remains illustrative and must not be represented as project evidence.

## Must complete or attach before submission

| Priority | Rubric item | What is missing / weak in this ZIP | Minimum required action |
|---|---|---|---|
| Critical | Independent task-based UI test | No actual external participant task log, completed tasks, interpretation errors, assistance, feedback, or implemented changes in the ZIP. Workbook references an external `evidence/user_test_log.md`, but it is **not included**. | Recruit one person outside the team (preferably a hotel revenue manager or knowledgeable substitute), run tasks on the **final app version**, record outcomes, and attach consent-safe log. |
| Critical | Two end-to-end decision walkthroughs | Workbook cites a `Validation_Memo.docx` and walkthroughs, but this document is **not in the supplied ZIP**; no final-app trace with UI outputs is packaged. | Execute a normal and a challenging scenario; trace input → model/report → UI → user interpretation → action/limits with screenshots and test IDs. |
| Critical | 2–3-page validation memo | No completed English validation memo in the supplied ZIP. | Review and finalize the included draft memo, with a defensible readiness conclusion. |
| Critical | Demonstration videos | Neither the **7-minute** selected-claims video nor the additional **12-minute** matrix walkthrough video is included. | Record both, showing current application behavior, two scenarios, and at least one limitation/failure. Verify whether instructor expects two distinct files. |
| Critical | Current app and change log | No packaged, runnable **updated application**, environment lock, working model compatibility check, or change log tied to findings. | Include current code, models/config, dependencies, commands, test run log, and changes with before/after evidence. |
| High | Evidence completeness / traceability | Many early matrix rows reference `validation/evidence/...`, `validate_app.py`, screenshots, `Validation_Memo.docx`, or the original `Hotel_DSS_Merged.zip`; these are not present within this handoff ZIP. One row explicitly notes `MISSING` for `ui_perf_panel.png`. | Supply original Week 11 evidence folder and corrected relative paths; verify each of 40 references resolves to a packaged file and precise output. |
| High | Requirements narrative | Matrix has three major decision tasks, but does not substitute for a concise explicit decision requirement catalog covering frequency, constraints, required information/KPIs, error consequences, acceptance criteria, and source for **each** task. | Add a requirements summary and reference rows from the matrix. |
| High | Synthetic data provenance / realism | Some checks recorded as Pass, but independent real-world plausibility, data dictionary, restrictions, and privacy evidence are not fully recoverable from this ZIP. | Attach generation configuration/seed/data dictionary/source citations/assumption table, rule-by-rule violation counts, external benchmark comparison and limitations. |
| High | Report/UI testing | Screenshots and prior tests are referenced but absent here; normal, boundary, and invalid/unsupported input evidence for current version is not demonstrated. | Provide input-to-KPI reconciliations, active-filter units/periods, summary correctness, errors/warnings, and current UI evidence. |
| High | Model readiness / Fail | Original `REQ-02-T03` is **Fail**; revised booking-pace result uses retrospective snapshots and previously inspected test dates. | Keep historical Fail; describe performance only as simulated/retrospective, test on unseen time data and verify deployment-specific features. |
| High | Pricing decision claims | Price optimization or causal uplift has not been validated; pricing inputs/elasticity missing. | Describe pricing as rule-based readiness, not proven profit-maximizing price optimization. |
| Medium | Group contribution summary | No signed/confirmed contribution report as a standalone file in the ZIP. Matrix owner names do not prove each member's specific contributions. | Complete the included contribution template with each person's verified work. |
| Medium | Repository/OneDrive submission and prior copy | No working shared link, access check or preserved identifiable previous submission in this ZIP. | Publish organized folder/repo, retain prior version, verify instructor/member access, submit link. |
| Medium | Consistent evidence/version mapping | `REQ-04-T05` notes a merged-model/version mismatch; matrix uses several naming conventions and manually recorded dates. | Add artifact manifest, hashes, compatible dependencies, exact filenames and run timestamps; reconcile row IDs and owners. |

## Rubric mapping and likely submission exposure

- **20% — Clear decision requirements/traceability:** matrix is largely populated; add decision requirement narrative and repair unresolvable evidence links.
- **20% — Synthetic data:** internal validity evidence exists; external realism, provenance detail and sharing/privacy restrictions need documented support.
- **25% — Reports and predictive models:** several meaningful offline results, but original occupancy Fail, retrospective leakage limits, missing screenshots and current-version mismatch remain.
- **25% — UI and end-to-end support:** highest-priority gap due to absence of packaged real independent user testing and final-app walkthroughs.
- **10% — Reproducibility/documentation:** nested scripts exist, but full app, dependency lock, original source data and clean reproduction instructions are not packaged.

## Numbers to report cautiously

- Calendar-only formal holdout: Test MAE **7.49 percentage points**, R² **0.440**, under a revised temporal evaluation protocol.
- Booking-pace-enhanced holdout: Test MAE **4.57 percentage points**, R² **0.777**, compared with same-protocol calendar-only MAE **7.81 percentage points** and R² **0.404**. This is a retrospective simulation, not independently verified live performance.
- Historical policy replay (318 hotel-nights; assumed costs): no-overbooking **$1,050,170**, fixed +10 **$938,792**, cancellation-rate buffer **$609,572**, risk-constrained DSS **$630,798**; eight walk-event nights for the cancellation-rate policy versus zero observed for the DSS in that replay. Do not claim this implies zero real-world walk probability.
- Simulated policy cost crossover about **9.55× ADR** under fixed assumptions; not a universal threshold.

**Readiness:** defensible as a classroom demonstration prototype **if the actual app runs and limitations are visible**; not yet suitable for unattended operational deployment. The provided ZIP alone is **not submission-complete** under the rubric.
