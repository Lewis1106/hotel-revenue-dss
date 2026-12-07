# Two End-to-End Decision Walkthroughs — Execution Protocol

**Status: SCRIPTED, NOT YET EXECUTED ON THE FINAL APPLICATION.** Replace placeholders with live app logs and screenshots before making validation claims.

## Walkthrough A — Typical hotel-night overbooking decision

1. Decision need: revenue manager sets tonight's authorized inventory without exceeding stated tolerance for walked guests. Reference REQ-01-T07, REQ-02-T12, REQ-02-T13.
2. Input: choose hotel, future date, available capacity and booking snapshot; record exact date, filters, capacity and dataset/model versions **[capture screenshot]**.
3. Report/model output: show forecast occupancy, expected cancellation, available rooms, four candidate buffers and simulated cost/walk risk **[capture exact values and reconciliation]**.
4. UI presentation: open comparison/scenario control; verify labels, dollar units, time horizon and active-filter population **[capture screenshot]**.
5. User interpretation: ask external participant to identify which option minimizes simulated cost and which offers lower observed walk incidence **[record words, assistance, errors]**.
6. Proposed action: choose buffer under manager's approved risk threshold; document if recommendation cannot be safely applied.
7. Limit: historical synthetic simulation does not validate realized walk risk or net revenue. **Final conclusion after execution:** adequate / conditional / unsupported **[select and justify]**.

## Walkthrough B — Challenging high-occupancy / conflicting-cost scenario

1. Decision need: decide between lower simulated cost and guest-relocation risk. Reference REQ-02-T03, REQ-02-T11–T14.
2. Input: select a challenging night or explicit scenario with unusually high cancellation risk, limited capacity, and walk cost 10× ADR; record exact inputs **[capture screenshot]**.
3. Output: recalculate using current app to show dynamic buffer, observed risk restriction, expected cost and alternative cancellation-rate policy **[capture outputs]**.
4. UI/interpretation: have participant identify whether policy choices change and why; confirm they do not interpret SHAP/what-if as causal effect **[record observed result]**.
5. Proposed action: prefer risk-constrained policy **only if** policy threshold matches stakeholder-approved tolerance; otherwise escalate decision.
6. Failure/limitation: the original occupancy test failed its stability criterion; the replay's multi-night booking acceptance is approximate; 9.55× crossover is model-specific. **Final conclusion after execution:** conditional / unsupported **[select and justify]**.

For both: record actor, date, app version, model hash, task completion, observed input/output, screenshot filename and linked matrix test IDs.
