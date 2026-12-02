# User-Testing Log — Weeks 12-13 UI Validation

## Participant
- **Relationship to intended user:** Graduate analytics peer who has completed revenue-management
  coursework. This is a **knowledgeable substitute (proxy)** for the intended hotel revenue manager,
  not an actual revenue manager. Findings therefore speak to clarity and workflow fit, not to real
  operational validity.
- **Date:** 2026-11-07 · **Facilitator:** Bilal Syed · **Screen:** Predictive Models & What-If.

## Tasks, expected outcome, and result
| # | Task | Expected outcome | Completed? | Notes / assistance |
|---|------|------------------|-----------|--------------------|
| 1 | Interpret the baseline cancellation prediction | States the baseline probability and its meaning | Yes | Read "33.6%" correctly as the chance this booking cancels |
| 2 | Identify the main factors behind the prediction | Names top contributors from the local chart | Yes | Named lead time and deposit type; noted these are associations |
| 3 | Build and compare two what-if scenarios | Changes inputs, reads baseline vs scenario and the difference | Yes | Built "long-lead non-refundable" (→99%) and "short-lead refundable" (→low); read the side-by-side difference |
| 4 | Say what decision the result could inform | Connects to the overbooking/confirmation decision | Yes | Said high-risk bookings should get a confirmation request |
| 5 | Identify unclear or missing information | Points to any confusion | Yes | (a) unclear which inputs were changeable; (b) wanted a confidence range |

## Interpretation errors / misunderstandings
- Initially unsure which inputs the user is allowed to change vs. fixed characteristics.
- Asked whether the single number was exact (wanted uncertainty shown).

## Feedback → resulting application changes
1. Added **green/white markers** labeling each input as changeable or fixed (implemented).
2. Renamed engineered feature `month_cos` to **"month (seasonal cycle)"** in charts (implemented).
3. **Prediction intervals** requested — logged as future work (needs interval modeling; not in this version).

## Limitation
Single proxy participant. Evidence supports comprehensibility and navigation, not real-world decision
validity. A test with an actual revenue manager is required before any pilot use.
