# T021 Walk Cost Sensitivity Analysis (AA 5960)

## Method
Independent reproduction of T020 hotel-night historical replay with walk cost at 1x, 2x, and 3x historical hotel median ADR (fixed empty-room penalty at 0.7x ADR). Validation 2016-10-18 through 2017-03-25; test 2017-03-26 through 2017-08-31. Dynamic DSS policy is **reoptimized at each walk-cost multiple** under the original binomial full-inventory probability-of-walk <= 5% risk constraint; the other policies retain their formulas. Historical cancellation rates are computed with 30-day embargo before period start.

## Observations
At all three cost multiples the dynamic policy has unchanged average buffer of 52.164 rooms and unchanged hypothetical cost $630,798.46 over 318 test hotel-nights; 0 observed walk-event nights. Cancellation-rate formula has 8 walk-event nights / 30 walked room-nights; total cost $606,761.35 / $609,571.53 / $612,381.71 at 1x/2x/3x respectively. Fixed 10 and zero buffers have no walked rooms and their costs are unaffected. Cancellation-rate method remains cheaper in all three scenarios, while the dynamic method avoids observed walks in this replay. Dynamic results are unchanged because the selected k remains binding under modeled walk risk constraint for tested multiples.

## Limitations
These are assumed economic cost proxies rather than observed losses or net revenue. The capacity is synthetically assigned. Independent hotel-night treatment violates multi-night booking acceptance consistency, and identical historical outcomes are reused under counterfactual policies. This is a risk-limited historical monthly-rate DSS comparator, not direct validation of the booking-level deployed overbooking.py. Existing test period has been used repeatedly, not prospective untouched validation. Observed zero events does not imply zero true risk. Risk cap is based on a binomial assumption rather than prospectively calibrated walk probabilities.

## Reproduce
Ensure pandas/numpy/scipy installed, run `python walk_cost_sensitivity.py`. The script writes nightly CSV, summary CSV and JSON into this folder. It reads `data/final/hotel_dss.db` from the repository root.
