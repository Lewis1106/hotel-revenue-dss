# T020 Overbooking Strategy Comparison

Run `python overbooking_strategy_compare.py` from anywhere; it reads `data/final/hotel_dss.db` from the repository root. Requirements: pandas, numpy, scipy. The script is supplied as a reproducibility reference and writes replay, summary, and JSON.

Four policies: zero buffer, fixed ten-room buffer, hotel-month historical cancellation rate formula, and cost/risk-constrained hotel-month dynamic buffer. Historical test 2017-03-26 through 2017-08-31; validation 2016-10-18 to 2017-03-25. Rates and prices use earlier reservations only with 30-day embargo. Multiple-night bookings are treated per hotel-night, not as an all-or-nothing booking acceptance decision. Historical canceled/no-show status is fixed across strategies; demand displacement and guest behavioral response are not estimated. Capacity is generated; costs are assumptions. Thus no real uplift, causal gain, deployment, or business-safe walk risk can be claimed. Compare expected penalty proxies and observed replay events only.

An important distinction: this T020 dynamic policy is a *historical cancellation-rate and cost/risk optimization policy*. It is not a deployment test of `overbooking.py`'s booking-level probability model, and it does not directly incorporate the T019 30-day booking pace. Separate integration tests remain necessary.
