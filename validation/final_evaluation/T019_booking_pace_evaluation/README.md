# T019 Booking Pace Occupancy Evaluation

`python booking_pace_formal.py`

30-day-ahead prediction of hotel-night physical occupancy. All stay-night counts from each booking are expanded, not just arrivals. The on-books feature uses only booking dates and cancellation dates at or before `stay_date - 30 days`; final outcome excluded. Same chronological train/validation/test dates as T018, plus 30-day label-availability embargo. Compare calendar-only and booking-pace model with identical data and training restrictions. 14d and 7d counts included for diagnostics only, never in the 30d predictor. See JSON for metrics and assumptions. Reconstructed histories are *not* independently observed real-time snapshots. Existing model and database untouched.
