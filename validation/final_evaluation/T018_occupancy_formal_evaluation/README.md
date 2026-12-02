# T018 Formal Occupancy Chronological Evaluation

Run `python formal_occupancy_evaluation.py` from anywhere; it reads `data/final/hotel_dss.db` from the repository root.

Uses the original SQL data and sklearn GradientBoosting configurations. Filters all hotel-night rows on or after 2017-09-01 *before* partitioning; partitions 60/20/20 by unique dates, selects model on validation R², retrains on train+validation and tests once. Uses physically capped occupancy. Compare models only within this new evaluation, not numerically against the old R² as if identical datasets/targets.

Test evidence: CSV has all holdout predictions, JSON stores split boundaries and metrics. The original REQ-02-T03 failure remains a historical result.
