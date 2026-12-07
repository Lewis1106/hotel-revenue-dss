# Hotel DSS independent model verification — partial

Source: uploaded Hotel_DSS_Merged.zip, evaluate_models.py, data/final/hotel_dss.db.
Execution: isolated copy, sklearn 1.8.0, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.

## Completed cancellation validation

| Metric | Recorded | Rerun |
|---|---:|---:|
| Original validation AUC | 0.868087 | 0.8681 |
| Original validation PR-AUC | 0.838998 | 0.8390 |
| Original validation Brier | 0.129170 | 0.1292 |
| Improved validation AUC | 0.868639 | 0.8687 |
| Improved validation PR-AUC | 0.832275 | 0.8317 |
| Improved validation Brier | 0.128700 | 0.1287 |

The run reached the model selection step and selected the improved configuration. It did not complete final test scoring or occupancy evaluation before the execution timeout. Consequently, test AUC 0.877424 and occupancy test R2 0.175456 remain recorded evidence only, not independently reproduced in this run.

No existing project models or evidence were overwritten; the script ran from a separate directory. See rerun.log for captured stdout.
