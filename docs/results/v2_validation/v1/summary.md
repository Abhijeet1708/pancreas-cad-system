# Validation Threshold Calibration Summary

- **Checkpoint**: `seg_best.pt`
- **Checkpoint Iteration**: 22500
- **Splits SHA256**: `ba2970de67739a8e9586623a6202368019ee845c390be56d8a2dd7fb293bf0ae`
- **Split**: `val` (val-only)
- **Validation Cases**: 129 (tumor=84, control=45)
- **Bootstrap Resamples / Seed**: 2000 / 42

## Case-Level AUROC (Score = `pred_tumor_ml`)

- **Val AUROC [95% CI]**: 0.562 [0.448, 0.671]
- **Mean Tumor Dice (tumor cases only)**: 0.2564

## Score Thresholds on Validation Controls (`pred_tumor_ml > threshold`)

| Target Specificity | Threshold (mL) | Actual Specificity | Sensitivity [95% CI] |
|---|---|---|---|
| 0.90 | 29.8500 | 0.911 | 0.024 [0.007, 0.083] |
| 0.95 | 40.7525 | 0.956 | 0.012 [0.002, 0.064] |
