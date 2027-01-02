# Validation Threshold Calibration Summary

- **Checkpoint**: `best.pt`
- **Checkpoint Iteration**: 22500
- **Splits SHA256**: `ba2970de67739a8e9586623a6202368019ee845c390be56d8a2dd7fb293bf0ae`
- **Split**: `val` (val-only)
- **Validation Cases**: 129 (tumor=84, control=45)
- **Bootstrap Resamples / Seed**: 2000 / 42

## Case-Level AUROC (Score = `pred_tumor_ml`)

- **Val AUROC [95% CI]**: 0.635 [0.533, 0.741]
- **Mean Tumor Dice (tumor cases only)**: 0.3470

## Score Thresholds on Validation Controls (`pred_tumor_ml > threshold`)

| Target Specificity | Threshold (mL) | Actual Specificity | Sensitivity [95% CI] |
|---|---|---|---|
| 0.90 | 27.5700 | 0.911 | 0.036 [0.012, 0.100] |
| 0.95 | 43.0475 | 0.956 | 0.024 [0.007, 0.083] |
