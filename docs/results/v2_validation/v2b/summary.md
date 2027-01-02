# Validation Threshold Calibration Summary

- **Checkpoint**: `best.pt`
- **Checkpoint Iteration**: 20000
- **Splits SHA256**: `ba2970de67739a8e9586623a6202368019ee845c390be56d8a2dd7fb293bf0ae`
- **Split**: `val` (val-only)
- **Validation Cases**: 129 (tumor=84, control=45)
- **Bootstrap Resamples / Seed**: 2000 / 42

## Case-Level AUROC (Score = `pred_tumor_ml`)

- **Val AUROC [95% CI]**: 0.684 [0.586, 0.781]
- **Mean Tumor Dice (tumor cases only)**: 0.3196

## Score Thresholds on Validation Controls (`pred_tumor_ml > threshold`)

| Target Specificity | Threshold (mL) | Actual Specificity | Sensitivity [95% CI] |
|---|---|---|---|
| 0.90 | 7.8875 | 0.911 | 0.345 [0.252, 0.452] |
| 0.95 | 29.6825 | 0.956 | 0.024 [0.007, 0.083] |
