# PANORAMA External Evaluation Summary

- **Checkpoint**: `seg_best.pt`
- **Selection SHA256**: `e95533ac2728b75157fa8a1a8ff2f64eb7714bcc479e253a6b64b5d9e0a131e1`
- **Seed**: 42
- **Cases Requested / Evaluated**: 240 / 240
- **Failed Cases**: 0

## Cohort Counts

- `pdac_gold`: 100
- `controls` (Dutch non-PDAC): 100
- `nih` (NIH Pancreas-CT): 40
- `all_controls`: 140

## Case-Level AUROC (Score = `pred_tumor_ml`)

| Comparison | N_pos | N_neg | AUROC [95% CI] |
|---|---|---|---|
| PDAC vs All Controls | 100 | 140 | 0.729 [0.660, 0.796] |
| PDAC vs Dutch Controls | 100 | 100 | 0.689 [0.612, 0.759] |
| PDAC vs NIH | 100 | 40 | 0.830 [0.755, 0.898] |

## Sensitivity at Fixed Control Specificity (All Controls)

| Target Specificity | Threshold (mL) | Actual Specificity | Sensitivity [95% CI] |
|---|---|---|---|
| 0.90 | 13.9250 | 0.900 | 0.330 [0.246, 0.427] |
| 0.95 | 21.9500 | 0.950 | 0.190 [0.125, 0.278] |

## Control False-Positive Rate at Pipeline Rule (`pred_tumor_ml >= 0.25 mL`)

| Control Group | FP / N | FPR [95% Wilson CI] |
|---|---|---|
| All Controls | 119/140 | 85.0% [78.2%, 90.0%] |
| Dutch Controls | 88/100 | 88.0% [80.2%, 93.0%] |
| NIH Controls | 31/40 | 77.5% [62.5%, 87.7%] |

## PDAC Lesion Detection & Dice (`pdac_gold`)

| Size Group | N | Found (Overlap > 0) | Strict (Dice >= 0.10) | Lesion Dice (Mean [95% CI]) |
|---|---|---|---|---|
| Overall | 100 | 68.0% (68/100) [58.3%, 76.3%] | 49.0% (49/100) [39.4%, 58.7%] | 0.206 [0.163, 0.253] |
| Small (<20mm) | 34 | 50.0% (17/34) [34.1%, 65.9%] | 35.3% (12/34) [21.5%, 52.1%] | 0.104 [0.053, 0.163] |
| Large (>=20mm) | 66 | 77.3% (51/66) [65.8%, 85.7%] | 56.1% (37/66) [44.1%, 67.4%] | 0.259 [0.197, 0.317] |

## Pancreas Not Found (`pred_pancreas_ml < 20 mL`, retained in all metrics)

| Group | Count / N | Rate [95% Wilson CI] |
|---|---|---|
| PDAC Gold | 10/100 | 10.0% (10/100) [5.5%, 17.4%] |
| Dutch Controls | 3/100 | 3.0% (3/100) [1.0%, 8.5%] |
| NIH Controls | 0/40 | 0.0% (0/40) [0.0%, 8.8%] |
| All Controls | 3/140 | 2.1% (3/140) [0.7%, 6.1%] |

> Note: Anatomy labels in PANORAMA controls and NIH Pancreas-CT are automatic.
> Note: Results are an external test of frozen v1 models: no tuning or retraining was performed on them.
