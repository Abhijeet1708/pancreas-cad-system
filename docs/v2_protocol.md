# v2 protocol (written before any locked-set evaluation of v2)

Research prototype. Not clinically validated.

## Question

Does training with expert PDAC lesion masks and tumor-free scans improve case-level detection and lesion
overlap compared with v1 (the college-submission model, trained only on MSD Task07)?

## Data and splits

- **Training and validation:** `docs/splits_v2_final.json` (SHA256 `ba2970de67739a8e9586623a6202368019ee845c390be56d8a2dd7fb293bf0ae`).
  Train 689 cases (197 MSD, 492 PANORAMA), validation 129 cases (42 MSD, 87 PANORAMA: 42 PDAC with expert masks and 45 controls).
  PANORAMA cases are split by patient. Patients of the locked external set and all MSD patients are excluded.
- **Locked sets (never used for training, checkpoint choice or thresholds):**
  1. PANORAMA external set: 240 cases listed in `docs/external/panorama_selection.json`
     (SHA256 `e95533ac2728b75157fa8a1a8ff2f64eb7714bcc479e253a6b64b5d9e0a131e1`): 100 PDAC, 100 Dutch controls, 40 NIH controls.
  2. MSD test split: 42 cases in `docs/splits.json`.
- **Limitation:** the 100 PDAC cases and 100 Dutch controls of the external set come from the same centres as the
  PANORAMA training cases (separated by patient, not by site). The 40 NIH scans are the only data from another source,
  and they are controls only. v2 results on the external set are therefore not a cross-site test.

## Models

| Model | Training data | Selected checkpoint |
|---|---|---|
| v1 | MSD train (197 cases), frozen college model | iteration 22,500 |
| v2a | MSD train + PANORAMA train (689 cases) | iteration 22,500 (validation AUROC) |
| v2b | PANORAMA train only (492 cases) | iteration 20,000 (validation AUROC) |

Same 3D U-Net, 30,000 iterations, AdamW with cosine schedule. Checkpoints for v2a and v2b were selected by case-level
AUROC on 40-case subsets of the validation split, which overlap the 129-case validation set used below.

## Validation results (129 cases: 84 with tumor, 45 controls; score = predicted tumor volume)

| Model | AUROC [95% CI] | Mean tumor Dice (tumor cases) | Sensitivity at 90% specificity | Threshold |
|---|---|---|---|---|
| v1 | 0.562 [0.448, 0.671] | 0.256 | 0.024 [0.007, 0.083] | 29.85 mL |
| v2a | 0.635 [0.533, 0.741] | 0.347 | 0.036 [0.012, 0.100] | 27.57 mL |
| v2b | 0.684 [0.586, 0.781] | 0.320 | 0.345 [0.252, 0.452] | 7.89 mL |

By source (validation):

| Model | AUROC PANORAMA PDAC vs controls (42 vs 45) | Tumor Dice, MSD val (42) | Tumor Dice, PANORAMA PDAC val (42) | Control predicted tumor, median / 90th percentile | Controls with more than 0.25 mL |
|---|---|---|---|---|---|
| v1 | 0.604 | 0.371 | 0.142 | 4.39 / 26.83 mL | 93% |
| v2a | 0.692 | 0.340 | 0.354 | 2.13 / 22.78 mL | 76% |
| v2b | 0.758 | 0.262 | 0.377 | 1.52 / 7.89 mL | 76% |

Observations: training on PANORAMA raises lesion overlap on PANORAMA PDAC cases (0.142 to 0.354 and 0.377).
v2b removes most large false positives in controls but still predicts some tumor in 76% of them, so "any predicted tumor"
is not a usable rule. v2b loses overlap on MSD tumors (0.371 to 0.262); v2a keeps it (0.340). Confidence intervals overlap.

## Rules fixed before the locked evaluation

1. **Primary model: v2b** (highest validation AUROC, overall and on PANORAMA PDAC against controls). v2a and v1 are reported as comparisons.
2. **Case score:** chosen on validation only, from the fixed list produced by `val_threshold --scores all`, as the score with the
   highest AUROC on PANORAMA PDAC against controls; ties go to the simpler score. The choice is committed in an addendum before the locked evaluation.
3. **Thresholds:** the score value giving 90% specificity (and 95%) on the 45 validation controls. No threshold is derived from locked data.
4. **Locked evaluation:** each model is evaluated once on the external set and once on the MSD test split. All results are reported,
   including models that do worse. Nothing is changed after seeing locked results.
5. **Success criteria for the primary model (external set):** AUROC of PDAC against all controls of at least 0.82 with a 95% interval
   whose lower bound is above v1's 0.729; control flag rate at the 90%-specificity threshold of at most 20%. MSD test pancreas Dice is reported.

## Files

Validation outputs: `docs/results/v2_validation/`. Checkpoints are kept outside the repository.
