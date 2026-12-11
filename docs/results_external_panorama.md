# External test on PANORAMA (frozen v1 models, no tuning)

Research prototype. Not clinically validated and not for diagnostic use.

## Setup

- **What was tested:** the frozen segmentation model from the college submission (`seg_best.pt`, iteration 22,500,
  trained only on MSD Task07 Pancreas). No threshold, checkpoint or setting was changed after seeing these results.
- **Data:** public PANORAMA training cohort (Hugging Face mirror `MedOtter/PANORAMA`). Every row from the MSD
  Task07 Pancreas collection was excluded, so no case overlaps the training data.
- **Case list:** fixed before any model ran (`docs/external/panorama_selection.json`, seed 42, one study per patient;
  SHA256 `e95533ac2728b75157fa8a1a8ff2f64eb7714bcc479e253a6b64b5d9e0a131e1`). 240 cases, all evaluated, 0 failures.

| Group | Cases | Description |
|---|---|---|
| PDAC with expert lesion masks | 100 | 34 small (< 20 mm) and 66 large (>= 20 mm) lesions |
| Dutch non-PDAC controls | 100 | patients from the same centres without PDAC |
| NIH Pancreas-CT | 40 | subjects without pancreatic lesions |

- **Preprocessing:** identical to training, plus reorientation of every scan to RAS (PANORAMA scans are LPS or LAI).
- **Case score:** predicted tumor volume in mL. Anatomy labels of controls are automatic.

## Results

### Case-level separation of PDAC from controls (score = predicted tumor volume)

| Comparison | AUROC [95% CI] |
|---|---|
| PDAC vs all controls (n = 100 vs 140) | 0.729 [0.660, 0.796] |
| PDAC vs Dutch controls (n = 100 vs 100) | 0.689 [0.612, 0.759] |
| PDAC vs NIH controls (n = 100 vs 40) | 0.830 [0.755, 0.898] |

| Control specificity | Threshold | Sensitivity [95% CI] |
|---|---|---|
| 0.90 | 13.9 mL | 0.330 [0.246, 0.427] |
| 0.95 | 22.0 mL | 0.190 [0.125, 0.278] |

### False positives at the pipeline's rule (predicted tumor volume >= 0.25 mL)

| Control group | Flagged | Rate [95% CI] |
|---|---|---|
| All controls | 119 / 140 | 85.0% [78.2%, 90.0%] |
| Dutch controls | 88 / 100 | 88.0% [80.2%, 93.0%] |
| NIH controls | 31 / 40 | 77.5% [62.5%, 87.7%] |

### Lesion detection and overlap (PDAC cases)

| Group | N | Found (any overlap) | Dice >= 0.10 | Mean lesion Dice [95% CI] |
|---|---|---|---|---|
| Overall | 100 | 68.0% (68/100) | 49.0% (49/100) | 0.206 [0.163, 0.253] |
| Small (< 20 mm) | 34 | 50.0% (17/34) | 35.3% (12/34) | 0.104 [0.053, 0.163] |
| Large (>= 20 mm) | 66 | 77.3% (51/66) | 56.1% (37/66) | 0.259 [0.197, 0.317] |

Pancreas not found (predicted pancreas volume under 20 mL): 10 of 100 PDAC cases and 3 of 140 controls.

## What this shows

- The model carries some signal across hospitals (AUROC 0.73), but it is **not usable as a detector** on external data:
  at 90% specificity it finds only a third of the PDAC cases.
- The pipeline's tumor-volume rule flags **85% of tumor-free controls**. The finding "tumor found" must therefore
  not be read as detection. This is consistent with training only on MSD, where every case contains a tumor, so
  the model never saw a tumor-free pancreas (a hypothesis, not tested here).
- Because so many controls receive tumor predictions, the lenient "found = any overlap" criterion overstates
  detection. The AUROC is the fairer summary.
- Lesion overlap is lower than on MSD (mean Dice 0.206, against 0.323 on the MSD test split). The share of lesions
  found by any overlap is similar to MSD (68% against 66.7%).
- The model fails to find the pancreas in 10% of PDAC cases from the other hospitals.

## Limitations

- 240 selected cases, one fixed selection, no repeated draws.
- Anatomy labels for controls are automatic; lesion masks for PDAC cases are expert-drawn.
- "Non-PDAC" controls are patients from the same centres and may include other conditions.
- The results describe v1 only. They are not a basis for tuning v1, and the 240 cases must not be used for training
  or model selection in later versions.

## Files

`docs/results/external_panorama/summary.md`, `summary.json`, `per_case.csv`. Overlay images are not committed
because of the dataset's non-commercial license. Data credit: PANORAMA challenge organizers and the contributing
centres; check the dataset license before redistributing any data or figures derived from it.
