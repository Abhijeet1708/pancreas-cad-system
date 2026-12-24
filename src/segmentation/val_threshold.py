"""
Validation-only tumor volume threshold calibration script.

HARD GUARD: Reads ONLY the "val" split from the splits JSON file, never "train"
or "test".

Usage:
    python -m src.segmentation.val_threshold \
        --data-root DATA_DIR \
        --splits docs/splits_v2_final.json \
        --checkpoint path/to/best.pt \
        --out-dir OUT_DIR
"""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.external.panorama import (
    VOXEL_VOLUME_ML,
    bootstrap_auroc_ci,
    clean_for_json,
    compute_auroc,
    sensitivity_at_specificity,
    sha256_file,
)
from src.pipeline.loaders import load_seg_model
from src.segmentation.data import (
    DEFAULT_PATCH_SIZE,
    LABEL_PANCREAS,
    LABEL_TUMOR,
    load_case,
    load_split_ids,
)
from src.segmentation.metrics import dice_score
from src.segmentation.model import predict_volume


def _fmt_val_ci(val: Optional[float], ci: Optional[Sequence[float]]) -> str:
    """Format a float value with optional 95% confidence interval."""
    if val is None:
        return "N/A"
    if ci is not None and len(ci) == 2:
        return f"{val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    return f"{val:.3f}"


def generate_markdown_summary(data: Dict[str, Any]) -> str:
    """Format validation threshold summary dictionary into Markdown."""
    auroc_entry = data.get("val_auroc", {})
    thresholds = data.get("thresholds", {})
    td_mean = data.get("tumor_dice_tumor_cases_mean")
    td_str = f"{td_mean:.4f}" if td_mean is not None else "N/A"

    lines = [
        "# Validation Threshold Calibration Summary",
        "",
        f"- **Checkpoint**: `{data.get('checkpoint', 'N/A')}`",
        f"- **Checkpoint Iteration**: {data.get('checkpoint_iteration', 'N/A')}",
        f"- **Splits SHA256**: `{data.get('splits_sha256', 'N/A')}`",
        f"- **Split**: `{data.get('split', 'val')}` (val-only)",
        f"- **Validation Cases**: {data.get('n_val', 0)} "
        f"(tumor={data.get('n_tumor', 0)}, control={data.get('n_control', 0)})",
        f"- **Bootstrap Resamples / Seed**: {data.get('n_boot', 0)} / {data.get('seed', 42)}",
        "",
        "## Case-Level AUROC (Score = `pred_tumor_ml`)",
        "",
        f"- **Val AUROC [95% CI]**: "
        f"{_fmt_val_ci(auroc_entry.get('auroc'), auroc_entry.get('ci_95'))}",
        f"- **Mean Tumor Dice (tumor cases only)**: {td_str}",
        "",
        "## Score Thresholds on Validation Controls (`pred_tumor_ml > threshold`)",
        "",
        "| Target Specificity | Threshold (mL) | Actual Specificity | Sensitivity [95% CI] |",
        "|---|---|---|---|",
    ]

    for spec_key in ["spec_0.90", "spec_0.95"]:
        sp = thresholds.get(spec_key, {})
        thresh_val = sp.get("threshold")
        thresh_str = f"{thresh_val:.4f}" if thresh_val is not None else "N/A"
        act_spec = sp.get("actual_specificity")
        act_str = f"{act_spec:.3f}" if act_spec is not None else "N/A"
        lines.append(
            f"| {sp.get('target_specificity', 0.0):.2f} | {thresh_str} | {act_str} | "
            f"{_fmt_val_ci(sp.get('sensitivity'), sp.get('sensitivity_ci_95'))} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_val_threshold(
    data_root: Path,
    splits_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    device: Optional[str] = None,
    patch_size: Tuple[int, int, int] = DEFAULT_PATCH_SIZE,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate a checkpoint on ONLY the 'val' split and calibrate volume thresholds.

    Raises ValueError if the validation split does not contain both tumor and control cases.
    """
    root = Path(data_root)
    splits_p = Path(splits_path)
    ckpt_p = Path(checkpoint_path)
    out_p = Path(out_dir)

    if not splits_p.is_file():
        raise FileNotFoundError(f"Splits file not found: {splits_p}")
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_p}")

    # HARD GUARD: Read ONLY the "val" split, never "train" or "test".
    val_ids = load_split_ids(splits_p, "val")
    if not val_ids:
        raise ValueError(f"Validation split is empty in {splits_p}")

    splits_sha = sha256_file(splits_p)
    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_seg_model(ckpt_p, dev)
    patch_tuple = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))

    rows: List[Dict[str, Any]] = []
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    y_true: List[int] = []
    y_score: List[float] = []
    tumor_dices: List[float] = []

    for case_id in val_ids:
        fname = case_id if case_id.endswith(".npz") else f"{case_id}.npz"
        image, label = load_case(root / fname)
        pred = predict_volume(
            model=model,
            image=image,
            patch_size=patch_tuple,
            device=dev,
            tumor_logit_bias=0.0,
        )

        gt_tumor_mask = label == LABEL_TUMOR
        pred_tumor_mask = pred == LABEL_TUMOR
        pred_pancreas_mask = (pred == LABEL_PANCREAS) | pred_tumor_mask

        has_tumor = bool(np.any(gt_tumor_mask))
        pred_tumor_ml = float(np.count_nonzero(pred_tumor_mask) * VOXEL_VOLUME_ML)
        pred_pancreas_ml = float(np.count_nonzero(pred_pancreas_mask) * VOXEL_VOLUME_ML)

        if has_tumor:
            t_dice: Optional[float] = float(dice_score(pred_tumor_mask, gt_tumor_mask))
            pos_scores.append(pred_tumor_ml)
            tumor_dices.append(t_dice)
            y_true.append(1)
        else:
            t_dice = None
            neg_scores.append(pred_tumor_ml)
            y_true.append(0)
        y_score.append(pred_tumor_ml)

        rows.append({
            "case_id": case_id,
            "has_tumor": has_tumor,
            "pred_tumor_ml": pred_tumor_ml,
            "pred_pancreas_ml": pred_pancreas_ml,
            "tumor_dice": t_dice,
        })

    n_tumor = len(pos_scores)
    n_control = len(neg_scores)
    if n_tumor == 0 or n_control == 0:
        raise ValueError(
            "Validation split must contain both tumor cases and tumor-free controls "
            f"to compute AUROC and thresholds (got n_tumor={n_tumor}, n_control={n_control})."
        )

    auc_val = compute_auroc(y_true, y_score)
    ci_val = bootstrap_auroc_ci(y_true, y_score, n_boot=n_boot, seed=seed)

    thresholds = {
        "spec_0.90": sensitivity_at_specificity(pos_scores, neg_scores, 0.90),
        "spec_0.95": sensitivity_at_specificity(pos_scores, neg_scores, 0.95),
    }

    summary_data = clean_for_json({
        "checkpoint": ckpt_p.name,
        "checkpoint_path": str(ckpt_p),
        "checkpoint_iteration": getattr(model, "iteration", None),
        "splits_path": str(splits_p),
        "splits_sha256": splits_sha,
        "split": "val",
        "seed": int(seed),
        "n_boot": int(n_boot),
        "patch_size": list(patch_tuple),
        "n_val": len(rows),
        "n_tumor": n_tumor,
        "n_control": n_control,
        "tumor_dice_tumor_cases_mean": float(np.mean(tumor_dices)),
        "val_auroc": {
            "auroc": auc_val,
            "ci_95": list(ci_val) if ci_val is not None else None,
        },
        "thresholds": thresholds,
    })

    out_p.mkdir(parents=True, exist_ok=True)

    with open(out_p / "threshold.json", mode="w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, allow_nan=False)

    with open(out_p / "per_case.csv", mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id",
            "has_tumor",
            "pred_tumor_ml",
            "pred_pancreas_ml",
            "tumor_dice",
        ])
        for r in rows:
            writer.writerow([
                r["case_id"],
                str(r["has_tumor"]),
                f"{r['pred_tumor_ml']:.4f}",
                f"{r['pred_pancreas_ml']:.4f}",
                f"{r['tumor_dice']:.6f}" if r["tumor_dice"] is not None else "",
            ])

    with open(out_p / "summary.md", mode="w", encoding="utf-8") as f:
        f.write(generate_markdown_summary(summary_data))

    return summary_data


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for validation-only threshold calibration."""
    parser = argparse.ArgumentParser(
        description="Calibrate tumor volume thresholds using ONLY the validation split."
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Directory of .npz cases")
    parser.add_argument("--splits", type=Path, required=True, help="Path to splits JSON file")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to segmentation checkpoint (.pt)",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=list(DEFAULT_PATCH_SIZE),
        help="Sliding window patch size (z y x)",
    )
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for python -m src.segmentation.val_threshold."""
    args = parse_args(argv)
    try:
        run_val_threshold(
            data_root=args.data_root,
            splits_path=args.splits,
            checkpoint_path=args.checkpoint,
            out_dir=args.out_dir,
            device=args.device,
            patch_size=(
                int(args.patch_size[0]),
                int(args.patch_size[1]),
                int(args.patch_size[2]),
            ),
            n_boot=args.n_boot,
            seed=args.seed,
        )
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
