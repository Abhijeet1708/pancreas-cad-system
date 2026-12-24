"""
External evaluation pipeline on PANORAMA (evaluation only, never training).

Subcommands:
    python -m src.external.panorama select ...
    python -m src.external.panorama fetch ...
    python -m src.external.panorama evaluate ...
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk
import torch

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from src.pipeline.loaders import load_seg_model  # noqa: E402
from src.preprocessing.preprocess import (  # noqa: E402
    load_nifti,
    reorient_to_ras,
    resample_image,
)
from src.segmentation.evaluate import (  # noqa: E402
    assign_size_group,
    bootstrap_ci,
    wilson_interval,
)
from src.segmentation.metrics import dice_score  # noqa: E402
from src.segmentation.model import predict_volume  # noqa: E402

DEFAULT_REPO_ID: str = "MedOtter/PANORAMA"
DEFAULT_CACHE_DIR: Path = Path("data/external/panorama")
DEFAULT_SELECTION_PATH: Path = Path("docs/external/panorama_selection.json")

TARGET_SPACING: Tuple[float, float, float] = (1.0, 1.0, 2.5)
WINDOW_MIN: float = -100.0
WINDOW_MAX: float = 240.0
VOXEL_VOLUME_ML: float = (1.0 * 1.0 * 2.5) / 1000.0  # 0.0025 mL
PIPELINE_TUMOR_THRESHOLD_ML: float = 0.25
PANCREAS_NOT_FOUND_THRESHOLD_ML: float = 20.0
MIN_FREE_DISK_BYTES: int = 10 * (1024 ** 3)  # 10 GB

GROUP_PDAC_GOLD: str = "pdac_gold"
GROUP_CONTROLS: str = "controls"
GROUP_NIH: str = "nih"

SELECTION_RULES: Dict[str, str] = {
    "exclude_all": "external_source == 'MSD_Task07_Pancreas'",
    GROUP_PDAC_GOLD: (
        "annotation_tier == 'manual' and label == 'PDAC' and external_source == ''"
    ),
    GROUP_CONTROLS: "label == 'non-PDAC' and external_source == ''",
    GROUP_NIH: "external_source == 'NIH_Pancreas-CT'",
    "patient_dedup": "One study per PANORAMA_patient_id (seeded random choice)",
    "sampling": "random.Random(seed) per group",
}

EXTERNAL_EVALUATION_NOTES: List[str] = [
    "Anatomy labels in PANORAMA controls and NIH Pancreas-CT are automatic.",
    (
        "Results are an external test of frozen v1 models: "
        "no tuning or retraining was performed on them."
    ),
]


def study_stem(pid: str, sid: str) -> str:
    """
    Build the canonical PANORAMA study file stem from patient ID and study ID.

    In PANORAMA clinical_information.csv, PANORAMA_study_id already includes
    the '{pid}_' prefix (e.g. '100000_00001'). If a synthetic sid omits the
    prefix (e.g. '00001'), prepend '{pid}_'.
    """
    pid_s = str(pid).strip()
    sid_s = str(sid).strip()
    if sid_s.startswith(f"{pid_s}_"):
        return sid_s
    return f"{pid_s}_{sid_s}"


def clean_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(item) for item in obj]
    return obj


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, mode="rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def download_hf_file(
    repo_id: str,
    filename: str,
    local_dir: Path,
    max_retries: int = 3,
    base_backoff_s: float = 1.0,
) -> Path:
    """
    Download a single file from a Hugging Face dataset repo into local_dir.

    Imports huggingface_hub lazily so CI tests run without it installed.
    Honors HF_TOKEN from the environment and disables symlink warnings.
    """
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from huggingface_hub import hf_hub_download

    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(local_dir),
                token=token,
            )
            return Path(downloaded)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_s = base_backoff_s * (2 ** (attempt - 1))
                time.sleep(sleep_s)

    assert last_exc is not None
    raise last_exc


def load_clinical_rows(
    csv_path: Optional[Path],
    repo_id: str = DEFAULT_REPO_ID,
) -> List[Dict[str, str]]:
    """
    Load clinical_information.csv from disk or download it from Hugging Face.
    """
    if csv_path is not None:
        p = Path(csv_path)
        if not p.is_file():
            raise FileNotFoundError(f"Clinical CSV not found: {p}")
        with open(p, mode="r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    with tempfile.TemporaryDirectory(prefix="panorama_csv_") as tmp_dir:
        downloaded = download_hf_file(
            repo_id=repo_id,
            filename="clinical_information.csv",
            local_dir=Path(tmp_dir),
        )
        with open(downloaded, mode="r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))


def _dedup_patients_and_sample(
    rows: Sequence[Dict[str, str]],
    group_name: str,
    n_target: int,
    seed: int,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Pick one study per patient deterministically and sample up to n_target."""
    by_patient: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        pid = row["PANORAMA_patient_id"].strip()
        by_patient.setdefault(pid, []).append(row)

    rng = random.Random(seed)
    deduped: List[Dict[str, str]] = []
    for pid in sorted(by_patient.keys()):
        studies = sorted(
            by_patient[pid],
            key=lambda r: r["PANORAMA_study_id"].strip(),
        )
        chosen_row = studies[0] if len(studies) == 1 else rng.choice(studies)
        deduped.append(chosen_row)

    if n_target < len(deduped):
        sampled = rng.sample(deduped, n_target)
    else:
        sampled = list(deduped)

    # Sort chosen cases by (pid, sid) for clean reproducible order
    sampled.sort(
        key=lambda r: (
            r["PANORAMA_patient_id"].strip(),
            r["PANORAMA_study_id"].strip(),
        )
    )

    cases = [
        {
            "group": group_name,
            "pid": r["PANORAMA_patient_id"].strip(),
            "sid": r["PANORAMA_study_id"].strip(),
            "level": r.get("level", "").strip(),
            "annotation_tier": r.get("annotation_tier", "").strip(),
        }
        for r in sampled
    ]
    counts = {
        "eligible_studies": len(rows),
        "eligible_patients": len(deduped),
        "requested": n_target,
        "selected": len(cases),
    }
    return cases, counts


def select_cases(
    rows: Sequence[Dict[str, str]],
    seed: int = 42,
    n_pdac: int = 100,
    n_controls: int = 100,
    n_nih: int = 40,
) -> Dict[str, Any]:
    """
    Apply fixed PANORAMA external evaluation selection rules and sample cohorts.
    """
    non_msd = [
        r for r in rows
        if r.get("external_source", "").strip() != "MSD_Task07_Pancreas"
    ]
    n_excluded_msd = len(rows) - len(non_msd)

    pdac_pool = [
        r for r in non_msd
        if r.get("annotation_tier", "").strip() == "manual"
        and r.get("label", "").strip() == "PDAC"
        and r.get("external_source", "").strip() == ""
    ]
    ctrl_pool = [
        r for r in non_msd
        if r.get("label", "").strip() == "non-PDAC"
        and r.get("external_source", "").strip() == ""
    ]
    nih_pool = [
        r for r in non_msd
        if r.get("external_source", "").strip() == "NIH_Pancreas-CT"
    ]

    pdac_cases, pdac_counts = _dedup_patients_and_sample(
        pdac_pool, GROUP_PDAC_GOLD, n_pdac, seed
    )
    ctrl_cases, ctrl_counts = _dedup_patients_and_sample(
        ctrl_pool, GROUP_CONTROLS, n_controls, seed
    )
    nih_cases, nih_counts = _dedup_patients_and_sample(
        nih_pool, GROUP_NIH, n_nih, seed
    )

    all_cases = pdac_cases + ctrl_cases + nih_cases
    return {
        "repo_id": DEFAULT_REPO_ID,
        "seed": seed,
        "rules": dict(SELECTION_RULES),
        "counts": {
            "total_csv_rows": len(rows),
            "excluded_msd_rows": n_excluded_msd,
            GROUP_PDAC_GOLD: pdac_counts,
            GROUP_CONTROLS: ctrl_counts,
            GROUP_NIH: nih_counts,
            "total_selected": len(all_cases),
        },
        "cases": all_cases,
    }


def run_select(
    csv_path: Optional[Path],
    out_path: Path = DEFAULT_SELECTION_PATH,
    seed: int = 42,
    n_pdac: int = 100,
    n_controls: int = 100,
    n_nih: int = 40,
    repo_id: str = DEFAULT_REPO_ID,
    force: bool = False,
) -> int:
    """Run selection and write selection JSON unless out_path exists without --force."""
    out_p = Path(out_path)
    if out_p.exists() and not force:
        sys.stderr.write(
            f"Error: Selection file already exists: {out_p}. Use --force to overwrite.\n"
        )
        return 1

    rows = load_clinical_rows(csv_path, repo_id=repo_id)
    selection = select_cases(
        rows=rows,
        seed=seed,
        n_pdac=n_pdac,
        n_controls=n_controls,
        n_nih=n_nih,
    )
    selection["repo_id"] = repo_id

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, mode="w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, allow_nan=False)

    print(
        f"Selected {selection['counts']['total_selected']} cases "
        f"({selection['counts'][GROUP_PDAC_GOLD]['selected']} {GROUP_PDAC_GOLD}, "
        f"{selection['counts'][GROUP_CONTROLS]['selected']} {GROUP_CONTROLS}, "
        f"{selection['counts'][GROUP_NIH]['selected']} {GROUP_NIH}) -> {out_p}"
    )
    return 0


def preprocess_panorama_case(
    image_path: Path,
    label_path: Optional[Path],
    out_path: Path,
) -> None:
    """
    Preprocess a PANORAMA CT volume (and optional manual label) to match training:
    reorient to RAS, resample to 1.0 x 1.0 x 2.5 mm, window [-100, 240] -> [0, 1],
    store float16 image and uint8 binary lesion (label == 1) atomically as .npz.
    """
    img = reorient_to_ras(load_nifti(image_path))
    img_res = resample_image(img, target_spacing=TARGET_SPACING, is_label=False)
    img_arr = sitk.GetArrayFromImage(img_res).astype(np.float32)

    img_arr = np.clip(img_arr, WINDOW_MIN, WINDOW_MAX)
    img_arr = (img_arr - WINDOW_MIN) / (WINDOW_MAX - WINDOW_MIN)
    img_arr = img_arr.astype(np.float16)

    if label_path is not None:
        lbl = reorient_to_ras(load_nifti(label_path))
        lbl_res = resample_image(lbl, target_spacing=TARGET_SPACING, is_label=True)
        lbl_raw = sitk.GetArrayFromImage(lbl_res)
        if lbl_raw.shape != img_arr.shape:
            raise ValueError(
                f"Shape mismatch after resampling: image {img_arr.shape} vs label {lbl_raw.shape}"
            )
        lbl_arr = (lbl_raw == 1).astype(np.uint8)
    else:
        lbl_arr = np.zeros(img_arr.shape, dtype=np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez_compressed(tmp_path, image=img_arr, label=lbl_arr)
    os.replace(tmp_path, out_path)


def fetch_single_case(
    case: Dict[str, str],
    cache_dir: Path,
    repo_id: str,
    downloader: Optional[Callable[[str, str, Path], Path]] = None,
) -> Path:
    """
    Download one PANORAMA case into cache_dir/raw/<stem>, preprocess to
    cache_dir/processed/{group}_{stem}.npz, and always delete the raw folder.
    """
    dl_fn = downloader if downloader is not None else download_hf_file
    group = case["group"]
    pid = case["pid"]
    sid = case["sid"]
    stem = study_stem(pid, sid)

    out_path = Path(cache_dir) / "processed" / f"{group}_{stem}.npz"
    raw_case_dir = Path(cache_dir) / "raw" / stem
    raw_case_dir.mkdir(parents=True, exist_ok=True)

    try:
        img_repo_path = f"images/{stem}_0000.nii.gz"
        img_local = dl_fn(repo_id, img_repo_path, raw_case_dir)

        lbl_local: Optional[Path] = None
        if group == GROUP_PDAC_GOLD:
            lbl_repo_path = f"labels/manual/{stem}.nii.gz"
            lbl_local = dl_fn(repo_id, lbl_repo_path, raw_case_dir)

        preprocess_panorama_case(img_local, lbl_local, out_path)
    finally:
        shutil.rmtree(raw_case_dir, ignore_errors=True)

    return out_path


def run_fetch(
    selection_path: Path = DEFAULT_SELECTION_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    repo_id: str = DEFAULT_REPO_ID,
    downloader: Optional[Callable[[str, str, Path], Path]] = None,
) -> int:
    """
    Fetch and preprocess all cases listed in selection_path.

    Checks free disk space (< 10 GB stops immediately), skips already processed
    cases, cleans raw downloads after each case, logs failures to failed.json,
    and returns 1 if any case failed or disk space was insufficient.
    """
    sel_p = Path(selection_path)
    if not sel_p.is_file():
        raise FileNotFoundError(f"Selection file not found: {sel_p}")

    with open(sel_p, mode="r", encoding="utf-8") as f:
        selection = json.load(f)

    cases: List[Dict[str, str]] = list(selection.get("cases", []))
    cache_p = Path(cache_dir)
    processed_dir = cache_p / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Remove leftover temp files from interrupted runs
    for tmp_file in processed_dir.glob("*.tmp.npz"):
        try:
            tmp_file.unlink()
        except OSError:
            pass

    failed_cases: List[Dict[str, str]] = []
    total = len(cases)
    disk_aborted = False

    for idx, case in enumerate(cases, start=1):
        group = case["group"]
        pid = case["pid"]
        sid = case["sid"]
        stem = study_stem(pid, sid)
        out_path = processed_dir / f"{group}_{stem}.npz"

        if out_path.exists():
            if idx % 20 == 0 or idx == total:
                free_gb = shutil.disk_usage(cache_p).free / (1024 ** 3)
                print(
                    f"[{idx}/{total}] Skipped existing {group}_{stem}.npz "
                    f"(free disk: {free_gb:.2f} GB)"
                )
            continue

        free_bytes = shutil.disk_usage(cache_p).free
        if free_bytes < MIN_FREE_DISK_BYTES:
            free_gb = free_bytes / (1024 ** 3)
            sys.stderr.write(
                f"Error: Free disk space at {cache_p} is {free_gb:.2f} GB, "
                "below the required 10.00 GB minimum. Stopping fetch.\n"
            )
            disk_aborted = True
            break

        try:
            fetch_single_case(
                case=case,
                cache_dir=cache_p,
                repo_id=repo_id,
                downloader=downloader,
            )
            if idx % 20 == 0 or idx == total:
                free_gb = shutil.disk_usage(cache_p).free / (1024 ** 3)
                print(
                    f"[{idx}/{total}] Processed {group}_{stem}.npz "
                    f"(free disk: {free_gb:.2f} GB)"
                )
            else:
                print(f"[{idx}/{total}] Processed {group}_{stem}.npz")
        except Exception as exc:
            print(f"[{idx}/{total}] Failed {group}_{stem}: {exc}")
            failed_cases.append({
                "group": group,
                "pid": pid,
                "sid": sid,
                "error": str(exc),
            })

    failed_path = cache_p / "failed.json"
    with open(failed_path, mode="w", encoding="utf-8") as f:
        json.dump(failed_cases, f, indent=2, allow_nan=False)

    if failed_cases or disk_aborted:
        return 1
    return 0


def equivalent_diameter_mm(
    voxel_count: int,
    voxel_volume_ml: float = VOXEL_VOLUME_ML,
) -> float:
    """Compute sphere-equivalent diameter in mm from voxel count."""
    if voxel_count <= 0:
        return 0.0
    volume_mm3 = float(voxel_count) * float(voxel_volume_ml) * 1000.0
    return float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0))


def compute_auroc(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Optional[float]:
    """
    Compute ROC AUC via Mann-Whitney U rank statistic with tie averaging.
    Returns None if only one class is present or inputs are empty.
    """
    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    s_arr = np.asarray(y_score, dtype=np.float64).ravel()
    if len(y_arr) == 0 or len(y_arr) != len(s_arr):
        return None

    pos_mask = y_arr == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y_arr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s_arr, kind="mergesort")
    ranks = np.empty(len(s_arr), dtype=np.float64)
    ranks[order] = np.arange(1, len(s_arr) + 1, dtype=np.float64)

    _, inverse, counts = np.unique(s_arr, return_inverse=True, return_counts=True)
    if len(counts) < len(s_arr):
        for idx, count in enumerate(counts):
            if count > 1:
                mask = inverse == idx
                ranks[mask] = np.mean(ranks[mask])

    r_pos = float(np.sum(ranks[pos_mask]))
    u = r_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u / (n_pos * n_neg))


def bootstrap_auroc_ci(
    y_true: Sequence[int],
    y_score: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Optional[Tuple[float, float]]:
    """
    Compute two-sided percentile bootstrap 95% CI for case-level AUROC.
    Resamples cases with replacement; skips replicates with a single class.
    """
    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    s_arr = np.asarray(y_score, dtype=np.float64).ravel()
    n = len(y_arr)
    if n == 0 or not (np.any(y_arr == 1) and np.any(y_arr == 0)):
        return None

    rng = np.random.default_rng(seed)
    boot_aucs: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        auc_val = compute_auroc(y_arr[idx], s_arr[idx])
        if auc_val is not None:
            boot_aucs.append(auc_val)

    if len(boot_aucs) < max(1, int(0.5 * n_boot)):
        return None

    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    return (
        float(np.percentile(boot_aucs, lower_pct)),
        float(np.percentile(boot_aucs, upper_pct)),
    )


def sensitivity_at_specificity(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    target_spec: float,
) -> Dict[str, Any]:
    """
    Find the lowest score threshold (> rule) on controls achieving at least
    target_spec specificity, and return sensitivity at that threshold.
    """
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    n_pos = int(len(pos))
    n_neg = int(len(neg))

    if n_pos == 0 or n_neg == 0:
        return {
            "target_specificity": float(target_spec),
            "rule": "score > threshold",
            "threshold": None,
            "actual_specificity": None,
            "sensitivity": None,
            "tp": 0,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "sensitivity_ci_95": None,
        }

    unique_neg = np.unique(np.sort(neg))
    chosen_thresh = float(unique_neg[-1])
    chosen_spec = 1.0
    for val in unique_neg:
        thresh = float(val)
        spec = float(np.sum(neg <= thresh) / n_neg)
        if spec + 1e-12 >= target_spec:
            chosen_thresh = thresh
            chosen_spec = spec
            break

    tp = int(np.sum(pos > chosen_thresh))
    sens = float(tp / n_pos)
    ci = list(wilson_interval(tp, n_pos))
    return {
        "target_specificity": float(target_spec),
        "rule": "score > threshold",
        "threshold": float(chosen_thresh),
        "actual_specificity": float(chosen_spec),
        "sensitivity": sens,
        "tp": tp,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "sensitivity_ci_95": ci,
    }


def compute_fpr_at_threshold(
    neg_scores: Sequence[float],
    threshold: float = PIPELINE_TUMOR_THRESHOLD_ML,
) -> Dict[str, Any]:
    """Compute false-positive count, rate, and 95% Wilson interval on controls."""
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    n = int(len(neg))
    if n == 0:
        return {
            "threshold": float(threshold),
            "fp": 0,
            "n": 0,
            "fpr": None,
            "ci_95": None,
        }
    fp = int(np.sum(neg >= threshold))
    fpr = float(fp / n)
    return {
        "threshold": float(threshold),
        "fp": fp,
        "n": n,
        "fpr": fpr,
        "ci_95": list(wilson_interval(fp, n)),
    }


def _summarize_pancreas_not_found(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute count, rate, and Wilson interval for pancreas_not_found."""
    n = len(rows)
    if n == 0:
        return {"count": 0, "n": 0, "rate": None, "ci_95": None}
    cnt = sum(1 for r in rows if r["pancreas_not_found"])
    return {
        "count": cnt,
        "n": n,
        "rate": float(cnt / n),
        "ci_95": list(wilson_interval(cnt, n)),
    }


def summarize_pdac_subgroups(
    pdac_rows: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Summarize found rate, found_strict rate, and lesion Dice overall and by size group."""
    def _group_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {
                "n": 0,
                "found": {"count": 0, "n": 0, "rate": None, "ci_95": None},
                "found_strict": {"count": 0, "n": 0, "rate": None, "ci_95": None},
                "lesion_dice": {"mean": None, "std": None, "median": None, "ci_95": None},
            }
        found_cnt = sum(1 for r in rows if r["found"])
        strict_cnt = sum(1 for r in rows if r["found_strict"])
        dices = [float(r["lesion_dice"]) for r in rows]
        return {
            "n": n,
            "found": {
                "count": found_cnt,
                "n": n,
                "rate": float(found_cnt / n),
                "ci_95": list(wilson_interval(found_cnt, n)),
            },
            "found_strict": {
                "count": strict_cnt,
                "n": n,
                "rate": float(strict_cnt / n),
                "ci_95": list(wilson_interval(strict_cnt, n)),
            },
            "lesion_dice": {
                "mean": float(np.mean(dices)),
                "std": float(np.std(dices, ddof=1)) if n > 1 else 0.0,
                "median": float(np.median(dices)),
                "ci_95": list(bootstrap_ci(dices, n_boot=n_boot, seed=seed)),
            },
        }

    small_rows = [r for r in pdac_rows if r["size_group"] == "small"]
    large_rows = [r for r in pdac_rows if r["size_group"] == "large"]
    return {
        "overall": _group_stats(pdac_rows),
        "small": _group_stats(small_rows),
        "large": _group_stats(large_rows),
    }


def save_case_overlay(
    image: np.ndarray,
    pred_label: np.ndarray,
    lesion_gt: Optional[np.ndarray],
    out_path: Path,
    title: str,
) -> bool:
    """
    Save an axial overlay PNG at the slice with largest predicted tumor (or GT lesion)
    area, showing CT window, predicted pancreas/tumor tint, and GT lesion contour.

    Imports matplotlib strictly inside this function and skips silently if missing.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    pred_tumor_areas = np.sum(pred_label == 2, axis=(1, 2))
    if np.any(pred_tumor_areas > 0):
        best_z = int(np.argmax(pred_tumor_areas))
    elif lesion_gt is not None and np.any(lesion_gt > 0):
        gt_areas = np.sum(lesion_gt > 0, axis=(1, 2))
        best_z = int(np.argmax(gt_areas))
    else:
        pancreas_areas = np.sum((pred_label == 1) | (pred_label == 2), axis=(1, 2))
        if np.any(pancreas_areas > 0):
            best_z = int(np.argmax(pancreas_areas))
        else:
            best_z = int(image.shape[0] // 2)

    img_slice = image[best_z]
    pred_slice = pred_label[best_z]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img_slice, cmap="gray", vmin=0.0, vmax=1.0)
    pred_pancreas = np.ma.masked_where(pred_slice != 1, pred_slice)
    pred_tumor = np.ma.masked_where(pred_slice != 2, pred_slice)
    ax.imshow(pred_pancreas, cmap="winter", alpha=0.45)
    ax.imshow(pred_tumor, cmap="autumn", alpha=0.60)

    if lesion_gt is not None:
        gt_slice = (lesion_gt[best_z] > 0).astype(np.float32)
        if np.any(gt_slice > 0):
            ax.contour(gt_slice, levels=[0.5], colors=["lime"], linewidths=1.5)

    ax.set_title(f"{title} (z={best_z})")
    ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_roc_curves(
    comparisons: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[float]]],
    out_path: Path,
) -> bool:
    """
    Save ROC curve figure comparing PDAC against control groups.
    Imports matplotlib strictly inside this function and skips silently if missing.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(6, 6))
    for label, (y_true, y_score, auc_val) in comparisons.items():
        if len(y_true) == 0 or not (np.any(y_true == 1) and np.any(y_true == 0)):
            continue
        unique_scores = np.unique(y_score)
        thresholds = np.concatenate(
            ([float("inf")], np.sort(unique_scores)[::-1], [-float("inf")])
        )
        pos_mask = y_true == 1
        neg_mask = y_true == 0
        n_pos = int(np.sum(pos_mask))
        n_neg = int(np.sum(neg_mask))
        fprs = [float(np.sum(y_score[neg_mask] >= t) / n_neg) for t in thresholds]
        tprs = [float(np.sum(y_score[pos_mask] >= t) / n_pos) for t in thresholds]
        auc_txt = f"{auc_val:.3f}" if auc_val is not None else "N/A"
        ax.plot(fprs, tprs, lw=2, label=f"{label} (AUROC = {auc_txt})")

    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("PANORAMA External ROC (Score = pred_tumor_ml)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _fmt_rate(entry: Dict[str, Any]) -> str:
    """Format count/n rate and 95% CI percentage string."""
    if entry.get("rate") is None:
        return "N/A"
    ci = entry.get("ci_95")
    ci_str = f" [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]" if ci else ""
    return f"{entry['rate'] * 100:.1f}% ({entry['count']}/{entry['n']}){ci_str}"


def _fmt_val_ci(val: Optional[float], ci: Optional[List[float]]) -> str:
    """Format float metric and optional 95% CI."""
    if val is None:
        return "N/A"
    if ci is not None and len(ci) == 2:
        return f"{val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    return f"{val:.3f}"


def generate_markdown_summary(summary_data: Dict[str, Any]) -> str:
    """Format PANORAMA external evaluation summary into Markdown."""
    counts = summary_data.get("counts", {})
    auroc = summary_data.get("auroc", {})
    sens_spec = summary_data.get("sensitivity_at_specificity", {})
    fpr = summary_data.get("fpr_at_pipeline_rule", {})
    pdac = summary_data.get("pdac_lesion_metrics", {})
    pnf = summary_data.get("pancreas_not_found", {})

    fpr_thresh = float(summary_data.get("fpr_threshold_ml", PIPELINE_TUMOR_THRESHOLD_ML))
    is_default_fpr_thresh = math.isclose(
        fpr_thresh, PIPELINE_TUMOR_THRESHOLD_ML, rel_tol=0.0, abs_tol=1e-12
    )

    lines = [
        "# PANORAMA External Evaluation Summary",
        "",
        f"- **Checkpoint**: `{summary_data.get('checkpoint', 'N/A')}`",
        f"- **Selection SHA256**: `{summary_data.get('selection_sha256', 'N/A')}`",
        f"- **Seed**: {summary_data.get('seed', 'N/A')}",
        f"- **Cases Requested / Evaluated**: {summary_data.get('cases_requested', 0)} / "
        f"{summary_data.get('cases_evaluated', 0)}",
        f"- **Failed Cases**: {len(summary_data.get('failed_cases', []))}",
    ]
    if not is_default_fpr_thresh:
        lines.append(f"- **FPR Threshold (`fpr_threshold_ml`)**: {fpr_thresh:g}")
    lines.extend([
        "",
        "## Cohort Counts",
        "",
        f"- `pdac_gold`: {counts.get(GROUP_PDAC_GOLD, 0)}",
        f"- `controls` (Dutch non-PDAC): {counts.get(GROUP_CONTROLS, 0)}",
        f"- `nih` (NIH Pancreas-CT): {counts.get(GROUP_NIH, 0)}",
        f"- `all_controls`: {counts.get('all_controls', 0)}",
        "",
        "## Case-Level AUROC (Score = `pred_tumor_ml`)",
        "",
        "| Comparison | N_pos | N_neg | AUROC [95% CI] |",
        "|---|---|---|---|",
    ])

    for key, label in [
        ("pdac_vs_all_controls", "PDAC vs All Controls"),
        ("pdac_vs_dutch_controls", "PDAC vs Dutch Controls"),
        ("pdac_vs_nih", "PDAC vs NIH"),
    ]:
        comp = auroc.get(key, {})
        lines.append(
            f"| {label} | {comp.get('n_pos', 0)} | {comp.get('n_neg', 0)} | "
            f"{_fmt_val_ci(comp.get('auroc'), comp.get('ci_95'))} |"
        )

    lines.extend([
        "",
        "## Sensitivity at Fixed Control Specificity (All Controls)",
        "",
        "| Target Specificity | Threshold (mL) | Actual Specificity | Sensitivity [95% CI] |",
        "|---|---|---|---|",
    ])
    for spec_key in ["spec_0.90", "spec_0.95"]:
        sp = sens_spec.get(spec_key, {})
        thresh_val = sp.get("threshold")
        thresh_str = f"{thresh_val:.4f}" if thresh_val is not None else "inf"
        act_spec = sp.get("actual_specificity")
        act_str = f"{act_spec:.3f}" if act_spec is not None else "N/A"
        lines.append(
            f"| {sp.get('target_specificity', 0):.2f} | {thresh_str} | {act_str} | "
            f"{_fmt_val_ci(sp.get('sensitivity'), sp.get('sensitivity_ci_95'))} |"
        )

    fpr_heading_val = "0.25" if is_default_fpr_thresh else f"{fpr_thresh:g}"
    lines.extend([
        "",
        "## Control False-Positive Rate at Pipeline Rule "
        f"(`pred_tumor_ml >= {fpr_heading_val} mL`)",
        "",
        "| Control Group | FP / N | FPR [95% Wilson CI] |",
        "|---|---|---|",
    ])
    for key, label in [
        ("all_controls", "All Controls"),
        (GROUP_CONTROLS, "Dutch Controls"),
        (GROUP_NIH, "NIH Controls"),
    ]:
        f_ent = fpr.get(key, {})
        fpr_val = f_ent.get("fpr")
        ci = f_ent.get("ci_95")
        fpr_str = (
            f"{fpr_val * 100:.1f}% [{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
            if fpr_val is not None and ci
            else "N/A"
        )
        lines.append(
            f"| {label} | {f_ent.get('fp', 0)}/{f_ent.get('n', 0)} | {fpr_str} |"
        )

    lines.extend([
        "",
        "## PDAC Lesion Detection & Dice (`pdac_gold`)",
        "",
        "| Size Group | N | Found (Overlap > 0) | Strict (Dice >= 0.10) | "
        "Lesion Dice (Mean [95% CI]) |",
        "|---|---|---|---|---|",
    ])
    for grp_key, grp_label in [
        ("overall", "Overall"),
        ("small", "Small (<20mm)"),
        ("large", "Large (>=20mm)"),
    ]:
        grp = pdac.get(grp_key, {})
        n = grp.get("n", 0)
        if n == 0:
            lines.append(f"| {grp_label} | 0 | N/A | N/A | N/A |")
            continue
        ld = grp.get("lesion_dice", {})
        lines.append(
            f"| {grp_label} | {n} | {_fmt_rate(grp.get('found', {}))} | "
            f"{_fmt_rate(grp.get('found_strict', {}))} | "
            f"{_fmt_val_ci(ld.get('mean'), ld.get('ci_95'))} |"
        )

    lines.extend([
        "",
        "## Pancreas Not Found (`pred_pancreas_ml < 20 mL`, retained in all metrics)",
        "",
        "| Group | Count / N | Rate [95% Wilson CI] |",
        "|---|---|---|",
    ])
    for key, label in [
        (GROUP_PDAC_GOLD, "PDAC Gold"),
        (GROUP_CONTROLS, "Dutch Controls"),
        (GROUP_NIH, "NIH Controls"),
        ("all_controls", "All Controls"),
    ]:
        ent = pnf.get(key, {})
        lines.append(
            f"| {label} | {ent.get('count', 0)}/{ent.get('n', 0)} | {_fmt_rate(ent)} |"
        )

    lines.append("")
    for note in summary_data.get("notes", EXTERNAL_EVALUATION_NOTES):
        lines.append(f"> Note: {note}")
    lines.append("")
    return "\n".join(lines)


def run_evaluate(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    selection_path: Path = DEFAULT_SELECTION_PATH,
    checkpoint_path: Path = Path("models/seg_best.pt"),
    out_dir: Path = Path("docs/external/results"),
    device: Optional[str] = None,
    patch_size: Tuple[int, int, int] = (64, 128, 128),
    seed: int = 42,
    n_boot: int = 2000,
    save_overlays: int = 6,
    fpr_threshold_ml: float = PIPELINE_TUMOR_THRESHOLD_ML,
) -> int:
    """Evaluate frozen segmentation model on preprocessed PANORAMA external cases."""
    sel_p = Path(selection_path)
    if not sel_p.is_file():
        raise FileNotFoundError(f"Selection file not found: {sel_p}")

    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {ckpt_p}")

    with open(sel_p, mode="r", encoding="utf-8") as f:
        selection = json.load(f)

    selection_sha = sha256_file(sel_p)
    cases: List[Dict[str, str]] = list(selection.get("cases", []))

    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_seg_model(ckpt_p, dev)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    processed_dir = Path(cache_dir) / "processed"

    evaluated_rows: List[Dict[str, Any]] = []
    failed_cases: List[Dict[str, str]] = []
    pdac_overlays_saved = 0
    ctrl_overlays_saved = 0

    total = len(cases)
    for idx, case in enumerate(cases, start=1):
        group = case["group"]
        pid = case["pid"]
        sid = case["sid"]
        stem = study_stem(pid, sid)
        npz_path = processed_dir / f"{group}_{stem}.npz"

        print(f"[{idx}/{total}] Evaluating {group}_{stem}...")
        try:
            if not npz_path.is_file():
                raise FileNotFoundError(f"Processed case not found: {npz_path}")

            with np.load(npz_path) as data:
                image = data["image"].astype(np.float32)
                lesion_gt = data["label"].astype(np.uint8)

            pred = predict_volume(
                model=model,
                image=image,
                patch_size=tuple(int(x) for x in patch_size),
                device=dev,
                tumor_logit_bias=0.0,
            )

            pred_tumor_mask = pred == 2
            pred_pancreas_mask = (pred == 1) | (pred == 2)

            pred_tumor_ml = float(np.count_nonzero(pred_tumor_mask) * VOXEL_VOLUME_ML)
            pred_pancreas_ml = float(np.count_nonzero(pred_pancreas_mask) * VOXEL_VOLUME_ML)
            pancreas_not_found = bool(pred_pancreas_ml < PANCREAS_NOT_FOUND_THRESHOLD_ML)

            is_pdac = group == GROUP_PDAC_GOLD
            if is_pdac:
                gt_lesion_mask = lesion_gt == 1
                lesion_vox = int(np.count_nonzero(gt_lesion_mask))
                lesion_ml: Optional[float] = float(lesion_vox * VOXEL_VOLUME_ML)
                equiv_diam_mm: Optional[float] = equivalent_diameter_mm(lesion_vox)
                size_group = assign_size_group(equiv_diam_mm)
                lesion_dice: Optional[float] = dice_score(pred_tumor_mask, gt_lesion_mask)
                found: Optional[bool] = bool(np.any(pred_tumor_mask & gt_lesion_mask))
                found_strict: Optional[bool] = bool(lesion_dice >= 0.10)
            else:
                lesion_ml = None
                equiv_diam_mm = None
                size_group = ""
                lesion_dice = None
                found = None
                found_strict = None

            row = {
                "group": group,
                "pid": pid,
                "sid": sid,
                "level": case.get("level", ""),
                "annotation_tier": case.get("annotation_tier", ""),
                "lesion_ml": lesion_ml,
                "equivalent_diameter_mm": equiv_diam_mm,
                "size_group": size_group,
                "pred_tumor_ml": pred_tumor_ml,
                "pred_pancreas_ml": pred_pancreas_ml,
                "found": found,
                "found_strict": found_strict,
                "lesion_dice": lesion_dice,
                "pancreas_not_found": pancreas_not_found,
            }
            evaluated_rows.append(row)

            if save_overlays > 0:
                if is_pdac and pdac_overlays_saved < save_overlays:
                    save_case_overlay(
                        image=image,
                        pred_label=pred,
                        lesion_gt=lesion_gt,
                        out_path=out_p / "overlays" / f"{group}_{stem}.png",
                        title=f"{group} {stem}",
                    )
                    pdac_overlays_saved += 1
                elif not is_pdac and ctrl_overlays_saved < save_overlays:
                    save_case_overlay(
                        image=image,
                        pred_label=pred,
                        lesion_gt=None,
                        out_path=out_p / "overlays" / f"{group}_{stem}.png",
                        title=f"{group} {stem}",
                    )
                    ctrl_overlays_saved += 1

        except Exception as exc:
            print(f"WARNING: Case {group}_{stem} failed: {exc}")
            failed_cases.append({
                "group": group,
                "pid": pid,
                "sid": sid,
                "error": str(exc),
            })

    pdac_rows = [r for r in evaluated_rows if r["group"] == GROUP_PDAC_GOLD]
    dutch_ctrl_rows = [r for r in evaluated_rows if r["group"] == GROUP_CONTROLS]
    nih_ctrl_rows = [r for r in evaluated_rows if r["group"] == GROUP_NIH]
    all_ctrl_rows = dutch_ctrl_rows + nih_ctrl_rows

    pdac_scores = [r["pred_tumor_ml"] for r in pdac_rows]
    dutch_scores = [r["pred_tumor_ml"] for r in dutch_ctrl_rows]
    nih_scores = [r["pred_tumor_ml"] for r in nih_ctrl_rows]
    all_ctrl_scores = dutch_scores + nih_scores

    def _auroc_entry(
        pos_s: Sequence[float],
        neg_s: Sequence[float],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        y_t = np.array([1] * len(pos_s) + [0] * len(neg_s), dtype=np.int64)
        y_sc = np.array(list(pos_s) + list(neg_s), dtype=np.float64)
        auc_val = compute_auroc(y_t, y_sc)
        ci = bootstrap_auroc_ci(y_t, y_sc, n_boot=n_boot, seed=seed)
        return y_t, y_sc, {
            "n_pos": len(pos_s),
            "n_neg": len(neg_s),
            "auroc": auc_val,
            "ci_95": list(ci) if ci is not None else None,
        }

    yt_all, ys_all, auroc_all = _auroc_entry(pdac_scores, all_ctrl_scores)
    yt_dutch, ys_dutch, auroc_dutch = _auroc_entry(pdac_scores, dutch_scores)
    yt_nih, ys_nih, auroc_nih = _auroc_entry(pdac_scores, nih_scores)

    sens_at_spec = {
        "spec_0.90": sensitivity_at_specificity(pdac_scores, all_ctrl_scores, 0.90),
        "spec_0.95": sensitivity_at_specificity(pdac_scores, all_ctrl_scores, 0.95),
    }

    fpr_summary = {
        "all_controls": compute_fpr_at_threshold(all_ctrl_scores, fpr_threshold_ml),
        GROUP_CONTROLS: compute_fpr_at_threshold(dutch_scores, fpr_threshold_ml),
        GROUP_NIH: compute_fpr_at_threshold(nih_scores, fpr_threshold_ml),
    }

    pdac_summary = summarize_pdac_subgroups(pdac_rows, n_boot=n_boot, seed=seed)
    pancreas_not_found_summary = {
        GROUP_PDAC_GOLD: _summarize_pancreas_not_found(pdac_rows),
        GROUP_CONTROLS: _summarize_pancreas_not_found(dutch_ctrl_rows),
        GROUP_NIH: _summarize_pancreas_not_found(nih_ctrl_rows),
        "all_controls": _summarize_pancreas_not_found(all_ctrl_rows),
    }

    # Write per_case.csv
    csv_path = out_p / "per_case.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "group",
            "pid",
            "sid",
            "level",
            "annotation_tier",
            "lesion_ml",
            "equivalent_diameter_mm",
            "size_group",
            "pred_tumor_ml",
            "pred_pancreas_ml",
            "found",
            "found_strict",
            "lesion_dice",
            "pancreas_not_found",
        ])
        for r in evaluated_rows:
            writer.writerow([
                r["group"],
                r["pid"],
                r["sid"],
                r["level"],
                r["annotation_tier"],
                f"{r['lesion_ml']:.4f}" if r["lesion_ml"] is not None else "",
                (
                    f"{r['equivalent_diameter_mm']:.4f}"
                    if r["equivalent_diameter_mm"] is not None
                    else ""
                ),
                r["size_group"],
                f"{r['pred_tumor_ml']:.4f}",
                f"{r['pred_pancreas_ml']:.4f}",
                str(r["found"]) if r["found"] is not None else "",
                str(r["found_strict"]) if r["found_strict"] is not None else "",
                f"{r['lesion_dice']:.6f}" if r["lesion_dice"] is not None else "",
                str(r["pancreas_not_found"]),
            ])

    summary_data = clean_for_json({
        "checkpoint": ckpt_p.name,
        "checkpoint_path": str(ckpt_p),
        "checkpoint_iteration": getattr(model, "iteration", None),
        "selection_path": str(sel_p),
        "selection_sha256": selection_sha,
        "seed": seed,
        "n_boot": n_boot,
        "patch_size": [int(x) for x in patch_size],
        "cases_requested": len(cases),
        "cases_evaluated": len(evaluated_rows),
        "failed_cases": failed_cases,
        "counts": {
            GROUP_PDAC_GOLD: len(pdac_rows),
            GROUP_CONTROLS: len(dutch_ctrl_rows),
            GROUP_NIH: len(nih_ctrl_rows),
            "all_controls": len(all_ctrl_rows),
        },
        "auroc": {
            "pdac_vs_all_controls": auroc_all,
            "pdac_vs_dutch_controls": auroc_dutch,
            "pdac_vs_nih": auroc_nih,
        },
        "sensitivity_at_specificity": sens_at_spec,
        "fpr_threshold_ml": float(fpr_threshold_ml),
        "fpr_at_pipeline_rule": fpr_summary,
        "pdac_lesion_metrics": pdac_summary,
        "pancreas_not_found": pancreas_not_found_summary,
        "notes": list(EXTERNAL_EVALUATION_NOTES),
    })

    with open(out_p / "summary.json", mode="w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, allow_nan=False)

    md_content = generate_markdown_summary(summary_data)
    with open(out_p / "summary.md", mode="w", encoding="utf-8") as f:
        f.write(md_content)

    plot_roc_curves(
        comparisons={
            "PDAC vs All Controls": (yt_all, ys_all, auroc_all["auroc"]),
            "PDAC vs Dutch Controls": (yt_dutch, ys_dutch, auroc_dutch["auroc"]),
            "PDAC vs NIH": (yt_nih, ys_nih, auroc_nih["auroc"]),
        },
        out_path=out_p / "roc.png",
    )

    if failed_cases:
        sys.stderr.write(
            f"WARNING: {len(failed_cases)} case(s) failed during external evaluation.\n"
        )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for python -m src.external.panorama."""
    parser = argparse.ArgumentParser(
        description="External evaluation of frozen v1 models on PANORAMA."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # select
    p_sel = subparsers.add_parser("select", help="Select external test cases from PANORAMA CSV.")
    p_sel.add_argument("--csv", type=Path, default=None, help="Local clinical_information.csv")
    p_sel.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SELECTION_PATH,
        help="Output selection JSON path",
    )
    p_sel.add_argument("--seed", type=int, default=42, help="Random seed")
    p_sel.add_argument("--n-pdac", type=int, default=100, help="Number of PDAC gold cases")
    p_sel.add_argument("--n-controls", type=int, default=100, help="Number of Dutch controls")
    p_sel.add_argument("--n-nih", type=int, default=40, help="Number of NIH controls")
    p_sel.add_argument("--repo", type=str, default=DEFAULT_REPO_ID, help="HF dataset repo ID")
    p_sel.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite existing selection file",
    )

    # fetch
    p_fetch = subparsers.add_parser("fetch", help="Download and preprocess selected cases.")
    p_fetch.add_argument(
        "--selection",
        type=Path,
        default=DEFAULT_SELECTION_PATH,
        help="Selection JSON path",
    )
    p_fetch.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory for raw/processed files",
    )
    p_fetch.add_argument("--repo", type=str, default=DEFAULT_REPO_ID, help="HF dataset repo ID")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate frozen model on fetched cases.")
    p_eval.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory containing processed/*.npz",
    )
    p_eval.add_argument(
        "--selection",
        type=Path,
        default=DEFAULT_SELECTION_PATH,
        help="Selection JSON path",
    )
    p_eval.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to frozen segmentation checkpoint (.pt)",
    )
    p_eval.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_eval.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")
    p_eval.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=[64, 128, 128],
        help="Sliding window patch size (z y x)",
    )
    p_eval.add_argument("--seed", type=int, default=42, help="Random seed")
    p_eval.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples")
    p_eval.add_argument(
        "--save-overlays",
        type=int,
        default=6,
        help="Save overlays for first N PDAC cases and N controls",
    )
    p_eval.add_argument(
        "--fpr-threshold-ml",
        type=float,
        default=PIPELINE_TUMOR_THRESHOLD_ML,
        help="Predicted tumor volume threshold (mL) for control FPR summary",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for python -m src.external.panorama."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "select":
        return run_select(
            csv_path=args.csv,
            out_path=args.out,
            seed=args.seed,
            n_pdac=args.n_pdac,
            n_controls=args.n_controls,
            n_nih=args.n_nih,
            repo_id=args.repo,
            force=args.force,
        )
    if args.command == "fetch":
        return run_fetch(
            selection_path=args.selection,
            cache_dir=args.cache_dir,
            repo_id=args.repo,
        )
    if args.command == "evaluate":
        return run_evaluate(
            cache_dir=args.cache_dir,
            selection_path=args.selection,
            checkpoint_path=args.checkpoint,
            out_dir=args.out_dir,
            device=args.device,
            patch_size=(
                int(args.patch_size[0]),
                int(args.patch_size[1]),
                int(args.patch_size[2]),
            ),
            seed=args.seed,
            n_boot=args.n_boot,
            save_overlays=args.save_overlays,
            fpr_threshold_ml=args.fpr_threshold_ml,
        )
    return 2


if __name__ == "__main__":
    sys.exit(main())
