"""
v2 data builder: pooled PANORAMA + MSD training/validation data with 3-class labels
(0 background, 1 pancreas, 2 lesion), patient-level splits, and a LOCKED external test.

Data preparation only: no training, no evaluation.

Subcommands:
    python -m src.external.panorama_v2 pool ...
    python -m src.external.panorama_v2 fetch ...
    python -m src.external.panorama_v2 verify ...
    python -m src.external.panorama_v2 assemble ...
"""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import SimpleITK as sitk

from src.external.panorama import (
    DEFAULT_REPO_ID,
    MIN_FREE_DISK_BYTES,
    TARGET_SPACING,
    WINDOW_MAX,
    WINDOW_MIN,
    clean_for_json,
    download_hf_file,
    load_clinical_rows,
    sha256_file,
    study_stem,
)
from src.preprocessing.preprocess import (
    load_nifti,
    reorient_to_ras,
    resample_image,
)

GROUP_PDAC_MANUAL: str = "pdac_manual"
GROUP_CONTROLS: str = "controls"
GROUP_NIH_REST: str = "nih_rest"
VALID_GROUPS: Tuple[str, ...] = (GROUP_PDAC_MANUAL, GROUP_CONTROLS, GROUP_NIH_REST)

DEFAULT_LOCKED_PATH: Path = Path("docs/external/panorama_selection.json")
DEFAULT_MSD_SPLITS_PATH: Path = Path("docs/splits.json")
DEFAULT_POOL_PATH: Path = Path("docs/external/panorama_v2_pool.json")
DEFAULT_SPLITS_V2_PATH: Path = Path("docs/splits_v2.json")
DEFAULT_SPLITS_FINAL_PATH: Path = Path("docs/splits_v2_final.json")
DEFAULT_CACHE_DIR: Path = Path("data/external/panorama_v2")

MIN_PANCREAS_VOXELS: int = 2000
SMALL_LESION_VOXEL_THRESHOLD: int = 20
GEOMETRY_TOL: float = 1e-3

POOL_RULES: Dict[str, str] = {
    "exclude_locked": (
        "Exclude every PANORAMA_patient_id appearing in the locked external selection "
        "file (all studies, across all groups)."
    ),
    "exclude_msd": (
        "Exclude every row with external_source == 'MSD_Task07_Pancreas' and every "
        "patient that has any MSD row (all studies)."
    ),
    "exclude_auto_pdac": (
        "Exclude automatic-tier PDAC rows completely (lesion labels are not gold)."
    ),
    GROUP_PDAC_MANUAL: (
        "annotation_tier == 'manual' and label == 'PDAC' and lesion_gt_gold is true"
    ),
    GROUP_CONTROLS: "label == 'non-PDAC' and external_source == ''",
    GROUP_NIH_REST: (
        "external_source == 'NIH_Pancreas-CT' (only included when --include-nih is set)"
    ),
    "patient_dedup": "One study per PANORAMA_patient_id, chosen with random.Random(seed)",
    "control_sampling": "Sample n_controls from controls with random.Random(seed)",
    "split": (
        "Patient-level train/val split per group with val_fraction, "
        "shuffled with random.Random(seed); zero patient overlap across splits."
    ),
}


def map_labels(raw: np.ndarray, group: str) -> np.ndarray:
    """
    Map raw 7-class PANORAMA labels (0..6) to 3-class labels (0 bg, 1 pancreas, 2 lesion).

    Raw PANORAMA classes:
        0: background, 1: PDAC lesion, 2: veins, 3: arteries,
        4: pancreas parenchyma, 5: pancreatic duct, 6: common bile duct.

    Mapping:
        - pdac_manual: {4, 5} -> 1, {1} -> 2, all others -> 0.
        - controls / nih_rest: {1, 4, 5} -> 1, all others -> 0 (never 2).
    """
    if group not in VALID_GROUPS:
        raise ValueError(f"Unknown group '{group}'. Expected one of {VALID_GROUPS}.")

    arr = np.asarray(raw)
    out = np.zeros(arr.shape, dtype=np.uint8)
    if group == GROUP_PDAC_MANUAL:
        out[(arr == 4) | (arr == 5)] = 1
        out[arr == 1] = 2
    else:
        out[(arr == 1) | (arr == 4) | (arr == 5)] = 1
    return out


def _is_true_flag(value: Any) -> bool:
    """Parse boolean-like CSV strings such as 'True', 'true', '1'."""
    return str(value).strip().lower() in {"true", "1", "yes"}


def _dedup_group_patients(
    rows: Sequence[Dict[str, str]],
    seed: int,
    n_target: Optional[int] = None,
) -> Tuple[List[Dict[str, str]], int]:
    """Pick one study per patient deterministically and optionally sample n_target."""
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
        chosen = studies[0] if len(studies) == 1 else rng.choice(studies)
        deduped.append(chosen)

    n_patients = len(deduped)
    if n_target is not None and n_target < n_patients:
        sampled = rng.sample(deduped, n_target)
    else:
        sampled = list(deduped)

    sampled.sort(
        key=lambda r: (
            r["PANORAMA_patient_id"].strip(),
            r["PANORAMA_study_id"].strip(),
        )
    )
    return sampled, n_patients


def _split_group_patients(
    rows: Sequence[Dict[str, str]],
    group: str,
    val_fraction: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """Assign patient-level train/val split deterministically within a group."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")

    ordered = sorted(
        rows,
        key=lambda r: (
            r["PANORAMA_patient_id"].strip(),
            r["PANORAMA_study_id"].strip(),
        ),
    )
    n = len(ordered)
    if n == 0:
        return []

    if val_fraction == 0.0 or n == 1:
        n_val = 0
    else:
        n_val = max(1, min(n - 1, int(round(n * val_fraction))))

    shuffled = list(ordered)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    val_pids = {r["PANORAMA_patient_id"].strip() for r in shuffled[:n_val]}
    entries: List[Dict[str, Any]] = []
    for row in ordered:
        pid = row["PANORAMA_patient_id"].strip()
        sid = row["PANORAMA_study_id"].strip()
        stem = study_stem(pid, sid)
        split = "val" if pid in val_pids else "train"
        entries.append({
            "group": group,
            "pid": pid,
            "sid": sid,
            "split": split,
            "case_id": f"pano_{group}_{stem}",
        })
    return entries


def _load_locked_pids(locked_path: Path) -> Tuple[Set[str], str]:
    """Load patient IDs and SHA256 digest from the locked external selection JSON."""
    p = Path(locked_path)
    if not p.is_file():
        raise FileNotFoundError(f"Locked selection file not found: {p}")
    with open(p, mode="r", encoding="utf-8") as f:
        data = json.load(f)
    pids = {str(c["pid"]).strip() for c in data.get("cases", [])}
    return pids, sha256_file(p)


def build_pool(
    rows: Sequence[Dict[str, str]],
    locked_pids: Set[str],
    msd_splits: Dict[str, Any],
    locked_sha256: str,
    seed: int = 42,
    n_controls: int = 300,
    val_fraction: float = 0.15,
    include_nih: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, int]]:
    """
    Apply fixed v2 pooling rules, patient-level splits, and build pool + splits_v2 dicts.
    """
    msd_pids: Set[str] = {
        r["PANORAMA_patient_id"].strip()
        for r in rows
        if r.get("external_source", "").strip() == "MSD_Task07_Pancreas"
    }

    removed_locked = 0
    removed_msd = 0
    removed_auto_pdac = 0
    removed_nih = 0
    removed_other = 0

    pdac_rows: List[Dict[str, str]] = []
    ctrl_rows: List[Dict[str, str]] = []
    nih_rows: List[Dict[str, str]] = []

    for row in rows:
        pid = row["PANORAMA_patient_id"].strip()
        ext = row.get("external_source", "").strip()
        tier = row.get("annotation_tier", "").strip()
        label = row.get("label", "").strip()
        gold = _is_true_flag(row.get("lesion_gt_gold", ""))

        if pid in locked_pids:
            removed_locked += 1
            continue
        if ext == "MSD_Task07_Pancreas" or pid in msd_pids:
            removed_msd += 1
            continue

        if ext == "NIH_Pancreas-CT":
            if include_nih:
                nih_rows.append(row)
            else:
                removed_nih += 1
            continue

        if tier == "manual" and label == "PDAC" and gold:
            pdac_rows.append(row)
        elif label == "non-PDAC" and ext == "":
            ctrl_rows.append(row)
        elif label == "PDAC":
            removed_auto_pdac += 1
        else:
            removed_other += 1

    pdac_sel, pdac_patients = _dedup_group_patients(pdac_rows, seed=seed, n_target=None)
    ctrl_sel, ctrl_patients = _dedup_group_patients(ctrl_rows, seed=seed, n_target=n_controls)

    pdac_entries = _split_group_patients(pdac_sel, GROUP_PDAC_MANUAL, val_fraction, seed)
    ctrl_entries = _split_group_patients(ctrl_sel, GROUP_CONTROLS, val_fraction, seed)

    all_entries: List[Dict[str, Any]] = pdac_entries + ctrl_entries
    group_counts: Dict[str, Dict[str, int]] = {
        GROUP_PDAC_MANUAL: _summarize_group_entries(
            pdac_entries, len(pdac_rows), pdac_patients
        ),
        GROUP_CONTROLS: _summarize_group_entries(
            ctrl_entries, len(ctrl_rows), ctrl_patients
        ),
    }

    if include_nih:
        nih_sel, nih_patients = _dedup_group_patients(nih_rows, seed=seed, n_target=None)
        nih_entries = _split_group_patients(nih_sel, GROUP_NIH_REST, val_fraction, seed)
        all_entries.extend(nih_entries)
        group_counts[GROUP_NIH_REST] = _summarize_group_entries(
            nih_entries, len(nih_rows), nih_patients
        )

    pool_pids = {e["pid"] for e in all_entries}
    locked_overlap = pool_pids & locked_pids
    assert not locked_overlap, (
        f"Pool shares patient(s) with locked external test: {sorted(locked_overlap)}"
    )
    msd_overlap = pool_pids & msd_pids
    assert not msd_overlap, (
        f"Pool shares patient(s) with MSD rows: {sorted(msd_overlap)}"
    )

    train_pids = {e["pid"] for e in all_entries if e["split"] == "train"}
    val_pids = {e["pid"] for e in all_entries if e["split"] == "val"}
    split_overlap = train_pids & val_pids
    assert not split_overlap, (
        f"Patient leakage across train/val splits: {sorted(split_overlap)}"
    )

    removed_counts = {
        "locked_patients": removed_locked,
        "msd_patients": removed_msd,
        "automatic_pdac": removed_auto_pdac,
        "nih_excluded": removed_nih,
        "other": removed_other,
    }

    n_train = sum(1 for e in all_entries if e["split"] == "train")
    n_val = sum(1 for e in all_entries if e["split"] == "val")

    pool_data: Dict[str, Any] = {
        "repo_id": DEFAULT_REPO_ID,
        "seed": seed,
        "val_fraction": val_fraction,
        "n_controls_requested": n_controls,
        "include_nih": bool(include_nih),
        "locked_selection_sha256": locked_sha256,
        "rules": dict(POOL_RULES),
        "counts": {
            "total_csv_rows": len(rows),
            "removed": removed_counts,
            "groups": group_counts,
            "splits": {"train": n_train, "val": n_val},
            "total_selected": len(all_entries),
        },
        "cases": all_entries,
    }

    pano_train_ids = [e["case_id"] for e in all_entries if e["split"] == "train"]
    pano_val_ids = [e["case_id"] for e in all_entries if e["split"] == "val"]

    splits_v2: Dict[str, Any] = {
        "seed": seed,
        "train": [str(cid) for cid in msd_splits.get("train", [])] + pano_train_ids,
        "val": [str(cid) for cid in msd_splits.get("val", [])] + pano_val_ids,
        "test": [str(cid) for cid in msd_splits.get("test", [])],
    }

    return pool_data, splits_v2, removed_counts


def _summarize_group_entries(
    entries: Sequence[Dict[str, Any]],
    eligible_studies: int,
    eligible_patients: int,
) -> Dict[str, int]:
    """Summarize counts for one group in the pool."""
    return {
        "eligible_studies": eligible_studies,
        "eligible_patients": eligible_patients,
        "selected": len(entries),
        "train": sum(1 for e in entries if e["split"] == "train"),
        "val": sum(1 for e in entries if e["split"] == "val"),
    }


def run_pool(
    csv_path: Optional[Path] = None,
    locked_path: Path = DEFAULT_LOCKED_PATH,
    msd_splits_path: Path = DEFAULT_MSD_SPLITS_PATH,
    out_path: Path = DEFAULT_POOL_PATH,
    splits_out_path: Path = DEFAULT_SPLITS_V2_PATH,
    seed: int = 42,
    n_controls: int = 300,
    val_fraction: float = 0.15,
    include_nih: bool = False,
    repo_id: str = DEFAULT_REPO_ID,
    force: bool = False,
) -> int:
    """Create pool JSON and splits_v2 JSON unless outputs exist without --force."""
    out_p = Path(out_path)
    splits_out_p = Path(splits_out_path)
    if not force:
        existing = [p for p in (out_p, splits_out_p) if p.exists()]
        if existing:
            paths_str = ", ".join(str(p) for p in existing)
            sys.stderr.write(
                f"Error: Output file(s) already exist: {paths_str}. "
                "Use --force to overwrite.\n"
            )
            return 1

    locked_pids, locked_sha256 = _load_locked_pids(locked_path)
    msd_p = Path(msd_splits_path)
    if not msd_p.is_file():
        raise FileNotFoundError(f"MSD splits file not found: {msd_p}")
    with open(msd_p, mode="r", encoding="utf-8") as f:
        msd_splits = json.load(f)

    rows = load_clinical_rows(csv_path, repo_id=repo_id)
    pool_data, splits_v2, removed_counts = build_pool(
        rows=rows,
        locked_pids=locked_pids,
        msd_splits=msd_splits,
        locked_sha256=locked_sha256,
        seed=seed,
        n_controls=n_controls,
        val_fraction=val_fraction,
        include_nih=include_nih,
    )
    pool_data["repo_id"] = repo_id

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(pool_data), f, indent=2, allow_nan=False)

    splits_out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_out_p, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(splits_v2), f, indent=2, allow_nan=False)

    print(f"Total CSV rows: {pool_data['counts']['total_csv_rows']}")
    print("Rows removed by rule:")
    for rule_name, count in removed_counts.items():
        print(f"  - {rule_name}: {count}")
    print(
        f"Pooled {pool_data['counts']['total_selected']} cases "
        f"(train={pool_data['counts']['splits']['train']}, "
        f"val={pool_data['counts']['splits']['val']}, "
        f"include_nih={include_nih}) -> {out_p}"
    )
    for gname, gcounts in pool_data["counts"]["groups"].items():
        print(
            f"  - {gname}: selected={gcounts['selected']} "
            f"(train={gcounts['train']}, val={gcounts['val']})"
        )
    print(
        f"Wrote splits_v2 -> {splits_out_p} "
        f"(train={len(splits_v2['train'])}, val={len(splits_v2['val'])}, "
        f"test={len(splits_v2['test'])})"
    )
    return 0


def _geometries_match(
    image: sitk.Image,
    label: sitk.Image,
    tol: float = GEOMETRY_TOL,
) -> bool:
    """Return True if size matches exactly and spacing, origin, direction match within tol."""
    if image.GetSize() != label.GetSize():
        return False
    return (
        all(abs(a - b) <= tol for a, b in zip(image.GetSpacing(), label.GetSpacing()))
        and all(abs(a - b) <= tol for a, b in zip(image.GetOrigin(), label.GetOrigin()))
        and all(abs(a - b) <= tol for a, b in zip(image.GetDirection(), label.GetDirection()))
    )


def preprocess_panorama_v2_case(
    image_path: Path,
    label_path: Path,
    group: str,
    out_path: Path,
    case_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Preprocess a PANORAMA CT volume and label to match training:
    reorient to RAS, align label onto image grid when geometries differ,
    resample to 1.0 x 1.0 x 2.5 mm, window [-100, 240] -> [0, 1],
    map labels to 3 classes via map_labels, and save atomically as .npz if valid.

    If a pdac_manual case has 0 lesion voxels after geometry alignment or resampling,
    or any case has fewer than MIN_PANCREAS_VOXELS pancreas voxels, no .npz is kept on disk.
    """
    img = reorient_to_ras(load_nifti(image_path))
    lbl = reorient_to_ras(load_nifti(label_path))

    resolved_case_id = case_id if case_id is not None else out_path.stem
    geometry_resampled = False
    if not _geometries_match(img, lbl):
        lbl = sitk.Resample(
            lbl,
            img,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            lbl.GetPixelID(),
        )
        geometry_resampled = True
        print(
            "Label geometry differs from image; resampled label onto image grid "
            f"(case {resolved_case_id})"
        )
        if group == GROUP_PDAC_MANUAL:
            lbl_geom_mapped = map_labels(sitk.GetArrayFromImage(lbl), group=group)
            if int(np.count_nonzero(lbl_geom_mapped == 2)) == 0:
                pancreas_voxels = int(
                    np.count_nonzero((lbl_geom_mapped == 1) | (lbl_geom_mapped == 2))
                )
                if out_path.exists():
                    out_path.unlink()
                return {
                    "kept": 0,
                    "excluded": 1,
                    "reason": "lesion_missing_after_geometry_resample",
                    "pancreas_voxels": pancreas_voxels,
                    "lesion_voxels": 0,
                    "geometry_resampled": True,
                }

    img_res = resample_image(img, target_spacing=TARGET_SPACING, is_label=False)
    lbl_res = resample_image(lbl, target_spacing=TARGET_SPACING, is_label=True)

    img_arr = sitk.GetArrayFromImage(img_res).astype(np.float32)
    lbl_raw = sitk.GetArrayFromImage(lbl_res)
    if lbl_raw.shape != img_arr.shape:
        raise ValueError(
            f"Shape mismatch after resampling: image {img_arr.shape} vs label {lbl_raw.shape}"
        )

    img_arr = np.clip(img_arr, WINDOW_MIN, WINDOW_MAX)
    img_arr = (img_arr - WINDOW_MIN) / (WINDOW_MAX - WINDOW_MIN)
    img_arr = img_arr.astype(np.float16)

    lbl_arr = map_labels(lbl_raw, group=group)
    lesion_voxels = int(np.count_nonzero(lbl_arr == 2))
    pancreas_voxels = int(np.count_nonzero((lbl_arr == 1) | (lbl_arr == 2)))

    exclusion_reason = _check_exclusion_reason(
        group=group,
        pancreas_voxels=pancreas_voxels,
        lesion_voxels=lesion_voxels,
    )
    if exclusion_reason is not None:
        if out_path.exists():
            out_path.unlink()
        return {
            "kept": 0,
            "excluded": 1,
            "reason": exclusion_reason,
            "pancreas_voxels": pancreas_voxels,
            "lesion_voxels": lesion_voxels,
            "geometry_resampled": geometry_resampled,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez_compressed(tmp_path, image=img_arr, label=lbl_arr)
    os.replace(tmp_path, out_path)
    return {
        "kept": 1,
        "excluded": 0,
        "reason": "",
        "pancreas_voxels": pancreas_voxels,
        "lesion_voxels": lesion_voxels,
        "geometry_resampled": geometry_resampled,
    }


def _check_exclusion_reason(
    group: str,
    pancreas_voxels: int,
    lesion_voxels: int,
) -> Optional[str]:
    """Return an exclusion reason string if a preprocessed case fails QC thresholds."""
    reasons: List[str] = []
    if group == GROUP_PDAC_MANUAL and lesion_voxels == 0:
        reasons.append("zero_lesion_voxels")
    if pancreas_voxels < MIN_PANCREAS_VOXELS:
        reasons.append("pancreas_below_2000_voxels")
    if not reasons:
        return None
    return ";".join(reasons)


def fetch_single_v2_case(
    case: Dict[str, str],
    cache_dir: Path,
    repo_id: str,
    downloader: Optional[Callable[[str, str, Path], Path]] = None,
) -> Dict[str, Any]:
    """
    Download one PANORAMA case into cache_dir/raw/<stem>, preprocess to
    cache_dir/processed/{case_id}.npz, and always delete the raw folder.
    """
    dl_fn = downloader if downloader is not None else download_hf_file
    group = case["group"]
    pid = case["pid"]
    sid = case["sid"]
    stem = study_stem(pid, sid)
    case_id = case.get("case_id") or f"pano_{group}_{stem}"

    out_path = Path(cache_dir) / "processed" / f"{case_id}.npz"
    raw_case_dir = Path(cache_dir) / "raw" / stem
    raw_case_dir.mkdir(parents=True, exist_ok=True)

    try:
        img_repo_path = f"images/{stem}_0000.nii.gz"
        img_local = dl_fn(repo_id, img_repo_path, raw_case_dir)

        label_subdir = "manual" if group == GROUP_PDAC_MANUAL else "automatic"
        lbl_repo_path = f"labels/{label_subdir}/{stem}.nii.gz"
        lbl_local = dl_fn(repo_id, lbl_repo_path, raw_case_dir)

        stats = preprocess_panorama_v2_case(
            img_local, lbl_local, group, out_path, case_id=case_id
        )
    finally:
        shutil.rmtree(raw_case_dir, ignore_errors=True)

    return stats


def _load_json_list_if_exists(path: Path) -> List[Dict[str, Any]]:
    """Load a JSON list from disk, returning [] if the file does not exist."""
    if not path.is_file():
        return []
    with open(path, mode="r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data) if isinstance(data, list) else []


def run_fetch(
    pool_path: Path = DEFAULT_POOL_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    repo_id: str = DEFAULT_REPO_ID,
    downloader: Optional[Callable[[str, str, Path], Path]] = None,
) -> int:
    """
    Fetch and preprocess all cases listed in pool_path.

    Skips already processed or previously excluded cases, stops if free disk
    falls below 10 GB, records excluded cases in excluded.json (not failures),
    and logs failed downloads/preprocessing to failed.json (returns 1).
    """
    pool_p = Path(pool_path)
    if not pool_p.is_file():
        raise FileNotFoundError(f"Pool file not found: {pool_p}")

    with open(pool_p, mode="r", encoding="utf-8") as f:
        pool_data = json.load(f)

    cases: List[Dict[str, Any]] = list(pool_data.get("cases", []))
    cache_p = Path(cache_dir)
    processed_dir = cache_p / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    for tmp_file in processed_dir.glob("*.tmp.npz"):
        try:
            tmp_file.unlink()
        except OSError:
            pass

    excluded_path = cache_p / "excluded.json"
    existing_excluded = _load_json_list_if_exists(excluded_path)
    excluded_by_id: Dict[str, Dict[str, Any]] = {
        str(item["case_id"]): item for item in existing_excluded if "case_id" in item
    }

    failed_cases: List[Dict[str, str]] = []
    geometry_resampled_cases: List[str] = []
    small_lesion_cases: List[Dict[str, Any]] = []
    group_summary: Dict[str, Dict[str, int]] = {}
    total = len(cases)
    disk_aborted = False

    def _bump(group: str, key: str) -> None:
        g = group_summary.setdefault(
            group,
            {
                "kept": 0,
                "skipped": 0,
                "excluded": 0,
                "failed": 0,
                "geometry_resampled": 0,
            },
        )
        g[key] += 1

    for idx, case in enumerate(cases, start=1):
        group = case["group"]
        pid = case["pid"]
        sid = case["sid"]
        stem = study_stem(pid, sid)
        case_id = case.get("case_id") or f"pano_{group}_{stem}"
        out_path = processed_dir / f"{case_id}.npz"

        if case_id in excluded_by_id:
            _bump(group, "excluded")
            prev = excluded_by_id[case_id]
            if group == GROUP_PDAC_MANUAL and int(prev.get("lesion_voxels", 0)) < (
                SMALL_LESION_VOXEL_THRESHOLD
            ):
                small_lesion_cases.append({
                    "case_id": case_id,
                    "lesion_voxels": int(prev.get("lesion_voxels", 0)),
                    "excluded": True,
                })
            if idx % 20 == 0 or idx == total:
                free_gb = shutil.disk_usage(cache_p).free / (1024 ** 3)
                print(
                    f"[{idx}/{total}] Skipped excluded {case_id} "
                    f"(free disk: {free_gb:.2f} GB)"
                )
            continue

        if out_path.exists():
            _bump(group, "skipped")
            if group == GROUP_PDAC_MANUAL:
                try:
                    with np.load(out_path) as data:
                        lesion_vox = int(np.count_nonzero(data["label"] == 2))
                    if lesion_vox < SMALL_LESION_VOXEL_THRESHOLD:
                        small_lesion_cases.append({
                            "case_id": case_id,
                            "lesion_voxels": lesion_vox,
                            "excluded": False,
                        })
                except Exception:
                    pass
            if idx % 20 == 0 or idx == total:
                free_gb = shutil.disk_usage(cache_p).free / (1024 ** 3)
                print(
                    f"[{idx}/{total}] Skipped existing {case_id}.npz "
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
            stats = fetch_single_v2_case(
                case=case,
                cache_dir=cache_p,
                repo_id=repo_id,
                downloader=downloader,
            )
            if stats.get("geometry_resampled"):
                _bump(group, "geometry_resampled")
                geometry_resampled_cases.append(case_id)
            if stats["excluded"]:
                _bump(group, "excluded")
                entry = {
                    "case_id": case_id,
                    "group": group,
                    "reason": stats["reason"],
                    "pancreas_voxels": stats["pancreas_voxels"],
                    "lesion_voxels": stats["lesion_voxels"],
                }
                excluded_by_id[case_id] = entry
                if (
                    group == GROUP_PDAC_MANUAL
                    and stats["lesion_voxels"] < SMALL_LESION_VOXEL_THRESHOLD
                ):
                    small_lesion_cases.append({
                        "case_id": case_id,
                        "lesion_voxels": stats["lesion_voxels"],
                        "excluded": True,
                    })
                status_msg = f"Excluded {case_id} ({stats['reason']})"
            else:
                _bump(group, "kept")
                if (
                    group == GROUP_PDAC_MANUAL
                    and stats["lesion_voxels"] < SMALL_LESION_VOXEL_THRESHOLD
                ):
                    small_lesion_cases.append({
                        "case_id": case_id,
                        "lesion_voxels": stats["lesion_voxels"],
                        "excluded": False,
                    })
                status_msg = f"Processed {case_id}.npz"

            if idx % 20 == 0 or idx == total:
                free_gb = shutil.disk_usage(cache_p).free / (1024 ** 3)
                print(f"[{idx}/{total}] {status_msg} (free disk: {free_gb:.2f} GB)")
            else:
                print(f"[{idx}/{total}] {status_msg}")
        except Exception as exc:
            _bump(group, "failed")
            print(f"[{idx}/{total}] Failed {case_id}: {exc}")
            failed_cases.append({
                "case_id": case_id,
                "group": group,
                "pid": pid,
                "sid": sid,
                "error": str(exc),
            })

    excluded_list = [
        excluded_by_id[cid] for cid in sorted(excluded_by_id.keys())
    ]
    with open(excluded_path, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(excluded_list), f, indent=2, allow_nan=False)

    failed_path = cache_p / "failed.json"
    with open(failed_path, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(failed_cases), f, indent=2, allow_nan=False)

    geometry_resampled_path = cache_p / "geometry_resampled.json"
    with open(geometry_resampled_path, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(geometry_resampled_cases), f, indent=2, allow_nan=False)

    print("\nFetch per-group counts:")
    for gname in sorted(group_summary.keys()):
        g = group_summary[gname]
        print(
            f"  {gname}: kept={g['kept']}, skipped={g['skipped']}, "
            f"excluded={g['excluded']}, failed={g['failed']}, "
            f"geometry_resampled={g['geometry_resampled']}"
        )

    print(f"\nCases needing geometry resample: {len(geometry_resampled_cases)}")
    for cid in geometry_resampled_cases:
        print(f"  - {cid}")

    print(
        f"\nPDAC cases with lesion_voxels < {SMALL_LESION_VOXEL_THRESHOLD} "
        f"(including 0): {len(small_lesion_cases)}"
    )
    for item in small_lesion_cases:
        tag = " [excluded]" if item["excluded"] else ""
        print(f"  - {item['case_id']}: {item['lesion_voxels']} voxels{tag}")

    if failed_cases or disk_aborted:
        return 1
    return 0


def run_verify(
    pool_path: Path = DEFAULT_POOL_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> int:
    """
    Verify all pool cases in cache_dir/processed, treating cases in excluded.json
    as expected-missing, writing verify.json, and printing a summary table.
    """
    pool_p = Path(pool_path)
    if not pool_p.is_file():
        raise FileNotFoundError(f"Pool file not found: {pool_p}")

    with open(pool_p, mode="r", encoding="utf-8") as f:
        pool_data = json.load(f)

    cases: List[Dict[str, Any]] = list(pool_data.get("cases", []))
    cache_p = Path(cache_dir)
    processed_dir = cache_p / "processed"
    excluded_list = _load_json_list_if_exists(cache_p / "excluded.json")
    excluded_by_id: Dict[str, Dict[str, Any]] = {
        str(item["case_id"]): item for item in excluded_list if "case_id" in item
    }

    failures: List[Dict[str, str]] = []
    group_stats: Dict[str, Dict[str, int]] = {}
    excluded_by_group_reason: Dict[str, Dict[str, int]] = {}

    for case in cases:
        group = case["group"]
        pid = case["pid"]
        sid = case["sid"]
        stem = study_stem(pid, sid)
        case_id = case.get("case_id") or f"pano_{group}_{stem}"
        gstats = group_stats.setdefault(
            group, {"total": 0, "passed": 0, "excluded": 0, "failed": 0}
        )
        gstats["total"] += 1

        if case_id in excluded_by_id:
            gstats["excluded"] += 1
            reason = str(excluded_by_id[case_id].get("reason", "unknown"))
            r_map = excluded_by_group_reason.setdefault(group, {})
            r_map[reason] = r_map.get(reason, 0) + 1
            continue

        npz_path = processed_dir / f"{case_id}.npz"
        error_msg = _validate_processed_npz(npz_path, group)
        if error_msg is not None:
            gstats["failed"] += 1
            failures.append({
                "case_id": case_id,
                "group": group,
                "error": error_msg,
            })
        else:
            gstats["passed"] += 1

    total_passed = sum(g["passed"] for g in group_stats.values())
    total_excluded = sum(g["excluded"] for g in group_stats.values())
    total_failed = sum(g["failed"] for g in group_stats.values())

    verify_report: Dict[str, Any] = {
        "pool_path": str(pool_p),
        "cache_dir": str(cache_p),
        "total_cases": len(cases),
        "passed": total_passed,
        "excluded": total_excluded,
        "failed": total_failed,
        "groups": group_stats,
        "excluded_by_group_and_reason": excluded_by_group_reason,
        "failures": failures,
    }

    cache_p.mkdir(parents=True, exist_ok=True)
    verify_path = cache_p / "verify.json"
    with open(verify_path, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(verify_report), f, indent=2, allow_nan=False)

    print("Verification Summary:")
    print(f"{'Group':<16} {'Total':>6} {'Passed':>7} {'Excluded':>9} {'Failed':>7}")
    print("-" * 49)
    for gname in sorted(group_stats.keys()):
        g = group_stats[gname]
        print(
            f"{gname:<16} {g['total']:>6} {g['passed']:>7} "
            f"{g['excluded']:>9} {g['failed']:>7}"
        )
    print("-" * 49)
    print(
        f"{'TOTAL':<16} {len(cases):>6} {total_passed:>7} "
        f"{total_excluded:>9} {total_failed:>7}"
    )

    if excluded_by_group_reason:
        print("\nExcluded cases by group and reason:")
        for gname in sorted(excluded_by_group_reason.keys()):
            for reason, cnt in sorted(excluded_by_group_reason[gname].items()):
                print(f"  - {gname} / {reason}: {cnt}")

    if failures:
        print(f"\nFailed cases ({len(failures)}):")
        for fail in failures:
            print(f"  - {fail['case_id']} ({fail['group']}): {fail['error']}")
        return 1
    return 0


def _validate_processed_npz(npz_path: Path, group: str) -> Optional[str]:
    """Validate one processed .npz file, returning an error string or None if valid."""
    if not npz_path.is_file():
        return f"Missing processed file: {npz_path}"

    try:
        with np.load(npz_path) as data:
            if "image" not in data or "label" not in data:
                return "Missing 'image' or 'label' key in npz"
            image = data["image"]
            label = data["label"]
    except Exception as exc:
        return f"Corrupt npz file: {exc}"

    if image.shape != label.shape:
        return f"Shape mismatch: image {image.shape} != label {label.shape}"

    unique_vals = set(np.unique(label).tolist())
    if not unique_vals.issubset({0, 1, 2}):
        return f"Invalid label values {sorted(unique_vals)} (expected subset of {{0, 1, 2}})"

    pancreas_voxels = int(np.count_nonzero((label == 1) | (label == 2)))
    if pancreas_voxels < MIN_PANCREAS_VOXELS:
        return f"Pancreas voxels {pancreas_voxels} < {MIN_PANCREAS_VOXELS}"

    lesion_voxels = int(np.count_nonzero(label == 2))
    if group == GROUP_PDAC_MANUAL and lesion_voxels <= 0:
        return "pdac_manual case has 0 lesion voxels"
    if group in {GROUP_CONTROLS, GROUP_NIH_REST} and lesion_voxels != 0:
        return f"Non-PDAC group '{group}' has {lesion_voxels} lesion voxels (expected 0)"

    return None


def _extract_panorama_pid(case_id: str) -> str:
    """Extract patient ID from a PANORAMA case_id of form pano_{group}_{stem}."""
    if not case_id.startswith("pano_"):
        raise ValueError(f"Not a PANORAMA case_id: {case_id}")
    rest = case_id[len("pano_"):]
    for group in VALID_GROUPS:
        prefix = f"{group}_"
        if rest.startswith(prefix):
            stem = rest[len(prefix):]
            return stem.split("_", 1)[0]
    return rest.split("_", 1)[0]


def run_assemble(
    splits_path: Path = DEFAULT_SPLITS_V2_PATH,
    msd_root: Path = Path("data/processed"),
    panorama_root: Path = DEFAULT_CACHE_DIR / "processed",
    out_dir: Path = Path("data/processed_v2"),
    splits_final_path: Path = DEFAULT_SPLITS_FINAL_PATH,
    locked_path: Path = DEFAULT_LOCKED_PATH,
    excluded_path: Optional[Path] = None,
    force: bool = False,
) -> int:
    """
    Assemble pooled MSD + PANORAMA processed .npz files into out_dir (os.link with
    shutil.copy2 fallback, never overwriting), drop excluded IDs, verify zero locked
    patient overlap, and write splits_v2_final.json.
    """
    splits_p = Path(splits_path)
    if not splits_p.is_file():
        raise FileNotFoundError(f"Splits file not found: {splits_p}")

    final_p = Path(splits_final_path)
    if final_p.exists() and not force:
        sys.stderr.write(
            f"Error: Final splits file already exists: {final_p}. "
            "Use --force to overwrite.\n"
        )
        return 1

    with open(splits_p, mode="r", encoding="utf-8") as f:
        splits_data = json.load(f)

    locked_pids, _ = _load_locked_pids(locked_path)

    msd_p = Path(msd_root)
    pano_p = Path(panorama_root)
    if excluded_path is not None:
        excl_p = Path(excluded_path)
        if not excl_p.is_file():
            raise FileNotFoundError(f"Excluded file not found: {excl_p}")
        excluded_list = _load_json_list_if_exists(excl_p)
    else:
        excluded_list = _load_json_list_if_exists(pano_p.parent / "excluded.json")

    excluded_ids: Set[str] = {
        str(item["case_id"]) for item in excluded_list if "case_id" in item
    }

    filtered_splits: Dict[str, List[str]] = {}
    dropped_ids: List[str] = []
    source_paths: Dict[str, Path] = {}
    split_source_counts: Dict[str, Dict[str, int]] = {}

    for split_name in ("train", "val", "test"):
        raw_ids = [str(cid) for cid in splits_data.get(split_name, [])]
        kept_ids: List[str] = []
        counts = {"msd": 0, "panorama": 0}
        for cid in raw_ids:
            if cid in excluded_ids:
                dropped_ids.append(cid)
                continue

            if cid.startswith("pano_"):
                pid = _extract_panorama_pid(cid)
                assert pid not in locked_pids, (
                    f"PANORAMA id '{cid}' belongs to locked patient '{pid}'"
                )
                src = pano_p / f"{cid}.npz"
                counts["panorama"] += 1
            else:
                src = msd_p / f"{cid}.npz"
                counts["msd"] += 1

            if not src.is_file():
                raise FileNotFoundError(
                    f"Missing source file for split '{split_name}' id '{cid}': {src}"
                )
            source_paths[cid] = src
            kept_ids.append(cid)

        filtered_splits[split_name] = kept_ids
        split_source_counts[split_name] = counts

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    linked_count = 0
    copied_count = 0
    existing_count = 0

    for cid, src in source_paths.items():
        dst = out_p / f"{cid}.npz"
        if dst.exists():
            existing_count += 1
            continue
        try:
            os.link(src, dst)
            linked_count += 1
        except OSError:
            shutil.copy2(src, dst)
            copied_count += 1

    final_data: Dict[str, Any] = {
        "seed": splits_data.get("seed", 42),
        "train": filtered_splits["train"],
        "val": filtered_splits["val"],
        "test": filtered_splits["test"],
        "dropped": dropped_ids,
    }
    final_p.parent.mkdir(parents=True, exist_ok=True)
    with open(final_p, mode="w", encoding="utf-8") as f:
        json.dump(clean_for_json(final_data), f, indent=2, allow_nan=False)

    print(f"Assembled dataset into {out_p} (linked={linked_count}, copied={copied_count}, "
          f"existing={existing_count})")
    print("Counts per split and per source:")
    for split_name in ("train", "val", "test"):
        sc = split_source_counts[split_name]
        total_s = len(filtered_splits[split_name])
        print(
            f"  - {split_name}: total={total_s} "
            f"(msd={sc['msd']}, panorama={sc['panorama']})"
        )
    print(f"  - dropped: {len(dropped_ids)}")
    print(f"Wrote final splits -> {final_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for python -m src.external.panorama_v2."""
    parser = argparse.ArgumentParser(
        description="v2 PANORAMA + MSD pooled data builder (data preparation only)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # pool
    p_pool = subparsers.add_parser(
        "pool",
        help="Build pooled PANORAMA v2 case list and splits_v2.json.",
    )
    p_pool.add_argument("--csv", type=Path, default=None, help="Local clinical_information.csv")
    p_pool.add_argument(
        "--locked",
        type=Path,
        default=DEFAULT_LOCKED_PATH,
        help="Locked external selection JSON path",
    )
    p_pool.add_argument(
        "--msd-splits",
        type=Path,
        default=DEFAULT_MSD_SPLITS_PATH,
        help="MSD splits JSON path",
    )
    p_pool.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_POOL_PATH,
        help="Output pool JSON path",
    )
    p_pool.add_argument(
        "--splits-out",
        type=Path,
        default=DEFAULT_SPLITS_V2_PATH,
        help="Output splits_v2 JSON path",
    )
    p_pool.add_argument("--seed", type=int, default=42, help="Random seed")
    p_pool.add_argument("--n-controls", type=int, default=300, help="Number of controls to sample")
    p_pool.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Patient-level validation fraction per group",
    )
    p_pool.add_argument(
        "--include-nih",
        action="store_true",
        default=False,
        help="Include remaining NIH_Pancreas-CT cases in the pool (default: off)",
    )
    p_pool.add_argument("--repo", type=str, default=DEFAULT_REPO_ID, help="HF dataset repo ID")
    p_pool.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite existing pool/splits output files",
    )

    # fetch
    p_fetch = subparsers.add_parser(
        "fetch",
        help="Download and preprocess pooled PANORAMA v2 cases.",
    )
    p_fetch.add_argument(
        "--pool",
        type=Path,
        default=DEFAULT_POOL_PATH,
        help="Pool JSON path",
    )
    p_fetch.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Cache directory for raw/processed files",
    )
    p_fetch.add_argument("--repo", type=str, default=DEFAULT_REPO_ID, help="HF dataset repo ID")

    # verify
    p_verify = subparsers.add_parser(
        "verify",
        help="Verify processed PANORAMA v2 .npz files against pool and excluded.json.",
    )
    p_verify.add_argument(
        "--pool",
        type=Path,
        default=DEFAULT_POOL_PATH,
        help="Pool JSON path",
    )
    p_verify.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Cache directory containing processed/*.npz",
    )

    # assemble
    p_asm = subparsers.add_parser(
        "assemble",
        help="Assemble MSD and PANORAMA v2 processed files and write splits_v2_final.json.",
    )
    p_asm.add_argument(
        "--splits",
        type=Path,
        default=DEFAULT_SPLITS_V2_PATH,
        help="Input splits_v2 JSON path",
    )
    p_asm.add_argument(
        "--msd-root",
        type=Path,
        required=True,
        help="Directory containing preprocessed MSD .npz files",
    )
    p_asm.add_argument(
        "--panorama-root",
        type=Path,
        default=DEFAULT_CACHE_DIR / "processed",
        help="Directory containing preprocessed PANORAMA v2 .npz files",
    )
    p_asm.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for assembled .npz dataset",
    )
    p_asm.add_argument(
        "--splits-final",
        type=Path,
        default=DEFAULT_SPLITS_FINAL_PATH,
        help="Output filtered splits JSON path",
    )
    p_asm.add_argument(
        "--locked",
        type=Path,
        default=DEFAULT_LOCKED_PATH,
        help="Locked external selection JSON path for leakage assertion",
    )
    p_asm.add_argument(
        "--excluded",
        type=Path,
        default=None,
        help="Optional excluded.json path (defaults to panorama-root/../excluded.json)",
    )
    p_asm.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite existing --splits-final file",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for python -m src.external.panorama_v2."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pool":
        return run_pool(
            csv_path=args.csv,
            locked_path=args.locked,
            msd_splits_path=args.msd_splits,
            out_path=args.out,
            splits_out_path=args.splits_out,
            seed=args.seed,
            n_controls=args.n_controls,
            val_fraction=args.val_fraction,
            include_nih=args.include_nih,
            repo_id=args.repo,
            force=args.force,
        )
    if args.command == "fetch":
        return run_fetch(
            pool_path=args.pool,
            cache_dir=args.cache_dir,
            repo_id=args.repo,
        )
    if args.command == "verify":
        return run_verify(
            pool_path=args.pool,
            cache_dir=args.cache_dir,
        )
    if args.command == "assemble":
        return run_assemble(
            splits_path=args.splits,
            msd_root=args.msd_root,
            panorama_root=args.panorama_root,
            out_dir=args.out,
            splits_final_path=args.splits_final,
            locked_path=args.locked,
            excluded_path=args.excluded,
            force=args.force,
        )
    return 2


if __name__ == "__main__":
    sys.exit(main())
