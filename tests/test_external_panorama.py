"""
Synthetic unit and integration tests for PANORAMA external evaluation (no network).
"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

from src.external import panorama
from src.segmentation.checkpoint import save_checkpoint
from src.segmentation.model import build_unet


def _write_clinical_csv(csv_path: Path, rows) -> None:
    fieldnames = [
        "PANORAMA_patient_id",
        "PANORAMA_study_id",
        "label",
        "level",
        "annotation_tier",
        "lesion_gt_gold",
        "external_source",
    ]
    with open(csv_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_select_excludes_msd_dedup_reproducible_and_no_overwrite(tmp_path: Path) -> None:
    rows = [
        # Excluded MSD rows across all combinations
        {
            "PANORAMA_patient_id": "900001",
            "PANORAMA_study_id": "900001_00001",
            "label": "PDAC",
            "level": "MSD_dataset",
            "annotation_tier": "manual",
            "lesion_gt_gold": "True",
            "external_source": "MSD_Task07_Pancreas",
        },
        {
            "PANORAMA_patient_id": "900002",
            "PANORAMA_study_id": "900002_00001",
            "label": "non-PDAC",
            "level": "MSD_dataset",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "MSD_Task07_Pancreas",
        },
        # Automatic PDAC in Dutch centres (must NOT be in pdac_gold)
        {
            "PANORAMA_patient_id": "100001",
            "PANORAMA_study_id": "100001_00001",
            "label": "PDAC",
            "level": "cytology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        # Eligible pdac_gold: patient 100002 has 2 studies -> must pick only 1
        {
            "PANORAMA_patient_id": "100002",
            "PANORAMA_study_id": "100002_00001",
            "label": "PDAC",
            "level": "pathology",
            "annotation_tier": "manual",
            "lesion_gt_gold": "True",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "100002",
            "PANORAMA_study_id": "100002_00002",
            "label": "PDAC",
            "level": "pathology",
            "annotation_tier": "manual",
            "lesion_gt_gold": "True",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "100003",
            "PANORAMA_study_id": "100003_00001",
            "label": "PDAC",
            "level": "histopathology",
            "annotation_tier": "manual",
            "lesion_gt_gold": "True",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "100004",
            "PANORAMA_study_id": "100004_00001",
            "label": "PDAC",
            "level": "histopathology",
            "annotation_tier": "manual",
            "lesion_gt_gold": "True",
            "external_source": "",
        },
        # Eligible Dutch controls: patient 200001 has 2 studies
        {
            "PANORAMA_patient_id": "200001",
            "PANORAMA_study_id": "200001_00001",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "200001",
            "PANORAMA_study_id": "200001_00002",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "200002",
            "PANORAMA_study_id": "200002_00001",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "200003",
            "PANORAMA_study_id": "200003_00001",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        # Eligible NIH group
        {
            "PANORAMA_patient_id": "300001",
            "PANORAMA_study_id": "300001_00001",
            "label": "non-PDAC",
            "level": "NIH_dataset",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "NIH_Pancreas-CT",
        },
        {
            "PANORAMA_patient_id": "300002",
            "PANORAMA_study_id": "300002_00001",
            "label": "non-PDAC",
            "level": "NIH_dataset",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "NIH_Pancreas-CT",
        },
    ]

    csv_path = tmp_path / "clinical_information.csv"
    _write_clinical_csv(csv_path, rows)

    out_a = tmp_path / "sel_a.json"
    out_b = tmp_path / "sel_b.json"

    rc_a = panorama.main([
        "select",
        "--csv", str(csv_path),
        "--out", str(out_a),
        "--seed", "42",
        "--n-pdac", "2",
        "--n-controls", "2",
        "--n-nih", "1",
    ])
    rc_b = panorama.main([
        "select",
        "--csv", str(csv_path),
        "--out", str(out_b),
        "--seed", "42",
        "--n-pdac", "2",
        "--n-controls", "2",
        "--n-nih", "1",
    ])
    assert rc_a == 0
    assert rc_b == 0

    data_a = json.loads(out_a.read_text(encoding="utf-8"))
    data_b = json.loads(out_b.read_text(encoding="utf-8"))
    assert data_a["cases"] == data_b["cases"]
    assert data_a["counts"]["excluded_msd_rows"] == 2
    assert len(data_a["cases"]) == 5

    chosen_pids = [(c["group"], c["pid"]) for c in data_a["cases"]]
    assert len(chosen_pids) == len(set(chosen_pids))
    assert all(c["pid"] not in {"900001", "900002", "100001"} for c in data_a["cases"])

    # Refuse to overwrite without --force
    rc_refuse = panorama.main([
        "select",
        "--csv", str(csv_path),
        "--out", str(out_a),
        "--seed", "99",
        "--n-pdac", "1",
        "--n-controls", "1",
        "--n-nih", "1",
    ])
    assert rc_refuse == 1
    assert json.loads(out_a.read_text(encoding="utf-8"))["seed"] == 42

    # Overwrite allowed with --force
    rc_force = panorama.main([
        "select",
        "--csv", str(csv_path),
        "--out", str(out_a),
        "--seed", "99",
        "--n-pdac", "1",
        "--n-controls", "1",
        "--n-nih", "1",
        "--force",
    ])
    assert rc_force == 0
    assert json.loads(out_a.read_text(encoding="utf-8"))["seed"] == 99


def test_compute_auroc_ties_perfect_and_inverted() -> None:
    assert panorama.compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0)
    assert panorama.compute_auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0)
    # Ties: pos=[1.0, 2.0], neg=[1.0, 0.0] -> (0.5 + 1.0 + 1.0 + 1.0) / 4 = 0.875
    assert panorama.compute_auroc([1, 1, 0, 0], [1.0, 2.0, 1.0, 0.0]) == pytest.approx(0.875)
    assert panorama.compute_auroc([1, 1], [0.5, 0.7]) is None


def test_sensitivity_at_specificity_hand_made_example() -> None:
    # 20 controls with scores 0, 1, ..., 19:
    # threshold 17.0 (score > 17.0) gives 18/20 = 0.90 specificity
    # threshold 18.0 (score > 18.0) gives 19/20 = 0.95 specificity
    neg_scores = [float(i) for i in range(20)]
    pos_scores = [16.5, 17.5, 18.5, 25.0]

    res_90 = panorama.sensitivity_at_specificity(pos_scores, neg_scores, 0.90)
    assert res_90["threshold"] == pytest.approx(17.0)
    assert res_90["actual_specificity"] == pytest.approx(0.90)
    assert res_90["sensitivity"] == pytest.approx(3.0 / 4.0)

    res_95 = panorama.sensitivity_at_specificity(pos_scores, neg_scores, 0.95)
    assert res_95["threshold"] == pytest.approx(18.0)
    assert res_95["actual_specificity"] == pytest.approx(0.95)
    assert res_95["sensitivity"] == pytest.approx(2.0 / 4.0)

    # All-zero controls edge case
    zero_res = panorama.sensitivity_at_specificity([0.0, 0.5, 1.0], [0.0] * 10, 0.90)
    assert zero_res["threshold"] == pytest.approx(0.0)
    assert zero_res["actual_specificity"] == pytest.approx(1.0)
    assert zero_res["sensitivity"] == pytest.approx(2.0 / 3.0)


def test_fetch_monkeypatched_lps_reorientation_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure disk check passes cleanly regardless of host drive state
    monkeypatch.setattr(
        panorama.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=20 * 1024**3, free=80 * 1024**3),
    )

    selection = {
        "repo_id": "MedOtter/PANORAMA",
        "seed": 42,
        "cases": [
            {
                "group": "pdac_gold",
                "pid": "100002",
                "sid": "100002_00001",
                "level": "pathology",
                "annotation_tier": "manual",
            },
            {
                "group": "controls",
                "pid": "100000",
                "sid": "100000_00001",
                "level": "radiology",
                "annotation_tier": "automatic",
            },
        ],
    }
    sel_path = tmp_path / "selection.json"
    sel_path.write_text(json.dumps(selection), encoding="utf-8")

    # Build tiny asymmetric LPS volumes (z=4, y=5, x=6)
    img_arr = np.full((4, 5, 6), -100.0, dtype=np.float32)
    img_arr[1, 0, 1] = 240.0  # bright lesion marker -> 1.0 after windowing
    lbl_arr = np.zeros((4, 5, 6), dtype=np.uint8)
    lbl_arr[1, 0, 1] = 1  # PDAC lesion class 1
    lbl_arr[3, 4, 5] = 2  # non-lesion class 2 should become 0 in binary lesion mask

    def fake_downloader(_repo_id: str, filename: str, local_dir: Path) -> Path:
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename.startswith("images/"):
            sitk_img = sitk.GetImageFromArray(img_arr)
        else:
            sitk_img = sitk.GetImageFromArray(lbl_arr)
        sitk_img.SetSpacing((1.0, 1.0, 2.5))
        assert (
            sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
                sitk_img.GetDirection()
            )
            == "LPS"
        )
        sitk.WriteImage(sitk_img, str(target))
        return target

    cache_dir = tmp_path / "cache"
    rc = panorama.run_fetch(
        selection_path=sel_path,
        cache_dir=cache_dir,
        repo_id="MedOtter/PANORAMA",
        downloader=fake_downloader,
    )
    assert rc == 0

    # Raw folder contents must be deleted after each case
    raw_dir = cache_dir / "raw"
    assert not any(raw_dir.iterdir()) if raw_dir.exists() else True

    pdac_npz = cache_dir / "processed" / "pdac_gold_100002_00001.npz"
    ctrl_npz = cache_dir / "processed" / "controls_100000_00001.npz"
    assert pdac_npz.is_file()
    assert ctrl_npz.is_file()

    with np.load(pdac_npz) as data:
        proc_img = data["image"]
        proc_lbl = data["label"]
        assert proc_img.dtype == np.float16
        assert proc_lbl.dtype == np.uint8
        assert set(np.unique(proc_lbl).tolist()).issubset({0, 1})
        # Brightest voxel in RAS image must align with the single positive lesion voxel
        lesion_coords = np.argwhere(proc_lbl == 1)
        assert len(lesion_coords) == 1
        lz, ly, lx = lesion_coords[0]
        assert float(proc_img[lz, ly, lx]) == pytest.approx(1.0, abs=1e-3)

    with np.load(ctrl_npz) as data:
        assert np.count_nonzero(data["label"]) == 0


def test_fetch_stops_when_free_disk_below_10gb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        panorama.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=95 * 1024**3, free=5 * 1024**3),
    )
    sel_path = tmp_path / "sel.json"
    sel_path.write_text(
        json.dumps({
            "cases": [{
                "group": "controls",
                "pid": "100000",
                "sid": "100000_00001",
            }]
        }),
        encoding="utf-8",
    )
    called = False

    def should_not_run(*_args, **_kwargs) -> Path:
        nonlocal called
        called = True
        return tmp_path / "unused"

    rc = panorama.run_fetch(
        selection_path=sel_path,
        cache_dir=tmp_path / "cache",
        downloader=should_not_run,
    )
    assert rc == 1
    assert not called


def test_evaluate_end_to_end_tiny_model_and_three_cases(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "tiny_seg_best.pt"
    model = build_unet(channels=(4, 8, 16), strides=(2, 2), num_res_units=1)
    save_checkpoint(
        ckpt_path,
        {
            "model": model.state_dict(),
            "iteration": 100,
            "args": {
                "channels": [4, 8, 16],
                "strides": [2, 2],
                "num_res_units": 1,
            },
        },
    )

    cache_dir = tmp_path / "cache"
    processed_dir = cache_dir / "processed"
    processed_dir.mkdir(parents=True)

    rng = np.random.default_rng(7)
    shape = (12, 20, 20)
    cases = [
        {
            "group": "pdac_gold",
            "pid": "100002",
            "sid": "100002_00001",
            "level": "pathology",
            "annotation_tier": "manual",
        },
        {
            "group": "controls",
            "pid": "100000",
            "sid": "100000_00001",
            "level": "radiology",
            "annotation_tier": "automatic",
        },
        {
            "group": "nih",
            "pid": "300001",
            "sid": "300001_00001",
            "level": "NIH_dataset",
            "annotation_tier": "automatic",
        },
    ]

    for case in cases:
        img = rng.uniform(0.0, 1.0, size=shape).astype(np.float16)
        lbl = np.zeros(shape, dtype=np.uint8)
        if case["group"] == "pdac_gold":
            lbl[4:8, 6:12, 6:12] = 1
        stem = panorama.study_stem(case["pid"], case["sid"])
        np.savez_compressed(processed_dir / f"{case['group']}_{stem}.npz", image=img, label=lbl)

    sel_path = tmp_path / "selection.json"
    sel_path.write_text(json.dumps({"seed": 42, "cases": cases}), encoding="utf-8")

    out_dir = tmp_path / "eval_out"
    rc = panorama.main([
        "evaluate",
        "--cache-dir", str(cache_dir),
        "--selection", str(sel_path),
        "--checkpoint", str(ckpt_path),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--patch-size", "8", "16", "16",
        "--seed", "42",
        "--n-boot", "20",
        "--save-overlays", "1",
    ])
    assert rc == 0

    csv_path = out_dir / "per_case.csv"
    summary_json_path = out_dir / "summary.json"
    summary_md_path = out_dir / "summary.md"
    assert csv_path.is_file()
    assert summary_json_path.is_file()
    assert summary_md_path.is_file()

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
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
    ]
    assert len(rows) == 4  # header + 3 cases

    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    assert summary["checkpoint"] == "tiny_seg_best.pt"
    assert len(summary["selection_sha256"]) == 64
    assert summary["cases_requested"] == 3
    assert summary["cases_evaluated"] == 3
    assert summary["failed_cases"] == []
    assert summary["seed"] == 42
    assert "pancreas_not_found" in summary
    assert "pdac_vs_all_controls" in summary["auroc"]
    assert "pdac_vs_dutch_controls" in summary["auroc"]
    assert "pdac_vs_nih" in summary["auroc"]
    assert "spec_0.90" in summary["sensitivity_at_specificity"]
    assert "spec_0.95" in summary["sensitivity_at_specificity"]

    md_text = summary_md_path.read_text(encoding="utf-8")
    assert "automatic" in md_text.lower()
    assert "frozen" in md_text.lower()
    assert "pancreas not found" in md_text.lower()


def test_evaluate_fpr_threshold_ml_default_and_custom(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "tiny_seg_best.pt"
    model = build_unet(channels=(4, 8, 16), strides=(2, 2), num_res_units=1)
    save_checkpoint(
        ckpt_path,
        {
            "model": model.state_dict(),
            "iteration": 10,
            "args": {
                "channels": [4, 8, 16],
                "strides": [2, 2],
                "num_res_units": 1,
            },
        },
    )

    cache_dir = tmp_path / "cache"
    processed_dir = cache_dir / "processed"
    processed_dir.mkdir(parents=True)

    rng = np.random.default_rng(19)
    shape = (12, 20, 20)
    cases = [
        {
            "group": "pdac_gold",
            "pid": "100002",
            "sid": "100002_00001",
            "level": "pathology",
            "annotation_tier": "manual",
        },
        {
            "group": "controls",
            "pid": "100000",
            "sid": "100000_00001",
            "level": "radiology",
            "annotation_tier": "automatic",
        },
    ]
    for case in cases:
        img = rng.uniform(0.0, 1.0, size=shape).astype(np.float16)
        lbl = np.zeros(shape, dtype=np.uint8)
        if case["group"] == "pdac_gold":
            lbl[4:8, 6:12, 6:12] = 1
        stem = panorama.study_stem(case["pid"], case["sid"])
        np.savez_compressed(processed_dir / f"{case['group']}_{stem}.npz", image=img, label=lbl)

    sel_path = tmp_path / "selection.json"
    sel_path.write_text(json.dumps({"seed": 42, "cases": cases}), encoding="utf-8")

    # Default --fpr-threshold-ml
    out_default = tmp_path / "eval_default"
    rc_def = panorama.main([
        "evaluate",
        "--cache-dir", str(cache_dir),
        "--selection", str(sel_path),
        "--checkpoint", str(ckpt_path),
        "--out-dir", str(out_default),
        "--device", "cpu",
        "--patch-size", "8", "16", "16",
        "--seed", "42",
        "--n-boot", "10",
        "--save-overlays", "0",
    ])
    assert rc_def == 0
    sum_def = json.loads((out_default / "summary.json").read_text(encoding="utf-8"))
    assert sum_def["fpr_threshold_ml"] == pytest.approx(panorama.PIPELINE_TUMOR_THRESHOLD_ML)
    assert sum_def["fpr_at_pipeline_rule"]["all_controls"]["threshold"] == pytest.approx(
        panorama.PIPELINE_TUMOR_THRESHOLD_ML
    )
    md_def = (out_default / "summary.md").read_text(encoding="utf-8")
    assert "fpr_threshold_ml" not in md_def
    assert "## Control False-Positive Rate at Pipeline Rule (`pred_tumor_ml >= 0.25 mL`)" in md_def

    # Custom --fpr-threshold-ml
    out_custom = tmp_path / "eval_custom"
    rc_cust = panorama.main([
        "evaluate",
        "--cache-dir", str(cache_dir),
        "--selection", str(sel_path),
        "--checkpoint", str(ckpt_path),
        "--out-dir", str(out_custom),
        "--device", "cpu",
        "--patch-size", "8", "16", "16",
        "--seed", "42",
        "--n-boot", "10",
        "--save-overlays", "0",
        "--fpr-threshold-ml", "0.0",
    ])
    assert rc_cust == 0
    sum_cust = json.loads((out_custom / "summary.json").read_text(encoding="utf-8"))
    assert sum_cust["fpr_threshold_ml"] == pytest.approx(0.0)
    assert sum_cust["fpr_at_pipeline_rule"]["all_controls"]["threshold"] == pytest.approx(0.0)
    assert sum_cust["fpr_at_pipeline_rule"]["all_controls"]["fp"] == 1
    md_cust = (out_custom / "summary.md").read_text(encoding="utf-8")
    assert "fpr_threshold_ml" in md_cust
    assert "`pred_tumor_ml >= 0 mL`" in md_cust
