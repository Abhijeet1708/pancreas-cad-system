"""
Synthetic unit and integration tests for PANORAMA v2 pooled data builder (no network).
"""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk

from src.external import panorama_v2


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


def _write_locked_json(path: Path, pids) -> None:
    cases = [
        {
            "group": "pdac_gold",
            "pid": pid,
            "sid": f"{pid}_00001",
            "level": "pathology",
            "annotation_tier": "manual",
        }
        for pid in pids
    ]
    path.write_text(json.dumps({"seed": 42, "cases": cases}), encoding="utf-8")


def _write_msd_splits(path: Path) -> None:
    splits = {
        "seed": 42,
        "train": ["pancreas_001", "pancreas_004"],
        "val": ["pancreas_029"],
        "test": ["pancreas_015", "pancreas_024"],
    }
    path.write_text(json.dumps(splits), encoding="utf-8")


def _build_synthetic_rows():
    return [
        # Locked patient with TWO studies (both must be excluded)
        {
            "PANORAMA_patient_id": "800001",
            "PANORAMA_study_id": "800001_00001",
            "label": "PDAC",
            "level": "pathology",
            "annotation_tier": "manual",
            "lesion_gt_gold": "True",
            "external_source": "",
        },
        {
            "PANORAMA_patient_id": "800001",
            "PANORAMA_study_id": "800001_00002",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        # MSD patient with TWO studies (one MSD row, one non-MSD row: BOTH must be excluded)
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
            "PANORAMA_patient_id": "900001",
            "PANORAMA_study_id": "900001_00002",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        # Automatic-tier PDAC (must be excluded)
        {
            "PANORAMA_patient_id": "100001",
            "PANORAMA_study_id": "100001_00001",
            "label": "PDAC",
            "level": "cytology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        # Eligible pdac_manual: 100002 has 2 studies -> 1 chosen; plus 100003, 100004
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
        # Eligible controls: 200001 has 2 studies -> 1 chosen; plus 200002, 200003, 200004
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
        {
            "PANORAMA_patient_id": "200004",
            "PANORAMA_study_id": "200004_00001",
            "label": "non-PDAC",
            "level": "radiology",
            "annotation_tier": "automatic",
            "lesion_gt_gold": "False",
            "external_source": "",
        },
        # NIH cases: 300001, 300002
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


def test_pool_exclusions_dedup_split_reproducible_and_no_overwrite(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "clinical_information.csv"
    _write_clinical_csv(csv_path, _build_synthetic_rows())

    locked_path = tmp_path / "locked.json"
    _write_locked_json(locked_path, ["800001"])

    msd_splits_path = tmp_path / "msd_splits.json"
    _write_msd_splits(msd_splits_path)

    pool_a = tmp_path / "pool_a.json"
    splits_a = tmp_path / "splits_a.json"
    pool_b = tmp_path / "pool_b.json"
    splits_b = tmp_path / "splits_b.json"

    rc_a = panorama_v2.main([
        "pool",
        "--csv", str(csv_path),
        "--locked", str(locked_path),
        "--msd-splits", str(msd_splits_path),
        "--out", str(pool_a),
        "--splits-out", str(splits_a),
        "--seed", "42",
        "--n-controls", "3",
        "--val-fraction", "0.34",
    ])
    rc_b = panorama_v2.main([
        "pool",
        "--csv", str(csv_path),
        "--locked", str(locked_path),
        "--msd-splits", str(msd_splits_path),
        "--out", str(pool_b),
        "--splits-out", str(splits_b),
        "--seed", "42",
        "--n-controls", "3",
        "--val-fraction", "0.34",
    ])
    assert rc_a == 0
    assert rc_b == 0

    data_a = json.loads(pool_a.read_text(encoding="utf-8"))
    data_b = json.loads(pool_b.read_text(encoding="utf-8"))
    assert data_a["cases"] == data_b["cases"]
    assert data_a["include_nih"] is False
    assert "nih_rest" not in data_a["counts"]["groups"]
    assert len(data_a["locked_selection_sha256"]) == 64

    # Locked patient (2 studies), MSD patient (2 studies), auto PDAC, NIH (2 rows) excluded
    removed = data_a["counts"]["removed"]
    assert removed["locked_patients"] == 2
    assert removed["msd_patients"] == 2
    assert removed["automatic_pdac"] == 1
    assert removed["nih_excluded"] == 2

    cases = data_a["cases"]
    pids = [c["pid"] for c in cases]
    assert len(pids) == len(set(pids))  # one study per patient
    assert all(pid not in {"800001", "900001", "100001", "300001", "300002"} for pid in pids)
    assert all(c["group"] in {"pdac_manual", "controls"} for c in cases)
    assert len(cases) == 6  # 3 pdac_manual + 3 sampled controls

    train_pids = {c["pid"] for c in cases if c["split"] == "train"}
    val_pids = {c["pid"] for c in cases if c["split"] == "val"}
    assert train_pids and val_pids
    assert train_pids.isdisjoint(val_pids)

    for c in cases:
        assert c["case_id"] == f"pano_{c['group']}_{c['sid']}"

    # splits_v2 schema matches docs/splits.json
    sp_a = json.loads(splits_a.read_text(encoding="utf-8"))
    sp_b = json.loads(splits_b.read_text(encoding="utf-8"))
    assert sp_a == sp_b
    assert set(sp_a.keys()) == {"seed", "train", "val", "test"}
    assert sp_a["seed"] == 42
    assert sp_a["test"] == ["pancreas_015", "pancreas_024"]
    assert sp_a["train"][:2] == ["pancreas_001", "pancreas_004"]
    assert sp_a["val"][:1] == ["pancreas_029"]

    # Refuse to overwrite without --force
    rc_refuse = panorama_v2.main([
        "pool",
        "--csv", str(csv_path),
        "--locked", str(locked_path),
        "--msd-splits", str(msd_splits_path),
        "--out", str(pool_a),
        "--splits-out", str(splits_a),
        "--seed", "99",
    ])
    assert rc_refuse == 1
    assert json.loads(pool_a.read_text(encoding="utf-8"))["seed"] == 42

    # Allow overwrite with --force
    rc_force = panorama_v2.main([
        "pool",
        "--csv", str(csv_path),
        "--locked", str(locked_path),
        "--msd-splits", str(msd_splits_path),
        "--out", str(pool_a),
        "--splits-out", str(splits_a),
        "--seed", "99",
        "--force",
    ])
    assert rc_force == 0
    assert json.loads(pool_a.read_text(encoding="utf-8"))["seed"] == 99


def test_pool_include_nih_flag(tmp_path: Path) -> None:
    csv_path = tmp_path / "clinical_information.csv"
    _write_clinical_csv(csv_path, _build_synthetic_rows())

    locked_path = tmp_path / "locked.json"
    _write_locked_json(locked_path, ["800001", "300002"])

    msd_splits_path = tmp_path / "msd_splits.json"
    _write_msd_splits(msd_splits_path)

    pool_off = tmp_path / "pool_off.json"
    splits_off = tmp_path / "splits_off.json"
    rc_off = panorama_v2.main([
        "pool",
        "--csv", str(csv_path),
        "--locked", str(locked_path),
        "--msd-splits", str(msd_splits_path),
        "--out", str(pool_off),
        "--splits-out", str(splits_off),
        "--n-controls", "3",
    ])
    assert rc_off == 0
    data_off = json.loads(pool_off.read_text(encoding="utf-8"))
    assert data_off["include_nih"] is False
    assert "nih_rest" not in data_off["counts"]["groups"]
    assert all(c["group"] != "nih_rest" for c in data_off["cases"])

    pool_on = tmp_path / "pool_on.json"
    splits_on = tmp_path / "splits_on.json"
    rc_on = panorama_v2.main([
        "pool",
        "--csv", str(csv_path),
        "--locked", str(locked_path),
        "--msd-splits", str(msd_splits_path),
        "--out", str(pool_on),
        "--splits-out", str(splits_on),
        "--n-controls", "3",
        "--include-nih",
    ])
    assert rc_on == 0
    data_on = json.loads(pool_on.read_text(encoding="utf-8"))
    assert data_on["include_nih"] is True
    assert data_on["counts"]["groups"]["nih_rest"]["selected"] == 1
    nih_cases = [c for c in data_on["cases"] if c["group"] == "nih_rest"]
    assert len(nih_cases) == 1
    assert nih_cases[0]["pid"] == "300001"  # 300002 was locked


def test_map_labels_pdac_and_controls() -> None:
    raw = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.uint8)

    pdac_mapped = panorama_v2.map_labels(raw, "pdac_manual")
    assert pdac_mapped.dtype == np.uint8
    np.testing.assert_array_equal(pdac_mapped, np.array([0, 2, 0, 0, 1, 1, 0], dtype=np.uint8))

    for ctrl_group in ("controls", "nih_rest"):
        ctrl_mapped = panorama_v2.map_labels(raw, ctrl_group)
        assert ctrl_mapped.dtype == np.uint8
        np.testing.assert_array_equal(
            ctrl_mapped, np.array([0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)
        )
        assert 2 not in ctrl_mapped

    with pytest.raises(ValueError, match="Unknown group"):
        panorama_v2.map_labels(raw, "invalid_group")


def test_fetch_monkeypatched_lps_reorientation_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        panorama_v2.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=20 * 1024**3, free=80 * 1024**3),
    )

    pool = {
        "cases": [
            {
                "group": "pdac_manual",
                "pid": "100002",
                "sid": "100002_00001",
                "split": "train",
                "case_id": "pano_pdac_manual_100002_00001",
            },
            {
                "group": "controls",
                "pid": "200001",
                "sid": "200001_00001",
                "split": "train",
                "case_id": "pano_controls_200001_00001",
            },
            {
                "group": "nih_rest",
                "pid": "300001",
                "sid": "300001_00001",
                "split": "val",
                "case_id": "pano_nih_rest_300001_00001",
            },
        ]
    }
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool), encoding="utf-8")

    # Tiny asymmetric LPS volumes with >= 2000 pancreas voxels: (12, 20, 20)
    img_arr = np.full((12, 20, 20), -100.0, dtype=np.float32)
    img_arr[2, 3, 4] = 240.0  # bright lesion marker -> 1.0 after windowing

    pdac_lbl = np.zeros((12, 20, 20), dtype=np.uint8)
    pdac_lbl[1:11, 2:18, 2:18] = 4  # 10*16*16 = 2560 parenchyma voxels
    pdac_lbl[2, 3, 4] = 1  # single PDAC lesion voxel
    pdac_lbl[0, 0, 0] = 2  # vein -> must map to 0
    pdac_lbl[0, 0, 1] = 6  # CBD -> must map to 0

    ctrl_lbl = np.zeros((12, 20, 20), dtype=np.uint8)
    ctrl_lbl[1:11, 2:18, 2:18] = 4
    ctrl_lbl[2, 3, 4] = 1  # raw class 1 in automatic control -> must map to 1, never 2
    ctrl_lbl[2, 3, 5] = 5  # pancreatic duct -> 1

    requested_paths = []

    def fake_downloader(_repo_id: str, filename: str, local_dir: Path) -> Path:
        requested_paths.append(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename.startswith("images/"):
            sitk_img = sitk.GetImageFromArray(img_arr)
        elif filename.startswith("labels/manual/"):
            sitk_img = sitk.GetImageFromArray(pdac_lbl)
        else:
            sitk_img = sitk.GetImageFromArray(ctrl_lbl)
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
    rc = panorama_v2.run_fetch(
        pool_path=pool_path,
        cache_dir=cache_dir,
        repo_id="MedOtter/PANORAMA",
        downloader=fake_downloader,
    )
    assert rc == 0
    assert "labels/manual/100002_00001.nii.gz" in requested_paths
    assert "labels/automatic/200001_00001.nii.gz" in requested_paths
    assert "labels/automatic/300001_00001.nii.gz" in requested_paths

    raw_dir = cache_dir / "raw"
    assert not any(raw_dir.iterdir()) if raw_dir.exists() else True

    pdac_npz = cache_dir / "processed" / "pano_pdac_manual_100002_00001.npz"
    ctrl_npz = cache_dir / "processed" / "pano_controls_200001_00001.npz"
    nih_npz = cache_dir / "processed" / "pano_nih_rest_300001_00001.npz"
    assert pdac_npz.is_file()
    assert ctrl_npz.is_file()
    assert nih_npz.is_file()

    with np.load(pdac_npz) as data:
        proc_img = data["image"]
        proc_lbl = data["label"]
        assert proc_img.dtype == np.float16
        assert proc_lbl.dtype == np.uint8
        assert set(np.unique(proc_lbl).tolist()) == {0, 1, 2}
        lesion_coords = np.argwhere(proc_lbl == 2)
        assert len(lesion_coords) == 1
        lz, ly, lx = lesion_coords[0]
        assert float(proc_img[lz, ly, lx]) == pytest.approx(1.0, abs=1e-3)

    for non_pdac_npz in (ctrl_npz, nih_npz):
        with np.load(non_pdac_npz) as data:
            proc_lbl = data["label"]
            assert proc_lbl.dtype == np.uint8
            assert 2 not in proc_lbl
            assert np.count_nonzero(proc_lbl == 1) == 2560


def test_fetch_excludes_vanished_lesion_and_tiny_pancreas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        panorama_v2.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=20 * 1024**3, free=80 * 1024**3),
    )

    pool = {
        "cases": [
            {
                "group": "pdac_manual",
                "pid": "100010",
                "sid": "100010_00001",
                "split": "train",
                "case_id": "pano_pdac_manual_100010_00001",
            },
            {
                "group": "controls",
                "pid": "200010",
                "sid": "200010_00001",
                "split": "train",
                "case_id": "pano_controls_200010_00001",
            },
            {
                "group": "pdac_manual",
                "pid": "100011",
                "sid": "100011_00001",
                "split": "train",
                "case_id": "pano_pdac_manual_100011_00001",
            },
        ]
    }
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool), encoding="utf-8")

    # Vanished lesion case: fine spacing (0.25, 0.25, 0.5), size (10, 160, 160).
    # Resampled to (1.0, 1.0, 2.5) -> shape (2, 40, 40) = 3200 voxels. Nearest neighbor
    # skips single-voxel lesion at (1, 1, 1) while preserving large parenchyma block.
    vanished_img = np.zeros((10, 160, 160), dtype=np.float32)
    vanished_lbl = np.zeros((10, 160, 160), dtype=np.uint8)
    vanished_lbl[:, 4:156, 4:156] = 4  # resampled >= 2000 pancreas voxels
    vanished_lbl[1, 1, 1] = 1  # outside resampled grid points -> vanishes to 0 voxels

    tiny_img = np.zeros((12, 20, 20), dtype=np.float32)
    tiny_lbl = np.zeros((12, 20, 20), dtype=np.uint8)
    tiny_lbl[2:5, 2:7, 2:7] = 4  # 75 voxels (< 2000)

    small_pdac_img = np.zeros((12, 20, 20), dtype=np.float32)
    small_pdac_lbl = np.zeros((12, 20, 20), dtype=np.uint8)
    small_pdac_lbl[1:11, 2:18, 2:18] = 4  # 2560 voxels
    small_pdac_lbl[2, 2:7, 2] = 1  # 5 lesion voxels (< 20, > 0)

    def fake_downloader(_repo_id: str, filename: str, local_dir: Path) -> Path:
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if "100010" in filename:
            arr = vanished_img if filename.startswith("images/") else vanished_lbl
            spacing = (0.25, 0.25, 0.5)
        elif "200010" in filename:
            arr = tiny_img if filename.startswith("images/") else tiny_lbl
            spacing = (1.0, 1.0, 2.5)
        else:
            arr = small_pdac_img if filename.startswith("images/") else small_pdac_lbl
            spacing = (1.0, 1.0, 2.5)
        sitk_img = sitk.GetImageFromArray(arr)
        sitk_img.SetSpacing(spacing)
        sitk.WriteImage(sitk_img, str(target))
        return target

    cache_dir = tmp_path / "cache"
    rc = panorama_v2.run_fetch(
        pool_path=pool_path,
        cache_dir=cache_dir,
        downloader=fake_downloader,
    )
    assert rc == 0

    failed = json.loads((cache_dir / "failed.json").read_text(encoding="utf-8"))
    assert failed == []

    excluded = json.loads((cache_dir / "excluded.json").read_text(encoding="utf-8"))
    excl_map = {e["case_id"]: e for e in excluded}
    assert set(excl_map.keys()) == {
        "pano_pdac_manual_100010_00001",
        "pano_controls_200010_00001",
    }
    assert excl_map["pano_pdac_manual_100010_00001"]["lesion_voxels"] == 0
    assert excl_map["pano_pdac_manual_100010_00001"]["pancreas_voxels"] >= 2000
    assert "zero_lesion_voxels" in excl_map["pano_pdac_manual_100010_00001"]["reason"]

    assert excl_map["pano_controls_200010_00001"]["pancreas_voxels"] == 75
    assert "pancreas_below_2000_voxels" in excl_map["pano_controls_200010_00001"]["reason"]

    assert not (cache_dir / "processed" / "pano_pdac_manual_100010_00001.npz").exists()
    assert not (cache_dir / "processed" / "pano_controls_200010_00001.npz").exists()
    assert (cache_dir / "processed" / "pano_pdac_manual_100011_00001.npz").is_file()

    out_text = capsys.readouterr().out
    assert "pano_pdac_manual_100010_00001: 0 voxels" in out_text
    assert "pano_pdac_manual_100011_00001: 5 voxels" in out_text


def test_fetch_stops_when_free_disk_below_10gb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        panorama_v2.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=95 * 1024**3, free=5 * 1024**3),
    )
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(
        json.dumps({
            "cases": [{
                "group": "controls",
                "pid": "200001",
                "sid": "200001_00001",
                "split": "train",
                "case_id": "pano_controls_200001_00001",
            }]
        }),
        encoding="utf-8",
    )
    called = False

    def should_not_run(*_args, **_kwargs) -> Path:
        nonlocal called
        called = True
        return tmp_path / "unused"

    rc = panorama_v2.run_fetch(
        pool_path=pool_path,
        cache_dir=tmp_path / "cache",
        downloader=should_not_run,
    )
    assert rc == 1
    assert not called


def test_verify_accepts_excluded_and_detects_corrupted_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool = {
        "cases": [
            {
                "group": "pdac_manual",
                "pid": "100002",
                "sid": "100002_00001",
                "split": "train",
                "case_id": "pano_pdac_manual_100002_00001",
            },
            {
                "group": "controls",
                "pid": "200001",
                "sid": "200001_00001",
                "split": "train",
                "case_id": "pano_controls_200001_00001",
            },
            {
                "group": "controls",
                "pid": "200002",
                "sid": "200002_00001",
                "split": "val",
                "case_id": "pano_controls_200002_00001",
            },
        ]
    }
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool), encoding="utf-8")

    cache_dir = tmp_path / "cache"
    proc_dir = cache_dir / "processed"
    proc_dir.mkdir(parents=True)

    shape = (12, 20, 20)
    img = np.zeros(shape, dtype=np.float16)

    lbl_pdac = np.zeros(shape, dtype=np.uint8)
    lbl_pdac[1:11, 2:18, 2:18] = 1
    lbl_pdac[4:6, 6:10, 6:10] = 2
    np.savez_compressed(
        proc_dir / "pano_pdac_manual_100002_00001.npz",
        image=img,
        label=lbl_pdac,
    )

    lbl_ctrl = np.zeros(shape, dtype=np.uint8)
    lbl_ctrl[1:11, 2:18, 2:18] = 1
    np.savez_compressed(
        proc_dir / "pano_controls_200001_00001.npz",
        image=img,
        label=lbl_ctrl,
    )

    # 200002 is excluded (missing .npz is expected)
    excluded = [{
        "case_id": "pano_controls_200002_00001",
        "group": "controls",
        "reason": "pancreas_below_2000_voxels",
        "pancreas_voxels": 100,
        "lesion_voxels": 0,
    }]
    (cache_dir / "excluded.json").write_text(json.dumps(excluded), encoding="utf-8")

    rc_ok = panorama_v2.main([
        "verify",
        "--pool", str(pool_path),
        "--cache-dir", str(cache_dir),
    ])
    assert rc_ok == 0
    verify_ok = json.loads((cache_dir / "verify.json").read_text(encoding="utf-8"))
    assert verify_ok["passed"] == 2
    assert verify_ok["excluded"] == 1
    assert verify_ok["failed"] == 0
    assert verify_ok["excluded_by_group_and_reason"] == {
        "controls": {"pancreas_below_2000_voxels": 1}
    }
    out_text = capsys.readouterr().out
    assert "controls / pancreas_below_2000_voxels: 1" in out_text

    # Corrupt control file with invalid label value 3 -> verify must fail
    bad_lbl = lbl_ctrl.copy()
    bad_lbl[0, 0, 0] = 3
    np.savez_compressed(
        proc_dir / "pano_controls_200001_00001.npz",
        image=img,
        label=bad_lbl,
    )
    rc_bad_val = panorama_v2.run_verify(pool_path=pool_path, cache_dir=cache_dir)
    assert rc_bad_val == 1

    # Corrupt npz bytes -> verify must fail
    (proc_dir / "pano_controls_200001_00001.npz").write_bytes(b"not-a-zip")
    rc_corrupt = panorama_v2.run_verify(pool_path=pool_path, cache_dir=cache_dir)
    assert rc_corrupt == 1

    # Missing non-excluded file -> verify must fail
    (proc_dir / "pano_controls_200001_00001.npz").unlink()
    rc_missing = panorama_v2.run_verify(pool_path=pool_path, cache_dir=cache_dir)
    assert rc_missing == 1


def _write_fake_npz(path: Path, tag: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((4, 4, 4), float(tag) / 10.0, dtype=np.float16)
    lbl = np.zeros((4, 4, 4), dtype=np.uint8)
    np.savez_compressed(path, image=img, label=lbl)


def test_assemble_links_copies_drops_excluded_and_fails_on_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msd_root = tmp_path / "msd_processed"
    pano_cache = tmp_path / "pano_cache"
    pano_root = pano_cache / "processed"
    out_dir = tmp_path / "assembled"

    _write_fake_npz(msd_root / "pancreas_001.npz", 1)
    _write_fake_npz(msd_root / "pancreas_029.npz", 2)
    _write_fake_npz(msd_root / "pancreas_015.npz", 3)
    _write_fake_npz(pano_root / "pano_pdac_manual_100002_00001.npz", 4)
    _write_fake_npz(pano_root / "pano_controls_200001_00001.npz", 5)

    excluded = [{
        "case_id": "pano_pdac_manual_100010_00001",
        "group": "pdac_manual",
        "reason": "zero_lesion_voxels",
        "pancreas_voxels": 3000,
        "lesion_voxels": 0,
    }]
    (pano_cache / "excluded.json").write_text(json.dumps(excluded), encoding="utf-8")

    locked_path = tmp_path / "locked.json"
    _write_locked_json(locked_path, ["800001"])

    splits_v2_path = tmp_path / "splits_v2.json"
    splits_v2 = {
        "seed": 42,
        "train": [
            "pancreas_001",
            "pano_pdac_manual_100002_00001",
            "pano_pdac_manual_100010_00001",
        ],
        "val": [
            "pancreas_029",
            "pano_controls_200001_00001",
        ],
        "test": ["pancreas_015"],
    }
    splits_v2_path.write_text(json.dumps(splits_v2), encoding="utf-8")

    # Pre-populate one output file to confirm assemble never overwrites existing files
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "pancreas_001.npz"
    sentinel.write_bytes(b"keep-existing")

    splits_final = tmp_path / "splits_v2_final.json"
    rc = panorama_v2.main([
        "assemble",
        "--splits", str(splits_v2_path),
        "--msd-root", str(msd_root),
        "--panorama-root", str(pano_root),
        "--out", str(out_dir),
        "--splits-final", str(splits_final),
        "--locked", str(locked_path),
    ])
    assert rc == 0

    assert sentinel.read_bytes() == b"keep-existing"
    for cid in (
        "pancreas_029",
        "pancreas_015",
        "pano_pdac_manual_100002_00001",
        "pano_controls_200001_00001",
    ):
        assert (out_dir / f"{cid}.npz").is_file()
    assert not (out_dir / "pano_pdac_manual_100010_00001.npz").exists()

    final_data = json.loads(splits_final.read_text(encoding="utf-8"))
    assert final_data == {
        "seed": 42,
        "train": ["pancreas_001", "pano_pdac_manual_100002_00001"],
        "val": ["pancreas_029", "pano_controls_200001_00001"],
        "test": ["pancreas_015"],
        "dropped": ["pano_pdac_manual_100010_00001"],
    }

    # Refuse to overwrite splits_final without --force
    rc_refuse = panorama_v2.run_assemble(
        splits_path=splits_v2_path,
        msd_root=msd_root,
        panorama_root=pano_root,
        out_dir=out_dir,
        splits_final_path=splits_final,
        locked_path=locked_path,
        force=False,
    )
    assert rc_refuse == 1

    # Test shutil.copy2 fallback when os.link fails
    out_copy = tmp_path / "assembled_copy"

    def fail_link(_src, _dst):
        raise OSError("cross-device link not permitted")

    monkeypatch.setattr(panorama_v2.os, "link", fail_link)
    rc_copy = panorama_v2.run_assemble(
        splits_path=splits_v2_path,
        msd_root=msd_root,
        panorama_root=pano_root,
        out_dir=out_copy,
        splits_final_path=splits_final,
        locked_path=locked_path,
        force=True,
    )
    assert rc_copy == 0
    assert (out_copy / "pancreas_001.npz").is_file()
    assert (out_copy / "pano_controls_200001_00001.npz").is_file()

    # Locked patient leakage triggers AssertionError
    leaked_splits = tmp_path / "leaked_splits.json"
    leaked_splits.write_text(
        json.dumps({
            "seed": 42,
            "train": ["pano_pdac_manual_800001_00001"],
            "val": [],
            "test": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="locked patient"):
        panorama_v2.run_assemble(
            splits_path=leaked_splits,
            msd_root=msd_root,
            panorama_root=pano_root,
            out_dir=tmp_path / "out_leaked",
            splits_final_path=tmp_path / "final_leaked.json",
            locked_path=locked_path,
        )

    # Missing source file aborts with FileNotFoundError
    missing_splits = tmp_path / "missing_splits.json"
    missing_splits.write_text(
        json.dumps({
            "seed": 42,
            "train": ["pancreas_999"],
            "val": [],
            "test": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="pancreas_999"):
        panorama_v2.run_assemble(
            splits_path=missing_splits,
            msd_root=msd_root,
            panorama_root=pano_root,
            out_dir=tmp_path / "out_missing",
            splits_final_path=tmp_path / "final_missing.json",
            locked_path=locked_path,
        )


def test_geometry_resample_different_z_spacing_and_extent(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Image covers z in [0, 30 * 2.5) = [0, 75) mm; spacing (1.0, 1.0, 2.5)
    img_arr = np.full((30, 20, 20), -100.0, dtype=np.float32)
    img_sitk = sitk.GetImageFromArray(img_arr)
    img_sitk.SetSpacing((1.0, 1.0, 2.5))
    img_sitk.SetOrigin((0.0, 0.0, 0.0))
    img_sitk.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    # Label has coarser z-spacing 4.8 mm and covers only part of image z extent:
    # origin z = 10.0 mm, 10 slices -> z in [10.0, 58.0) mm.
    lbl_arr = np.zeros((10, 20, 20), dtype=np.uint8)
    lbl_arr[:, 2:18, 2:18] = 4  # large parenchyma block (>= 2000 voxels after resample)
    # Place marker lesion (raw class 1) at index (x=9, y=10, z=4) -> array [4, 10, 9]
    lbl_arr[4, 10, 9] = 1
    lbl_sitk = sitk.GetImageFromArray(lbl_arr)
    lbl_sitk.SetSpacing((1.0, 1.0, 4.8))
    lbl_sitk.SetOrigin((0.0, 0.0, 10.0))
    lbl_sitk.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    marker_phys = lbl_sitk.TransformIndexToPhysicalPoint((9, 10, 4))

    img_path = tmp_path / "img.nii.gz"
    lbl_path = tmp_path / "lbl.nii.gz"
    out_path = tmp_path / "out.npz"
    sitk.WriteImage(img_sitk, str(img_path))
    sitk.WriteImage(lbl_sitk, str(lbl_path))

    stats = panorama_v2.preprocess_panorama_v2_case(
        img_path, lbl_path, "pdac_manual", out_path, case_id="case_zdiff"
    )
    assert stats["kept"] == 1
    assert stats["excluded"] == 0
    assert stats["geometry_resampled"] is True
    assert out_path.is_file()

    out_text = capsys.readouterr().out
    assert (
        "Label geometry differs from image; resampled label onto image grid "
        "(case case_zdiff)"
    ) in out_text

    # Reconstruct the output image physical grid to verify lesion physical coordinates
    img_ras = panorama_v2.reorient_to_ras(panorama_v2.load_nifti(img_path))
    img_res = panorama_v2.resample_image(
        img_ras, target_spacing=panorama_v2.TARGET_SPACING, is_label=False
    )

    with np.load(out_path) as data:
        proc_img = data["image"]
        proc_lbl = data["label"]

    assert proc_img.shape == proc_lbl.shape
    lesion_coords = np.argwhere(proc_lbl == 2)
    assert len(lesion_coords) > 0

    lesion_phys_pts = [
        img_res.TransformIndexToPhysicalPoint((int(x), int(y), int(z)))
        for z, y, x in lesion_coords
    ]
    dists = [
        float(np.linalg.norm(np.array(p) - np.array(marker_phys)))
        for p in lesion_phys_pts
    ]
    # Marker physical position (9.0, 10.0, 29.2) maps to nearest image grid voxel
    # (9, 10, 12) at (9.0, 10.0, 30.0) -> distance 0.8 mm (<= half z-spacing 1.25 mm)
    assert min(dists) <= 1.25
    assert (9.0, 10.0, 30.0) in lesion_phys_pts


def test_geometry_resample_same_shape_shifted_origin(tmp_path: Path) -> None:
    shape = (12, 20, 20)
    spacing = (1.0, 1.0, 2.5)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    img_sitk = sitk.GetImageFromArray(np.full(shape, -100.0, dtype=np.float32))
    img_sitk.SetSpacing(spacing)
    img_sitk.SetOrigin((0.0, 0.0, 0.0))
    img_sitk.SetDirection(direction)

    # Same shape, spacing, direction, but label origin shifted by +5 voxels in x (+5.0 mm)
    lbl_arr = np.zeros(shape, dtype=np.uint8)
    lbl_arr[1:11, 2:18, 0:15] = 4  # 10 * 16 * 15 = 2400 voxels inside image after shift
    lbl_arr[4, 8, 5] = 1  # marker at label index (x=5, y=8, z=4) -> image x=10 after +5 shift
    lbl_sitk = sitk.GetImageFromArray(lbl_arr)
    lbl_sitk.SetSpacing(spacing)
    lbl_sitk.SetOrigin((5.0, 0.0, 0.0))
    lbl_sitk.SetDirection(direction)

    img_path = tmp_path / "img.nii.gz"
    lbl_path = tmp_path / "lbl.nii.gz"
    out_path = tmp_path / "out.npz"
    sitk.WriteImage(img_sitk, str(img_path))
    sitk.WriteImage(lbl_sitk, str(lbl_path))

    stats = panorama_v2.preprocess_panorama_v2_case(
        img_path, lbl_path, "pdac_manual", out_path, case_id="case_shifted"
    )
    assert stats["kept"] == 1
    assert stats["geometry_resampled"] is True

    with np.load(out_path) as data:
        proc_lbl = data["label"]

    assert proc_lbl.shape == shape
    lesion_coords = np.argwhere(proc_lbl == 2)
    assert len(lesion_coords) == 1
    # In RAS, x is flipped vs LPS, so check shift magnitude and physical coordinate match
    img_ras = panorama_v2.reorient_to_ras(panorama_v2.load_nifti(img_path))
    lbl_ras = panorama_v2.reorient_to_ras(panorama_v2.load_nifti(lbl_path))
    # Locate raw lesion voxel in RAS label and verify physical coordinate matches output
    raw_lbl_ras = sitk.GetArrayFromImage(lbl_ras)
    rz, ry, rx = np.argwhere(raw_lbl_ras == 1)[0]
    marker_phys_ras = lbl_ras.TransformIndexToPhysicalPoint((int(rx), int(ry), int(rz)))

    img_res = panorama_v2.resample_image(
        img_ras, target_spacing=panorama_v2.TARGET_SPACING, is_label=False
    )
    lz, ly, lx = lesion_coords[0]
    out_phys = img_res.TransformIndexToPhysicalPoint((int(lx), int(ly), int(lz)))
    np.testing.assert_allclose(out_phys, marker_phys_ras, atol=1e-3)
    # Without resampling, the lesion index would have been (rx, ry, rz) on img_ras (5 mm off)
    unaligned_phys = img_res.TransformIndexToPhysicalPoint((int(rx), int(ry), int(rz)))
    assert abs(out_phys[0] - unaligned_phys[0]) == pytest.approx(5.0, abs=1e-3)


def test_geometry_identical_and_within_tol_matches_old_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shape = (12, 20, 20)
    spacing = (1.0, 1.0, 2.5)
    direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    img_arr = np.full(shape, -100.0, dtype=np.float32)
    img_arr[4, 8, 9] = 240.0
    lbl_arr = np.zeros(shape, dtype=np.uint8)
    lbl_arr[1:11, 2:18, 2:18] = 4
    lbl_arr[4, 8, 9] = 1

    img_sitk = sitk.GetImageFromArray(img_arr)
    img_sitk.SetSpacing(spacing)
    img_sitk.SetOrigin((1.0, 2.0, 3.0))
    img_sitk.SetDirection(direction)

    lbl_sitk = sitk.GetImageFromArray(lbl_arr)
    lbl_sitk.SetSpacing(spacing)
    lbl_sitk.SetOrigin((1.0, 2.0, 3.0))
    lbl_sitk.SetDirection(direction)

    img_path = tmp_path / "img.nii.gz"
    lbl_path = tmp_path / "lbl.nii.gz"
    out_path = tmp_path / "out.npz"
    sitk.WriteImage(img_sitk, str(img_path))
    sitk.WriteImage(lbl_sitk, str(lbl_path))

    # Direct old path
    old_img = panorama_v2.reorient_to_ras(panorama_v2.load_nifti(img_path))
    old_lbl = panorama_v2.reorient_to_ras(panorama_v2.load_nifti(lbl_path))
    old_img_res = panorama_v2.resample_image(
        old_img, target_spacing=panorama_v2.TARGET_SPACING, is_label=False
    )
    old_lbl_res = panorama_v2.resample_image(
        old_lbl, target_spacing=panorama_v2.TARGET_SPACING, is_label=True
    )
    old_img_arr = sitk.GetArrayFromImage(old_img_res).astype(np.float32)
    old_img_arr = np.clip(old_img_arr, panorama_v2.WINDOW_MIN, panorama_v2.WINDOW_MAX)
    old_img_arr = (old_img_arr - panorama_v2.WINDOW_MIN) / (
        panorama_v2.WINDOW_MAX - panorama_v2.WINDOW_MIN
    )
    old_img_arr = old_img_arr.astype(np.float16)
    old_lbl_arr = panorama_v2.map_labels(
        sitk.GetArrayFromImage(old_lbl_res), group="pdac_manual"
    )

    stats = panorama_v2.preprocess_panorama_v2_case(
        img_path, lbl_path, "pdac_manual", out_path, case_id="case_ident"
    )
    assert stats["kept"] == 1
    assert stats["geometry_resampled"] is False
    assert "Label geometry differs from image" not in capsys.readouterr().out

    with np.load(out_path) as data:
        np.testing.assert_array_equal(data["image"], old_img_arr)
        np.testing.assert_array_equal(data["label"], old_lbl_arr)

    # Origin differing by 5e-4 (< 1e-3 tolerance) must still be treated as identical
    lbl_tol = sitk.GetImageFromArray(lbl_arr)
    lbl_tol.SetSpacing((1.0, 1.0, 2.5 + 5e-4))
    lbl_tol.SetOrigin((1.0 + 5e-4, 2.0, 3.0))
    lbl_tol.SetDirection(direction)
    lbl_tol_path = tmp_path / "lbl_tol.nii.gz"
    out_tol_path = tmp_path / "out_tol.npz"
    sitk.WriteImage(lbl_tol, str(lbl_tol_path))

    stats_tol = panorama_v2.preprocess_panorama_v2_case(
        img_path, lbl_tol_path, "pdac_manual", out_tol_path, case_id="case_tol"
    )
    assert stats_tol["kept"] == 1
    assert stats_tol["geometry_resampled"] is False
    assert "Label geometry differs from image" not in capsys.readouterr().out


def test_geometry_resample_lesion_outside_image_excluded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        panorama_v2.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(
            total=100 * 1024**3, used=20 * 1024**3, free=80 * 1024**3
        ),
    )

    pool = {
        "cases": [
            {
                "group": "pdac_manual",
                "pid": "100028",
                "sid": "100028_00001",
                "split": "train",
                "case_id": "pano_pdac_manual_100028_00001",
            },
            {
                "group": "controls",
                "pid": "200028",
                "sid": "200028_00001",
                "split": "train",
                "case_id": "pano_controls_200028_00001",
            },
        ]
    }
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool), encoding="utf-8")

    # PDAC image covers z in [0, 30) mm; label extends to z in [0, 60) mm with lesion at z=50 mm
    img_arr = np.zeros((12, 20, 20), dtype=np.float32)
    pdac_lbl = np.zeros((24, 20, 20), dtype=np.uint8)
    pdac_lbl[1:11, 2:18, 2:18] = 4  # pancreas inside image extent
    pdac_lbl[20, 10, 10] = 1  # lesion at z=50 mm, outside image extent [0, 30) mm

    ctrl_lbl = np.zeros((12, 20, 20), dtype=np.uint8)
    ctrl_lbl[1:11, 2:18, 2:18] = 4

    def fake_downloader(_repo_id: str, filename: str, local_dir: Path) -> Path:
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename.startswith("images/"):
            sitk_img = sitk.GetImageFromArray(img_arr)
        elif "100028" in filename:
            sitk_img = sitk.GetImageFromArray(pdac_lbl)
        else:
            sitk_img = sitk.GetImageFromArray(ctrl_lbl)
        sitk_img.SetSpacing((1.0, 1.0, 2.5))
        sitk_img.SetOrigin((0.0, 0.0, 0.0))
        sitk.WriteImage(sitk_img, str(target))
        return target

    cache_dir = tmp_path / "cache"
    rc = panorama_v2.run_fetch(
        pool_path=pool_path,
        cache_dir=cache_dir,
        downloader=fake_downloader,
    )
    assert rc == 0

    failed = json.loads((cache_dir / "failed.json").read_text(encoding="utf-8"))
    assert failed == []

    excluded = json.loads((cache_dir / "excluded.json").read_text(encoding="utf-8"))
    assert len(excluded) == 1
    assert excluded[0]["case_id"] == "pano_pdac_manual_100028_00001"
    assert excluded[0]["reason"] == "lesion_missing_after_geometry_resample"
    assert excluded[0]["lesion_voxels"] == 0
    assert not (cache_dir / "processed" / "pano_pdac_manual_100028_00001.npz").exists()
    assert (cache_dir / "processed" / "pano_controls_200028_00001.npz").is_file()

    geom_resampled_path = cache_dir / "geometry_resampled.json"
    assert geom_resampled_path.is_file()
    geom_resampled = json.loads(geom_resampled_path.read_text(encoding="utf-8"))
    assert geom_resampled == ["pano_pdac_manual_100028_00001"]

    out_text = capsys.readouterr().out
    assert "pdac_manual:" in out_text
    assert "geometry_resampled=1" in out_text
    assert "controls:" in out_text
    assert "geometry_resampled=0" in out_text
    assert "Cases needing geometry resample: 1" in out_text
    assert "  - pano_pdac_manual_100028_00001" in out_text
