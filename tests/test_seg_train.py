"""
Unit and integration tests for segmentation training, dataset, and resume logic.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
monai = pytest.importorskip("monai")

from src.segmentation.checkpoint import load_checkpoint  # noqa: E402
from src.segmentation.data import LABEL_PANCREAS, LABEL_TUMOR  # noqa: E402
from src.segmentation.train import (  # noqa: E402
    PatchDataset,
    filter_ids_by_prefix,
    main,
    select_val_cases,
    validate_with_auroc,
)


def _create_synthetic_case(npz_path: Path, shape=(20, 36, 36)) -> None:
    """Helper to create a synthetic preprocessed CT case."""
    rng = np.random.default_rng(123)
    image = rng.uniform(0.1, 0.9, size=shape).astype(np.float32)
    label = np.zeros(shape, dtype=np.uint8)
    label[5:15, 10:25, 10:25] = LABEL_PANCREAS
    label[8:12, 14:18, 14:18] = LABEL_TUMOR
    np.savez(npz_path, image=image.astype(np.float16), label=label)


def test_select_val_cases_evenly_spaced() -> None:
    """Test select_val_cases picks evenly spaced cases across sorted val ids."""
    val_ids = [f"pancreas_{i:03d}" for i in range(10)]

    # 0 or negative returns all
    assert select_val_cases(val_ids, 0) == sorted(val_ids)
    assert select_val_cases(val_ids, -1) == sorted(val_ids)

    # N >= total returns all
    assert select_val_cases(val_ids, 15) == sorted(val_ids)

    # N = 3 picks indices [0, 4, 9]
    assert select_val_cases(val_ids, 3) == ["pancreas_000", "pancreas_004", "pancreas_009"]

    # N = 4 picks indices [0, 3, 6, 9]
    assert select_val_cases(val_ids, 4) == [
        "pancreas_000",
        "pancreas_003",
        "pancreas_006",
        "pancreas_009",
    ]


def test_patch_dataset_shapes_and_dtypes(tmp_path: Path) -> None:
    """Test PatchDataset item shapes, dtypes, and random replacement sampling."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    case_ids = ["case_001", "case_002"]
    for cid in case_ids:
        _create_synthetic_case(data_dir / f"{cid}.npz")

    patch_size = (16, 32, 32)
    patches_per_case = 2
    dataset = PatchDataset(
        case_ids=case_ids,
        data_root=data_dir,
        patches_per_case=patches_per_case,
        patch_size=patch_size,
        seed=42,
    )

    images, labels = dataset[0]

    assert isinstance(images, torch.Tensor)
    assert isinstance(labels, torch.Tensor)
    assert images.shape == (patches_per_case, 1, 16, 32, 32)
    assert labels.shape == (patches_per_case, 16, 32, 32)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64


def test_train_main_4_iterations_and_resume(tmp_path: Path) -> None:
    """
    Test main for 4 iterations (val-every 2) creates artifacts, and a second run
    with --max-iterations 8 resumes at iteration 4.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "experiment"

    train_ids = ["train_001", "train_002"]
    val_ids = ["val_001", "val_002"]
    for cid in train_ids + val_ids:
        _create_synthetic_case(data_dir / f"{cid}.npz")

    splits_file = tmp_path / "splits.json"
    splits_data = {
        "seed": 42,
        "train": train_ids,
        "val": val_ids,
        "test": ["test_001"],
    }
    splits_file.write_text(json.dumps(splits_data), encoding="utf-8")

    base_args = [
        "--data-root",
        str(data_dir),
        "--splits",
        str(splits_file),
        "--out-dir",
        str(out_dir),
        "--batch-cases",
        "1",
        "--patches-per-case",
        "2",
        "--num-workers",
        "0",
        "--patch-size",
        "16",
        "32",
        "32",
        "--channels",
        "4",
        "8",
        "16",
        "--strides",
        "2",
        "2",
        "--num-res-units",
        "1",
        "--no-amp",
    ]

    # First run: 4 iterations, val-every 2
    exit_code = main(base_args + ["--max-iterations", "4", "--val-every", "2", "--val-cases", "1"])
    assert exit_code == 0

    assert (out_dir / "last.pt").is_file()
    assert (out_dir / "best.pt").is_file()
    assert (out_dir / "metrics.csv").is_file()
    assert (out_dir / "run_config.json").is_file()

    # Verify run_config.json contains plain types and valid configuration
    with open(out_dir / "run_config.json", mode="r", encoding="utf-8") as f:
        config_data = json.load(f)
    assert config_data["max_iterations"] == 4
    assert isinstance(config_data["data_root"], str)

    ckpt_4 = load_checkpoint(out_dir / "last.pt")
    assert ckpt_4["iteration"] == 4
    assert isinstance(ckpt_4["best_metric"], float)
    assert isinstance(ckpt_4["args"]["data_root"], str)
    assert len(ckpt_4["history"]) == 2

    with open(out_dir / "metrics.csv", mode="r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    # Header + 2 iterations (2, 4)
    assert len(rows) == 3
    assert rows[1][0] == "2"
    assert rows[2][0] == "4"

    # Second run: 8 iterations, resumes from 4
    exit_code_resume = main(
        base_args + ["--max-iterations", "8", "--val-every", "2", "--val-cases", "1"]
    )
    assert exit_code_resume == 0

    ckpt_8 = load_checkpoint(out_dir / "last.pt")
    assert ckpt_8["iteration"] == 8
    assert len(ckpt_8["history"]) == 4

    with open(out_dir / "metrics.csv", mode="r", encoding="utf-8") as f:
        rows_after = list(csv.reader(f))
    # Header + 4 iterations (2, 4, 6, 8)
    assert len(rows_after) == 5
    assert [r[0] for r in rows_after[1:]] == ["2", "4", "6", "8"]


def test_train_max_minutes_stops_gracefully_and_saves_last(tmp_path: Path) -> None:
    """Test tiny max-minutes budget terminates gracefully and leaves last.pt."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "timeout_exp"

    train_ids = ["train_001", "train_002"]
    val_ids = ["val_001"]
    for cid in train_ids + val_ids:
        _create_synthetic_case(data_dir / f"{cid}.npz")

    splits_file = tmp_path / "splits.json"
    splits_data = {"seed": 42, "train": train_ids, "val": val_ids, "test": []}
    splits_file.write_text(json.dumps(splits_data), encoding="utf-8")

    args = [
        "--data-root",
        str(data_dir),
        "--splits",
        str(splits_file),
        "--out-dir",
        str(out_dir),
        "--max-iterations",
        "50",
        "--max-minutes",
        "0.00001",
        "--val-every",
        "25",
        "--batch-cases",
        "1",
        "--patches-per-case",
        "1",
        "--num-workers",
        "0",
        "--patch-size",
        "16",
        "32",
        "32",
        "--channels",
        "4",
        "8",
        "16",
        "--strides",
        "2",
        "2",
        "--num-res-units",
        "1",
        "--no-amp",
    ]

    ret = main(args)
    assert ret == 0
    assert (out_dir / "last.pt").is_file()
    ckpt = load_checkpoint(out_dir / "last.pt")
    assert ckpt["iteration"] < 50


def test_training_works_when_test_split_files_missing(tmp_path: Path) -> None:
    """Test that training never attempts to load test split cases."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "no_test_exp"

    train_ids = ["train_001", "train_002"]
    val_ids = ["val_001"]
    for cid in train_ids + val_ids:
        _create_synthetic_case(data_dir / f"{cid}.npz")

    # test case does not exist on disk
    splits_file = tmp_path / "splits.json"
    splits_data = {
        "seed": 42,
        "train": train_ids,
        "val": val_ids,
        "test": ["non_existent_test_case"],
    }
    splits_file.write_text(json.dumps(splits_data), encoding="utf-8")

    args = [
        "--data-root",
        str(data_dir),
        "--splits",
        str(splits_file),
        "--out-dir",
        str(out_dir),
        "--max-iterations",
        "2",
        "--val-every",
        "2",
        "--batch-cases",
        "1",
        "--patches-per-case",
        "1",
        "--num-workers",
        "0",
        "--patch-size",
        "16",
        "32",
        "32",
        "--channels",
        "4",
        "8",
        "16",
        "--strides",
        "2",
        "2",
        "--num-res-units",
        "1",
        "--no-amp",
    ]

    ret = main(args)
    assert ret == 0
    assert (out_dir / "last.pt").is_file()


def _create_synthetic_control_case(npz_path: Path, shape=(20, 36, 36)) -> None:
    """Helper to create a synthetic tumor-free control CT case (no label 2)."""
    rng = np.random.default_rng(456)
    image = rng.uniform(0.1, 0.9, size=shape).astype(np.float32)
    label = np.zeros(shape, dtype=np.uint8)
    label[5:15, 10:25, 10:25] = LABEL_PANCREAS
    np.savez(npz_path, image=image.astype(np.float16), label=label)


def _tiny_train_args(data_dir: Path, splits_file: Path, out_dir: Path):
    return [
        "--data-root",
        str(data_dir),
        "--splits",
        str(splits_file),
        "--out-dir",
        str(out_dir),
        "--batch-cases",
        "1",
        "--patches-per-case",
        "1",
        "--num-workers",
        "0",
        "--patch-size",
        "16",
        "32",
        "32",
        "--channels",
        "4",
        "8",
        "16",
        "--strides",
        "2",
        "2",
        "--num-res-units",
        "1",
        "--no-amp",
    ]


def test_train_selection_metric_auroc_and_resume_mismatch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Train with --selection-metric auroc on 6 tiny val cases (3 tumor, 3 control)
    for 4 iterations, check new CSV columns, log format, checkpoint metadata,
    and verify resume with a different selection metric is refused.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "auroc_exp"

    tumor_val_ids = [f"pano_pdac_manual_{i:03d}" for i in range(1, 4)]
    ctrl_val_ids = [f"pano_controls_{i:03d}" for i in range(1, 4)]
    val_ids = tumor_val_ids + ctrl_val_ids
    train_ids = ["train_t1", "train_c1"]

    for cid in tumor_val_ids + ["train_t1"]:
        _create_synthetic_case(data_dir / f"{cid}.npz")
    for cid in ctrl_val_ids + ["train_c1"]:
        _create_synthetic_control_case(data_dir / f"{cid}.npz")

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps({"seed": 42, "train": train_ids, "val": val_ids, "test": ["missing_test"]}),
        encoding="utf-8",
    )

    args = _tiny_train_args(data_dir, splits_file, out_dir) + [
        "--max-iterations",
        "4",
        "--val-every",
        "2",
        "--selection-metric",
        "auroc",
    ]
    assert main(args) == 0

    captured = capsys.readouterr().out
    assert "AUROC=" in captured
    assert "Pancreas Dice=" in captured
    assert "Tumor Dice (tumor cases)=" in captured
    assert "n_tumor=3" in captured
    assert "n_control=3" in captured
    assert "val_seconds=" in captured

    assert (out_dir / "best.pt").is_file()
    assert (out_dir / "last.pt").is_file()
    config = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    assert config["selection_metric"] == "auroc"

    best_ckpt = load_checkpoint(out_dir / "best.pt")
    assert best_ckpt["selection_metric"] == "auroc"
    assert "best_tiebreaker" in best_ckpt

    with open(out_dir / "metrics.csv", mode="r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    expected_header = [
        "iteration",
        "mean_train_loss",
        "val_pancreas_dice",
        "val_tumor_dice",
        "score",
        "lr",
        "elapsed_minutes",
        "val_auroc",
        "val_tumor_dice_tumor_cases",
        "n_tumor",
        "n_control",
    ]
    assert rows[0] == expected_header
    assert "val_seconds" not in rows[0]
    assert len(rows) == 3  # header + iters 2 and 4
    assert rows[1][9] == "3"
    assert rows[1][10] == "3"

    # Resume with different selection metric must be refused
    mismatch_args = _tiny_train_args(data_dir, splits_file, out_dir) + [
        "--max-iterations",
        "6",
        "--val-every",
        "2",
        "--selection-metric",
        "score",
        "--resume-from",
        str(out_dir / "last.pt"),
    ]
    with pytest.raises(ValueError, match="selection_metric"):
        main(mismatch_args)


def test_validate_with_auroc_excludes_controls_from_tumor_dice(tmp_path: Path) -> None:
    """Controls (where empty==empty gives Dice 1.0) must be excluded from tumor-case Dice mean."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _create_synthetic_case(data_dir / "t1.npz")
    _create_synthetic_control_case(data_dir / "c1.npz")

    class _AllBackgroundModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, _, z, y, w = x.shape
            logits = torch.zeros((b, 3, z, y, w), dtype=x.dtype, device=x.device)
            logits[:, 0] = 5.0
            return logits

    res = validate_with_auroc(
        model=_AllBackgroundModel(),
        val_ids=["t1", "c1"],
        data_root=data_dir,
        patch_size=(16, 32, 32),
        device=torch.device("cpu"),
    )
    assert res["n_tumor"] == 1
    assert res["n_control"] == 1
    # On control c1, pred tumor is empty and GT tumor is empty -> Dice 1.0.
    # On tumor t1, pred tumor is empty and GT tumor is non-empty -> Dice 0.0.
    assert res["tumor_dice"] == pytest.approx(0.5)
    assert res["tumor_dice_tumor_cases"] == pytest.approx(0.0)
    assert res["val_auroc"] == pytest.approx(0.5)


def test_train_auroc_single_class_aborts_before_training(tmp_path: Path) -> None:
    """In --selection-metric auroc mode, single-class val must raise ValueError immediately."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "single_class_exp"

    _create_synthetic_case(data_dir / "train_t1.npz")
    _create_synthetic_control_case(data_dir / "val_c1.npz")
    _create_synthetic_control_case(data_dir / "val_c2.npz")

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps({"seed": 42, "train": ["train_t1"], "val": ["val_c1", "val_c2"], "test": []}),
        encoding="utf-8",
    )

    args = _tiny_train_args(data_dir, splits_file, out_dir) + [
        "--max-iterations",
        "2",
        "--val-every",
        "2",
        "--selection-metric",
        "auroc",
    ]
    with pytest.raises(ValueError, match="both tumor cases and tumor-free controls"):
        main(args)
    assert not (out_dir / "last.pt").exists()
    assert not (out_dir / "best.pt").exists()


def test_train_id_prefix_filters_train_and_val(tmp_path: Path) -> None:
    """--id-prefix keeps only matching train and val IDs."""
    assert filter_ids_by_prefix(
        ["pancreas_001", "pano_pdac_manual_1", "pano_controls_1"],
        None,
    ) == ["pancreas_001", "pano_pdac_manual_1", "pano_controls_1"]
    assert filter_ids_by_prefix(
        ["pancreas_001", "pano_pdac_manual_1", "pano_controls_1"],
        ["pano_pdac_manual_", "pano_controls_"],
    ) == ["pano_pdac_manual_1", "pano_controls_1"]

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "prefix_exp"

    _create_synthetic_case(data_dir / "pano_pdac_manual_t1.npz")
    _create_synthetic_control_case(data_dir / "pano_controls_c1.npz")
    _create_synthetic_case(data_dir / "pano_pdac_manual_v1.npz")
    _create_synthetic_control_case(data_dir / "pano_controls_v2.npz")

    # pancreas_* files intentionally do NOT exist; if not filtered, training will fail
    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps({
            "seed": 42,
            "train": ["pancreas_missing_1", "pano_pdac_manual_t1", "pano_controls_c1"],
            "val": ["pancreas_missing_2", "pano_pdac_manual_v1", "pano_controls_v2"],
            "test": ["pancreas_missing_test"],
        }),
        encoding="utf-8",
    )

    args = _tiny_train_args(data_dir, splits_file, out_dir) + [
        "--max-iterations",
        "2",
        "--val-every",
        "2",
        "--id-prefix",
        "pano_pdac_manual_",
        "--id-prefix",
        "pano_controls_",
    ]
    assert main(args) == 0
    assert (out_dir / "best.pt").is_file()
