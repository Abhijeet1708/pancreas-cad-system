"""
Synthetic unit and integration tests for validation-only threshold calibration.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
monai = pytest.importorskip("monai")

from src.segmentation.checkpoint import save_checkpoint  # noqa: E402
from src.segmentation.data import LABEL_PANCREAS, LABEL_TUMOR  # noqa: E402
from src.segmentation.model import build_unet  # noqa: E402
from src.segmentation.val_threshold import main, run_val_threshold  # noqa: E402


def _make_tiny_checkpoint(ckpt_path: Path, iteration: int = 12) -> None:
    model = build_unet(channels=(4, 8, 16), strides=(2, 2), num_res_units=1)
    save_checkpoint(
        ckpt_path,
        {
            "model": model.state_dict(),
            "iteration": iteration,
            "args": {
                "channels": [4, 8, 16],
                "strides": [2, 2],
                "num_res_units": 1,
            },
        },
    )


def _make_case(npz_path: Path, with_tumor: bool, shape=(20, 36, 36)) -> None:
    rng = np.random.default_rng(7 if with_tumor else 11)
    image = rng.uniform(0.1, 0.9, size=shape).astype(np.float16)
    label = np.zeros(shape, dtype=np.uint8)
    label[5:15, 10:25, 10:25] = LABEL_PANCREAS
    if with_tumor:
        label[8:12, 14:18, 14:18] = LABEL_TUMOR
    np.savez(npz_path, image=image, label=label)


def test_val_threshold_end_to_end_reads_only_val(tmp_path: Path) -> None:
    """
    Runs val_threshold with missing train and test files; confirms only val is read
    and threshold.json, per_case.csv, summary.md are produced with required fields.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    ckpt_path = tmp_path / "tiny_best.pt"
    _make_tiny_checkpoint(ckpt_path, iteration=42)

    _make_case(data_dir / "val_t1.npz", with_tumor=True)
    _make_case(data_dir / "val_t2.npz", with_tumor=True)
    _make_case(data_dir / "val_c1.npz", with_tumor=False)
    _make_case(data_dir / "val_c2.npz", with_tumor=False)

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps({
            "seed": 42,
            "train": ["missing_train_001"],
            "val": ["val_t1", "val_t2", "val_c1", "val_c2"],
            "test": ["missing_test_001", "missing_test_002"],
        }),
        encoding="utf-8",
    )
    expected_sha = hashlib.sha256(splits_file.read_bytes()).hexdigest()

    out_dir = tmp_path / "val_thresh_out"
    rc = main([
        "--data-root", str(data_dir),
        "--splits", str(splits_file),
        "--checkpoint", str(ckpt_path),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--patch-size", "16", "32", "32",
        "--n-boot", "20",
        "--seed", "42",
    ])
    assert rc == 0

    json_path = out_dir / "threshold.json"
    csv_path = out_dir / "per_case.csv"
    md_path = out_dir / "summary.md"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert md_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["checkpoint"] == "tiny_best.pt"
    assert data["checkpoint_iteration"] == 42
    assert data["splits_sha256"] == expected_sha
    assert data["split"] == "val"
    assert data["n_val"] == 4
    assert data["n_tumor"] == 2
    assert data["n_control"] == 2
    assert "auroc" in data["val_auroc"]
    assert "ci_95" in data["val_auroc"]
    assert "spec_0.90" in data["thresholds"]
    assert "spec_0.95" in data["thresholds"]
    assert data["thresholds"]["spec_0.90"]["threshold"] is not None
    assert data["thresholds"]["spec_0.95"]["sensitivity"] is not None

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
        "case_id",
        "has_tumor",
        "pred_tumor_ml",
        "pred_pancreas_ml",
        "tumor_dice",
    ]
    assert len(rows) == 5
    by_id = {r[0]: r for r in rows[1:]}
    assert by_id["val_t1"][1] == "True"
    assert by_id["val_t1"][4] != ""
    assert by_id["val_c1"][1] == "False"
    assert by_id["val_c1"][4] == ""

    md_text = md_path.read_text(encoding="utf-8")
    assert "tiny_best.pt" in md_text
    assert expected_sha in md_text
    assert "0.90" in md_text
    assert "0.95" in md_text


def test_val_threshold_fails_on_single_class_val(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-class validation set must fail with a clear error message."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    ckpt_path = tmp_path / "tiny_best.pt"
    _make_tiny_checkpoint(ckpt_path, iteration=5)

    _make_case(data_dir / "val_c1.npz", with_tumor=False)
    _make_case(data_dir / "val_c2.npz", with_tumor=False)

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps({"seed": 42, "train": [], "val": ["val_c1", "val_c2"], "test": []}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "single_out"
    with pytest.raises(ValueError, match="both tumor cases and tumor-free controls"):
        run_val_threshold(
            data_root=data_dir,
            splits_path=splits_file,
            checkpoint_path=ckpt_path,
            out_dir=out_dir,
            device="cpu",
            patch_size=(16, 32, 32),
            n_boot=10,
        )

    rc = main([
        "--data-root", str(data_dir),
        "--splits", str(splits_file),
        "--checkpoint", str(ckpt_path),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--patch-size", "16", "32", "32",
        "--n-boot", "10",
    ])
    assert rc == 1
    assert "both tumor cases and tumor-free controls" in capsys.readouterr().err
    assert not (out_dir / "threshold.json").exists()
