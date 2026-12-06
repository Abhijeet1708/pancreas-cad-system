import numpy as np
import pytest
import SimpleITK as sitk

from src.preprocessing.preprocess import (
    get_case_id,
    discover_files,
    reorient_to_ras,
    resample_image,
    process_case
)


def test_get_case_id():
    assert get_case_id("case_001.nii") == "case_001"
    assert get_case_id("case_002.nii.gz") == "case_002"
    assert get_case_id("pancreas_050.nii.gz") == "pancreas_050"


def test_discover_files(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    # Create dummy files
    (images_dir / "case_001.nii.gz").touch()
    (labels_dir / "case_001.nii.gz").touch()

    (images_dir / "case_002.nii").touch()
    (labels_dir / "case_002.nii").touch()

    (images_dir / "case_003_no_label.nii.gz").touch()

    # Ignored files
    (images_dir / "._case_004.nii.gz").touch()
    (labels_dir / "._case_004.nii.gz").touch()

    cases = discover_files(tmp_path)

    assert "case_001" in cases
    assert "image" in cases["case_001"]
    assert "label" in cases["case_001"]

    assert "case_002" in cases
    assert "image" in cases["case_002"]
    assert "label" in cases["case_002"]

    assert "case_003_no_label" in cases
    assert "image" in cases["case_003_no_label"]
    assert "label" not in cases["case_003_no_label"]

    assert "._case_004" not in cases
    assert "case_004" not in cases


def test_resample_image():
    # Create synthetic array: z=5, y=10, x=10
    arr = np.zeros((5, 10, 10), dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    # Original spacing: 2.0, 2.0, 5.0
    img.SetSpacing((2.0, 2.0, 5.0))
    img.SetOrigin((10.0, 20.0, 30.0))

    target_spacing = (1.0, 1.0, 2.5)
    res_img = resample_image(img, target_spacing=target_spacing, is_label=False)

    assert res_img.GetSpacing() == target_spacing
    assert res_img.GetOrigin() == (10.0, 20.0, 30.0)
    # Target size should be 2x original size due to half spacing
    # Note: sitk size is (x, y, z)
    assert res_img.GetSize() == (20, 20, 10)


def test_process_case(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    out_dir = tmp_path / "processed"
    images_dir.mkdir()
    labels_dir.mkdir()
    out_dir.mkdir()

    # Synthetic image with specific values to test clipping and normalization
    # -150 should clip to -100 and map to 0.0
    # -100 should map to 0.0
    # 70 should map to (70+100)/340 = 170/340 = 0.5
    # 240 should map to 1.0
    # 300 should clip to 240 and map to 1.0
    img_arr = np.array([[-150, -100], [70, 240], [300, 0]], dtype=np.float32)
    # Shape for sitk is (z, y, x). Here it's 2D but that's fine for testing.
    # We will expand it to 3D to match real-world
    img_arr = img_arr[np.newaxis, ...]

    lbl_arr = np.array([[0, 1], [2, 0], [1, 2]], dtype=np.uint8)[np.newaxis, ...]

    img = sitk.GetImageFromArray(img_arr)
    lbl = sitk.GetImageFromArray(lbl_arr)

    # Needs a 3D spacing to avoid resampling failure if expecting 3 values
    img.SetSpacing((1.0, 1.0, 2.5))
    lbl.SetSpacing((1.0, 1.0, 2.5))

    img_path = images_dir / "case_test.nii.gz"
    lbl_path = labels_dir / "case_test.nii.gz"

    sitk.WriteImage(img, str(img_path))
    sitk.WriteImage(lbl, str(lbl_path))

    process_case(img_path, lbl_path, out_dir, "case_test")

    out_file = out_dir / "case_test.npz"
    assert out_file.exists()

    # Check no tmp files are left behind
    assert len(list(out_dir.glob("*.tmp.npz"))) == 0

    data = np.load(out_file)
    assert "image" in data
    assert "label" in data

    proc_img = data["image"]
    proc_lbl = data["label"]

    assert proc_img.dtype == np.float16
    assert proc_lbl.dtype == np.uint8

    # The output array shape should match input because spacing didn't change
    assert proc_img.shape == proc_lbl.shape
    assert proc_lbl.shape == lbl_arr.shape

    # Check label values preserved
    np.testing.assert_array_equal(
        proc_lbl, np.array([[[2, 1], [0, 2], [1, 0]]], dtype=np.uint8)
    )

    # Check specific mapped values
    # Original: [-150, -100], [70, 240], [300, 0]
    expected_img_vals = [[100 / 340.0, 1.0], [1.0, 0.5], [0.0, 0.0]]
    expected_img = np.array(expected_img_vals, dtype=np.float16)[np.newaxis, ...]
    np.testing.assert_allclose(proc_img, expected_img, rtol=1e-3)


def test_process_case_shape_mismatch(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    out_dir = tmp_path / "processed"
    images_dir.mkdir()
    labels_dir.mkdir()
    out_dir.mkdir()

    img_arr = np.zeros((5, 10, 10), dtype=np.float32)
    lbl_arr = np.zeros((5, 10, 11), dtype=np.uint8)  # Different shape

    img = sitk.GetImageFromArray(img_arr)
    lbl = sitk.GetImageFromArray(lbl_arr)

    img.SetSpacing((1.0, 1.0, 2.5))
    lbl.SetSpacing((1.0, 1.0, 2.5))

    img_path = images_dir / "case_test_mismatch.nii.gz"
    lbl_path = labels_dir / "case_test_mismatch.nii.gz"

    sitk.WriteImage(img, str(img_path))
    sitk.WriteImage(lbl, str(lbl_path))

    with pytest.raises(ValueError, match="Shape mismatch after resampling"):
        process_case(img_path, lbl_path, out_dir, "case_test_mismatch")

    # Assert no final .npz or .tmp.npz left on failure (wait, exception is raised before saving)
    assert not (out_dir / "case_test_mismatch.npz").exists()
    assert not (out_dir / "case_test_mismatch.tmp.npz").exists()


def test_reorient_to_ras_lps_flips_xy(capsys):
    arr = np.zeros((3, 4, 5), dtype=np.float32)
    arr[1, 0, 1] = 42.0
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0, 2.5))

    orig_code = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
        img.GetDirection()
    )
    assert orig_code == "LPS"

    out = reorient_to_ras(img)
    out_code = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
        out.GetDirection()
    )
    assert out_code == "RAS"

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) == 1
    assert "LPS" in captured[0]

    out_arr = sitk.GetArrayFromImage(out)
    np.testing.assert_array_equal(out_arr, arr[:, ::-1, ::-1])
    assert out_arr[1, 3, 3] == 42.0
    assert np.count_nonzero(out_arr) == 1


def test_reorient_to_ras_already_ras_unchanged(capsys):
    arr = np.arange(60, dtype=np.float32).reshape((3, 4, 5))
    img = sitk.GetImageFromArray(arr)
    img.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))

    out = reorient_to_ras(img)
    out_code = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
        out.GetDirection()
    )
    assert out_code == "RAS"
    assert capsys.readouterr().out == ""
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), arr)


def test_process_case_lps_matches_preconverted_ras(tmp_path):
    out_lps = tmp_path / "out_lps"
    out_ras = tmp_path / "out_ras"
    out_lps.mkdir()
    out_ras.mkdir()

    img_arr = np.linspace(-100.0, 240.0, 60, dtype=np.float32).reshape((3, 4, 5))
    lbl_arr = (np.arange(60, dtype=np.uint8) % 3).reshape((3, 4, 5))

    img_lps = sitk.GetImageFromArray(img_arr)
    lbl_lps = sitk.GetImageFromArray(lbl_arr)
    img_lps.SetSpacing((1.0, 1.0, 2.5))
    lbl_lps.SetSpacing((1.0, 1.0, 2.5))

    img_ras = sitk.DICOMOrient(img_lps, "RAS")
    lbl_ras = sitk.DICOMOrient(lbl_lps, "RAS")

    img_lps_path = tmp_path / "img_lps.nii.gz"
    lbl_lps_path = tmp_path / "lbl_lps.nii.gz"
    img_ras_path = tmp_path / "img_ras.nii.gz"
    lbl_ras_path = tmp_path / "lbl_ras.nii.gz"

    sitk.WriteImage(img_lps, str(img_lps_path))
    sitk.WriteImage(lbl_lps, str(lbl_lps_path))
    sitk.WriteImage(img_ras, str(img_ras_path))
    sitk.WriteImage(lbl_ras, str(lbl_ras_path))

    process_case(img_lps_path, lbl_lps_path, out_lps, "case_pair")
    process_case(img_ras_path, lbl_ras_path, out_ras, "case_pair")

    with np.load(out_lps / "case_pair.npz") as d_lps, np.load(
        out_ras / "case_pair.npz"
    ) as d_ras:
        np.testing.assert_array_equal(d_lps["image"], d_ras["image"])
        np.testing.assert_array_equal(d_lps["label"], d_ras["label"])


def test_process_case_image_and_label_stay_aligned(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    img_arr = np.full((3, 4, 5), -100.0, dtype=np.float32)
    lbl_arr = np.zeros((3, 4, 5), dtype=np.uint8)
    img_arr[1, 0, 1] = 240.0
    lbl_arr[1, 0, 1] = 2

    img = sitk.GetImageFromArray(img_arr)
    lbl = sitk.GetImageFromArray(lbl_arr)
    img.SetSpacing((1.0, 1.0, 2.5))
    lbl.SetSpacing((1.0, 1.0, 2.5))

    img_path = tmp_path / "img.nii.gz"
    lbl_path = tmp_path / "lbl.nii.gz"
    sitk.WriteImage(img, str(img_path))
    sitk.WriteImage(lbl, str(lbl_path))

    process_case(img_path, lbl_path, out_dir, "aligned")

    with np.load(out_dir / "aligned.npz") as data:
        proc_img = data["image"]
        proc_lbl = data["label"]

    img_markers = np.argwhere(proc_img > 0.5)
    lbl_markers = np.argwhere(proc_lbl == 2)
    np.testing.assert_array_equal(img_markers, np.array([[1, 3, 3]]))
    np.testing.assert_array_equal(lbl_markers, np.array([[1, 3, 3]]))
    np.testing.assert_array_equal(img_markers, lbl_markers)
