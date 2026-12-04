"""In-plane orientation: every input path must reach the model in the training frame."""
import numpy as np
import pytest

from src.data.orientation import (TRAINING_AXES, axes_from_affine, axes_from_dicom_iop,
                                  to_axes)

STANDARD_IOP = [1, 0, 0, 0, 1, 0]     # usual axial DICOM: columns -> Left, rows -> Posterior


def _marker(shape=(6, 8)):
    """Image with a unique value at every pixel, so any permutation is detectable."""
    return np.arange(np.prod(shape)).reshape(shape)


def test_training_frame_is_rows_right_columns_anterior():
    assert TRAINING_AXES == ("R", "A")


def test_standard_dicom_is_rows_posterior_columns_left():
    assert axes_from_dicom_iop(STANDARD_IOP) == ("P", "L")


def test_dicom_to_training_is_a_transpose_with_both_axes_reversed():
    """Radiological view -> training frame is a mirror, not a rotation: the
    TotalSegmentator slice is the DICOM slice transposed and flipped on both axes."""
    d = _marker()
    t = to_axes(d, ("P", "L"), TRAINING_AXES)
    assert np.array_equal(t, d[::-1, ::-1].T)


def test_anatomy_lands_where_the_training_frame_puts_it():
    """A pixel at the patient's anterior-right in a DICOM slice (top-left of the
    radiological view) must end up at high row (Right) and high column (Anterior)."""
    d = np.zeros((10, 12))
    d[0, 0] = 1                                   # anterior (row 0), patient right (col 0)
    t = to_axes(d, ("P", "L"), TRAINING_AXES)
    r, c = np.argwhere(t == 1)[0]
    assert r == t.shape[0] - 1 and c == t.shape[1] - 1


@pytest.mark.parametrize("src", [("R", "A"), ("L", "A"), ("L", "P"), ("R", "P"),
                                 ("P", "L"), ("A", "R"), ("P", "R"), ("A", "L")])
def test_round_trip_is_exact(src):
    x = _marker()
    back = to_axes(to_axes(x, src, TRAINING_AXES), TRAINING_AXES, src)
    assert np.array_equal(back, x)


def test_identity_when_already_in_training_frame():
    x = _marker()
    assert np.array_equal(to_axes(x, ("R", "A"), TRAINING_AXES), x)


def test_ctorg_lps_is_a_180_degree_rotation_and_las_a_row_flip():
    x = _marker()
    assert np.array_equal(to_axes(x, ("L", "P"), TRAINING_AXES), x[::-1, ::-1])
    assert np.array_equal(to_axes(x, ("L", "A"), TRAINING_AXES), x[::-1, :])


def test_axes_from_affine_reads_nifti_codes():
    ras = np.diag([1.5, 1.5, 1.5, 1.0])
    lps = np.diag([-0.8, -0.8, 2.0, 1.0])
    assert axes_from_affine(ras) == ("R", "A")
    assert axes_from_affine(lps) == ("L", "P")


def test_oblique_or_non_axial_orientations_are_refused():
    with pytest.raises(ValueError):
        axes_from_dicom_iop([0.9, 0.1, 0, 0, 1, 0])
    with pytest.raises(ValueError):
        axes_from_dicom_iop([1, 0, 0, 0, 0, 1])          # coronal
    with pytest.raises(ValueError):
        to_axes(_marker(), ("L", "R"), TRAINING_AXES)


def test_channel_axis_is_left_alone():
    """Display images are (H, W, 3): only the two image axes may move."""
    rgb = np.random.RandomState(0).rand(6, 8, 3)
    out = to_axes(rgb, ("R", "A"), ("P", "L"))
    assert out.shape == (8, 6, 3)
    for ch in range(3):
        assert np.array_equal(out[..., ch], to_axes(rgb[..., ch], ("R", "A"), ("P", "L")))
