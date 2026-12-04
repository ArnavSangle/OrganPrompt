"""In-plane slice orientation: bring every input into the frame the model trained in.

The model is trained on TotalSegmentator slices taken as ``ct[:, :, z]`` from
RAS NIfTI volumes, so in every training slice the row index increases toward the
patient's Right and the column index toward Anterior. That frame is
``TRAINING_AXES``.

Other inputs arrive in other frames. A DICOM pixel array is the standard
radiological view (rows toward Posterior, columns toward the patient's Left for
the usual orientation), which is the training frame transposed and mirrored, not
merely rotated. CT-ORG NIfTIs come in RAS, LAS and LPS. Feeding any of these to
the model unconverted shows it anatomy it never saw in that arrangement.

Orientation is described per slice as a pair of patient directions, one for the
row axis and one for the column axis, each one of "L", "R", "A", "P".
``to_axes`` maps an image between any two such frames with transposes and flips,
so a map computed in the training frame can be returned exactly to the native
grid with the inverse call.
"""
import numpy as np

TRAINING_AXES = ("R", "A")

_AXIS = {"L": "LR", "R": "LR", "A": "AP", "P": "AP"}
_LPS = {(0, 1): "L", (0, -1): "R", (1, 1): "P", (1, -1): "A"}


def _check(axes):
    a = tuple(axes)
    if len(a) != 2 or any(x not in _AXIS for x in a) or _AXIS[a[0]] == _AXIS[a[1]]:
        raise ValueError(f"not an axial in-plane orientation: {axes!r}")
    return a


def axes_from_dicom_iop(iop):
    """(row direction, column direction) of a DICOM pixel array.

    ImageOrientationPatient holds the direction cosines (LPS) of the image's row
    direction (the direction in which the COLUMN index increases) followed by its
    column direction (the direction in which the ROW index increases). Only
    axis-aligned axial orientations are supported.
    """
    v = np.asarray([float(x) for x in iop]).reshape(2, 3)
    out = []
    for cos in (v[1], v[0]):                       # row index first, then column index
        r = np.round(cos)
        if not np.allclose(cos, r, atol=1e-3) or np.abs(r).sum() != 1 or r[2] != 0:
            raise ValueError(f"non axis-aligned or non-axial orientation {list(iop)}")
        ax = int(np.flatnonzero(r)[0])
        out.append(_LPS[(ax, int(r[ax]))])
    return _check(out)


def axes_from_affine(affine):
    """(row direction, column direction) of ``vol[:, :, z]`` for a NIfTI affine."""
    import nibabel as nib
    codes = nib.aff2axcodes(affine)
    if codes[2] not in ("S", "I"):
        raise ValueError(f"third axis is not superior-inferior: {codes}")
    return _check(codes[:2])


def to_axes(img, src, dst):
    """Re-express a 2D image given in frame ``src`` in frame ``dst``.

    Transposes when the row axes lie on different anatomical axes, then flips any
    axis that points the opposite way. ``to_axes(to_axes(x, a, b), b, a)`` is x.
    Only the first two axes move, so an (H, W, channels) image keeps its channels.
    """
    src, dst = _check(src), _check(dst)
    out = np.asarray(img)
    cur = src
    if _AXIS[cur[0]] != _AXIS[dst[0]]:
        out = np.swapaxes(out, 0, 1)
        cur = (cur[1], cur[0])
    if cur[0] != dst[0]:
        out = out[::-1, :]
    if cur[1] != dst[1]:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)
