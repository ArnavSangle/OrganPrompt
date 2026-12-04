"""Load CT-ORG cases: HU volume + integer organ-label volume, aligned (z,x,y)."""
import nibabel as nib
import numpy as np


def load_ctorg_case(vol_path, label_path):
    """CT-ORG labels: 0 bg, 1 liver, 2 bladder, 3 lungs, 4 kidneys, 5 bone.

    NIfTI arrays are (X,Y,Z). We move Z to the front for a per-slice (D,H,W)
    volume and keep each file's own in-plane (X,Y) axes. CT-ORG files are stored
    in RAS, LAS or LPS, so that frame differs between cases and from the
    training frame; callers must pass ctorg_slice_axes(vol_path) to the
    inference functions, which convert every slice (src/data/orientation.py).
    """
    v = nib.load(vol_path)
    ct = np.asarray(v.dataobj).astype(np.float32)
    # CT-ORG label NIfTIs store integers as float32 just under the true value
    # (e.g. 2.9999999993, not 3.0) — .astype(int) truncates toward zero and
    # silently shifts every label down by one. Round first.
    lab = np.round(np.asarray(nib.load(label_path).dataobj)).astype(np.int16)
    zoom = v.header.get_zooms()
    spacing = (float(zoom[2]), float(zoom[0]), float(zoom[1]))  # z,x,y
    ct = np.transpose(ct, (2, 0, 1))
    lab = np.transpose(lab, (2, 0, 1))
    return ct, lab, spacing


def ctorg_slice_axes(vol_path):
    """(row, column) patient directions of load_ctorg_case's slices.

    CT-ORG volumes are stored in RAS, LAS or LPS. load_ctorg_case keeps each file's
    own in-plane axes, so the frame differs between cases and must be converted to
    the training frame at inference (src.data.orientation).
    """
    from src.data.orientation import axes_from_affine
    return axes_from_affine(nib.load(vol_path).affine)
