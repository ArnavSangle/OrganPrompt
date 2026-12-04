"""Audit: does every input path reach the model in the training frame?

Anatomy, not headers, is the check. In the training frame (TotalSegmentator RAS
slices, src/data/orientation.TRAINING_AXES) the row index increases toward the
patient's Right and the column index toward Anterior. Positions are measured
relative to the patient's own body outline (HU > -500) on the same slice, not the
image centre, because the spine sits near the middle of the field of view:

  - liver (patient right of midline): liver row - body row > 0
  - spine (posterior):                spine column - body column < 0

Each is measured on slices as the loader returns them ("native") and after
src.data.orientation.to_axes ("converted"). A path is in the training frame only if
its converted offsets have TotalSegmentator's signs. Spine-Mets has no liver
labels, so its left-right axis rests on the DICOM header alone.

    python scripts/audit_input_frames.py --n 8
"""
import argparse
import json
import random
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.orientation import TRAINING_AXES, axes_from_affine, to_axes  # noqa: E402

TS_ROOT = Path("data/TotalSeg/Totalsegmentator_dataset_v201")
CTORG_ROOT = Path("data/CT-ORG")
SM_ROOT = Path("data/Spine-Mets-CT-SEG_v1_2024")


def centroid_fracs(mask2d):
    """(row fraction, column fraction) of a 2D mask's centroid, or None if empty."""
    rc = np.argwhere(mask2d)
    if not len(rc):
        return None
    return float(rc[:, 0].mean() / (mask2d.shape[0] - 1)), float(rc[:, 1].mean() / (mask2d.shape[1] - 1))


def _largest_slice(vol):
    return int(np.argmax(vol.sum(axis=(0, 1))))


def _measure(mask2d, axes, ct2d):
    """Organ centroid minus body centroid, as (row, column) image fractions."""
    body = ct2d > -500

    def off(m, b):
        cm, cb = centroid_fracs(m), centroid_fracs(b)
        return None if cm is None or cb is None else (cm[0] - cb[0], cm[1] - cb[1])
    return {"native": off(mask2d, body),
            "converted": off(to_axes(mask2d, axes, TRAINING_AXES),
                             to_axes(body, axes, TRAINING_AXES))}


def audit_totalseg(n, rng):
    vols = sorted(d for d in TS_ROOT.iterdir() if d.is_dir() and d.name.startswith("s"))
    out = []
    for d in rng.sample(vols, n):
        seg = d / "segmentations"
        liver = np.asarray(nib.load(seg / "liver.nii.gz").dataobj) > 0
        if not liver.any():
            continue
        img = nib.load(d / "ct.nii.gz")
        axes = axes_from_affine(img.affine)
        z = _largest_slice(liver)
        ct2d = np.asarray(img.dataobj[:, :, z], dtype=np.float32)
        spine = None
        for lvl in ("T12", "L1", "T11", "L2"):
            v = np.asarray(nib.load(seg / f"vertebrae_{lvl}.nii.gz").dataobj) > 0
            if v[:, :, z].any():
                spine = _measure(v[:, :, z], axes, ct2d)
                break
        out.append({"case": d.name, "axes": axes, "liver": _measure(liver[:, :, z], axes, ct2d),
                    "spine": spine})
    return out


def audit_ctorg(n_per_frame, rng):
    from src.data.ct_org import ctorg_slice_axes, load_ctorg_case
    vols = sorted(CTORG_ROOT.rglob("volume-*.nii*"))
    by_frame = {}
    for v in vols:
        by_frame.setdefault(ctorg_slice_axes(v), []).append(v)
    out = []
    for axes, group in sorted(by_frame.items()):
        for v in rng.sample(group, min(n_per_frame, len(group))):
            lab_path = v.with_name(v.name.replace("volume", "labels"))
            ct, lab, _ = load_ctorg_case(v, lab_path)       # (z, x, y): slices are [z]
            liver = lab == 1
            if not liver.any():
                continue
            z = int(np.argmax(liver.sum(axis=(1, 2))))
            bone = (lab[z] == 5)
            out.append({"case": v.name, "axes": axes, "liver": _measure(liver[z], axes, ct[z]),
                        "bone": _measure(bone, axes, ct[z]) if bone.any() else None})
    return out


def audit_spine_mets(n, rng):
    from src.data.spine_mets import (ct_slice_axes, find_series, load_ct_volume,
                                     load_vertebra_masks)
    cases = sorted(d for d in (SM_ROOT / "spine_mets_ct_seg").iterdir() if d.is_dir())
    out = []
    for d in rng.sample(cases, n):
        ct_paths, seg_path = find_series(d)
        axes = ct_slice_axes(ct_paths)
        masks = load_vertebra_masks(seg_path, ct_paths)
        lvl = next((l for l in ("L1", "T12", "L2", "T11", "T8") if l in masks), next(iter(masks)))
        m = masks[lvl]
        z = int(np.argmax(m.sum(axis=(1, 2))))
        ct, _ = load_ct_volume(ct_paths)
        out.append({"case": d.name, "axes": axes, "level": lvl,
                    "spine": _measure(m[z], axes, ct[z])})
    return out


def verdict(rows, key, idx, want_above):
    """Cases whose offset from the body centre has the training frame's sign."""
    vals = [r[key]["converted"][idx] for r in rows if r.get(key) and r[key]["converted"]]
    nat = [r[key]["native"][idx] for r in rows if r.get(key) and r[key]["native"]]
    ok = [(v > 0) == want_above for v in vals]
    nok = [(v > 0) == want_above for v in nat]
    return {"n": len(vals), "converted_ok": sum(ok), "native_ok": sum(nok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="cases per source (per frame for CT-ORG)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/revision2/input_frame_audit.json")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    res = {"training_axes": TRAINING_AXES,
           "totalseg": audit_totalseg(a.n, rng),
           "ctorg": audit_ctorg(a.n, rng),
           "spine_mets": audit_spine_mets(a.n, rng)}
    res["summary"] = {
        "totalseg liver right of body (row+)": verdict(res["totalseg"], "liver", 0, True),
        "totalseg spine behind body (col-)": verdict(res["totalseg"], "spine", 1, False),
        "ctorg liver right of body (row+)": verdict(res["ctorg"], "liver", 0, True),
        "ctorg bone behind body (col-)": verdict(res["ctorg"], "bone", 1, False),
        "spine-mets spine behind body (col-)": verdict(res["spine_mets"], "spine", 1, False),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res["summary"].items():
        print(f"{k:42s} converted {v['converted_ok']}/{v['n']}   native {v['native_ok']}/{v['n']}")
    print("frames seen:", sorted({tuple(r["axes"]) for s in ("totalseg", "ctorg", "spine_mets")
                                  for r in res[s]}))


if __name__ == "__main__":
    main()
