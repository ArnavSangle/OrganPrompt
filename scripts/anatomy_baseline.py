"""Anatomy-only comparator for the downstream ranking (BSPC round 2, Reviewer 6 pt 2).

Reviewer 6: a mean rank of 1.82 against 2.91 under random ranking shows agreement
with the expected-organ lists, but those lists are anatomy, so a ranking that
knows only the vertebral level might do as well. This builds that ranking and
scores it on the same 180 involved vertebrae.

The ranking must not come from the EXPECTED table (it would be correct by
construction) or from the metastasis cohort (it would be fitted on the
evaluation set). It comes from TotalSegmentator ground truth: for each vertebral
level, the minimum surface distance (mm) from that vertebra to each of the 11
organs, over a seeded sample of TRAINING-split volumes. Each level's fixed
ranking orders organs by their median distance.

Configuration fixed before any output existed (see PREREG, written into every
output):
  - source: 200 TotalSegmentator training volumes, sampled with seed 20261202
    from the seed-42 80/10/10 volume split the rest of the paper uses
  - a vertebra counts only if non-empty and not touching the first or last
    axial slice (a truncated vertebra biases distances)
  - an organ counts if its ground truth is non-empty in that volume
  - ranking: ascending median distance over volumes containing both; a
    (level, organ) pair seen in fewer than 10 volumes is ranked after every
    pair that meets the minimum, by median, then by name
  - primary comparator: that fixed 11-organ ranking per level
  - secondary comparator: the same ranking restricted to the organs the model
    actually returned for that vertebra (the model's candidate set), which asks
    whether the image-derived ORDER beats the anatomical order
  - uncertainty: patient-clustered bootstrap (5000 draws, seed 0), as
    analyze_lesions.py; paired difference model - comparator on lesions both rank

    python scripts/anatomy_baseline.py fit --workers 8
    python scripts/anatomy_baseline.py eval
"""
import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

PREREG = {
    "n_volumes": 200,
    "sample_seed": 20261202,
    "split_seed": 42,
    "min_volumes_per_pair": 10,
    "statistic": "median",
    "n_boot": 5000,
    "boot_seed": 0,
}
LEVELS = [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)] + ["S1"]


# --- pure pieces (unit-tested) ------------------------------------------------

def train_volume_dirs(root, seed=PREREG["split_seed"]):
    """Training volumes of the seed-42 80/10/10 split, exactly as
    src.data.totalsegmentator.load_totalsegmentator draws it."""
    dirs = sorted(d for d in Path(root).iterdir() if d.is_dir() and d.name.startswith("s"))
    rng = random.Random(seed)
    rng.shuffle(dirs)
    return dirs[:int(0.8 * len(dirs))]


def surface_points_mm(mask, zooms):
    """(N,3) physical coordinates of the mask's boundary voxels.

    The minimum distance between two disjoint voxel sets is attained on their
    boundaries, so interior voxels can be dropped without changing it.
    """
    from scipy.ndimage import binary_erosion
    surf = mask & ~binary_erosion(mask)
    return np.argwhere(surf).astype(np.float64) * np.asarray(zooms, dtype=np.float64)


def min_distance_mm(a_pts, b_pts):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(a_pts).query(b_pts, k=1)
    return float(d.min())


def vertebra_usable(mask):
    """Non-empty and not cut by the scan's first or last axial slice."""
    zs = np.flatnonzero(mask.any(axis=(0, 1)))
    return len(zs) > 0 and zs[0] > 0 and zs[-1] < mask.shape[2] - 1


def fixed_rankings(distances, organs, min_n=PREREG["min_volumes_per_pair"]):
    """{level: [organ, ...]} nearest-first by median distance.

    `distances` is {level: {organ: [mm, ...]}}. Pairs with fewer than min_n
    observations go after every pair that meets it; ties break by name.
    """
    out = {}
    for level, per in distances.items():
        def key(o):
            ds = per.get(o, [])
            med = float(np.median(ds)) if ds else float("inf")
            return (len(ds) < min_n, med, o)
        out[level] = sorted(organs, key=key)
    return out


def rank_in(ranking, expected):
    """1-based rank of the first expected organ in `ranking`, None if absent."""
    for i, o in enumerate(ranking, 1):
        if o in expected:
            return i
    return None


def clustered_mean_ci(values_by_patient, n_boot=PREREG["n_boot"], seed=PREREG["boot_seed"]):
    """(mean, lo, hi): percentile CI of the mean, resampling patients."""
    groups = [np.asarray(v, float) for v in values_by_patient.values() if len(v)]
    allv = np.concatenate(groups)
    rng = np.random.RandomState(seed)
    n = len(groups)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, n, size=n)
        means[b] = np.concatenate([groups[i] for i in pick]).mean()
    return float(allv.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score_lesions(per_lesion, rankings):
    """Per lesion: model rank, primary comparator rank, secondary comparator rank."""
    rows = {}
    for key, v in per_lesion.items():
        expected = set(v["expected"])
        fixed = rankings[v["level"]]
        restricted = [o for o in fixed if o in set(v["ranking"])]
        rows[key] = {"case": v["case"], "level": v["level"], "model": v["rank"],
                     "anatomy": rank_in(fixed, expected),
                     "anatomy_restricted": rank_in(restricted, expected)}
    return rows


def summarize(rows, which):
    """Mean rank (+clustered CI) over ranked lesions; top-1/top-3 over ALL lesions,
    an unranked lesion counting as a miss, as validate_lesions.summarize does."""
    n = len(rows)
    by_pat = {}
    for r in rows.values():
        if r[which] is not None:
            by_pat.setdefault(r["case"], []).append(r[which])
    mean, lo, hi = clustered_mean_ci(by_pat)
    ranks = [r[which] for r in rows.values() if r[which] is not None]
    return {"n_ranked": len(ranks), "mean_rank": mean, "ci95": [lo, hi],
            "top1": sum(x <= 1 for x in ranks) / n, "top3": sum(x <= 3 for x in ranks) / n}


def paired(rows, which):
    """Model minus comparator, on lesions both rank; clustered CI. Negative = model better."""
    by_pat = {}
    for r in rows.values():
        if r["model"] is not None and r[which] is not None:
            by_pat.setdefault(r["case"], []).append(r["model"] - r[which])
    mean, lo, hi = clustered_mean_ci(by_pat)
    return {"n_pairs": sum(len(v) for v in by_pat.values()), "mean_diff": mean, "ci95": [lo, hi]}


# --- heavy stages (run by the user) -------------------------------------------

def _one_volume(vol):
    import nibabel as nib
    from src.data.totalsegmentator import ORGAN_FILES
    from src.labels.templates import CLASS_NAMES
    seg = Path(vol) / "segmentations"
    zooms = nib.load(seg / "vertebrae_T1.nii.gz").header.get_zooms()[:3]
    organs = {}
    for c, names in ORGAN_FILES.items():
        m = None
        for n_ in names:
            x = np.asarray(nib.load(seg / f"{n_}.nii.gz").dataobj) > 0
            m = x if m is None else (m | x)
        if m.any():
            organs[CLASS_NAMES[c]] = surface_points_mm(m, zooms)
    out = {}
    for level in LEVELS:
        v = np.asarray(nib.load(seg / f"vertebrae_{level}.nii.gz").dataobj) > 0
        if not vertebra_usable(v):
            continue
        vp = surface_points_mm(v, zooms)
        out[level] = {o: min_distance_mm(vp, pts) for o, pts in organs.items()}
    return Path(vol).name, out


def fit(a):
    out = Path(a.out)
    if out.exists() and not a.force:
        print(f"[anatomy] SKIP fit: {out} exists (--force to redo)")
        return
    train = train_volume_dirs(a.root)
    rng = random.Random(PREREG["sample_seed"])
    vols = sorted(rng.sample(train, PREREG["n_volumes"]), key=lambda p: p.name)
    if a.limit:
        vols = vols[:a.limit]
    per_volume = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (name, d) in enumerate(ex.map(_one_volume, vols), 1):
            per_volume[name] = d
            print(f"[anatomy] {i}/{len(vols)} {name}: {len(d)} usable levels", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"prereg": PREREG, "volumes": [v.name for v in vols],
                               "per_volume": per_volume}, indent=1))
    print(f"[anatomy] wrote {out}")


def evaluate(a):
    from src.labels.templates import CLASS_NAMES
    fitd = json.loads(Path(a.distances).read_text())
    distances = {lvl: {} for lvl in LEVELS}
    for d in fitd["per_volume"].values():
        for lvl, per in d.items():
            for o, mm in per.items():
                distances[lvl].setdefault(o, []).append(mm)
    organs = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]
    rankings = fixed_rankings(distances, organs)
    per_lesion = json.loads(Path(a.summary).read_text())["per_lesion"]
    rows = score_lesions(per_lesion, rankings)
    res = {"prereg": PREREG, "summary_source": a.summary,
           "rankings": rankings,
           "pair_counts": {l: {o: len(v) for o, v in p.items()} for l, p in distances.items()},
           "pair_medians": {l: {o: float(np.median(v)) for o, v in p.items()}
                            for l, p in distances.items()},
           "model": summarize(rows, "model"),
           "anatomy": summarize(rows, "anatomy"),
           "anatomy_restricted": summarize(rows, "anatomy_restricted"),
           "paired_vs_anatomy": paired(rows, "anatomy"),
           "paired_vs_anatomy_restricted": paired(rows, "anatomy_restricted"),
           "per_lesion": rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for k in ("model", "anatomy", "anatomy_restricted"):
        s = res[k]
        print(f"[anatomy] {k:>19}: mean rank {s['mean_rank']:.2f} "
              f"[{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]  top1 {s['top1']:.3f}  "
              f"top3 {s['top3']:.3f}  (n_ranked {s['n_ranked']})")
    for k in ("paired_vs_anatomy", "paired_vs_anatomy_restricted"):
        s = res[k]
        print(f"[anatomy] model - {k[10:]}: {s['mean_diff']:+.2f} "
              f"[{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]  (n {s['n_pairs']})")
    print(f"[anatomy] wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--root", default="data/TotalSeg/Totalsegmentator_dataset_v201")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--limit", type=int, default=0, help="volumes, 0 = all 200 (smoke test)")
    f.add_argument("--out", default="results/revision2/anatomy_distances.json")
    f.add_argument("--force", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--distances", default="results/revision2/anatomy_distances.json")
    e.add_argument("--summary", default="results/lesion_validation_v2/summary.json")
    e.add_argument("--out", default="results/revision2/anatomy_baseline.json")
    a = ap.parse_args(argv)
    {"fit": fit, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
