"""Second-round revision analysis (BSPC-D-26-16296, Reviewer 6 points 1 and 4).

Reads what `linear_probe.py perslice/absent` wrote; computes nothing model-side.

Point 1. Paired OrganPrompt - probe difference in pooled test mIoU, with a 95%
percentile CI from a bootstrap over TEST VOLUMES (slices of one volume are not
independent). Both methods' per-item records must cover the same items. No
equivalence margin is claimed (decided before the run): the difference and its
interval are reported as they are.

Point 4. False localization on target-absent slices, by class:
  - slice level: among sampled slices of scans that contain the organ but not on
    that slice, the fraction with any pixel above the validation threshold,
    split at 20 mm from the organ's nearest slice (adjacent vs distant)
  - scan level: among scans that do not contain the organ at all, the fraction
    in which any sampled slice is positive
and, from the downstream summary, how often each class is returned, ranked
first, ranked first correctly, and ranked first while unexpected within 50 mm
(the "impossible top-1" rule of analyze_lesions.py).

    python scripts/revision2_analysis.py
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

PREREG = {"n_boot": 10000, "boot_seed": 0, "near_mm": 20.0, "impossible_mm": 50.0}


# --- pure pieces (unit-tested) ------------------------------------------------

def _key(r):
    return (r["volume"], r["slice"], r["class"])


def volume_paired_bootstrap(rec_a, rec_b, n_boot=PREREG["n_boot"], seed=PREREG["boot_seed"],
                            metric="iou"):
    """Pooled-mean difference a - b with a volume-level percentile CI.

    The pooled mean is over all items, as the headline mIoU is computed. A
    volume drawn k times contributes its items k times to both methods, so the
    pairing is kept inside every draw.
    """
    a = {_key(r): r[metric] for r in rec_a if r[metric] is not None}
    b = {_key(r): r[metric] for r in rec_b if r[metric] is not None}
    if set(a) != set(b):
        raise ValueError(f"item sets differ: {len(set(a) ^ set(b))} unmatched items")
    vols = sorted({k[0] for k in a})
    idx = {v: i for i, v in enumerate(vols)}
    sa, sb, cnt = np.zeros(len(vols)), np.zeros(len(vols)), np.zeros(len(vols))
    for k in a:
        i = idx[k[0]]
        sa[i] += a[k]
        sb[i] += b[k]
        cnt[i] += 1
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(vols), np.full(len(vols), 1 / len(vols)), size=n_boot)
    ma, mb = (w @ sa) / (w @ cnt), (w @ sb) / (w @ cnt)
    d = ma - mb
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"n_items": len(a), "n_volumes": len(vols),
            "mean_a": float(sa.sum() / cnt.sum()), "ci_a": pct(ma),
            "mean_b": float(sb.sum() / cnt.sum()), "ci_b": pct(mb),
            "diff": float((sa.sum() - sb.sum()) / cnt.sum()), "ci_diff": pct(d),
            "frac_draws_a_better": float((d > 0).mean())}


def per_class_paired(rec_a, rec_b, **kw):
    out = {}
    for c in sorted({r["class"] for r in rec_a}):
        out[c] = volume_paired_bootstrap([r for r in rec_a if r["class"] == c],
                                         [r for r in rec_b if r["class"] == c], **kw)
    return out


def absent_rates(records, near_mm=PREREG["near_mm"]):
    """{class: slice-level FP (all/near/far), scan-level FP, area among positives}."""
    by_c = defaultdict(list)
    for r in records:
        by_c[r["class"]].append(r)
    out = {}
    for c, rs in sorted(by_c.items()):
        sl = [r for r in rs if r["stratum"] == "slice_absent"]
        near = [r for r in sl if r["mm_to_organ"] is not None and r["mm_to_organ"] <= near_mm]
        far = [r for r in sl if r["mm_to_organ"] is not None and r["mm_to_organ"] > near_mm]
        scans = defaultdict(list)
        for r in rs:
            if r["stratum"] == "scan_absent":
                scans[r["volume"]].append(r["positive"])
        rate = lambda xs: (sum(r["positive"] for r in xs) / len(xs)) if xs else None
        pos_area = [r["area_frac"] for r in rs if r["positive"]]
        out[c] = {"slice_n": len(sl), "slice_fp": rate(sl),
                  "near_n": len(near), "near_fp": rate(near),
                  "far_n": len(far), "far_fp": rate(far),
                  "scan_n": len(scans),
                  "scan_fp": (sum(any(v) for v in scans.values()) / len(scans)) if scans else None,
                  "median_area_frac_if_positive": float(np.median(pos_area)) if pos_area else None}
    return out


def downstream_class_table(per_lesion, impossible_mm=PREREG["impossible_mm"]):
    """{organ: returned, top1, top1_correct, top1_unexpected_near} over all lesions."""
    t = defaultdict(lambda: {"returned": 0, "top1": 0, "top1_correct": 0,
                             "top1_unexpected_near": 0})
    for v in per_lesion.values():
        for o in v["ranking"]:
            t[o]["returned"] += 1
        if not v["ranking"]:
            continue
        top = v["ranking"][0]
        t[top]["top1"] += 1
        if top in v["expected"]:
            t[top]["top1_correct"] += 1
        elif v["distances_mm"][top] < impossible_mm:
            t[top]["top1_unexpected_near"] += 1
    return {"n_lesions": len(per_lesion), "by_class": dict(sorted(t.items()))}


# --- driver --------------------------------------------------------------------

def main(argv=None):
    from src.labels.templates import CLASS_NAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/revision2")
    ap.add_argument("--equal_dir", default="results/equal_supervision")
    ap.add_argument("--summary", default="results/lesion_validation_v2/summary.json")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    res = {"prereg": PREREG}

    pa, pb = d / "perslice_organprompt.json", d / "perslice_probe.json"
    if pa.exists() and pb.exists():
        ra = json.loads(pa.read_text())["records"]
        rb = json.loads(pb.read_text())["records"]
        p1 = volume_paired_bootstrap(ra, rb)
        # the per-item records must reproduce the published val-tuned mIoU
        pub = {m: json.loads((Path(a.equal_dir) / f"{m}.json").read_text())
               ["test_val_tuned"]["mean"]["iou"] for m in ("organprompt", "probe")}
        p1["published"] = pub
        p1["reproduces_published"] = (abs(p1["mean_a"] - pub["organprompt"]) < 1e-4
                                      and abs(p1["mean_b"] - pub["probe"]) < 1e-4)
        p1["dice"] = volume_paired_bootstrap(ra, rb, metric="dice")
        p1["per_class"] = {CLASS_NAMES[c]: v for c, v in per_class_paired(ra, rb).items()}
        res["point1"] = p1
        print(f"[r2] pt1 mIoU OrganPrompt {p1['mean_a']:.4f} {p1['ci_a']}  "
              f"probe {p1['mean_b']:.4f} {p1['ci_b']}")
        print(f"[r2] pt1 diff {p1['diff']:+.4f}  95% CI [{p1['ci_diff'][0]:+.4f}, "
              f"{p1['ci_diff'][1]:+.4f}]  ({p1['n_volumes']} volumes, {p1['n_items']} items)  "
              f"reproduces published: {p1['reproduces_published']}")
    else:
        print("[r2] pt1 skipped: perslice outputs missing")

    res["point4"] = {}
    for m in ("organprompt", "probe"):
        f = d / f"absent_{m}.json"
        if not f.exists():
            print(f"[r2] pt4 {m} skipped: {f} missing")
            continue
        rates = absent_rates(json.loads(f.read_text())["records"])
        res["point4"][m] = {CLASS_NAMES[c]: v for c, v in rates.items()}
        print(f"[r2] pt4 {m}: class  slice_fp (near / far)  scan_fp")
        for c, v in rates.items():
            fmt = lambda x: "  -  " if x is None else f"{x:.3f}"
            print(f"       {CLASS_NAMES[c]:>12}  {fmt(v['slice_fp'])} ({fmt(v['near_fp'])} / "
                  f"{fmt(v['far_fp'])})  {fmt(v['scan_fp'])} [n scans {v['scan_n']}]")

    per_lesion = json.loads(Path(a.summary).read_text())["per_lesion"]
    res["point4"]["downstream"] = downstream_class_table(per_lesion)
    print("[r2] pt4 downstream: organ  returned  top1  correct  unexpected<50mm")
    for o, v in res["point4"]["downstream"]["by_class"].items():
        print(f"       {o:>12}  {v['returned']:4d}  {v['top1']:4d}  {v['top1_correct']:4d}  "
              f"{v['top1_unexpected_near']:4d}")

    out = d / "analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"[r2] wrote {out}")


if __name__ == "__main__":
    main()
