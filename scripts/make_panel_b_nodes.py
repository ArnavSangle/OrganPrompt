"""Figure 1, panel B: the model-output node images, regenerated with the input in
the training frame (round-2 orientation correction).

The submitted nodes were rendered from slices passed to the model in the DICOM
frame, which is the training frame transposed and mirrored, and the scripts that
made them (make_pipeline_node_images.node_8_and_9, make_blocky_similarity_node)
call an older render_case signature. This renders all four panel-B model-output
nodes from the current code path for case 10355, T3:

    node8b_similarity_blocky.png   14x14 per-patch cosine similarity (lung-left)
    node8_similarity_map.png       the same map upsampled to the native grid
    node9_organ_mask.png           top 2% of that map, as before
    node11_distance_ranking.png    via scripts/make_node11_ranking.py (run separately)

The slice is the one holding the most T3 lesion voxels. The model sees it in the
training frame; every image here is shown in the native (radiological) frame,
like the CT nodes beside it, so the 14x14 grid is mapped back cell for cell.

    python scripts/make_panel_b_nodes.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import src.explainability.patch_similarity as ps                      # noqa: E402
from src.data.orientation import TRAINING_AXES, to_axes               # noqa: E402
from src.data.spine_mets import load_patient                          # noqa: E402
from src.data.spine_mets_labels import load_lesion_labels             # noqa: E402
from src.labels.templates import CLASS_NAMES                          # noqa: E402
from src.tumor.organ_volume import build_organ_volume, load_organcam  # noqa: E402

ROOT = "data/Spine-Mets-CT-SEG_v1_2024"
OUT = Path("figures/paper/pipeline_nodes_v3")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"[panelB] wrote {OUT / name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/totalseg_patch_v5/epoch_011_val3.4584.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--case", default="10355")
    ap.add_argument("--level", default="T3")
    ap.add_argument("--organ", default="lung-left")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    labels = load_lesion_labels(str(Path(ROOT) / "Spine-Mets-CT-SEG_Clinical.xlsx"))
    p = load_patient(ROOT, a.case, labels)
    coords = np.asarray(p.lesion_coords[a.level])
    z = int(np.bincount(coords[:, 0]).argmax())
    organ = {v: k for k, v in CLASS_NAMES.items()}[a.organ]
    print(f"[panelB] {a.case}:{a.level} slice {z}, frame {p.axes} -> {TRAINING_AXES}, "
          f"prompt {a.organ}", flush=True)

    model, tf = load_organcam(a.checkpoint, a.device)
    grabbed = {}
    original = ps.F.interpolate

    def spy(t, *args, **kw):
        if hasattr(t, "ndim") and t.ndim == 4 and tuple(t.shape[-2:]) == (14, 14):
            grabbed["cells"] = t.detach().squeeze().cpu().numpy().copy()
        return original(t, *args, **kw)

    ps.F.interpolate = spy
    try:
        sim = build_organ_volume(p.ct[z:z + 1], model, tf, a.device, organs=[organ],
                                 slice_axes=p.axes)[0, 0]
    finally:
        ps.F.interpolate = original
    if "cells" not in grabbed:
        raise SystemExit("did not intercept the 14x14 tensor -- engine path changed?")
    cells = to_axes(grabbed["cells"], TRAINING_AXES, p.axes)       # back to display frame
    ct_disp = (np.clip(p.ct[z], -150, 250) + 150) / 400

    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ax.imshow(np.kron(cells, np.ones((16, 16))), cmap="viridis")
    for k in range(1, 14):
        ax.axhline(k * 16, color="#888888", linewidth=0.3)
        ax.axvline(k * 16, color="#888888", linewidth=0.3)
    ax.axis("off")
    save(fig, "node8b_similarity_blocky.png")

    thresh = np.percentile(sim, 98)
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ax.imshow(ct_disp, cmap="gray")
    ax.imshow(np.ma.masked_where(sim < thresh, sim), cmap="viridis", alpha=0.75,
              vmin=thresh, vmax=float(sim.max()))
    ax.axis("off")
    save(fig, "node8_similarity_map.png")

    mask = sim >= thresh
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ax.imshow(ct_disp, cmap="gray")
    ax.imshow(np.ma.masked_where(~mask, mask), cmap="viridis", alpha=0.85)
    ax.axis("off")
    save(fig, "node9_organ_mask.png")

    # Which side of the image the map's mass falls on, as a check that lung-left
    # lights up on the image right (radiological view).
    cols = np.argwhere(mask)[:, 1]
    print(f"[panelB] mask columns: {np.mean(cols > sim.shape[1] / 2):.0%} on the image right "
          f"(patient left)")


if __name__ == "__main__":
    main()
