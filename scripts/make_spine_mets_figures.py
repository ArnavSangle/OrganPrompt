"""Visualization figure for the bone-cancer (Spine-Mets) dataset.

Mirrors how the Phase 1 TotalSegmentator work was visualized
(figures/gradcam/gradcam_summary.png) but on bone-metastasis data:

  figures/paper/fig4_spine_organ_grid.{svg,png}
      11 organ columns x 3 rows (CT / patch-similarity / overlay) on a single
      Spine-Mets slice -- the direct analog of the Grad-CAM summary figure,
      showing every organ map the ranking is computed from.

A second figure, fig5_spine_lesion_overlays, was removed on 2026-12-16. It
displayed the alpha/beta blended "index" of results/bone_index/summary.json --
a quantity the analysis no longer defines, since the overlap term is identically
zero and organs are ranked directly by minimum physical distance -- and it
labelled argmax-of-similarity-inside-the-lesion as the "nearest organ", which is
a different quantity and never ran competitive assignment at all. The figure that
shows what the ranking actually measures is scripts/make_qualitative_figure.py
(figures/paper/fig3_qualitative.png), which renders the finalized
CompetitiveAssigner mask and reads every outcome from the lesion summary.

Usage:
    python scripts/make_spine_mets_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.spine_mets_labels import load_lesion_labels
from src.data.spine_mets import load_patient
from src.tumor.organ_volume import load_organcam, build_organ_volume
from src.labels.templates import CLASS_NAMES
import scripts.compute_index as ci

ROOT = "data/Spine-Mets-CT-SEG_v1_2024"
OUT = Path("figures/paper")

# Grid figure: a THORACIC lesion slice, not the whole-patient peak-tumor slice.
# 13055's peak tumor burden sits at the pelvis (slice 183), where heart, lungs,
# liver and spleen are simply not in frame -- their columns would show noise and
# imply the model hallucinates, when in fact the organs are absent. The T8 lesion
# slice has most of the 11 classes genuinely present, so each column is a fair
# test of whether the map lands on the right structure.
GRID_CASE = "13055"
GRID_LEVEL = "T8"


def _register_latin_modern():
    """Match the paper body font (main.tex loads lmodern).

    TeX Live ships Latin Modern as OTF but does not install it as a system font,
    so matplotlib cannot see it until it is registered. No-op without TeX Live.
    """
    import matplotlib.font_manager as fm
    for root in (Path(r"C:/texlive"), Path("/usr/share/texmf-dist")):
        if not root.exists():
            continue
        for otf in root.glob("**/fonts/opentype/public/lm/lmroman10-*.otf"):
            try:
                fm.fontManager.addfont(str(otf))
            except Exception:
                pass


_register_latin_modern()

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 14,
    "svg.fonttype": "none",
})


def _ct_window(sl):
    """Soft-tissue window, matching visualize_index.py."""
    return (np.clip(sl, -150, 250) + 150) / 400



def draw_organ_grid(vol, ct, case, level, z):
    """Lay out and save fig4. Pure plotting: no model, no patient I/O,
    so the layout can be checked with synthetic arrays."""
    n = len(CLASS_NAMES)
    # Drawn at the printed width (\textwidth = 6.5in). Eleven columns across
    # 6.5in leaves ~0.59in per panel, which is narrower than an 8pt column
    # label such as "kidney-right", so the labels collided. Worse, the
    # one-line suptitle was wider than the figure, and bbox_inches="tight"
    # then grew the canvas to fit the title (the saved PNG came out 10.6in
    # wide) while the axes stayed laid out for 6.5in -- the title stretched
    # across the top and printed through the column titles.
    # Fixed the way the earlier comment suggested and the way Appendix B.1
    # was fixed: two stacked blocks of six and five, so each panel is ~1.08in
    # wide, and a wrapped title that fits inside the figure width.
    ncol = 6
    blocks = [range(0, ncol), range(ncol, n)]       # 6 + 5
    fig, axes = plt.subplots(6, ncol, figsize=(6.5, 7.4))

    for b, cols in enumerate(blocks):
        for slot, oc in enumerate(cols):
            sim = vol[oc, 0]
            # Same percentile highlight as fig3: raw similarity is routinely
            # negative everywhere, so organs win relatively, not absolutely --
            # an absolute cutoff would render most columns blank.
            thresh = np.percentile(sim, 98)
            masked = np.ma.masked_where(sim < thresh, sim)

            r0 = b * 3
            axes[r0, slot].imshow(ct, cmap="gray")
            axes[r0, slot].set_title(CLASS_NAMES[oc], fontsize=8)
            axes[r0 + 1, slot].imshow(sim, cmap="viridis")
            axes[r0 + 2, slot].imshow(ct, cmap="gray")
            axes[r0 + 2, slot].imshow(masked, cmap="viridis", alpha=0.65,
                                      vmin=thresh, vmax=float(sim.max()))
            for r in range(r0, r0 + 3):
                axes[r, slot].axis("off")

        # The second block holds five organs, so blank the unused slots
        # instead of leaving empty framed axes.
        for slot in range(len(list(cols)), ncol):
            for r in range(b * 3, b * 3 + 3):
                axes[r, slot].axis("off")

        # Row labels sit clear of the first column. The offset and the font
        # size are tied together -- enlarging one without the other reopens
        # the "similarity"/"overlay" overprint this spacing fixed.
        for r, lab in enumerate(["CT", "similarity", "overlay"]):
            axes[b * 3 + r, 0].text(-0.30, 0.5, lab,
                                    transform=axes[b * 3 + r, 0].transAxes,
                                    rotation=90, va="center", ha="center",
                                    fontsize=8, fontweight="bold")

    # Wrapped onto two lines at a size that fits inside 6.5in, so the tight
    # bbox no longer widens the canvas to accommodate it.
    fig.suptitle("OrganPrompt organ maps on bone-metastasis CT\n"
                 f"(Spine-Mets case {case}, {level} lesion slice {z})",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.subplots_adjust(hspace=0.25)
    fig.savefig(OUT / "fig4_spine_organ_grid.svg", bbox_inches="tight", transparent=True)
    fig.savefig(OUT / "fig4_spine_organ_grid.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_organ_grid(model, tf, device):
    labels = load_lesion_labels(str(Path(ROOT) / "Spine-Mets-CT-SEG_Clinical.xlsx"))
    p = load_patient(ROOT, GRID_CASE, labels)
    coords = p.lesion_coords[GRID_LEVEL]
    z = int(np.bincount(coords[:, 0]).argmax())
    print(f"[spine_figs] grid: case {GRID_CASE} level {GRID_LEVEL}, slice {z}", flush=True)

    vol = build_organ_volume(p.ct[z:z + 1], model, tf, device, slice_axes=p.axes)  # (11,1,H,W)
    ct = _ct_window(p.ct[z])

    draw_organ_grid(vol, ct, GRID_CASE, GRID_LEVEL, z)
    print(f"[spine_figs] wrote {OUT / 'fig4_spine_organ_grid.png'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, tf = load_organcam(ci.DEFAULT_CKPT, "cuda")
    fig4_organ_grid(model, tf, "cuda")


if __name__ == "__main__":
    main()
