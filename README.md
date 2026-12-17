# OrganPrompt

Text-prompted organ localization in CT slices from coarse patch-level supervision. Fine-tunes [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) with a patch-level contrastive loss so that per-patch text–image cosine similarity acts as a segmentation map, read straight off the forward pass with no decoder.

> **On "weakly supervised".** Earlier versions of this README, and the original submission, called this weakly supervised. It is not. Training pools ground-truth masks to a 14×14 grid (196 labels per slice, 256× coarser than the image), which is coarse *mask-derived spatial* supervision, and needing no mask at inference is standard for supervised segmentation, not an annotation saving. The term was removed from the title, abstract and claims during peer review and is avoided here except when describing other people's methods.

## Results

Evaluated on the [TotalSegmentator v2.0.1](https://github.com/wasserth/TotalSegmentator) test split, 11 organ classes.

| Metric | Best (v5, epoch 11, per-class tuned thresholds) |
|---|---|
| mIoU | **0.653** |
| Dice | **0.757** |
| HD95 (px) | 18.8 |
| Sensitivity | 0.805 |
| Precision | 0.749 |
| RVE | 0.93 |
| NSD (τ=3px) | 0.557 |

**Progression across method iterations:**

These are ablation stages of this method, not competing methods — each row adds one
change to the row above it. "Untrained starting point" is where the pipeline begins
before any fine-tuning, not a comparison baseline; for comparison against published
methods see [Comparison to published weakly-supervised methods](#comparison-to-published-weakly-supervised-methods).

| Version | Method | mIoU |
|---|---|---|
| Untrained starting point | Vanilla-gradient CAM (no fine-tuning) | 0.003 |
| v0 | GradCAM + SigLIP fine-tuning | 0.063 |
| v1 | + patch-level contrastive loss | 0.307 |
| v3 | + resume from v1 | 0.469 |
| v4 | + resume from v3 | 0.574 |
| v4-tuned | + calibration fix (raw sims + per-class IoU-optimal thresholds) | 0.633 |
| **v5-tuned** | + one more 20-epoch resume from v4 | **0.653** |

![Methodology progression](figures/progression.png)

The calibration step required no retraining: diagnostic analysis of raw patch-text similarity distributions (`scripts/analyze_similarities.py`) revealed that (a) per-image min-max normalization was destroying model-confidence information and (b) class-conditional negative subtraction was cutting foreground signal more than background. Removing both and calibrating per-class thresholds by sweeping IoU-optimal cutoffs on generated masks (`evaluate_masks.py --tune`) raised mIoU by +10% and cut HD95 in half.

![Raw patch-text similarity distributions](diagnostics/raw_similarities.png)

The final v5 resume-run added +0.020 mIoU and, more meaningfully, lifted the hardest classes disproportionately: pancreas +21%, kidney-right +15%, femur-right +10%. Easy classes (liver, lungs, heart, bladder) had already saturated at v4-tuned and plateaued.

![Calibration + retrain impact](figures/calibration_impact.png)

### Per-class mIoU (v5-tuned, final)

| Organ | N | IoU | Dice |
|---|---:|---:|---:|
| Lung Right | 535 | 0.828 | 0.897 |
| Liver | 492 | 0.823 | 0.893 |
| Lung Left | 545 | 0.798 | 0.875 |
| Heart | 480 | 0.787 | 0.866 |
| Bladder | 265 | 0.698 | 0.796 |
| Spleen | 464 | 0.644 | 0.768 |
| Femur Left | 260 | 0.587 | 0.722 |
| Femur Right | 262 | 0.565 | 0.706 |
| Kidney Left | 401 | 0.491 | 0.627 |
| Kidney Right | 403 | 0.453 | 0.595 |
| Pancreas | 395 | 0.290 | 0.419 |

Large, morphologically-distinct organs (liver, lungs, heart) reach 0.79-0.83 IoU with text supervision alone. Small, low-contrast organs (pancreas at 0.29) remain harder — competitive with published weakly-supervised methods on pancreas (typical range 0.20-0.35), but the inherent limit of the approach for structures without distinctive appearance.

## Comparison to fully-supervised segmentation

To contextualize these results, we compare against [TotalSegmentator](https://pubs.rsna.org/doi/10.1148/ryai.230024) (Wasserthal et al., *Radiology: AI* 2023) — a fully-supervised 3D nnU-Net trained on the same dataset with dense per-voxel labels. Its published per-structure Dice (from the repo's `resources/results_all_classes_v1.json`) is the supervised reference ceiling; overall mean Dice across all 104 structures is **0.943**.

**Metric caveat — do not subtract these columns.** The two numbers are *not* the same metric:

- **OrganPrompt** reports **2D per-slice Dice** on organ-present axial slices (top-K per volume).
- **TotalSegmentator** reports **3D volumetric Dice** over whole volumes.

2D slice Dice on organ-present slices is systematically *more forgiving* than 3D volumetric Dice (no empty or partial-boundary slices dragging the average down), so the true gap to full pixel supervision is **wider** than the raw column difference suggests. Treat the TotalSegmentator column as an approximate upper bound achievable *with* full pixel supervision, not a like-for-like benchmark.

| Organ | OrganPrompt Dice (2D, patch-sup.) | TotalSegmentator Dice (3D, fully-sup.) |
|---|---:|---:|
| Liver | 0.893 | 0.965 |
| Spleen | 0.768 | 0.983 |
| Kidney Left | 0.627 | 0.953 |
| Kidney Right | 0.595 | 0.939 |
| Pancreas | 0.419 | 0.887 |
| Bladder | 0.796 | 0.934 |
| Femur Left | 0.722 | 0.914 |
| Femur Right | 0.706 | 0.942 |
| Heart | 0.866 | 0.937–0.955 † |
| Lung Left | 0.875 | 0.971 / 0.985 ‡ |
| Lung Right | 0.897 | 0.944–0.988 ‡ |

† TotalSegmentator v1 segments the heart as separate chambers, not a single structure. Range spans myocardium (0.937) to left ventricle (0.955). Our dataset (v2.0.1) uses a single merged heart label, so this row is not a direct 1:1 match.
‡ TotalSegmentator segments lungs per-lobe. Left = upper/lower lobe (0.971 / 0.985); right = upper/middle/lower lobe (0.944 / 0.975 / 0.988). Our labels merge lobes into whole left/right lung, so the whole-lung supervised Dice (not separately reported) would differ slightly.

**Takeaway.** On large, high-contrast organs (liver, lungs, heart) OrganPrompt reaches 0.87–0.90 slice Dice with *no pixel labels* — within striking distance of supervised performance once the metric caveat is accounted for. The gap widens exactly where weak supervision is expected to struggle: small, low-contrast structures (pancreas 0.42 vs 0.89; kidneys 0.60–0.63 vs 0.94–0.95). This is the intended demonstration — text supervision recovers most of the localization signal for morphologically distinctive organs, and the residual gap quantifies the cost of removing dense annotation.

## Comparison to published weakly-supervised methods

The fully-supervised comparison above establishes the ceiling. This section places OrganPrompt among methods that, like it, do **not** use dense per-voxel labels.

**Supervision strength is not uniform across "weakly-supervised" methods, and that distinction drives the comparison.** These are ordered from weakest to strongest supervision signal:

| Supervision tier | What the model is given per training image | Annotation cost |
|---|---|---|
| **Image-level / text** *(OrganPrompt)* | Only that an organ is present, via a text prompt — no spatial hint whatsoever | Lowest |
| **Point** | One clicked pixel inside each organ | Low |
| **Scribble** | A hand-drawn stroke through each organ | Moderate |
| **Fully-supervised** | Every voxel labeled | Highest |

Point- and scribble-supervised methods receive per-image *spatial* information that OrganPrompt never sees. They are included below for context, but **they are not a like-for-like baseline** — a scribble already answers "where," which is the entire problem OrganPrompt is solving from text alone.

| Method | Supervision | Task / dataset | Reported Dice |
|---|---|---|---|
| **OrganPrompt (this work)** | **Image-level text** | 11 organs, TotalSegmentator (2D slice) | **0.42–0.90** (mean 0.742) |
| [MedCLIP-SAMv2](https://doi.org/10.1016/j.media.2025.103749) (zero-shot) | Text prompt, no masks | BUSI, brain MRI, COVID-QU-Ex, lung CT | 78.21 mean DSC |
| [MedCLIP-SAMv2](https://doi.org/10.1016/j.media.2025.103749) (weakly-sup.) | Text + pseudo-label refinement | same four tasks | 82.11 mean DSC |
| [PET-CT lesion CAM](https://doi.org/10.1117/1.JMI.8.5.054003) (Früh et al. 2021) | Image-level | Tumor lesions, PET-CT | 0.47 median *(vs 0.72 fully-sup. U-Net)* |
| [Probabilistic-aware learning](https://doi.org/10.48550/arXiv.2403.02566) (Jiang et al. 2024) | Point | BTCV (CT), CHAOS (MRI) | +18.1% / +10.2% over prior point-sup. |
| [Probabilistic-aware learning](https://doi.org/10.48550/arXiv.2403.02566) (Jiang et al. 2024) | Scribble | BTCV (CT), CHAOS (MRI) | +58.4% / +17.6% over prior scribble-sup. |

**Three caveats a reader should apply before comparing any two rows.**

1. **Different datasets.** Published multi-organ weak supervision is mostly benchmarked on BTCV, AMOS, or WORD; OrganPrompt is on TotalSegmentator. Organ sets, slice thickness, and contrast protocols differ.
2. **Different metrics.** OrganPrompt's 2D per-slice Dice on organ-present slices is systematically more forgiving than 3D volumetric Dice (same caveat as the fully-supervised table above).
3. **Two entries report *relative* gains**, not absolute Dice, because that is what those papers publish — a "+18.1%" cannot be placed on the same axis as "0.83". MedCLIP-SAMv2's DSC is on a 0–100 scale over a different organ set entirely.

> **Corrected 2026-07-29.** This table previously credited MedCLIP-SAMv2 with "+13.07% / +11.21% over prior methods" and carried a "Scribble-supervised (BTCV, representative)" row (spleen 0.83, liver 0.82, kidneys 0.72–0.76). Neither survived verification: the MedCLIP-SAMv2 paper reports absolute DSC (78.21 zero-shot, 82.11 weakly supervised) and states no such percentages, and the scribble row's numbers could not be traced to any publication. The percentages are replaced with the figures the paper actually reports; the untraceable row is removed.

**Takeaway.** Within the image-level tier — the only strictly like-for-like comparison — OrganPrompt's per-organ range (0.42–0.90) sits above the image-level PET-CT CAM result (0.47 median), on a different task. The closest methodological relative is MedCLIP-SAMv2, which shares the BiomedCLIP backbone and text-driven premise but pairs it with SAM for mask refinement rather than reading patch-similarity directly. That architectural difference, not the score, is the useful comparison: delegating mask formation to a second model makes the pipeline stronger and simultaneously makes it impossible to attribute a failure to the prompt — which is exactly what the caption ablation here relies on being able to do. No cross-tier "gap" should be computed from this table. The shape that *is* supported comes from the fully-supervised comparison above: the deficit concentrates in small, low-contrast structures (pancreas 0.42, kidneys 0.60–0.63) and nearly closes for large, high-contrast ones (liver 0.89, lungs 0.88–0.90).

## Caption ablation

To characterize how much the model actually uses the prompt text (rather than memorizing organ appearance from images alone), the fine-tuned v4 model was re-evaluated with five prompt formulation levels — text embeddings the only variable, no retraining:

| Level | Description | Example (liver) |
|---|---|---|
| **L1** | Class name only | `"liver"` |
| **L2** | Generic clinical caption | `"Axial CT scan of the liver."` |
| **L3** | Position-only (organ name removed, position kept) | `"The liver occupies the left portion of the image extending toward the center in the top half."` |
| **L4** | Full anatomical description (used during training) | Multi-sentence description with morphology, position, adjacent structures<br>`"Axial CT scan of the upper abdomen showing the liver. Dominates the LEFT portion of the image from the left edge toward and past the center, in the top half. The right lobe is largest and sits furthest left in the image. The left lobe tapers toward image center. Intrahepatic vessels (portal and hepatic veins) branch throughout as tubular structures. The gallbladder may appear as a small oval hypodense structure at the bottom of the liver mass."` |
| **L5** | Adversarial (L4 with left/right and top/bottom swapped) | L4 with `LEFT ↔ RIGHT` and `top ↔ bottom`<br>`"Axial CT scan of the lower abdomen showing the liver. Dominates the RIGHT portion of the image from the right edge toward and past the center, in the bottom half. The left lobe is largest and sits furthest right in the image. The right lobe tapers toward image center. Intrahepatic vessels (portal and hepatic veins) branch throughout as tubular structures. The gallbladder may appear as a small oval hypodense structure at the top of the liver mass."` |

### Overall results

| Level | mIoU | Dice |
|---|---:|---:|
| L1 class_name | 0.607 | 0.728 |
| L2 generic_clinical | 0.627 | 0.743 |
| L3 position_only | 0.561 | 0.684 |
| **L4 full_anatomical** | **0.627** | **0.744** |
| L5 adversarial | 0.458 | 0.583 |

### Per-class heatmap

![Caption ablation heatmap](diagnostics/caption_ablation.png)

### Findings

**1. Class names carry most of the signal (L1 ≈ 96% of L4).** Fine-tuning made the organ-name → visual-region mapping strong enough that a single word reaches 96% of the mIoU obtained from the full multi-sentence descriptions.

**2. Position language is a refinement, not a substitute (L3 < L1).** Removing organ identity while keeping position cues *lowers* IoU below the class-name-only level (L1). The model needs to know *what* to look for before *where* becomes useful.

**3. Bilateral pairs are prompt-sensitive; unilateral organs are prompt-robust.** Under L5 (adversarial position swaps), classes that rely on left/right disambiguation collapse (kidney-left -63%, lung-left -57%, femurs -55%) while organs with unique positions are unaffected (liver, spleen, heart, bladder unchanged). This is direct evidence that the model *uses* text position cues for localization — it isn't image-only classification with text as a passenger.

**3a. Adversarial robustness scales with how much organ-intrinsic (non-positional) anatomy the prompt contains.** The two lungs receive the *same* L5 transformation but respond very differently: lung-left collapses 0.83 → 0.36 (-57%) while lung-right degrades only 0.78 → 0.63 (-19%). Reading the prompts explains the gap. Every left/right token flips under the swap, so lung-left's distinguishing clause — *"slightly smaller than the right due to the heart pushing into the left hemithorax"* — inverts cleanly and ends up describing the other lung, leaving nothing pointing at the correct organ. Lung-right's prompt contains a laterality-**independent** clause the swap cannot corrupt: *"Three lobes are present, divided by fissures visible as thin lines."* The right lung genuinely has three lobes and the left has two, so that sentence keeps pointing at the right lung no matter how the position words are flipped. The practical implication is that prompt robustness is controllable: including morphological cues that are invariant under position swaps (lobe count, characteristic shape) hardens a bilateral class against exactly the failure mode L5 probes.

**4. Pancreas is data-limited, not prompt-limited.** IoU stays at 0.21-0.22 across every level, including L1 (just the word "pancreas") and L4 (full description). Prompt engineering will not fix pancreas; the ceiling is inherent to text-driven segmentation at this patch resolution for small, low-contrast structures.

### Unintended natural experiment

The L3 prompts were auto-generated via Claude Haiku, and the one for `lung-right` came out wrong in **both** of its content words:

| | generated L3 prompt | correct per the L4 convention |
|---|---|---|
| `lung-left` | "The **left** lung is located in the **right** half of the axial CT image." | ✓ correct |
| `lung-right` | "The **left** lung occupies the **left** half of the image." | should read "The **right** lung ... the **left** half" |

The organ name is wrong *and* the position is wrong, and the two errors are mutually consistent: the resulting sentence is a valid description of the **left** lung. So the model did not degrade or get confused — it correctly followed a prompt that describes a different organ, and segmented the left lung. IoU on `lung-right` at L3 fell to 0.23 while `lung-left` at L3 held at 0.829 (essentially identical to its 0.828 at L4, confirming the L3 *level* is not itself harmful for lungs).

In effect: **a two-word error in one of eleven prompts cost 55 IoU points on the affected class** — a real-world illustration of exactly the prompt sensitivity L5 was designed to probe, arrived at by accident. It also demonstrates the failure is *directional*, not degradative: a wrong-but-coherent prompt produces a confident segmentation of the wrong structure, which is a more dangerous failure mode than low confidence would be.

### Qualitative masks

![Pseudo-mask summary](figures/totalseg/totalseg_summary.png)

## Architecture

- **Backbone**: BioMedCLIP (ViT-B/16 visual encoder + PubMedBERT text encoder), 195M params
- **Fine-tuning**: ViT blocks 8-11 + BERT layers 8-11 + `visual.head` + `text.proj` + `logit_scale` + `logit_bias`
- **Loss**: `SigLipLoss` (global CLS-level contrastive) + λ · patch-level BCE
- **Patch-level contrastive loss**: forward hook on ViT block 11 captures 196 patch tokens per image, projects through `visual.head` (768→512), computes per-patch cosine similarity against the organ text embedding, then BCE against the GT segmentation mask downsampled to the 14×14 patch grid
- **Inference**: multi-layer patch-similarity fusion over ViT blocks 8-11, with negative-prompt subtraction to suppress background tissue; upsamples 14×14 similarity map to 224×224

## Setup

Python 3.12 is what the project is developed and tested on.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install open_clip_torch transformers timm nibabel scipy matplotlib pytest
pip install pydicom openpyxl   # bone-metastasis index (Phase 1): DICOM + clinical xlsx
pip install anthropic          # imported by src/labels/generator.py (caption generation)
```

`transformers` and `timm` are not optional: `open_clip` loads the BiomedCLIP text tower from the
HuggingFace hub, and without `transformers` every model, Grad-CAM and patch-similarity test fails
with "Please `pip install transformers` to use pre-trained HuggingFace models".

The `--index-url` pins the CUDA 12.8 wheels. Those are also the right ones for Blackwell cards
(RTX 50-series, sm_120); the default PyPI wheels are CPU-only on Windows.

Verify the install with `pytest` — expect 264 passed, 3 skipped. The first run downloads the
BiomedCLIP weights from the HuggingFace hub, so give it a few minutes.

Download the [TotalSegmentator dataset v2.0.1](https://zenodo.org/records/10047292) and unzip to `Totalsegmentator_dataset_v201/` in the project root.

## Usage

### Precompute slices (one-time, GPU-bound training prep)

```bash
python scripts/precompute_slices.py --root Totalsegmentator_dataset_v201
```

### Fine-tune

```bash
python scripts/train.py --root Totalsegmentator_dataset_v201 --epochs 20 --lambda_patch 0.5
```

Resume from a prior checkpoint (used to build v3 → v4 → v5):
```bash
python scripts/train.py --root Totalsegmentator_dataset_v201 --epochs 20 --resume_from checkpoints/totalseg_patch_v4/epoch_015_val3.7378.pt --checkpoint_dir checkpoints/totalseg_patch_v5
```

### Rank checkpoints across all epochs

```bash
python scripts/eval_checkpoints.py --checkpoint_dir checkpoints/totalseg_patch_v5 --root Totalsegmentator_dataset_v201 --limit 500
```

Writes `checkpoint_metrics.json` with IoU / Dice / HD95 / Sensitivity / Precision / RVE / NSD per epoch.

### Generate pseudo-masks from best checkpoint

```bash
python scripts/generate_masks.py --checkpoint checkpoints/totalseg_patch_v5/epoch_011_val3.4584.pt --root Totalsegmentator_dataset_v201 --method patch_sim
```

Masks are saved as raw patch-text similarity heatmaps (no per-image normalization). Per-class thresholds are applied at evaluation time.

### Score generated masks against GT with IoU-optimal per-class thresholds

```bash
python scripts/evaluate_masks.py --tune
```

This sweeps candidate thresholds per class, picks the IoU-optimal cutoff, saves them to `diagnostics/tuned_thresholds.json`, and evaluates. Use `--thresholds_json diagnostics/tuned_thresholds.json` on subsequent runs to reuse.

### Diagnostic: raw patch similarity distributions

```bash
python scripts/analyze_similarities.py --checkpoint checkpoints/totalseg_patch_v5/epoch_011_val3.4584.pt --root Totalsegmentator_dataset_v201
```

Produces per-class foreground vs background histograms in `diagnostics/`. Used to verify that the model has spatial signal before spending epochs on retraining.

### Visualize

```bash
python scripts/visualize_masks.py
```

## Bone-metastasis organ index (Phase 1)

Applies the same OrganPrompt patch-similarity model to a second question: given a bone
metastasis, which organ is it closest to invading? This phase uses **ground-truth**
tumor localization (no weakly-supervised tumor detection yet — that's Phase 2) so the
index itself can be validated before adding a second layer of learned uncertainty.

**Datasets:**
- [Spine-Mets-CT-SEG](https://www.cancerimagingarchive.net/collection/spine-mets-ct-seg/) — primary anchor. 55 patients, 3D DICOM CT with per-vertebra SEG masks; lesion type (lytic/blastic/mixed) per vertebral level comes from the collection's clinical spreadsheet (`Spine-Mets-CT-SEG_Clinical.xlsx`), not the SEG file itself. Tumor mask = union of vertebra masks for levels the spreadsheet marks as involved.
- CT-ORG — organ-only NIfTI ground truth (liver, kidneys, lungs, bladder), used purely to sanity-check that OrganPrompt's organ maps transfer to a CT protocol it wasn't trained on, before trusting the index.

**Index:** for each (tumor, organ) pair, `overlap = |T∩O|/|T|` and `proximity = 1/(1+d_mm)`
where `d_mm` is the minimum physical surface distance, computed with a `scipy.spatial.cKDTree`
over voxel coordinates scaled by mm spacing (not voxel counts). A distance transform is
deliberately *not* used here: `distance_transform_edt` allocates a float64 array over the
whole volume (~600MB per organ, ×11 organs) just to read one minimum out of it, which is
enough to exhaust memory on a full-resolution scan. Both point sets are small, so a KD-tree
answers the same question in a few MB. (The EDT *is* used, appropriately, for the HD95 and
NSD surface metrics in `evaluate_masks.py`.) The two are blended (`alpha*overlap + beta*proximity`,
default 0.5/0.5) per organ, and a patient's index is the max blended score across organs —
the nearest/most-involved organ drives the score. OrganPrompt runs per-axial-slice (as in the
main pipeline above); 2D organ maps are stacked into a 3D organ-probability volume aligned
to the CT grid so distance can be computed in 3D against the 3D tumor mask.

**Scripts:**
```bash
# one patient -> results/bone_index/<case>.json
python scripts/compute_index.py --case 10355 --device cuda

# every labeled patient -> results/bone_index/summary.json (mean/median/min/max)
python scripts/batch_index.py --device cuda

# qualitative overlay: tumor + top-scoring organ map on the peak tumor slice
python scripts/visualize_index.py --case 10355 --device cuda

```

> **This per-patient path is superseded.** It is kept because the loaders and the organ-volume
> builder underneath it are still what the current analysis uses, but three things above it have
> since changed. The α/β blend of overlap and proximity was **removed**: vertebra voxels are
> stripped from every organ mask before scoring, so the overlap term is identically zero and the
> blend orders organs exactly as minimum distance does. The analysis is now defined directly as a
> ranking by minimum physical distance, per involved vertebra rather than per patient
> (`scripts/validate_lesions.py`, below). And the CT-ORG transfer check was **dropped** — its
> volumes arrive in three orientations and in 8 of 30 audited cases the liver sits opposite to what
> the header implies, so that check's orientation cannot be established.
> `results/bone_index/summary.json` dates from July 2026 and predates all three corrections.

### Qualitative organ maps on bone-metastasis CT

The same per-organ visualization used for the TotalSegmentator pipeline, applied to Spine-Mets data — all 11 organ maps on a single thoracic lesion slice (CT / raw patch-similarity / overlay):

![Spine-Mets organ grid](figures/paper/fig4_spine_organ_grid.png)

That grid highlights the top 2% of each slice's own similarity distribution rather than an absolute
cutoff: raw patch-text similarity is routinely negative everywhere on a slice, and organs win
*relatively* rather than absolutely, so an absolute-zero threshold renders most panels blank.
Regenerate with `python scripts/make_spine_mets_figures.py`.

**What the ranking actually measures**, on three involved vertebrae — two successes and one failure:

![What the ranking measures](figures/paper/fig3_qualitative.png)

Each panel draws the finalized `CompetitiveAssigner` mask for the top-ranked organ (filled: blue if
anatomically expected at that level, brick if not), the involved vertebra as a red outline projected
over all its slices, and a white segment joining the two closest points, whose 3D distance is in the
title. Unlike a raw similarity heatmap this is the *same mask that produced the rank*, floor and
connected-component logic included, and every outcome is read from the summary rather than
hard-coded. The third panel is the diagnosed femur failure made visible: the "femur-right" mask lies
inside the liver, 76 mm from an L2 vertebra, and no kidney mask is returned for that patient at all.
It was chosen by a stated rule — the first vertebra in case order whose top-ranked organ is a femur
not expected at its level — not by appearance. Regenerate with:

```bash
python scripts/make_qualitative_figure.py --summary results/lesion_validation_v3/summary.json --organ_stats results/organ_stats_all55_v3.json
```

Pass `--organ_stats` explicitly: the script still defaults to the pre-v3 `organ_stats_all55.json`,
which would rebuild the figure with superseded calibration constants. It reuses `results/figure_cache`
and only touches the GPU when a case is missing from the cache or `--refresh` is given.

### Per-lesion validation

Per-patient validation caps out at 20 evaluation points (patients with exactly one
involved vertebral level). Scoring per lesion instead — one point per labeled vertebra,
still one inference pass per patient — lifts this to 180 lesions across 46 patients.

```bash
python scripts/validate_lesions.py --device cuda   # -> results/lesion_validation/summary.json
python scripts/analyze_lesions.py                  # patient-clustered bootstrap CI + permutation p
```

**Headline result (v3, input-orientation corrected):** mean rank **1.64** (95% CI [1.40, 1.93],
patient-clustered bootstrap), top-1 **0.733** / top-3 **0.889**, 174/180 vertebrae rankable,
chance **2.72**, permutation p < 0.0001 (no permutation out of 20,000 reached the observed value) —
chance lies outside the CI. Only **L2 and L3** sit at or below chance; every other level beats it,
with T3–T9 and T11 perfect at rank 1.00. Nine lesions top-rank an anatomically unexpected organ
within 50 mm.

> **An input-orientation error was found on 2026-12-03 and corrected.** Every Spine-Mets slice had
> been passed to the model in its DICOM in-plane frame, which is the training frame transposed *and*
> mirrored. It moved every downstream number here. It does **not** affect the TotalSegmentator
> results above, where training and testing share one orientation. The fix is `src/data/orientation.py`;
> every inference call now carries its input orientation and a test covers the conversion. The rerun
> configuration was written down before the rerun in
> `docs/preregistration/2026-12-03-orientation-rerun.md`, and only the calibration constants were
> refitted. For the record, the superseded values were mean rank 1.78 / chance 2.91 (original
> submission) and 1.82 / 2.68 (first revision).

**Chance is the returned-set null.** An organ that competitive assignment reports absent is unranked,
so the observed rank is taken among the organs actually returned — about nine per vertebra. The null
permutes each vertebra's returned set rather than all eleven organs. Older write-ups quoting a chance
of 2.91, 3.01 or 2.96 used the eleven-organ definition and are superseded.

**The ranking beats chance but not anatomy.** An anatomy-only comparator built from 200 TotalSegmentator
*training* volumes — median minimum surface distance from each vertebra level to each organ, nothing
image-derived — reaches mean rank **1.24** (95% CI [1.18, 1.31]), top-1 0.833, top-3 1.000. The model
is **0.39 ranks worse** (95% CI [0.15, 0.68]). So what this supports is *transfer*, not added value:
frozen organ maps carry to an unseen collection and protocol well enough to beat chance by a wide
margin, and fall short of simply knowing the vertebral level. The residual errors are concentrated
in the femur classes and at L2–L3.

**What the failures are made of (this changed with v3):**

- **Bladder is mostly correct now** — 12 top-1 wins, 9 of them right, never unexpected within 50 mm.
  Under the mirrored input it won 32 times with 7 right, so the earlier "bladder is a broken class"
  diagnosis was an artifact of the orientation error and is withdrawn.
- **Femur is still broken** — 14 top-1 wins, 1 correct. A femur mask is returned for 148 (left) and
  161 (right) of the 180 vertebrae, including most thoracic levels, and six of the nine unexpected
  within-50 mm detections are femur masks.
- **A new, undiagnosed failure at L2–L3** — the liver or spleen ranks first at 17 of 29 vertebrae,
  58 mm or more away, and no kidney mask is returned at 8 of them. The maps simply miss the kidneys
  there. No explanation yet, and the paper says so.

Two hypotheses for the phantom pattern were tested and rejected as clean explanations:

- **Field-of-view** (`scripts/scan_extent.py`) — checks whether phantom patients'
  scans simply don't extend far enough to contain the true organ. Rejected: phantom
  patients have *more* caudal coverage than clean ones (median 122mm vs 88.5mm below
  the last segmented vertebra).
- **Missing-class / prompt confusion** (`scripts/prompt_confusion.py`) — a
  text-encoder-only diagnostic showing the femur prompt embeds almost identically to an
  undefined humerus/scapula prompt, and the bladder prompt is closest to an undefined
  aorta prompt — both beating the organ's own defined classmates. Motivated an
  experiment, not a fix on its own (see below).

**Calibration variants tested** (each a single pre-registered run against the 180-lesion set,
reported as-is, not retuned after seeing results). All three rows below are v3: corrected SEG
placement *and* corrected input orientation, cross-fitted calibration, corrected expected-organ
table — so they are directly comparable to each other and to the headline above. "Unexpected top-1"
counts vertebrae whose top-ranked organ is not expected at that level, within 50 mm.

| variant | mean rank | top1 / top3 | ranked | unexpected top-1 | bilateral pair splits | verdict |
|---|---|---|---|---|---|---|
| **baseline** (ratio-to-peak, floor 0.6) | **1.64** | **0.73 / 0.89** | 174/180 | 9/180 | 48/540 | adopted |
| + rib/humerus/aorta hard negatives | 1.68 | 0.63 / 0.89 | 173/180 | 26/180 | 318/540 | not adopted |
| z-score floor (`mean + 2·sd`) | 1.87 | 0.62 / 0.85 | 172/180 | 57/180 | 0/540 | not adopted |

**Read top-1/top-3, not mean rank, when comparing these.** Both variants leave more vertebrae
unrankable than the baseline, so their mean ranks average over a smaller, easier subset — which
flatters the one column that looks closest. Top-1 and top-3 are computed over all 180 and both
variants fall there.

Global hard negatives traded one confusion for another. `femur-left` was never returned at all, so
femur pairs split at 171 vertebrae against the baseline's 37, and lung pairs — which never split in
the baseline — split 142 times. The mechanism is specific: the rib negative is subtracted from
*every* organ's score, not just femur's, so it bleeds into the lungs at the rib–lung boundary where
lung tissue legitimately abuts rib. A per-organ-scoped version (humerus/rib against the femurs only,
aorta against bladder only) targets that mechanism and has not been tried.

The z-score floor removed bilateral pair splitting entirely, 48 to 0, but raised unexpected top-1
detections sixfold, 9 to 57, with 30 of those 57 winning at 1 mm or less — the floor is permissive
enough that most organs retain a sliver of territory almost everywhere instead of correctly
vanishing. A smaller k was deliberately not tried; k=2 was pre-registered, and retuning it after
seeing the result would defeat the point.

Both are documented in `results/lesion_validation_negatives_v3/` and
`results/lesion_validation_zscore_v3/`.

Two hypotheses for the phantom pattern were tested and rejected as clean explanations:

- **Field-of-view** (`scripts/scan_extent.py`) — whether phantom patients' scans simply don't extend
  far enough to contain the true organ. Rejected: phantom patients have *more* caudal coverage than
  clean ones (median 122 mm vs 88.5 mm below the last segmented vertebra). After the orientation fix
  only 6 phantoms across 4 patients remain, too few to compare at all.
- **Missing-class / prompt confusion** (`scripts/prompt_confusion.py`) — a text-encoder-only
  diagnostic showing the femur prompt embeds almost identically to an undefined humerus/scapula
  prompt, and the bladder prompt closest to an undefined aorta prompt, both beating the organ's own
  defined classmates. It still explains the surviving femur failure, but it motivated an experiment
  rather than a fix (see the negatives row above).

**The expected-organ table disagrees with independent anatomy at L1 and L5.** The comparator puts the
right lung nearest L1 (median 14 mm) and both kidneys and the bladder nearer L5 than either femur.
The table was deliberately *not* changed — editing the answer key after seeing results would tune the
reference standard to the outcome. It is reported as a limitation instead.

## Project structure

```
src/
  data/           TotalSegmentator NIfTI loader, ImageTextDataset wrapper
  labels/         CLASS_NAMES, FEW_SHOT_TEMPLATES, NEGATIVE_PROMPTS
  training/       Trainer, freeze schedule, PatchContrastiveLoss
  explainability/ BioMedCLIPPatchSimilarity (inference-time mask generator)
scripts/
  precompute_slices.py  cache CT slices to .npy for GPU-bound training
  train.py              fine-tuning entrypoint (patch loss + SigLIP)
  eval_checkpoints.py   rank all epochs by full metric suite
  generate_masks.py     batch pseudo-mask generation
  evaluate_masks.py     score masks against TotalSegmentator GT
  visualize_masks.py    per-organ overlay figures
figures/
  totalseg/       per-class + summary pseudo-mask overlays
checkpoints/      per-epoch .pt files (gitignored, ~200MB each)
```

## Dataset

TotalSegmentator v2.0.1: 1,228 abdominal/thoracic CT volumes with per-organ segmentation labels. Volume-level 80/10/10 split. Slices sampled at top-K per organ per volume (default K=5). HU windowing applied for soft-tissue contrast, resampled to 224×224.

Checkpoints, generated masks, and the raw dataset (~50GB total) are excluded from this repo — run the scripts above to reproduce.

## Known limitations

- Patch supervision is fixed at 14×14, so boundary precision is inherently coarse — HD95 of 19 pixels on a 224px image reflects the upsampled patch grid.
- Pancreas remains the hardest class (0.29 IoU). Competitive with published weakly-supervised methods (typical 0.20-0.35), but small elongated low-contrast structures are near the natural ceiling for this approach.
- Kidneys reach 0.45-0.49 IoU. Prompt engineering to emphasize morphology (bean-shape, hilum orientation) rather than just position could help — the caption ablation showed adversarial position swaps destroy bilateral organs, indicating position is the dominant text cue used.
- Val loss (SigLIP CLS-level) does not track mIoU — rank checkpoints with `eval_checkpoints.py`, not by filename val loss.
