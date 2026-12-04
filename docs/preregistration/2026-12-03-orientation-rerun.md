# Pre-registration: downstream rerun with the input-orientation correction

Written 2026-12-03, **before** any result with the corrected input frame has been
seen. The paper reports whatever these runs return.

## Why a rerun

While fixing the display of Appendix Figure B.1 we found that Spine-Mets slices
reach the model in a different in-plane frame from the one it was trained in.

- Training (TotalSegmentator, RAS NIfTI, `ct[:, :, z]`): rows toward the patient's
  Right, columns toward Anterior (`TRAINING_AXES = ("R", "A")`).
- Spine-Mets inference (DICOM `pixel_array`): rows toward Posterior, columns toward
  the patient's Left, `("P", "L")`. All 55 patients share this frame and are
  head-first supine (checked from headers).

The second frame is the first transposed and mirrored, so every downstream number
so far was computed on anatomy presented to the model mirrored relative to
training. CT-ORG files come in RAS, LAS and LPS, and in 8 of 30 audited cases the
liver lies on the side opposite to what the header implies, so CT-ORG cannot be
corrected from headers (`results/revision2/input_frame_audit.json`,
`scripts/audit_input_frames.py`).

## The change, and only the change

`src/data/orientation.py` converts every slice into the training frame before
encoding and converts the map back to the native grid (`src/tumor/organ_volume.py`,
required `slice_axes` argument on every inference call). Nothing downstream of the
map changes: lesion coordinates, distances, competitive assignment and its midline
split all stay on the native grid. Every run records
`"input_frame": "converted to training frame"` in its summary.

## Fixed configuration (identical to the round-1 rerun otherwise)

| Setting | Value |
|---|---|
| Checkpoint | `checkpoints/totalseg_patch_v5/epoch_011_val3.4584.pt` (frozen) |
| Stride | 2 |
| SEG placement | geometry-based (`dicom-iop-ipp`), unchanged |
| Cross-fit folds | `results/crossfit_folds.json` (unchanged, seed 20260929) |
| Organ statistics | **refit** under the corrected frame: `results/organ_stats_all55_v3.json` (`fit_organ_stats.py --include_single_level --stride 2`), because the calibration constants are measured on model output |
| Calibration | scale, floor 0.6 (primary); negatives and z-score variants as before |
| Expected-organ table | unchanged (no edits at L1 or L5 despite the comparator disagreement) |
| Chance | returned-set null (round-2 correction), unchanged |

## Runs

| Name | Role |
|---|---|
| `organ_stats_all55_v3.json` | calibration constants, corrected frame |
| `lesion_validation_v3` | **primary** |
| `lesion_validation_negatives_v3` | correction of an already-reported variant |
| `lesion_validation_zscore_v3` | correction of an already-reported variant |

No new variant is added and nothing is retuned after seeing results.

## Endpoints

As before: mean rank vs returned-set chance with patient-clustered CI and
permutation p; top-1/top-3 over all 180; per-level and subgroup tables descriptive;
anatomy-only comparator paired difference (`scripts/anatomy_baseline.py eval`,
comparator fit unchanged); downstream per-class phantom table.

## Commitments

- The paper reports the v3 numbers whatever they are, and states the change from
  v2 in the response letter.
- If bilateral pair-splitting or the bladder/femur phantoms change materially, the
  Discussion is re-derived from the v3 counts, not carried over.
- The CT-ORG sentence is removed from the paper rather than rerun, because its
  input frame cannot be established from headers.
