# Superseded — do not quote these numbers

Everything in this directory was produced in **July 2026** and predates all three corrections found
during peer review. Nothing in the current analysis reads it.

## Why it is wrong

1. **SEG/CT orientation.** The SEG stored its column direction as `(0,-1,0)` and the CT as `(0,1,0)`;
   the loader pasted them index-for-index, mirroring every vertebra front to back. Raised by
   Reviewer 5 and fixed in R1.
2. **Calibration leak.** Constants were fitted on patients later re-admitted to the evaluation.
   Replaced with nested patient-level cross-fitting (5 folds, seed 20260929).
3. **Input orientation.** Every slice reached the model in its DICOM in-plane frame `("P","L")`,
   which is the training frame `("R","A")` transposed *and* mirrored. Found 2026-12-03; it moved
   every downstream number.

## And the quantity itself is retired

These files hold a per-patient `index` = `alpha*overlap + beta*proximity`, the Equation (2) blend.
Vertebra voxels are stripped from every organ mask before scoring, so the overlap term is
**identically zero** and the blend orders organs exactly as minimum distance does. Reviewer 5 raised
this; the weights were removed and the analysis is now defined directly as a ranking by minimum
physical distance, scored **per involved vertebra** (n=180) rather than per patient (n=20).

## What to use instead

```
results/lesion_validation_v3/summary.json
```

Mean rank 1.64, 95% CI [1.40, 1.93]; top-1 0.733; top-3 0.889; 174/180 rankable; chance 2.72
(returned-set null); p < 0.0001. Produced by `scripts/validate_lesions.py` and analysed by
`scripts/analyze_lesions.py`.

This directory is kept because `scripts/compute_index.py` and `scripts/batch_index.py` still write
here, and the loaders and organ-volume builder beneath them are still what the current analysis
uses. The outputs are not.
