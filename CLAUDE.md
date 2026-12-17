# OrganPrompt

Text-prompted organ localization in CT from coarse patch-level supervision, via fine-tuned BiomedCLIP
patch-similarity, with an exploratory application to organ distance from metastasis-involved vertebrae.
Three phases: a frozen training pipeline (Phase 1), the downstream metastasis analysis (Phase 2), and
the BSPC peer-review cycle (Phase 3, current work).

**Do not call the supervision "weakly supervised."** Reviewer 5 established that pooling ground-truth
masks to a 14x14 grid is coarse, mask-derived *spatial* supervision. The term was removed from the
title, abstract and claims in R1 and must not come back.

## Project map

```
Phase 0 — OrganAMNIST prototype           DELETED (proved the idea, then removed)
       |
       v
Phase 1 — TotalSegmentator training       FROZEN, checkpoint v5, mIoU 0.651
  Grad-CAM -> patch-similarity engine (src/explainability/patch_similarity.py)
  patch-contrastive loss + multi-layer fusion (ViT blocks 8-11)
  caption ablation -> FEW_SHOT_TEMPLATES (src/labels/templates.py)
  inference-time calibration (mIoU 0.574 -> 0.633, no retrain)
  checkpoint: checkpoints/totalseg_patch_v5/epoch_011_val3.4584.pt
       |
       v
Phase 2 — Downstream organ ranking         FROZEN at v3
  data loaders (Spine-Mets DICOM/SEG, src/data/spine_mets.py)
  distance ranking (src/tumor/index.py; the overlap term is identically zero — see below)
  per-patient validation (n=20) -> bilateral-pair fix, calibration-leak fix
  per-lesion validation (n=180) -> SIGNIFICANT, p<0.0001
  three corrections found in review: SEG placement, calibration leak, input orientation
       |
       v
Phase 3 — BSPC peer review                 ACTIVE
  BSPC-D-26-16296, major revision -> R1 submitted 2026-10-11
  R1: Reviewer 3 (Q1-Q9) + Reviewer 5 (points 1-4) -> Reviewer 3 ACCEPTED
  R2: Reviewer 6 (points 1-4) + self-found orientation bug -> submitted 2026-12-05
       |
       v
  Awaiting the editor's R2 decision         YOU ARE HERE
```

Docs: `docs/plans/2026-07-23-bone-metastasis-index-phase1.md` (implementation plan),
`docs/specs/2026-07-23-bone-metastasis-index-design.md` (design spec),
`docs/preregistration/2026-12-03-orientation-rerun.md` (the v3 rerun, written before the results).

## Current state (Phase 3)

**R2 was submitted on 2026-12-05** (deadline was Dec 30). Editorial Manager built a 51-page PDF, checked
page by page. No decision yet. Everything below is the v3, orientation-corrected state.

- **Headline (v3):** 180 involved vertebrae / 46 patients. Mean rank **1.64**, 95% CI [1.40, 1.93]
  (patient-clustered bootstrap), top-1 **0.733**, top-3 0.889, ranked 174/180, chance **2.72**,
  p < 0.0001. Unexpected organ ranked first within 50 mm: **9** (was 35).
- **Chance is now the returned-set null.** An organ that competitive assignment reports absent is
  unranked, so the rank is taken among the organs actually returned (~9 per vertebra). The null
  permutes each vertebra's returned set: (m+1)/(k'+1). Disclosed to the reviewers as a self-found
  error. Earlier figures of 2.91 / 3.01 / 2.96 were the old eleven-organ definition — do not quote them
  except as labelled history.
- **The ranking beats chance but not anatomy.** An anatomy-only comparator built from 200
  TotalSegmentator *training* volumes (median minimum surface distance per vertebra level, seed
  20261202) reaches mean rank 1.24 [1.18, 1.31], top-1 0.833, top-3 1.000. The model is **+0.39 ranks
  worse** [0.15, 0.68]. The supported claim is therefore **transfer, not added value**: frozen organ
  maps carry to an unseen collection and protocol well enough to beat chance by a wide margin, and
  fall short of knowing the vertebral level alone.
- **Per-level (v3):** T3-T9 and T11 perfect at 1.00. T1 1.14, T2 1.10, T10 1.20, T12 1.30, L1 1.18,
  L4 2.23, L5 2.15 all beat their own chance. **Only L2 (4.33 vs 3.41, n=9) and L3 (3.86 vs 3.63,
  n=14) sit at or below chance.** The old "T12/L1/L2/L5" band was a v2 artifact and is gone.
- **The failure diagnosis changed with v3, and the paper says so:**
  - **Bladder is mostly correct now** — 12 top-1 wins, 9 of them right, never unexpected within 50 mm.
    Under the mirrored input it won 32 times with 7 right. **The "bladder is a broken class" claim is
    withdrawn in print.** Its spurious wins were the orientation error, not spurious masks.
  - **Femur is still broken** — 14 top-1 wins, 1 correct. A femur mask comes back for 148 (left) and
    161 (right) of the 180 vertebrae, including 90 and 101 of the 108 thoracic ones. Six of the nine
    unexpected-within-50 mm detections are femur masks. `scripts/prompt_confusion.py` still explains
    it (the femur prompt embeds almost identically to humerus/scapula) and fig3 still shows winning
    femur patches sitting on ribs.
  - **A new, undiagnosed failure:** at L2 and L3 the liver or spleen ranks first at 17 of 29 vertebrae,
    58 mm or more away, and no kidney mask is returned at 8 of them. The maps simply miss the kidneys
    there. The paper reports this without an explanation, which is the honest position.
- **Presence detection is the main gap.** Under the evaluation thresholds OrganPrompt returns a small
  spurious mask (median 1-5% of the image) on 70% (femur-right) to 99% (kidney-left) of organ-absent
  slices; the lungs are the exception at 14-22%. The linear probe is lower on 9 of 11 classes. The
  thresholds were tuned to maximize IoU where the organ *is* present, which rewards permissive
  cut-offs. **A thresholded mask is not evidence that the organ is present**, and a returned mask
  should not be used for a distance estimate without an independent presence check.
- **Equal-supervision comparison.** A text-free linear probe on the same frozen features and the same
  targets reaches 0.646 mIoU against 0.651. Volume-level paired bootstrap (10,000 draws): **+0.006
  mIoU [-0.0003, +0.012]**, Dice +0.004 [-0.002, +0.011]. The interval includes zero. **"On par" was
  removed throughout and no equivalence claim is made** — there is no pre-specified margin, and
  choosing one now would be post hoc.

### Corrections found and disclosed across the review (all self-reported)

1. **SEG/CT orientation (R1).** The SEG stored its column direction as (0,-1,0) and the CT as (0,1,0);
   the loader pasted them index-for-index, mirroring every vertebra front to back. Raised by Reviewer 5.
2. **Calibration leak (R1).** Constants fitted on patients who were later re-admitted to the evaluation.
   Replaced with nested patient-level cross-fitting, 5 folds, seed 20260929. Raised by Reviewer 5.
3. **Input orientation (R2, self-found 2026-12-03).** Every Spine-Mets slice reached the model in its
   DICOM in-plane frame ("P","L"), which is the training frame `TRAINING_AXES=("R","A")` transposed
   **and** mirrored. Found while fixing Appendix Figure B.1 being sideways. It moved every downstream
   number. **TotalSegmentator results are unaffected** — training and testing shared one orientation,
   so 0.651 mIoU, the probe comparison and the prompt ablations all stand.
4. **Chance null (R2, self-found).** See above.
5. **Ablation checkpoint (R2, self-found).** The prompt ablation ran on Patch-tuned-III weights with the
   calibrated readout (the "Calibrated" row, 0.633), not the Final checkpoint. Section 3.4 now says so.

### Rejected and tested-not-adopted, re-confirmed on v3

- **Field-of-view: rejected.** `scripts/scan_extent.py` showed phantom patients have *more* caudal
  coverage, not less. On v3 only 6 phantoms across 4 patients remain, too few to compare at all.
- **T11/T12 lung ground truth: fixed (R1 era).** The `EXPECTED` table dropped lungs abruptly after T10;
  the literature (PMID 19589417 + others, `docs/references/anatomy-citations.md`) puts the costophrenic
  recess at T11 or below. Decided from the literature first, then applied.
- **Global hard negatives: tested, not adopted.** v3: mean rank 1.68, top-1 0.633, top-3 0.894, against
  the baseline's 1.64 / 0.733 / 0.889, and bilateral pair splits blow up to 318/540 (femur 171, lung
  142) against the baseline's 48/540. The rib negative, subtracted from every organ, bleeds into lung's
  own scoring at the rib-lung boundary. Results: `results/lesion_validation_negatives_v3/`.
- **Z-score calibration (k=2, pre-registered): tested, not adopted.** v3: 1.87 / 0.617 / 0.850, with
  pair splits at **zero** (perfect) but unexpected detections up to 57. The floor is too permissive —
  most organs retain a sliver of territory almost everywhere instead of correctly vanishing. Results:
  `results/lesion_validation_zscore_v3/`.
- **Caveat when comparing variants:** they leave more vertebrae *unrankable* than the baseline, so
  their mean ranks average over a smaller, easier subset. **Quote top-1 and top-3, not mean rank
  alone** — both variants fall there.
- **The overlap term is identically zero.** Vertebra voxels are removed from every organ mask before
  scoring, so the alpha/beta blend of Equation (2) orders organs exactly as minimum distance does.
  Raised by Reviewer 5; the weights were removed and the analysis is now defined directly as a ranking
  by minimum physical distance.
- **The `EXPECTED` table disagrees with independent anatomy at L1 and L5.** The comparator puts the
  right lung nearest L1 (median 14 mm) and both kidneys and the bladder nearer L5 than either femur.
  **The table was deliberately not changed** — editing the answer key after seeing results would tune
  the reference standard to the outcome. Reported as a limitation instead.
- **CT-ORG transfer check: removed from the paper.** Its volumes arrive in three orientations and in
  8 of 30 audited cases the liver sits opposite to what the header implies, so that check's orientation
  cannot be established.

## Future steps, roughly in order

1. **Wait for the editor's R2 decision.** Nothing in the manuscript should move until it arrives. If it
   comes back with another round, the R2 structure under `paper/revision/` is the template for R3.
2. **Figure 1 panel B is current** but the editable diagram lives *inside* `pipeline.png`
   ("include a copy of my diagram"). `paper/figures_for_upload/pipeline.drawio` is a stale pre-R1 copy —
   don't open it. Use `pipeline_R2_current.drawio`.
3. **Per-organ-scoped negative prompts, still untried.** The global-negative failure has a specific
   diagnosed cause (rib subtracted from every organ, not just femur). A scoped version — humerus/rib
   only against femur-left/right, aorta only against bladder — targets exactly that mechanism. On hold;
   not to be launched without discussion, given eval-set fatigue.
4. **The L2/L3 kidney miss is undiagnosed** and is the most interesting open question in the analysis.
   Any investigation needs fresh pre-registration.
5. **Bone-tumor + metastasis-index dataset extension** (separate, lower priority) — same algorithm on a
   new tissue target; paper strategy TBD.

## Standing rules

- **Never run `git commit` or `git push`.** Not when it looks approved, not when a checkpoint seems
  like the natural place for one, not when a bundled question got a short "yes". The user makes every
  commit and every push.
- **Always hand over the commit and push commands** once work is in a committable state — don't wait
  to be asked. Give `git add` with explicit paths, `git status --short` to check staging, the full
  `git commit -m` (message written out, no placeholders), then `git push`. **One command per line, no
  PowerShell backtick continuations** — the user's terminal is often `cmd.exe`, where backticks fail
  silently and nothing gets staged.
- **No `Co-Authored-By` trailer or any AI/Claude mention** in commit messages or history. The AI-use
  declaration is also deliberately absent from the manuscript — the user's call.
- **The user runs the heavy jobs.** Write the script plus tests, verify with unit tests and small
  fixtures, then hand over the exact commands in order, with expected outputs and paths. Quick checks
  (unit tests, a couple of file headers, a one-patient diagnostic under a minute) are fine to run.
  Anything over a few minutes, touching the GPU, or producing a number the paper reports: hand it over.
  Give commands **one per line, no PowerShell backtick continuations** — the user's terminal is often
  `cmd.exe`, where backticks fail silently and nothing gets staged or run.
- **Check in at every major checkpoint** rather than running a whole plan silently. This overrides the
  executing-plans skill's no-pause default.
- **Scripts first, prose afterwards.** Build and run the analysis, then write the text from its output.
- **Manuscript edits go in `paper/revision/R<n>/BSPC-D-26-16296_R<n>_source/main_bspc.tex`.** Never edit
  `paper/main_bspc.tex` — the user rejected and reverted that. Each round is a self-contained snapshot.
- **Do not suggest higher-resolution input.** Upsampling breaks mask generation; the 14x14 ViT-B/16
  patch grid is an accepted architectural constraint.
- **Pre-register experiments on the evaluation set.** Decide the configuration before seeing results;
  report whatever comes back. The eval set has absorbed many comparisons — treat it as scarce.
- **Do not tune ground truth to results.** If an `EXPECTED` table or similar looks wrong, settle it from
  an independent (anatomical) reference before touching it, never by checking which change helps.
- **Every inference call must carry its input orientation.** `slice_axes` is required through
  `organ_volume` / `spine_mets` / `ct_org`; a test covers the conversion on every supported orientation.
  Never add a code path that encodes a slice without converting it to `TRAINING_AXES` first.
- **Rejected explanations, don't re-litigate without new evidence:** see the section above.
- **Verify subagent process claims directly** (`tasklist`/`Get-Process`/`nvidia-smi`), don't trust
  self-reports. A subagent told to switch `--device` mid-task may refuse, silently launch a second
  competing process, or revert even after explicit supersession.
- **Do not use the Agent tool, workflows, or deep-research unless explicitly requested.**

## Environment

- Python 3.12.10 at `.venv/` (created 2026-12-16 on this machine). Use `.venv/Scripts/python.exe`;
  the system Python has no packages. Full suite: **264 passed, 3 skipped**.
- There is no `requirements.txt`, and **`README.md`'s Setup block is incomplete** — it omits
  `transformers`, `timm` and `anthropic`. Without `transformers` every model test errors with
  "Please `pip install transformers` to use pre-trained HuggingFace models"; `anthropic` is needed to
  import `src/labels/generator.py`, which `tests/test_labels.py` collects. The real list is:
  `torch torchvision` (cu128 index) + `open_clip_torch nibabel scipy matplotlib pytest pydicom
  openpyxl transformers timm anthropic`.
- GPU: RTX 5080 Laptop, 16 GB VRAM, driver 616.56. Blackwell (sm_120), so PyTorch **cu128** wheels —
  torch 2.11.0+cu128 lists sm_120 in its arch list and runs. The previous machine had 8 GB, so any
  VRAM ceiling or batch size inherited from it is conservative here.
- LaTeX: `pdflatex`/`bibtex` directly, not `latexmk` — it hangs after a bibtex failure. `latexdiff`
  breaks booktabs rules, which `paper/revision/R2/marked_changes_build/fix_diff.py` repairs.
  `build_r2.sh` in that folder rebuilds the whole R2 package in one command.
- **Bash heredocs collapse `\\`.** Use the Write tool or a script file for LaTeX or Python containing
  backslashes.
- Editorial Manager auto-unpacks the submitted zip and forbids subfolders, so the source zip is flat.
  It does **not** compile LaTeX at revision stage: it links the source files and shows reviewers the
  marked-up PDF.

## Key files

- `src/labels/templates.py` — `CLASS_NAMES` (11 organs, dict keyed by int), `FEW_SHOT_TEMPLATES` (the
  prompts actually used), `NEGATIVE_PROMPTS` (rib, humerus, aorta — tested, not adopted as default;
  opt in via `load_organcam(..., with_negatives=True)`).
- `src/data/orientation.py` — `TRAINING_AXES=("R","A")`, `axes_from_dicom_iop`, `axes_from_affine`,
  `to_axes` (uses `np.swapaxes`, not `.T`, so it survives `(H,W,3)` arrays).
- `src/tumor/assign.py` — competitive cross-organ assignment, bilateral pair grouping, `TYPICAL_PEAK`
  calibration constants, and `CompetitiveAssigner(..., calibration="scale"|"zscore")` — `scale` is the
  unchanged default.
- `src/tumor/index.py` — per-lesion distance scoring (the overlap term is identically zero).
- `src/data/spine_mets.py` — Spine-Mets DICOM/SEG loader, `ct_slice_axes`, per-vertebra coordinates.
- `src/data/scan_extent.py` — header-only scan coverage measurement (no pixels, no model).
- `scripts/validate_lesions.py` / `scripts/analyze_lesions.py` — the per-lesion validation pipeline and
  its patient-clustered statistics, including the returned-set chance null.
- `scripts/anatomy_baseline.py` — the anatomy-only comparator (fit/eval).
- `scripts/linear_probe.py` — the equal-supervision baseline, plus `perslice` and `absent` subcommands.
- `scripts/revision2_analysis.py`, `scripts/audit_input_frames.py` — Reviewer 6 analyses and the
  body-relative orientation audit.
- `scripts/prompt_confusion.py` — text-encoder-only diagnostic behind the femur/humerus confusion.
- `scripts/fit_organ_stats.py` — refits `TYPICAL_PEAK` (use this, not the old `fit_organ_peaks.py`).
- `scripts/make_panel_b_nodes.py`, `scripts/make_node11_ranking.py` — Figure 1 panel B node images.
- `docs/references/anatomy-citations.md` — sources behind the T11/T12 lung fix, for the methods section.
- `paper/revision/R1/`, `paper/revision/R2/` — the two submitted rounds, each self-contained.
  `paper/revision/BSPC-D-26-16296_R2.pdf` is the 51-page PDF Editorial Manager built.
- `_local/` — gitignored, local-only: the exported session logs and their digest, the confidential
  journal documents, and the Zotero export. See `_local/README.md`. Nothing here is needed to run
  the code or rebuild the paper.
- `.superpowers/sdd/2026-09-29-bspc-major-revision/` — the R1 execution ledger, kept as history.

## Memory

Additional context — user preferences, past findings, and project history that predates or supplements
this file — lives in the auto-memory system (`MEMORY.md` and linked files), not duplicated here. The
memory was rebuilt on 2026-12-16 from the exported session transcript after a machine change.
