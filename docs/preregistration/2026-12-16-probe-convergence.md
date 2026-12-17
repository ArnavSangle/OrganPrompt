# Pre-registration — linear probe trained to a validation-based stopping criterion

Written 2026-12-16, **before the run**, in response to Reviewer 6's second point on Revision 2 of
BSPC-D-26-16296. Committed before any result of this run is seen.

## Why

Reviewer 6 observed that the equal-supervision comparison reported +0.006 mIoU (95% CI −0.0003 to
+0.012) against a linear probe whose validation loss was still falling at the end of its five-epoch
schedule, and asked us either to describe the result as a comparison with that specific probe
configuration, or — if a broader claim about performance relative to a text-free approach is retained
— to train the probe to a validation-based stopping criterion and update the paired comparison.

The manuscript retains a performance comparison in its abstract and Conclusion, so we take the second
option. The recorded validation trajectory of the submitted probe
(`checkpoints/linear_probe/train_history.json`) is 0.03088, 0.02585, 0.02375, 0.02255, 0.02195, with
the per-epoch improvement halving each epoch; a geometric extrapolation puts the converged value near
0.0213. The probe is therefore expected to improve by a small but non-negligible amount, of the same
order as the 0.006 difference being defended. We do not know which way the comparison will come out.

## What changes, and what does not

**Changed: the schedule only.** Maximum 20 epochs instead of 5. The reported probe is the epoch with
the lowest validation loss, which is the existing selection rule applied over a schedule long enough
for it to bind.

**Unchanged:** pretrained BiomedCLIP backbone, frozen, no `init_checkpoint`; features the mean of ViT
blocks 8–11 with CLS dropped; a single `nn.Linear(768, 11)`; AdamW, learning rate 1e-3, weight decay
1e-4, **batch 64**, seed 0; the same `14x14` area-pooled targets at > 0.5; the same seed-42 volume
split; per-class thresholds swept on validation and applied to test. The batch size is deliberately
held at 64 despite more VRAM being available on this machine, so that the schedule is the only
difference from the submitted run. `--num_workers` is raised for throughput; it does not affect the
sampling order or the result.

**Extension rule, fixed now:** if validation loss is still falling monotonically at epoch 20, that
fact is reported and the schedule is extended once, to 30 epochs. No further extension.

**One seed, fixed now.** The probe is trained at seed 0 only, matching the single OrganPrompt
fine-tuning run it is compared against. A multi-seed probe mean set against a single-seed OrganPrompt
would quantify training variance on one arm of the comparison and not the other, which is not a
comparison we could interpret. If the converged difference falls within 0.002 mIoU in either
direction — too close to call at this resolution — we will say so and treat a matched multi-seed
comparison on **both** arms as the follow-up, reported as such, rather than reseeding the probe alone.

**Reproduction check, fixed now:** epochs 0–4 of the new run must reproduce the recorded validation
losses above to within 1e-3 (the tolerance allows for different GPU arithmetic on a different card).
If they do not, the run is stopped and investigated before any of its numbers are used.

## Primary endpoint

The paired difference in per-slice mIoU between OrganPrompt (checkpoint
`totalseg_patch_v5/epoch_011_val3.4584.pt`, unchanged) and the converged probe, over the same
TotalSegmentator test slices, with a 95% percentile interval from a bootstrap over the 120 test
volumes, 10,000 draws, seed 0 — the protocol already used in `scripts/revision2_analysis.py`.
Secondary: the same paired difference in Dice, the per-class differences (descriptive), and the
probe's organ-absent slice rates.

## Reporting commitment

**The result of this run is reported whatever it is.** The submitted five-epoch result is retained in
the manuscript as labelled history, as the earlier downstream versions already are. The manuscript
wording for each outcome is fixed here, so that no wording choice is made after the result is known:

- **Converged probe mIoU below OrganPrompt's 0.651.** The abstract and Conclusion report the new
  difference and state that the probe was trained to a validation-based stopping criterion. No
  equivalence claim is made, as before, since there is no pre-specified margin.
- **Converged probe mIoU at or marginally above 0.651, interval still spanning zero.** The abstract
  and Conclusion say the method is comparable to, or marginally behind, a converged text-free probe
  on this metric, and that what the text adds is that the organ is selected by a written prompt with
  nothing between the prompt and the mask.
- **Converged probe higher with an interval excluding zero in its favour.** The abstract and
  Conclusion state plainly that a text-free probe on the same frozen features is the more accurate of
  the two on this metric, and the contribution is restated as the prompt interface and its
  inspectability, which the ablation and the adversarial prompt swap already support independently.
  The downstream analysis and the prompt ablations are unaffected either way.

Under every outcome, the sentence identifying the probe as under-trained at five epochs is removed,
because it will no longer be true of the reported probe.

## Outputs

New paths, so that every submitted R2 artifact stays reproducible:

- `checkpoints/linear_probe_converged/`
- `results/equal_supervision_converged/probe.json`
- `results/revision2_converged/perslice_probe.json`, `absent_probe.json`, `analysis.json`

The OrganPrompt side is not re-run: only the probe changed, so its existing per-slice and
organ-absent records are reused unchanged.
