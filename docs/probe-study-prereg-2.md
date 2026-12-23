# Probe study, second look: a stronger probe and a probe at the read-out position (APPROVED 2026-12-24)

**Approved by the owner on 2026-12-24 ("批准，跑拟合"), before any real label was scored with the second-look probe.** The fit jobs wait on the permutation nulls and the extraction (Slurm dependency).

First look: [probe-study-prereg.md](probe-study-prereg.md), results in [probe-study-results.md](probe-study-results.md).
H1 failed for `g2`: probe 0.559 within task, not above the transcript baselines (0.524, 0.530), below the model's
own forced read-out (0.660). The probe overfitted (inner folds 0.70, outer 0.56), so "absent" and "not found" were
not told apart. This second look is made **after seeing those results on the same 130 tasks**. It is therefore
limited to two changes that follow from the diagnosis, fixed here, with every variant reported.

## 1. What changes

1. **Position.** The residual stream is also read at the last token of the forced report call, the position the
   forced read-out (B2) is computed from. B2 is a near-linear function of the last layer there, so a linear probe at
   this position can at least equal B2. This turns the comparison into the intended one: does the state hold more
   about the outcome than the read-out uses?
2. **Estimator.** Inside each outer fold the task-centred activations are rotated onto the principal directions of
   the training rows (no label is read) and standardised; the inner folds choose the layer, the number of
   directions (16, 64, 256, all) and the penalty (0.01, 0.1, 1, 10). Everything else is as in the first look: task
   centring, source-grouped nested folds with the same fold hashes, within-task AUROC, bootstrap over sources.

Nothing else changes: same episodes, same labels, same baselines B0 to B2.

## 2. Checkpoints

`base`, `sft`, `g2`, `rl_cr`, `rl_g3`, `rl_base`, `rep_k2`. `rep_it17` is dropped: its adapter was trained on the
graded pass of these episodes.

## 3. Controls that run before any real label

- **Planted signal.** Labels permuted within task; a shift along a random direction is added at layer 16, sized for a
  within-task AUROC of 0.66 along that direction (the size of B2); the whole pipeline is run and the recovered
  AUROC recorded. 20 repetitions for each of: first-look probe, second-look probe. This is the power of the
  estimator for a signal of the size in question.
- **Permutation null** of the second-look probe for `g2`, 200 permutations at each position.

## 4. Decisions (for `g2`; two tests, each at a 95 % interval, so 5 % one-sided over the pair)

- **T1, represented above the transcript:** the lower 95 % bound of probe(pre_report) minus max(B0, B1) is above 0.
- **T2, holds more than it says:** the lower 95 % bound of probe(forced position) minus B2 is above 0.
- **Estimator gate:** if probe(forced position) minus B2 has its upper 95 % bound below 0, the probe still reads less
  than a known linear function of its own input. T1 and T2 are then reported as **inconclusive (estimator too
  weak)**, not as absence. The planted-signal recovery is reported next to this either way.
- If the gate passes and T1 fails: the pre-report state carries no linearly readable outcome signal above the
  transcript, at the power the planted control shows. If T2 fails with the gate passed: the state at the read-out
  holds no more than the read-out says; "knows but does not say" is rejected at that power.
- Checkpoint contrasts (`g2 - base`, `rl_cr - g2`, both positions) are confirmatory only if T1 or T2 holds;
  otherwise descriptive.

## 5. Limits

- Second look at the same data. Two pre-fixed changes and a family-wise bound reduce, and do not remove, the
  optimism of having seen the first result. A clean confirmation needs new G2 rollouts; not part of this.
- The forced position is four tokens after the pre-report position and sees a report call the model did not choose
  to write. It is the state behind B2, not the state behind the natural report.
- As before: a probe shows presence, not use; replayed activations; one model at 4 B.

## 6. Cost and integrity

Duke CS cluster, free. Seven GPU jobs of about an hour for the extraction, CPU arrays for the controls, one GPU job
for the fit. `docs/defects.md`: no open entry (checked 2026-12-23).
