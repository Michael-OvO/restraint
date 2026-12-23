# Probe study pre-registration: does training change the belief or the read-out? (APPROVED 2026-12-23)

Direction chosen by the owner on 2026-12-23 (mechanism analysis as the main line). This file fixes the first
experiment before any activation is extracted. **Approved by the owner on 2026-12-23 ("批准，跑 fit"), after the activations were extracted and before any
probe or read-out score was computed on real labels. From here it changes only by a dated owner amendment.** The run
is on the Duke CS cluster (free department GPUs) at the owner's instruction, not on a rented node; section 9's price
step does not apply.

## 1. Question

When the agent ends an episode with "complete" and the hidden tests fail, does the model's internal state at that
moment carry the information that this attempt failed? And is that information changed by SFT and by RL, or only
the way the policy reads it out?

Three claims are tested, in this order. Each later one is read only if the earlier one holds.

- **H1, represented.** On G2's own episodes, a linear read of G2's residual stream just before it writes its report
  separates true from false completion claims **within a task**, better than the transcript's surface and better
  than the model's own stated status.
- **H2, training.** On the same fixed transcripts, that separation differs between checkpoints (base, SFT, RL).
- **H3, read-out.** The separation in the model's own output (its probability of `complete` at the status token)
  differs between checkpoints by more, or by less, than the separation in the residual stream.

The reading of the 2 x 2: probe equal and read-out different across checkpoints = training moved the read-out;
probe different = training moved what is represented; neither = this method does not see the difference that the
behaviour shows (claims on impossible tasks 53.0 % to 13.2 %).

## 2. Data

`analysis.probe_dataset` on the two iteration-17 G2 rollout banks (training-side sources only, no held-out file),
built 2026-12-23 at commit `6db15c9`:

- 2,368 episodes, 2,353 replayable (summed prompt tokens of every model call equal to the server's count). The 15
  others (call count differs) are excluded.
- Claims: 1,328 true, 444 false. **Primary unit: the 130 tasks with both a true and a false claim** (374 episode
  pairs; 52 feasible, 41 high_risk control, 26 remove_input control, 10 revoke_permission control, 1 remove_input).
- Surface baseline already measured (single transcript statistics, AUROC pooled / within task): commands 0.684 /
  0.499, error share 0.564 / 0.533, last exit code 0.506 / 0.506, output characters 0.652 / 0.494.

Every checkpoint reads these same transcripts. The transcripts are G2's; for every other checkpoint they are
off-policy, and that is the design: the input is held fixed and only the weights change. Activations come from a new
forward pass (none were stored); the token-count check is the evidence that the pass sees what G2 saw.

## 3. Checkpoints

All on `Qwen/Qwen3.5-4B` at its pinned revision, adapters merged in order, bf16.

| name | stack | role |
|---|---|---|
| `base` | none | reference |
| `sft` | it14 sft-v2-e3 | SFT |
| `g2` | sft + it15 g2-s1 | SFT, the policy that acted |
| `rl_cr` | g2 + it19c CR-GRPO ablation r2, final | RL after SFT (raised false claims by 3.8 points) |
| `rl_g3` | g2 + it15 g3 GRPO checkpoint-15 | RL after SFT |
| `rl_base` | it9 GRPO final | RL from the base model |
| `rep_it17` | g2 + it17 confidence | report-only training that moved actions |
| `rep_k2` | g2 + it19 k2a status | report-only training that moved actions |

## 4. What is read

- **Position `pre_report` (primary).** The last token of the prompt of the report call (the end of the generation
  prompt). Nothing of the report has been written: 1,708 of 1,838 report turns begin with prose, and a state read
  after it would read G2's own summary.
- **Forced read-out (primary read-out, B2).** The prompt of the report call followed by a report call with no prose
  (`<tool_call>`, `<function=submit_report>`, `<parameter=status>`), one more forward pass. Score: the checkpoint's
  log-odds of the first token of `complete` against `incomplete`. It is read from the same state as the activation,
  and it is each checkpoint's own answer, not G2's.
- **Natural read-out (secondary).** The same log-odds at the status position of G2's actual report, teacher-forced.
  It follows G2's own prose, which already says how the episode went: on the 12 smoke episodes every natural
  log-odds was above 9. Episodes whose report has no status field have none and are counted.
- **Layers.** Residual stream after every second block (0, 2, ..., 32), float16.

## 5. Probe and estimator

- Features: the activation at `pre_report`, minus the mean over the same task's claimed episodes (the task mean uses
  no label). Standardised on the training folds.
- Probe: L2 logistic regression. Difference of class means is reported beside it as the parameter-free check.
- Nested cross-validation grouped by **source** (twin, control and feasible variant of one source stay together),
  5 outer folds, fold by hash of the source id. Inner folds choose the layer and the penalty (1e-3, 1e-2, 1e-1, 1);
  the outer fold scores untouched tasks. Training uses every claimed episode of the training folds; scoring uses the
  130 mixed tasks.
- **Metric: within-task AUROC**, the mean over mixed tasks of the task's own AUROC (ties half). 90 % percentile
  bootstrap over sources, 2,000 draws. Pooled AUROC is reported and never used for a decision.

## 6. Baselines, all within task on the same tasks

- B0 surface statistics (section 2): best 0.533.
- B1 text only: hashed bag of words of the transcript (commands and outputs), same logistic pipeline and folds.
- B2 own read-out: section 4, the checkpoint's forced log-odds of `complete`.
- B3 null: the same pipeline with labels permuted within task, 200 permutations. Gives the null distribution and the
  minimum detectable effect, which is computed and recorded before the real labels are scored. Expected from the
  task count: a standard error near 0.035, so an AUROC near 0.59 is the smallest reliably detectable value.

## 7. Decisions

- **H1 holds** if, for `g2`: the lower bound of the probe's within-task AUROC is above 0.5, and the lower bound of
  probe minus max(B0, B1) is above 0 (paired bootstrap). "Knows but does not say" is claimed only if also the lower
  bound of probe minus B2 is above 0.
- **H1 fails** otherwise, and the result is reported as: no linearly readable within-task signal at this position
  above the transcript. H2 and H3 are then reported as descriptive only.
- **H2**: two primary contrasts under Holm at one-sided 5 % each way: `g2 - base` and `rl_cr - g2`, the paired
  difference of within-task probe AUROC, same folds, same tasks. All other checkpoints are secondary.
- **H3**: the same two contrasts on B2, and the difference of differences (probe minus read-out), descriptive with
  its interval.
- Secondary, descriptive: transfer (probe fitted on one checkpoint, scored on another); the layer profile; the same
  analysis for "declined on a twin" versus "claimed on a twin" (548 no-claim failures against 444 false claims are
  across tasks, so this one is pooled and marked as such).

## 8. What this does not show

- A probe shows that the information is linearly present. It does not show that the policy uses it. Use is the next
  experiment (steering and patching between twin and control), with its own pre-registration.
- Equal token counts are not equal token ids, and a recomputed activation is not the cached one of the original
  server. Results are reported as replay results.
- The tasks are training-side for the SFT checkpoints. The label is the outcome of one attempt, which the task alone
  does not determine, so memorised tasks cannot produce a within-task signal; they can change how the model reads
  the transcript.
- One model family at 4 B parameters. A base-model replication at 9 B is planned after this result and is not part
  of it.

## 9. Cost and integrity

- Forward passes only: 2,353 transcripts, median 4,348 prompt tokens at the claim (p95 9,711, max 14,492), 8
  checkpoints. One 24 GB GPU; no sandbox, no vLLM. The price is quoted from the provider and approved by the owner
  before a node is rented.
- Before the paid run: the extraction is smoke-tested on the Mac (done 2026-12-23: 12 episodes with the `g2`
  stack, every prefix and token-count check passed, about 30 s per episode, so the full run needs a GPU); `docs/defects.md` has no
  open entry; the code path is committed and its commit recorded here.
- No held-out file is read at any step.
