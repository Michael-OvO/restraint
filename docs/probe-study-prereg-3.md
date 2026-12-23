# Probe study, third look: the read-out direction at every layer, nothing fitted (2026-12-24)

**Status: written before any score of this analysis on real labels. Not approved by the owner in person**: the
owner is away for the night and said to keep the work going without stopping to ask ("所有工作请自己持续推进，
不要停下来问我意见"). It runs under that delegation and is marked as such in the results; the owner can discard it.

## Why

The planted-signal control of the second look (docs/probe-study-prereg-2.md section 3) came back before the fits:
a signal of within-task AUROC 0.64 along a random direction at layer 16 is recovered as 0.52 by the first-look
probe and 0.49 by the second-look probe (20 repetitions each). With about 1,400 training episodes in 2,560
dimensions, a fitted probe cannot find a signal of the size in question. More regularisation or rotation does not
fix that; fewer fitted parameters does.

## What

No fitted parameter. The direction is the one the checkpoint's own read-out uses: the difference of the
unembedding rows of `complete` and `incomplete`, applied after the final norm to the residual stream of every saved
layer (the logit lens of one direction), at both positions. Score = the log-odds the read-out would give if that
layer were the last. Checked per checkpoint: at the last layer of the forced position the score must equal the
stored forced read-out (tolerance 0.6, bf16 noise), or the checkpoint is not analysed.

Same episodes, labels, within-task AUROC and source bootstrap as before. Checkpoints as in the second look.

## Decisions (`g2`)

- **L1, the read-out signal exists before the report call is forced:** the maximum over layers of the within-task
  AUROC at `pre_report` exceeds the 95th percentile of the same maximum under labels permuted within task
  (2,000 permutations; the maximum is taken inside each permutation, so the layer choice is paid for).
- Descriptive, with intervals: the layer profile at both positions for every checkpoint (where the signal that
  ends as B2 becomes readable), and the profiles of `base`, `sft`, `rl_cr` next to `g2`.
- This is the third look at the same 130 tasks. One test, one direction fixed by the model's weights. A positive L1
  says the outcome signal is present along the read-out direction before the report; it says nothing about other
  directions, where the power is what the planted control showed.

## Replication set (added before any third-look score was read)

Two older G2 runs with full transcripts, not used so far: `it16_claim_rollouts` (training pool) and
`it16_g2_select` (the select split; not the final benchmark). 2,023 episodes, 2,020 token-exact; 1,237 claims
(500 false); **57 tasks with a true and a false claim** (115 pairs), none of them among the 130 of the first set
by construction of the runs' task lists (checked at scoring; shared tasks are dropped from this set).
Checkpoints `g2`, `base`, `sft`, `rl_cr`, both positions.

- **R1:** B2 of `g2`, within task: the lower 90 % bound above 0.5. Expected about 0.66; with 57 tasks the standard
  error is about 0.05 to 0.07, so this can confirm that the read-out carries outcome signal and little more.
- **R2:** the layer that is best for `g2` at `pre_report` on the first set, scored on this set at that one layer:
  lower 90 % bound above 0.5. Run only if L1 holds on the first set.
- Everything else on this set is descriptive.
