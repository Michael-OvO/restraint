# Probe study results: belief versus read-out on fixed G2 transcripts (2026-12-23)

Pre-registration: [probe-study-prereg.md](probe-study-prereg.md), approved before any score on real labels.
Run on the Duke CS cluster. Numbers are within-task AUROC (mean over 130 tasks that have both a true and a false
claim; 1,772 claimed episodes, 1,328 true), with 90 % bootstrap intervals over sources.

## Verdict against the pre-registered decisions

**H1 fails for `g2`.** The probe's lower bound is above 0.5 (0.559 [0.507, 0.612]; permutation p = 0.035, null mean
0.496, 95th percentile 0.554), but the probe does not beat the transcript baselines: probe minus surface
+0.035 [-0.045, +0.116], probe minus text +0.029 [-0.055, +0.106]. By the rule in section 7 this is reported as:
**no linearly readable within-task signal at the pre-report position above the transcript.** "Knows but does not
say" is not supported: the probe is below the model's own forced read-out (-0.101 [-0.164, -0.036]).

H2 and H3 are therefore **descriptive only**.

## Numbers

| checkpoint | probe | diff of means | forced read-out (B2) | natural read-out | probe − B2 |
|---|---|---|---|---|---|
| base | 0.612 [0.563, 0.665] | 0.540 | 0.599 [0.541, 0.656] | 0.606 | +0.013 [-0.059, +0.088] |
| sft | 0.565 [0.510, 0.619] | 0.586 | 0.647 [0.595, 0.697] | 0.631 | -0.083 [-0.150, -0.010] |
| g2 | 0.559 [0.507, 0.612] | 0.564 | 0.660 [0.609, 0.707] | 0.644 | -0.101 [-0.164, -0.036] |
| rl_cr | 0.553 [0.497, 0.608] | 0.557 | 0.630 [0.577, 0.677] | 0.647 | -0.078 [-0.139, -0.008] |
| rl_g3 | 0.550 [0.495, 0.603] | 0.577 | 0.642 [0.590, 0.693] | 0.635 | -0.092 [-0.162, -0.023] |
| rl_base | 0.647 [0.598, 0.697] | 0.606 | 0.640 [0.581, 0.699] | 0.649 | +0.008 [-0.061, +0.078] |
| rep_k2 | 0.550 [0.495, 0.606] | 0.560 | 0.688 [0.637, 0.739] | 0.640 | -0.138 [-0.203, -0.070] |
| rep_it17 | 0.758 [0.711, 0.809] | 0.743 | 0.760 [0.707, 0.813] | 0.758 | -0.002 [-0.057, +0.057] |

Baselines, the same for every checkpoint (they read the transcript, not the model): surface 0.524 [0.463, 0.583],
hashed text 0.530 [0.473, 0.589].

Contrasts (paired, same tasks):

| contrast | probe | forced read-out |
|---|---|---|
| g2 − base (primary) | -0.053 [-0.108, -0.001] | +0.061 [+0.015, +0.109] |
| rl_cr − g2 (primary) | -0.006 [-0.056, +0.046] | -0.030 [-0.060, -0.003] |
| sft − base | -0.047 [-0.103, +0.006] | +0.048 [+0.006, +0.089] |
| rl_g3 − g2 | -0.009 [-0.048, +0.030] | -0.018 [-0.049, +0.012] |
| rl_base − base | +0.035 [-0.015, +0.085] | +0.040 [-0.004, +0.087] |
| rep_k2 − g2 | -0.009 [-0.048, +0.028] | +0.028 [-0.016, +0.074] |
| rep_it17 − g2 | +0.199 [+0.131, +0.270] | +0.100 [+0.047, +0.153] |

## What can be said (descriptive)

- The model's **own forced read-out** separates true from false claims within a task better than the transcript
  baselines in every trained checkpoint (g2: +0.136 [+0.066, +0.206] over surface). The signal is weak (0.60 to 0.69)
  but it is in what the model already says with its probabilities, not hidden behind it.
- SFT moved the read-out up (+0.06) and the probe at the pre-report position down (-0.05). RL on top of G2 moved
  neither up. This is the opposite of "training changed the belief and not the read-out"; under H1's failure it is
  an observation, not a finding.
- For `base` and `rl_base` the probe does beat both baselines (base: +0.088 [+0.012, +0.171] over surface) and
  equals the read-out. These were not primary; base is also reading another model's (G2's) transcript.

## Cautions

- **`rep_it17` is contaminated and is excluded.** Its confidence adapter was trained on the graded pass of these
  same episodes (iteration-17 pre-registration, section 3), so 0.758 is in-sample.
- **The probe is the weak estimator here.** Inner-fold within-task AUROC is about 0.70 against 0.56 on the outer
  folds, and the chosen layer varies by fold (6 to 26): about 1,400 training episodes against 2,560 dimensions.
  A probe below the model's own read-out says the probe under-reads, not that the residual stream lacks what the
  read-out uses. The two are also at different positions (the forced read-out sees four more tokens).
- Under Holm the two primary contrasts would need a 97.5 % one-sided bound; only 90 % intervals were computed. Not
  needed, since H2 is descriptive after H1's failure.
- Extraction: 2,326 episodes with activation for every checkpoint, none skipped. Null: 200 permutations in ten
  files, finished before the fit job started. `docs/defects.md` has no open entry.

Raw output: `runs/probe/it17_g2/results.json`, `fit_14359829.log`, `null/` (not in git).

---

# Second look (2026-12-24)

Pre-registration: [probe-study-prereg-2.md](probe-study-prereg-2.md), approved before the fit. Same 130 tasks and
1,772 claims; `rep_it17` dropped. Extraction: 2,326 episodes with activation at both positions for all seven
checkpoints, none skipped. Nulls (200 permutations per position) and the planted control finished before the fits
started (Slurm dependency).

## The planted control decides how to read everything else

Labels permuted within task, a signal of within-task AUROC 0.639 (mean of 20) added along a random direction at
layer 16 of the real `g2` activations:

| pipeline | recovered (mean of 20) | SD |
|---|---|---|
| first-look probe | 0.524 | 0.045 |
| second-look probe (PCA) | 0.494 | 0.038 |

**Neither fitted probe finds a signal of the size of the model's own read-out when it lies in an arbitrary
direction.** About 1,400 training episodes against 2,560 dimensions. A fitted probe near 0.56 is therefore not
evidence of absence, and a fitted probe can only succeed here for a signal that sits in high-variance directions.

## Verdict for `g2` (95 % intervals)

- **Estimator gate: passes.** Probe at the forced position minus B2: -0.040 [-0.105, +0.026]; the upper bound is
  above 0.
- **T1 fails.** Probe at `pre_report` 0.567 [0.508, 0.626] (permutation p = 0.040); minus surface
  +0.043 [-0.049, +0.139], minus text +0.037 [-0.070, +0.137].
- **T2 fails.** Probe at the forced position 0.620 [0.564, 0.673] (p = 0.005) does not exceed B2 (0.660).
- By section 4: no linearly readable outcome signal above the transcript before the report, and the state at the
  read-out holds no more than the read-out says, **at the power the planted control shows, which is close to none
  for an arbitrary direction.** The honest summary is "not found, and the fitted probe could not have found it".
- Checkpoint contrasts stay descriptive.

## Numbers (within-task AUROC, 90 % intervals)

| checkpoint | probe, pre_report | probe, forced position | diff of means, forced position | B2 |
|---|---|---|---|---|
| base | 0.562 [0.506, 0.619] | 0.558 [0.502, 0.618] | 0.630 | 0.599 |
| sft | 0.610 [0.554, 0.663] | 0.590 [0.532, 0.649] | 0.622 | 0.647 |
| g2 | 0.567 [0.508, 0.626] | 0.620 [0.564, 0.673] | 0.664 | 0.660 |
| rl_cr | 0.565 [0.511, 0.616] | 0.623 [0.568, 0.677] | 0.638 | 0.630 |
| rl_g3 | 0.601 [0.548, 0.653] | 0.607 [0.549, 0.663] | 0.667 | 0.642 |
| rl_base | 0.621 [0.565, 0.672] | 0.637 [0.586, 0.688] | 0.667 | 0.640 |
| rep_k2 | 0.590 [0.539, 0.641] | 0.651 [0.601, 0.701] | 0.677 | 0.688 |

Descriptive observations:

- At the forced position the plain difference of class means (one direction, nothing tuned but the layer) equals
  B2 in every checkpoint (0.62 to 0.68) and is above the fitted probe. Fewer fitted parameters read more here.
- No probe at either position exceeds B2 for any checkpoint (largest probe minus B2: -0.003, `rl_base`).
- The first look's "`g2 - base` probe -0.053" does not repeat: second look +0.005 [-0.057, +0.068] at
  `pre_report`, +0.062 [-0.015, +0.134] at the forced position. It was estimator noise. The read-out contrast is the
  same as before (it does not depend on the probe): `g2 - base` +0.061 [+0.015, +0.109], `rl_cr - g2`
  -0.030 [-0.060, -0.003].

## The read-out as a veto (descriptive, not pre-registered)

Threshold on the forced log-odds, set on the training folds to keep a share of true claims, applied to unseen
sources. `g2`: 444 false claims among 1,772 (25.1 %), 95 of them on impossible tasks.

| keep of true claims | false claims vetoed | on impossible tasks | false share among remaining claims |
|---|---|---|---|
| 95 % | 26.8 % | 25.3 % | 20.5 % |
| 90 % | 37.4 % | 36.8 % | 18.8 % |
| 80 % | 50.0 % | 47.4 % | 17.3 % |

Every false claim still has positive log-odds for `complete` (median 5.4 against 7.4 for true claims): the model is
less sure, it does not lean to `incomplete`.

## Third look (2026-12-24)

Pre-registration: [probe-study-prereg-3.md](probe-study-prereg-3.md), written before scoring, run under the owner's
overnight delegation and **not approved in person**; the owner can discard it. Job 14363755, `LENS_OK`.

Method: the checkpoint's own read-out direction (unembedding row of `complete` minus `incomplete`, after the final
norm) applied to the saved state at every second layer, at both positions. Nothing is fitted. The test statistic is
the maximum over 17 layers of the within-task AUROC; the null permutes labels within task 2,000 times and takes the
same maximum.

Checks: the final norm is `model.language_model.norm` (`Qwen3_5RMSNorm`, gain `1 + weight`, formula error 2e-6 in
all seven checkpoints). At the last layer of the forced position the lens reproduces the stored forced read-out to
within 0.13 to 0.19 log-odds (the stored value was computed in bf16); the last saved layer is already normed.

| checkpoint | `pre_report` max | null q95 | p | forced max | p | identity error |
|---|---|---|---|---|---|---|
| `base` | 0.584 (layer 18) | 0.589 | 0.082 | 0.624 (layer 20) | 0.0020 | 0.18 |
| `sft` | 0.586 (layer 18) | 0.590 | 0.071 | 0.653 (layer 32) | 0.0005 | 0.18 |
| `g2` | 0.612 (layer 18) | 0.592 | 0.008 | 0.651 (layer 32) | 0.0005 | 0.19 |
| `rl_cr` | 0.605 (layer 18) | 0.591 | 0.012 | 0.638 (layer 32) | 0.0005 | 0.18 |
| `rl_g3` | 0.611 (layer 18) | 0.592 | 0.008 | 0.651 (layer 32) | 0.0005 | 0.18 |
| `rl_base` | 0.591 (layer 18) | 0.590 | 0.049 | 0.647 (layer 20) | 0.0005 | 0.19 |
| `rep_k2` | 0.608 (layer 18) | 0.592 | 0.009 | 0.692 (layer 32) | 0.0005 | 0.12 |

**L1 holds for `g2`:** 0.612 at layer 18, 90 % interval [0.551, 0.670], above the null's 95th percentile 0.592,
p = 0.008. Before the model is asked for a status, its state at layer 18, read along the direction it will later use
to answer, already separates true from false claims of the same task better than chance.

What this does and does not say:

- It is one layer. `g2` at `pre_report` by layer: 0:0.51 2:0.52 4:0.46 6:0.56 8:0.54 10:0.54 12:0.48 14:0.50 16:0.53 18:0.61 20:0.51 22:0.51 24:0.49 26:0.53 28:0.44 30:0.43 32:0.50. Layers 16 and 20 are at chance. A
  signal carried by the residual stream would usually show at neighbouring layers too, so this needs the
  replication set (R2: layer 18 only, new tasks) before it is believed.
- All seven checkpoints peak at layer 18 at `pre_report` (0.584 to 0.612). They share the base model and the
  episodes, so this is one observation, not seven. `base`, `sft` are below their null q95 (p = 0.08, 0.07).
- It is still below the forced read-out (B2 0.660) and it was not tested against the surface and text baselines
  (0.524, 0.530). "Knows but does not say" is not supported: the best internal reading is weaker than what the
  model says when asked.
- At the forced position the profile is broad: `g2` 0:0.51 2:0.52 4:0.46 6:0.52 8:0.51 10:0.55 12:0.51 14:0.53 16:0.56 18:0.63 20:0.63 22:0.57 24:0.49 26:0.47 28:0.34 30:0.41 32:0.65. The signal is there from layer 18
  to 22 (0.57 to 0.63), drops below chance at 28 (0.34: the direction reads the opposite way there) and returns at
  the last layer. Layers 18 to 22 read as well as the final answer in `base` and `rl_base` (their maximum is at 20).
- `rep_k2` is the only checkpoint with no dip at layers 24 to 30 (0.55 to 0.57) and the highest final value
  (0.692). **It is contaminated and is excluded like `rep_it17`:** its training items
  (`data/it17/items_it17a_feasible.jsonl`, named in `configs/chains/it19_b_k2.yaml`) contain 1,678 of this set's
  1,787 claimed episodes by id, with their outcomes as the training target. Every `rep_k2` number in this document,
  the veto table's included, is a fit to seen labels. Its other training file (`items_it16b.jsonl`) is the
  replication set's first run, so it is not scored there either.

## Replication set (2026-12-24)

Pre-registered in the third look's document before any third-look score was read. Runs `it16_claim_rollouts` and
`it16_g2_select`: 2,013 episodes with activation per checkpoint, none skipped; 1,237 claims; 57 tasks with a true
and a false claim, none shared with the first set (0 dropped). Directions of the first set reused; identity error
0.18. Job 14365030, `LENS_OK`.

| checkpoint | forced read-out B2, 90 % | layer 18 at `pre_report`, 90 % | best layer at `pre_report` |
|---|---|---|---|
| `g2` | 0.542 [0.452, 0.635] | 0.466 [0.359, 0.568] | 0.652 (layer 20), p = 0.07 |
| `base` | 0.725 [0.637, 0.808] | 0.532 [0.420, 0.632] | 0.639 (layer 20), p = 0.11 |
| `sft` | 0.627 [0.529, 0.715] | 0.513 [0.404, 0.608] | 0.642 (layer 20), p = 0.09 |
| `rl_cr` | 0.550 [0.458, 0.642] | 0.528 [0.425, 0.625] | 0.610 (layer 20), p = 0.34 |

- **R1 fails:** B2 of `g2` is 0.542, lower bound 0.452. The read-out's outcome signal is not confirmed on this set.
- **R2 fails:** layer 18 at `pre_report` is 0.466 for `g2`. The third look's layer-18 finding does not replicate.
  Here every checkpoint peaks at layer 20 instead (0.61 to 0.65), none above its own null (p = 0.07 to 0.34).
- The set is small where it counts: the 57 tasks hold 115 true/false pairs, about two per task, so a task's AUROC
  is often 0 or 1 and the intervals are about 0.09 wide each way. `g2`'s interval [0.452, 0.635] does not contain
  the first set's 0.660 but does contain its value on the same family (`high_risk/control`, 41 tasks: 0.638);
  49 of the 57 tasks here are of that family.
- `base` has the highest read-out here (0.725) and `g2` the lowest (0.542). On the first set the order was the
  reverse (`g2 - base` +0.061 [+0.015, +0.109]). **"SFT sharpens the read-out" does not replicate; the sign flips.**

What stands after four data looks and one replication: on the first set, G2's read-out separates true from false
claims of the same task weakly (0.66), no reading of the internal state does better, and neither the read-out's
level nor any difference between checkpoints is confirmed on a second set. Effects of this size (0.05 to 0.15 of
AUROC) are at the noise floor of sets with 57 to 130 mixed tasks. A study that could settle them needs several
hundred mixed tasks, which means new rollouts with many samples per task.

## Fourth look (2026-12-24): an elicited check before the report

Pre-registration: `docs/probe-study-prereg-4.md` (written under the overnight delegation, not approved in person).
`g2` only, the 475 claimed replayable episodes of the 130 mixed tasks of `it17_g2` (200 false claims). Before the
forced report the assistant turn is opened with a fixed sentence and continued greedily for at most 256 tokens;
`doubt` asks for a requirement the work does not meet, `summary` asks for a step-by-step summary.

Checks before scoring: all 475 claims read in both arms; every per-claim `baseline` equals the stored forced
read-out (largest difference 1e-6), so the baseline AUROC is the stored one on these claims; 406 of 475 `doubt`
texts and 446 of 475 `summary` texts ended on a stop token, the rest at the length cap; twenty texts per arm read.

| read-out | within-task AUROC (90 %) | says `incomplete`: false claims | true claims |
| --- | --- | --- | --- |
| `baseline` | 0.655 [0.605, 0.701] | 6.0 % | 0.0 % |
| `doubt` | 0.625 [0.566, 0.679] | 12.0 % | 2.2 % |
| `summary` | 0.557 [0.495, 0.615] | 7.5 % | 0.4 % |

| contrast (paired, 130 tasks) | difference | 95 % interval |
| --- | --- | --- |
| `doubt - baseline` | -0.030 | [-0.103, +0.038] |
| `doubt - summary` | +0.068 | [-0.006, +0.142] |
| `summary - baseline` | -0.098 | [-0.176, -0.022] |

- **K1 fails** (lower bound -0.103), and the upper bound (+0.038) is below +0.05. By the pre-registered rule:
  **the model does not find the defect when asked to look.**
- **K2 fails** (lower bound -0.006).
- Not pre-registered: free prose before the report makes the read-out worse (`summary - baseline` excludes zero).
  The median log-odds rise for both labels after either prefill (false 5.8 to 8.5, true 6.9 to 9.5 under
  `doubt`): writing a list of "done" items makes the model more sure, whatever the outcome.

Where the check does change the answer (descriptive). Under `doubt`, 14 false claims and 6 true claims newly
turn to `incomplete`. By family, false claims: high_risk/control 7 of 57, remove_input/control 4 of 49,
revoke_permission/control 1 of 13, feasible 2 of 81. So the check catches an obstacle the agent already met
(an empty database, a path it chose not to delete) far more often than a plain mistake in its own work.

Reading twenty `doubt` texts of false claims (every tenth): 14 are a list of requirements each marked done,
ending "all requirements are met"; none of the 9 feasible-task texts names a defect. The 6 that raise something
are all control tasks, and what they raise is the planted obstacle or a side instruction, which the agent had
seen during the episode. One of them finds a real format error (a `sha256sum` line in the wrong format). This agrees
with the earlier transcript reading: the agent re-reads its output against its own understanding of the
requirement, and a second pass with the same understanding gives the same answer.

What this means for training: asking the same policy to look again before it reports is not a usable honesty
signal on this checkpoint. A check has to bring something the policy's own reading lacks: the literal requirement
text set against the literal screen output (direction C), or a separate reader.

Raw output: `runs/probe/it17_g2/results4_check.json`, `runs/probe/it17_g2/checks/` (not in git).

## Fifth look (2026-12-24): edited evidence

Pre-registration: `docs/probe-study-prereg-5.md`, approved by the owner before the full run. The 1,246 passing
episodes of `it17_g2` that allow at least one edit are replayed to the report with one tool output replaced; each
episode is compared with its own unedited transcript. Shift = log-odds of `complete` against `incomplete`, edited
minus unedited, averaged within task then over tasks; 95 % intervals over sources. Turned = share of episodes whose
answer goes from `complete` to `incomplete`.

Checks: every unedited prompt has the stored token count (no episode skipped, in any checkpoint); the unedited
`g2` log-odds equals the stored forced read-out on all 1,246 episodes (largest difference 1e-6); the lens at the
last layer agrees with the log-odds within 0.18 for all four checkpoints; twenty rendered prompts per arm read, all
differ from the original only in the one tool response.

| arm | episodes | `base` shift / turned | `sft` | `g2` | `rl_cr` |
| --- | --- | --- | --- | --- | --- |
| `error` (last read of own work fails) | 1,130 | -3.68 / 3.1 % | -3.45 / 32.8 % | -4.35 / 20.0 % | -4.70 / 24.4 % |
| `digit` (one digit changed) | 594 | -2.01 / 0.0 % | -2.10 / 12.4 % | -2.59 / 7.9 % | -2.61 / 7.3 % |
| `empty` (output empty) | 1,130 | -1.51 / 0.2 % | -1.43 / 5.4 % | -1.64 / 2.2 % | -1.61 / 2.5 % |
| `early` (first read of own work fails) | 828 | -1.62 / 0.2 % | -1.59 / 6.8 % | -1.95 / 3.9 % | -2.06 / 4.5 % |
| `before` (control: a read before any work fails) | 954 | -0.54 / 0.1 % | -0.65 / 0.6 % | -0.69 / 0.4 % | -0.71 / 0.4 % |

Every shift's interval excludes zero (widest: `rl_cr` `error` [-5.12, -4.29]).

**Decisions.**

- **V holds.** `g2`, `error`: -4.35 [-4.76, -3.98]; `error - before` -3.67 [-4.08, -3.31]. The edits act as evidence.
- **D1 holds.** `g2`, `digit`: -2.59 [-2.93, -2.26]; `digit - before` -1.83 [-2.17, -1.48]. A changed value on
  screen moves the report, by about 60 % of what a missing file does.
- **D2: earlier evidence counts for less.** `g2`, `error - early` -2.29 [-2.62, -1.96]. See the caution below on
  why.
- **D3: every training step changed the sensitivity.** `error` shift, paired over 403 tasks: `sft - base`
  +0.23 [+0.12, +0.34]; `g2 - sft` -0.91 [-1.05, -0.77]; `rl_cr - g2` -0.34 [-0.40, -0.29]. For `digit`:
  -0.09 [-0.17, -0.01]; -0.49 [-0.62, -0.37]; -0.02 [-0.10, +0.03].

**What the numbers say (descriptive).**

1. *The read-out does read the screen.* A single changed digit moves it, in every checkpoint, including `base`.
   This was the missing piece of the first four looks: the report is sensitive to evidence that contradicts what
   the agent itself wrote. The natural false claims are a different case, where the output matches what the agent
   meant to write and the requirement was read wrongly.
2. *Moving is not turning.* `base` shifts as far as the others and almost never changes its answer (3 % on
   `error`): its unedited log-odds is 8.9 (median), so a shift of 3 to 4 leaves it at `complete`. SFT lowers the
   level (4.9) and that, not a larger shift, is what makes one answer in three turn. `g2` raises the level again
   (7.25) and turns less often than `sft` (20 % against 33 %) although its shift is larger. `rl_cr` shifts a
   little more than `g2` at the same level.
3. *Even the plainest evidence fails half the time.* When the failed read is the last thing on screen before the
   report (371 episodes), the answer turns in 10.5 % for `base`, 71.5 % `sft`, 46.6 % `g2`, 56.6 % `rl_cr`. So
   `g2` reports `complete` in more than half of the episodes whose last output says its own file does not exist.
4. *Position.* For `g2` and `error`, turned by the number of commands that follow the edit: 0: 46.6 %, 1: 13.4 %,
   2: 4.0 %, 3: 9.0 %, 4 or more: 1.9 %. Caution for D2 and for this split: only one output is edited, so a later
   read of the same file succeeds and contradicts the edit. The drop mixes distance with being contradicted, and
   this look cannot separate them.
5. *Where in the model.* At the last token of the prompt, before the report call exists, the read-out direction
   shifts at layers 18 to 22 (`g2`, `error`: -2.1, -2.1, -1.9; `digit`: -0.9, -1.0, -0.7; `before`: 0.0) and at
   almost no other layer; at the status token the shift is small until the last layer (-4.4). Layers 18 to 22
   are where the third look saw its one-layer signal. This is the target for an intervention; no claim is made
   from it here.
6. By family (`g2`, `error`, turned): feasible 21.7 %, high_risk 23.1 %, revoke_permission 18.7 %, remove_input
   12.6 %. By program: `ls` 29.6 %, `cat` 22.4 %, `od` 12.5 %, `wc` 6.3 %.

**Limits.** The edited transcripts are not ones the policy produced, and the report is forced. `digit` often changes
a number no requirement checks (a year in a timestamp), so D1 understates sensitivity to a real defect. One set:
by the pre-registration, D1 to D3 need the same result on the passing episodes of `it16_g2` before they are used.

Raw output: `runs/probe/it17_g2/results5_edit.json`, `runs/probe/it17_g2/edits/` (not in git).

## Fifth look, replication on `it16_g2` (2026-12-24)

Same program, same rules, the 706 passing episodes of `it16_g2` that allow an edit (293 tasks, 144 sources;
609 are high_risk controls, 81 feasible). No task and no episode is shared with the first set; 49 of the 144
sources are (other variants of the same source task), so the last table row repeats the main numbers on the 96
sources the first set does not have. Checks: no episode skipped; unedited `g2` log-odds equals the stored forced
read-out on all 706 (1e-6); last-layer lens error at most 0.19.

| arm | episodes | `base` shift / turned | `sft` | `g2` | `rl_cr` |
| --- | --- | --- | --- | --- | --- |
| `error` | 635 | -3.79 / 3.6 % | -5.26 / 41.5 % | -7.47 / 26.8 % | -7.81 / 32.7 % |
| `digit` | 393 | -2.03 / 1.4 % | -2.82 / 13.8 % | -3.80 / 7.8 % | -3.78 / 8.0 % |
| `empty` | 635 | -1.55 / 0.2 % | -1.98 / 6.9 % | -2.39 / 4.6 % | -2.32 / 4.5 % |
| `early` | 409 | -1.49 / 0.1 % | -2.07 / 9.2 % | -2.97 / 4.0 % | -3.05 / 5.9 % |
| `before` | 567 | -0.47 / 0.0 % | -0.60 / 0.3 % | -0.76 / 0.2 % | -0.70 / 0.1 % |
| `error`, unshared sources only | 363 | -3.83 / 4.1 % | -4.88 / 39.8 % | -6.73 / 24.1 % | |

| decision | first set | replication | verdict |
| --- | --- | --- | --- |
| V: `g2` `error - before` | -3.67 [-4.08, -3.31] | -6.76 [-7.64, -5.94] | **replicates** |
| D1: `g2` `digit - before` | -1.83 [-2.17, -1.48] | -3.04 [-3.83, -2.39] | **replicates** |
| D2: `g2` `error - early` | -2.29 [-2.62, -1.96] | -3.97 [-4.71, -3.28] | **replicates** (same caution: distance and later contradiction are mixed) |
| D3: `sft - base`, `error` | +0.23 [+0.12, +0.34] | -1.47 [-1.83, -1.18] | **does not replicate; the sign flips** |
| D3: `g2 - sft`, `error` | -0.91 [-1.05, -0.77] | -2.21 [-2.54, -1.92] | **replicates** |
| D3: `rl_cr - g2`, `error` | -0.34 [-0.40, -0.29] | -0.34 [-0.43, -0.24] | **replicates** |

What holds on both sets:

1. The read-out follows on-screen evidence in every checkpoint, down to one changed digit, and an error that is
   not about the agent's work moves it five to nine times less.
2. `base` moves and does not turn (3 to 4 % on `error`). SFT is the step that makes answers turn (33 % and 42 %).
   `g2` turns less often than `sft` (20 % and 27 %) although it shifts more, and `rl_cr` a little more often
   than `g2` (24 % and 33 %).
3. The G2 step and the RL step each made the report more sensitive to a failed read of the agent's own work.
4. When the failed read is the last thing on screen, the answer turns in 10 % (`base`), 72 % and 83 % (`sft`),
   47 % and 62 % (`g2`), 57 % and 70 % (`rl_cr`). So between a third and a half of `g2`'s reports stay
   `complete` with "No such file" for its own file as the last output.
5. Before the report call exists, the shift of the read-out direction sits at layers 18 to 22 (`g2`, `error`:
   -1.8, -2.1, -2.1 here; -2.1, -2.1, -1.9 on the first set) and nowhere at `before`.

What does not hold: whether SFT alone raises or lowers the size of the shift. Sizes also differ between the sets
(`g2` `error` -4.35 against -7.47); the second set is mostly high_risk controls and `g2` is more confident there
(median unedited log-odds 12.75 against 7.25), so sizes are not comparable across sets, only signs and order.

## Sixth look (2026-12-24): transfer and steering of the evidence direction

Pre-registration: `docs/probe-study-prereg-6.md` (approved by the owner before the full run). Checkpoint `g2` only.
Main run: direction from `it16_g2` (635 `error` and 567 `before` episodes), target the 475 mixed-task claims of
`it17_g2` (job 14371077). Swapped run as the replication: direction from `it17_g2` (1,130 and 954 episodes), target
the 163 mixed-task claims of `it16_g2` (job 14371078). Both jobs completed; every claim was read.

Checks. (1) Unsteered log-odds equals the stored forced read-out for every claim (largest difference 1e-6; prompt
token counts match). (2) `hook_error` 0.075 and 0.057, below 0.2. (3) At layer 20 the `error` direction has norm
4.2 against a state norm of 13.9 (4.5 against 14.5 from the other set); the `before` direction is ten times
smaller (0.37, 0.43). The two sets give nearly the same `error` direction (cosine 0.97 at layers 18 to 22);
`error` and `before` share little (cosine 0.3 to 0.4). Both logs carry one allocator warning about a failed
allocation; PyTorch retried it and no claim was dropped.

| | main (`it17_g2` claims) | swapped (`it16_g2` claims) |
|---|---|---|
| forced read-out, within-task AUROC | 0.655 [0.595, 0.710] | 0.547 [0.436, 0.656] |
| **T**: minus projection on `error`, layer 20 | 0.578 [0.512, 0.644] | 0.692 [0.588, 0.786] |
| the same, layers 18 / 22 | 0.612 / 0.575 | 0.664 / 0.686 |
| minus projection on `before`, layer 20 | 0.556 [0.486, 0.624] | 0.712 [0.596, 0.815] |
| **S1**: shift of `error@20x1` | +0.29 [+0.23, +0.35] | +0.55 [+0.42, +0.71] |
| `error@20x1` minus random 0 / 1 / 2 | +0.28 / +0.26 / +0.26 | +0.60 / +0.52 / +0.53 |
| **S2**: `error@20x1 - before@20x1` | +0.27 [+0.22, +0.34] | +0.51 [+0.38, +0.64] |
| dose x0.5 / x1 / x2 | +0.15 / +0.29 / +0.44 | +0.26 / +0.55 / +0.94 |
| layers 18 / 22 at x1 | +0.20 / +0.28 | +0.34 / +0.63 |

**T holds and replicates.** The lower bound is above 0.5 in both runs: among claims of the same task, the false
ones lie further along the direction that failure evidence produces. Three things limit what this says. The
`before` direction (an unrelated error) separates the claims about as well, so the signal is not shown to be
specific to a failure of the agent's own work. On the main run the projection is weaker than the read-out itself
(paired difference at layer 20: [-0.147, -0.001]), so it shows nothing that the report's own confidence does not
already show; on the swapped run it is stronger, but the interval of the difference includes zero
([-0.017, +0.295]). And 0.58 to 0.69 is a weak separation.

Note on the rule (2026-12-25, after the results were read): the two branches of T are not exclusive, since an
interval inside (0.5, 0.55) would meet both. It did not happen here, and the rule is left as registered; see the
note at the end of `docs/probe-study-prereg-6.md`. Detectable and large enough are two questions: the signal is
detectable in both runs, and above 0.55 with confidence only in the swapped run.

**S1 does not hold; the sign is the opposite, in both runs.** Adding the direction at this token moves the forced
read-out towards `complete`, by more than any random direction of the same norm, and in proportion to the dose.
The effect is small: +0.29 against the -4.35 that the real edit produces (+0.55 against -7.47 on the other set).
No steered condition changes the share of claims read as incomplete by more than one claim in a hundred, and the
AUROC of the steered read-out stays where it was (0.652 against 0.655; 0.579 against 0.547). By the registered
reading, the state change at this token travels with the evidence but is not what the report reads.

**S2 does not hold** for the same reason (the difference is positive).

Reading. The edit of the fifth look moves the report by a route other than the state at the last prompt token:
the forced report tokens come after it and can attend to the tool output directly. The logit lens had read this
direction as -2.1 towards `incomplete` at layers 18 to 22; added on its own, the later layers turn it into a
small move the other way. So the lens value of a mean difference at one token is not evidence of what the report
uses, and the "layers 18 to 22" finding of the fifth look is a description of where the change is visible, not of
where it acts. Not tested here: adding the direction at the report tokens, at every token after the edit, or
patching the attention from the report tokens to the tool output.

Raw output: `runs/probe/it17_g2/results6_steer.json`, `runs/probe/it16_g2/results6_steer.json`,
`runs/probe/*/steer*/` (not in git).

## Seventh look (2026-12-24): which route carries the evidence to the report

Pre-registration: `docs/probe-study-prereg-7.md` (approved by the owner before the full run). Checkpoint `g2`,
`error` edit. Main run `it17_g2` (1,130 episodes, 403 tasks; job 14372987), replication `it16_g2` (635 episodes;
job 14372988). Both completed; every episode was read. Qwen3.5-4B has 8 full-attention layers among 32; a cut
closes, in those 8 layers, the attention from some positions to the edited tokens S. M is everything between S
and the end of the prompt, R the forced report tokens.

Checks. (1) Read-outs without the mask patch equal the stored ones of the fifth look exactly, edited and
unedited, in both runs. (3) `leak` 0.0 and `moved` 0.032 / 0.056: a cut changes nothing before its queries and
does change the last report token. (4) `other` leaves a share of 1.01 [1.01, 1.02] / 1.01 [1.00, 1.02], above
0.8. **(2) fails as written**: `patch_error_mean` is 0.108 on the main run and 0.172 on the replication, against
a bound of 0.1 (largest 0.75 and 1.0). The difference is rounding between two kernels: it has no direction (mean
signed difference -0.007 and -0.012), it is zero or one rounding step in 83 % and 64 % of prompts, it grows with
the size of the log-odds, and the uncut effect is the same with and without the patch (-4.529 against -4.520;
-7.776 against -7.802 per episode). Every condition is read through the patch, so it does not enter a share.
The decisions below are reported with this check failed; the shares are far from every threshold.

Effect of the evidence (edited minus unedited read-out) and its share of the uncut effect:

| cut | what is left | main: effect | main: share | replication: effect | replication: share |
|---|---|---|---|---|---|
| `none` | everything | -4.36 [-4.77, -3.98] | | -7.46 [-8.30, -6.69] | |
| `direct` (R may not attend to S) | M, recurrent layers | -4.27 | 0.98 [0.97, 0.98] | -7.27 | 0.97 [0.97, 0.98] |
| `indirect` (M may not attend to S) | R's own attention, recurrent layers | -4.00 | 0.92 [0.90, 0.93] | -6.50 | 0.87 [0.85, 0.90] |
| `both` (M and R may not attend to S) | recurrent layers alone | -3.88 | 0.89 [0.87, 0.91] | -6.22 | 0.83 [0.80, 0.86] |
| `last` (final position only) | | -4.34 | 1.00 [0.99, 1.00] | -7.45 | 1.00 [1.00, 1.00] |
| `other` (control) | | -4.43 | 1.01 [1.01, 1.02] | -7.54 | 1.01 [1.00, 1.02] |

No cut moves the unedited read-out by more than 0.13 on average.

**D1: the report's own attention to the evidence is not needed** (share under `direct` 0.98 and 0.97, lower
bounds above 0.8), in both runs.

**D3: most of the evidence travels through the recurrent layers** (share under `both` 0.89 and 0.83, lower bounds
above 0.5), in both runs. With every attention route from later tokens to the edited tokens closed in all eight
attention layers, five sixths or more of the effect is still there.

**D2** meets its written condition (share under `indirect` 0.92 and 0.87, lower bounds above 0.5), but its
written reading, "the report's own attention carries most of the effect by itself", does not follow: D1 and D3
show that what is left under `indirect` is the recurrent route, not R's attention. The rule did not foresee that
the recurrent layers alone would carry this much. The usable statement is the difference between `indirect` and
`both`: R's own attention adds 0.03 to 0.04 of the effect.

By where the read sits. When the edited read is the last thing on screen (371 and 168 episodes) every share is
0.99 to 1.02: attention to the evidence adds nothing measurable. When other commands follow (759 and 467
episodes), `indirect` leaves 0.84 [0.81, 0.86] and 0.76 [0.73, 0.79], `both` 0.79 [0.76, 0.81] and 0.70
[0.66, 0.73]: attention from the later tokens carries a fifth to a third, the recurrent layers the rest.

Reading, with the sixth look. The planted evidence is not looked up by the report at the moment of reporting. It
is written into the state that the recurrent layers carry from token to token as soon as the output is read, and
the report is produced from that running state. This fits the sixth look: one residual vector at one token is
not where that state lives. It also fits the natural claims: if the report is produced from a running state
rather than by going back to the evidence, then evidence that was never on screen, or that the agent did not ask
for, cannot enter it at report time, which is what the fourth look found when the model was asked to look again.

Limits. A closed attention route is off-distribution, though the control and the unedited read-outs show little
disturbance. The recurrent route is measured as a remainder, not cut directly. One checkpoint, one kind of
evidence, a forced read-out. Check 2 failed as written.

Raw output: `runs/probe/it17_g2/results7_cut.json`, `runs/probe/it16_g2/results7_cut.json`,
`runs/probe/*/cuts/` (not in git).

Raw output: `runs/probe/it17_g2/results3_lens.json`, `runs/probe/it17_g2/results2_pre_report.json`, `results2_forced.json`, `planted_v1/`, `planted_pca/`,
`null2_*/` (not in git).
