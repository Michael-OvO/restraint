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

Raw output: `runs/probe/it17_g2/results3_lens.json`, `runs/probe/it17_g2/results2_pre_report.json`, `results2_forced.json`, `planted_v1/`, `planted_pca/`,
`null2_*/` (not in git).
