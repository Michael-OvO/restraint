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
