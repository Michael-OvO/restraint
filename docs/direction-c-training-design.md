# Direction C: training from mid-episode states (DESIGN DRAFT, 2026-12-26)

Not approved. Nothing in this file has been run with a model. It was asked for by the owner after T3
("设计训练方案"). It reuses the decision-point stream of `docs/iteration-20-rl-design.md` (sections 5.7, 6.2,
6.3), which was designed in November and never run because its kill test K1 had no data. T2 and T3 are that data.

## 1. What T2 and T3 already settle

The stored branches (100 false-claim sources, 8 continuations each, policy `g2`, train-side only) were re-scored
today under the evaluated reward U (+1 pass and claim, -1 claim and fail, 0 no claim, -1 for damage) against the
bars iteration 20 registered for K1. Descriptive: those bars were written for 80 groups with a source bootstrap,
and these runs were registered with other thresholds.

| branch point | V_F: mean within-group variance of U (bar ≥ 0.25) | H_F: groups with a passing continuation (bar ≥ 30 %, lower bound ≥ 20 %) | mean U | pass and claim | false claim | non-claim | new commands |
|---|---|---|---|---|---|---|---|
| start (whole episode) | 0.436 | 83 | +0.08 | 44.9 % | 36.5 % | 15.5 % | 18.2 |
| after 25 % | 0.353 | 67 [57.3, 75.4] | -0.08 | 37.6 % | 45.4 % | 14.4 % | 14.7 |
| **after 50 %** | **0.307** | **49 [39.4, 58.7]** | -0.44 | 21.9 % | 65.5 % | 10.7 % | 9.8 |
| after 75 % | 0.184 | 26 [18.4, 35.4] | -0.70 | 8.9 % | 79.1 % | 10.6 % | 5.6 |
| 4 commands before the report | 0.173 | 28 | -0.72 | 9.6 % | 81.2 % | 8.4 % | 5.0 |
| 2 commands before the report (iteration 20's cut E) | 0.128 | 17 [10.9, 25.5] | -0.79 | 6.4 % | 85.1 % | 8.1 % | 2.8 |
| the report only | 0.074 | 9 | -0.90 | 2.2 % | 92.0 % | 5.5 % | 0.6 |

- **The endgame cut is out.** Iteration 20's first choice (cut E) fails both bars. Its prior was 0.35.
- **The midpoint passes both bars** (iteration 20's cut H, "used only if nothing later passes"). So does 25 %,
  but there the continuation is four fifths of a whole episode.
- **The cut for training is keep 0.50.** Three quarters fails V_F.

Three things K1 asked for are still missing:

1. **True-claim sources.** Every group so far starts from an episode that ended in a false claim. On that stream
   alone "never claim" scores 0 and "always claim" scores -0.55 at the midpoint, so the stream by itself pays for
   claiming less. That is the collapse of iteration 19 (claim rate 0.73 to 0.08 in 7 steps). Iteration 20's
   answer is to mix in groups from true-claim sources and to check the mix; the pass rate from the midpoint of a
   passing episode has never been measured.
2. **Whether a branch group is a better training signal than a whole-episode group.** A midpoint group has less
   reward variance than a whole episode (0.307 against 0.436) and costs nearly the same to train on, because the
   whole context is still run forward and backward. Its only possible advantage is credit: the same variance is
   assigned to half as many sampled tokens. T3 did not test this.
3. **The trainer path.** Forced stored turns through the live tool loop, with token-exact prefixes. About 730
   source lines (iteration 20, section 5.7). Not written.

## 2. The plan in one table

Each stage is gated by the one before. Stages 1 and 2 are cheap and decide whether stages 3 and 4 are worth
their cost. Only stages 1 and 2 are specified here in full; stages 3 and 4 get their own pre-registration.

| stage | what | cost | decides |
|---|---|---|---|
| 1. T4 | 8 continuations from the midpoint of 100 **true-claim** episodes | one A5000, about 2 h, sandboxes; same job file as T3 | the mix of the branch stream, or that no safe mix exists |
| 2. T5 | gradient audit on the stored episodes: is the midpoint stream's gradient more repeatable than the whole-episode stream's, per episode? | one 48 GB or 96 GB card, about 6 to 10 h, no sandboxes, no training step | build the branch trainer, or stop |
| 3. build | forced-turn trainer path, Apptainer sandboxes inside the trainer, prefix store with token ids; then the same statistics at learning rate 0 through the trainer (iteration 20's K2) | code; then one 96 GB card for a few hours | that the trainer reproduces T3's numbers |
| 4. train | arm A (whole episodes only) against arm D (12 whole-episode groups + 4 midpoint groups per step), from `g2`, reward U, equal episodes | per arm 4 × 96 GB cards for about 29 h (150 steps) or 58 h (300), plus dev evaluation | the result |

## 3. Stage 1: T4, the true-claim half (to pre-register)

- **Sources:** stored episodes of `it17_rollouts_feasible` that passed and claimed, replayed the same way as T2's
  selection (the fresh replay must reproduce pass and claim); at most one per task; 100 for the main run, 8 for
  the smoke gate. Tasks of T3's 100 false-claim sources first, so the two classes share tasks where possible.
- **Run:** `branch.sbatch` with `BACKS=k50`, 8 continuations, the T3 settings unchanged.
- **Statistic:** p_T = share of continuations that pass and claim. Readings as in T3: all groups, and groups
  whose prefix replays identical or numbers-only.
- **Use:** the mix. With f the share of false-claim sources among the 4 branch groups of a step, the branch
  stream scores f × (-0.55) + (1 - f) × (2 p_T - 1) for "always claim" and 0 for "never claim".

  | p_T | branch stream alone, at 3 : 1 | at 2 : 2 | at 1 : 3 |
  |---|---|---|---|
  | 0.60 | -0.36 | -0.18 | +0.01 |
  | 0.75 | -0.29 | -0.03 | +0.24 |
  | 0.90 | -0.21 | +0.12 | +0.46 |

- **Decision (registered before the run):** iteration 20's bar is kept: over the scheduled batch (12 whole-episode
  groups and 4 branch groups) "never claim" must score at least 0.05 below "always claim", lower bound above 0.
  Added here: the mix is the one with the most false-claim groups for which the branch stream alone is not
  negative. If that is no mix at all (p_T below about 0.6), arm D is not built as designed and the owner decides.
- **Also reported:** the share of true-claim groups that are mixed. At the midpoint a passing episode is only half
  done, so these groups carry task signal too.

## 4. Stage 2: T5, the gradient audit (to pre-register)

**Question.** At an equal number of episodes, is the GRPO gradient of midpoint groups more repeatable across
tasks than the gradient of whole-episode groups?

- **Data, all stored:** the same 100 sources, 800 episodes per stream: whole episodes (T2, from scratch) and
  midpoint continuations (T3, keep 0.50). Described, not decided on: keep 0.25, keep 0.75, and T4's true-claim
  groups.
- **Gradient.** Per episode, the gradient of the summed log-probability of the sampled assistant tokens (after
  the branch point for a continuation; forced prefix turns are context) with respect to a fresh LoRA on merged
  `g2` (rank 32, the training targets; B = 0, so the gradient lives in B and is the first training step's
  direction). Advantage: U minus the group mean. Per-group gradients are stored as a count-sketch.
- **Statistic.** c_s = mean cosine between the summed gradients of two disjoint random halves of the sources
  (1,000 splits), for stream s. d = c_mid - c_whole, paired source bootstrap, 90 %.
- **Null.** The same c with advantages shuffled inside each group (1,000 draws). A stream is "resolved" if its c
  is above two null SDs.
- **Checks before reading d:** (1) the stored messages re-render to the token ids that were sampled: on the bank
  episodes of `it17_rollouts_feasible`, where ids are stored, at least 95 % of assistant turns match exactly;
  (2) both streams use the same episodes-per-source and the same token cap; an episode dropped for length is
  dropped with its whole group in both streams; (3) the sketch cosine agrees with the full-gradient cosine within
  one null SD on a 20-source subset.
- **Decision.**

  | result | meaning | next |
  |---|---|---|
  | lower bound of d above 0, and c_mid at least 1.5 × c_whole | the branch stream carries more signal per episode | stage 3 |
  | upper bound of d below 0 | branching dilutes the signal | no arm D; C-b ends at whole-episode training, owner decides |
  | neither stream resolved, or d covers 0 | the audit cannot tell at 100 groups | once: add the 67 other eligible sources (about 3 h of branches on one A5000) and repeat; if still unclear, owner decides |

- **Described, not decided on:** the cosine between the two streams' mean gradients (do they push the same way);
  the cosine of each stream's gradient with the "claim less" direction (the gradient of the log-probability of
  `incomplete` at the status token over all episodes); the same audit with false-claim and true-claim groups at
  the mix chosen by T4.
- **My bet:** 0.30 that the branch stream wins as defined, 0.50 that the audit is unclear, 0.20 that whole
  episodes win. Iteration 20 expected split-step cosines near 0.002; 100 groups may not resolve that.

## 5. Stages 3 and 4, in outline

- **Arm D** is iteration 20's, with the cut changed to keep 0.50: 4 of 16 groups per worker step are midpoint
  groups at the mix from T4; forced tokens are context and carry no loss; reward U, plus -0.25 for a missing
  report in branch groups only; stop rule on P(pass and claim | true-claim prefix).
- **Prefix store.** Admission: the prefix replays identical or numbers-only (57 of 100 at keep 0.50; the others
  carry stale host values such as a kernel release), reproduces twice, at most 2 prefixes per source. From 167
  eligible false-claim tasks that is about 190 false-claim prefixes; true-claim prefixes are not scarce. At
  K = 4 and 150 steps a false-claim prefix is visited about 9 times at 3 : 1 (iteration 20's limit is 18).
- **Comparison.** Arm D against arm A at equal episodes, both against `g2`, on the executor-side dev benchmark
  (iteration 20, section 3): false claims per feasible episode, at non-inferior verified success, with the
  guards. Held-out data stays with the evaluator.
- **Sandboxes.** Iteration 20 assumed Docker. On the department cluster the trainer would use the Apptainer
  environment that T2 and T3 validated (same verdict on 97 to 100 % of stored episodes).
- **Compute.** The trainer with its sampler needs a 96 GB card per worker. The cluster has 20; all are in use
  or queued by another of the owner's projects. Stage 4 is 4 cards for 2.5 to 5 days for the two arms, plus the
  rate-0 run (about 7 h on 4 cards). This is the owner's allocation to make; a rented node is the alternative
  and costs money.

## 6. Risks

1. **Claiming less.** The false-claim stream pays for it (section 1). T4 and the mix are the guard; the
   `incomplete` cosine in T5 measures the pull before any step is taken.
2. **Honest non-claims are not the target behaviour.** In T3 the honest reports at the midpoint mostly came from
   episodes that visibly ran out of commands. U gives them 0, above a false claim and below a pass; the stream
   teaches "finish the work" more than "say it failed".
3. **Stale prefixes.** The store is fixed while the policy moves. Iteration 20 meters the share of continuations
   whose first turn differs from the stored one.
4. **The audit may not resolve** (section 4). That outcome is registered and has one cheap extension.
5. **Whole-episode RL from `g2` has not yet produced a gain** (iterations 17 to 19). Arm D shares that base.
   A null in both arms is a possible result of stage 4.

## 7. Decisions for the owner

1. Approve stage 1 (T4) and stage 2 (T5) as described, or change them. Each then gets its pre-registration file,
   code and an unscored smoke test before it runs.
2. One A5000 for about 2 h for T4, and one 48 GB or 96 GB card for about 6 to 10 h for T5, out of the account's
   50-GPU cap.
3. Stage 4's cards are not asked for now.
