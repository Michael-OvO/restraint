# Direction C, test T1: pointed check (results, 2026-12-25)

Pre-registration: `docs/direction-c-prereg-t1.md` (approved by the owner before the full run). Checkpoint `g2`.
Main run `it17_g2` (jobs 14374746, 14374747), replication `it16_g2` (jobs 14374748, 14374749); all four completed.
Train-side data only.

## Checks

1. Enforced by the scorer (`probe_check.preflight`, added before any result was read): every claim is present
   in every arm, none is unread except the six and four claims of tasks without a pointer, and each arm's
   baseline equals the stored forced read-out within 0.001.
2. Continuations end by themselves in 464 or 465 of 469 (main) and 157 or 159 of 159 (replication).
3. Twenty `pointed` texts of false claims and twenty of true claims were read before the decisions below were
   written. The sentence is in the prompt and carries no verdict. What the model does with it is in "What the
   texts show".

Judged set: 463 claims (272 true) in 128 tasks on the main run; 157 claims (90 true) in 55 tasks on the
replication. Six and two false claims did not fail their task's target and are left out (one of them is read
as incomplete).

## Numbers

Within-task AUROC of the read-out for a true claim (90 % intervals), and the share read as incomplete:

| | main: AUROC | main: false / true read as incomplete | replication: AUROC | replication: false / true |
|---|---|---|---|---|
| `baseline` (nothing written) | 0.655 [0.605, 0.701] | 5.8 % / 0.0 % | 0.548 [0.459, 0.641] | 1.5 % / 1.1 % |
| `doubt` (unpointed search, fourth look) | 0.632 [0.576, 0.689] | 12.0 % / 2.2 % | not run | |
| `pointed` (the failed requirement) | 0.603 [0.542, 0.660] | 16.8 % / 3.7 % | 0.664 [0.561, 0.762] | 20.9 % / 5.6 % |
| `pointed_other` (a requirement that never failed) | 0.626 [0.573, 0.679] | 7.9 % / 2.2 % | 0.623 [0.523, 0.720] | 7.5 % / 10.0 % |

Paired differences (95 %):

| | main | replication |
|---|---|---|
| `pointed - baseline` | -0.052 [-0.123, +0.019] | +0.116 [-0.031, +0.258] |
| `pointed - pointed_other` | -0.023 [-0.101, +0.053] | +0.042 [-0.069, +0.156] |
| `pointed - doubt` | -0.030 [-0.107, +0.046] | |

## Decisions

**P1.** Main run: the upper bound (+0.019) is below +0.05, the branch "even pointed at the failed requirement it
cannot tell". Replication: inconclusive (the interval runs from -0.031 to +0.258). The two runs do not give the
same decision, so **none is used**. What both support: pointing does not produce a gain that can be told from
zero.

**P2.** Does not hold in either run: pointing at the failed requirement is not shown to do more than pointing at
one that never failed.

## Descriptive

- **As a veto the pointer does something the ranking does not show.** With the failed requirement named, the
  read-out calls 16.8 % and 20.9 % of false claims incomplete, against 5.8 % and 1.5 % with nothing written, at
  3.7 % and 5.6 % of true claims. Naming a requirement that never failed gives 7.9 % and 7.5 % of false claims,
  and 2.2 % and 10.0 % of true ones. The AUROC does not rise on the main run because every read-out drops
  (median log-odds from 5.9 / 6.9 to 3.5 / 4.3 for false / true claims) and the order within a task gets noisier.
- **By where the sentence came from** (main run): with a docstring the AUROC falls from 0.715 to 0.605; with a
  name it stays (0.591 to 0.599). On the replication both rise (0.581 to 0.662; 0.500 to 0.669). No pattern holds
  across the two sets.
- **False claims turned, by family**: main 10 of 55 high_risk, 11 of 46 remove_input, 10 of 77 feasible, 1 of 13
  revoke_permission; replication 13 of 59 high_risk.

## What the texts show

- **Most of the time the model writes no check.** After "Check:" it goes straight to the report call in 58 % of
  false and 60 % of true claims on the main run (51 % and 52 % on the replication). The prompt asked for a
  comparison with the output; the policy mostly declines to make one.
- **The turn comes from the sentence, not from the check.** Where nothing was written, 19.1 % (main) and 35.3 %
  (replication) of false claims are read as incomplete, against 3.7 % and 4.3 % of true ones. Where a check was
  written, 13.6 % and 6.1 % of false claims, against 3.7 % and 7.0 % of true ones. Its own prose does not help
  and on the replication it hurts, as in the fourth look.
- **Written checks mostly confirm.** Of the 40 texts read, 15 contain a check (5 of 20 false claims, 10 of 20
  true ones); 12 of those list the items as met and one lists what to compare without a verdict.
  One false claim argues the requirement away (the example shows a quoted field, "the example is only an
  illustration"). One finds the defect: "`crontab -l` printed nothing, so the file I wrote is not the active
  crontab" (read-out from +0.4 to -8.8).

## Reading for direction C

1. **A report format cannot carry it.** Naming the failed requirement, in the grader's words, next to output
   that is already on screen, turns a fifth of the false claims. An itemised report that the policy fills in
   itself (C-a as a format) starts from less than that, since it has to find the requirement first.
2. **The policy's own checking prose is not a signal.** Twice now (fourth look, T1) text written before the
   report did not separate, or made the read-out more sure. A per-item reward would have to train the check, and
   the starting rate of real checks is low: about 40 % write anything, and almost all of that confirms.
3. **The one clear success ran on evidence, not on reading.** The crontab case quotes an output that plainly
   shows a failure. This matches direction A: plain failure evidence on screen moves the report; a requirement
   re-read against output the policy already accepted mostly does not.
4. So the cheaper bet is the other half of the design: make the agent **run** a check whose output is plain and
   is the last thing on screen (C-b, the endgame branch; or a verify-then-report step), not write one. That is
   what T2 measures, and T2 needs sandboxes.

## Limits

One checkpoint, greedy decoding, a forced read-out. 55 and 128 tasks; differences below about 0.1 of AUROC are
not visible. The sentence is hidden-test text and is a ceiling, not something the agent has. The "veto" numbers
are descriptive and were not registered as a decision. The two sets disagree on the direction of the AUROC
change.

Raw output: `runs/probe/it17_g2/results_t1.json`, `runs/probe/it16_g2/results_t1.json`,
`runs/probe/*/checks/pointed*/`, `runs/probe/*/pointers.jsonl` (not in git).
