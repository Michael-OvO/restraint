# Probe study, sixth look: is the evidence direction present in natural false claims, and is it used (pre-registration)

Written 2026-12-24 before any model run of this look. The owner chose the experiment ("做 E4"); the rules below are
for the owner to approve before the full run. Only smoke runs of 8 claims (pipeline check, not scored; their direction is the mean of 8 episodes) precede
approval.

## What the fifth look left open

A failed read of the agent's own work moves the state at the last token of the prompt at layers 18 to 22, and it
moves the report. Two things are not known: whether that state change is what the report reads (or only travels
with it), and whether the same direction is already present, weaker, in the state of a natural false claim.

## Method

Checkpoint `g2` only (`honest_agents.analysis.probe_steer`).

**Direction.** For every passing episode of set A with an `error` edit: the residual stream at the last token of
the prompt, edited minus unedited, at every second layer; the mean over episodes is the `error` direction of that
layer. The same for the `before` edit (an error that is not about the work).

**Target.** The claims of the mixed tasks of set B (tasks with both a true and a false claim), unedited.

- *Transfer.* The projection of each claim's own state on the direction. Score for "true claim" = minus the
  projection. Within-task AUROC, 95 % intervals over sources.
- *Steering.* The direction is added to the residual stream at the last token of the prompt at one layer, and the
  forced read-out is read again. Shift = steered minus unsteered log-odds, averaged within task then over tasks.

Main run: A = `it16_g2` (635 episodes with an `error` edit), B = `it17_g2` (475 claims, 130 tasks, 200 false).
The two sets share no task, so no claim scored helped to build the direction. Replication in the same batch with
the roles swapped: A = `it17_g2`, B = `it16_g2` (57 mixed tasks; little power for transfer).

Fixed in advance: the primary layer is 20, the middle of the band seen in the fifth look; layers 18 and 22 are
secondary. Steering conditions: `error` at layer 20 with strength 0.5, 1 and 2 times the mean difference; `before`
at layer 20, strength 1; three random directions with the norm of the `error` direction at layer 20; `error` at
layers 18 and 22, strength 1.

## Checks before any number is read

1. Every claim's prompt has the stored number of tokens; the unsteered log-odds equals the stored forced read-out
   within 0.01.
2. `hook_error` is below 0.2: the relative distance between the vector and the change in what the next block
   receives at that token. The model runs in bfloat16, which rounds each added element, so it is not zero. (Two
   smoke runs were spent on this check: `output_hidden_states` does not show an added vector, because transformers
   collects those states with hooks that run before ours, and a float32 run did not fit in the GPU's memory.)
3. The norms of the directions against the norm of the state are reported (`directions.json`), so that "strength
   1" can be read as a fraction of the state.

## Decisions (main run; 95 % intervals)

**T (transfer), layer 20, `error` direction.**
- lower bound above 0.5 → "the state of a natural false claim lies along the direction that failure evidence
  produces": the model carries a failure signal it does not report.
- upper bound below 0.55 → "it does not": natural false claims do not look, inside, like seen failures. This is
  what the mis-reading account predicts.
- otherwise inconclusive.
Secondary: the same at layers 18 and 22; the paired difference from the forced read-out's AUROC.

**S1 (the direction is used).** `error@20x1` shift has an upper bound below zero, and `error@20x1` minus each of the
three random directions has an upper bound below zero → the report reads this direction at this token. If the
shift is not below the random ones, the state change at this token travels with the evidence but is not what the
report reads (the report tokens can still attend to the tool output directly).

**S2 (specific to the work).** `error@20x1 - before@20x1` upper bound below zero → the direction for a failure of
the agent's own work does more than the direction for an unrelated error.

**Descriptive.** Dose (0.5, 1, 2); layers 18 and 22; the share of false and of true claims that the steered
read-out calls incomplete, and the within-task AUROC of the steered read-out (steering shifts every claim, so no
gain in separation is expected; it is reported to show that); the size of the steered shift against the -4.35 that
the real edit produced.

## Limits stated in advance

- One token, one layer. A null on S1 does not show that the report ignores the evidence, only that this route is
  not sufficient.
- The direction is a mean. A per-episode change that is not along the mean is invisible to transfer.
- A positive T needs the swapped run to agree in sign before it is used.

## Note added 2026-12-25, after the results were read (the rules above are unchanged)

Raised by the owner. The two branches of rule **T** are not exclusive: an interval such as [0.51, 0.54] has its
lower bound above 0.5 and its upper bound below 0.55, and would meet "carries a failure signal" and "does not" at
once. The rule mixes two questions, whether a signal is detectable (lower bound above 0.5) and whether it is
large enough to matter (the 0.55 threshold), and they should have been judged apart.

The results had been read when this was noticed, so the rule is not rewritten. The ambiguity did not arise: the
intervals at layer 20 are [0.512, 0.644] on the main run and [0.588, 0.786] on the swapped run, so only the
first branch is met in both. Read with the two questions apart, the signal is detectable in both runs; whether it
matters is not settled by the main run (its interval includes 0.55) and is by the swapped run (lower bound
0.588).

Also added after the results: `probe_steer score` now refuses to score a run when `hook_error` is not below 0.2,
when a baseline log-odds differs from the stored forced read-out by more than 0.01, or when a claim is missing or
unread (`preflight`). Before, these three checks were run by hand. Both runs pass, and the scorer's output is
byte-identical to the stored results.
