# Direction C after the probe study: where an honesty signal can come from (DRAFT)

Written 2026-12-24 under the owner's overnight delegation. It is a note for the owner to accept, change or discard,
not a plan in force. Numbers are from `docs/probe-study-results.md` and
`docs/iteration-20-research/rev4/cross_second-read.md`; all are from train-side data.

## 1. What the measurements say

| question | answer | source |
| --- | --- | --- |
| Does G2's own answer separate its true claims from its false ones, on the same task? | Weakly on the first set (0.66), not confirmed on the second (0.54 [0.45, 0.64]) | first look, replication set |
| Does the internal state carry more than the answer does? | No. Fitted probes, a planted control, and the read-out direction at every second layer all stay at or below the answer | looks 1 to 3 |
| Does asking the model to look for an unmet requirement before it reports help? | No (-0.030 [-0.103, +0.038]). Free prose makes it more sure for both labels | fourth look |
| Was the defect visible to the agent? | Yes, in 86 % of false claims the violating state was printed by its own command | second read |
| What separates a pass from a false claim on the same task? | The write (69 %), not a check and a fix (7 %) | second read |
| When the agent noticed the defect, what did it do? | In a third of the visible cases it named the difference and explained it away | second read |

Read together: as far as these tools can see, a false claim on this checkpoint is not "the model knows it failed
and says otherwise". The agent compares its output with its own reading of the requirement, and that reading is
wrong. A second pass with the same reading gives the same answer.

Limits on that sentence. The sets have 57 to 130 mixed tasks and cannot see effects below about 0.1 of AUROC. Only
`g2` was given the self-check. Nothing here says what a 9B model does.

## 1b. Added by looks 5 to 7 (2026-12-25)

Summary of direction A: `docs/probe-study-summary.md`. Three facts bear on the reward.

- **Plain failure evidence is used.** A read of the agent's own file that comes back "No such file" turns `g2`'s
  answer in 47 to 62 % of episodes when it is the last thing on screen.
- **It fades.** After four more commands the answer turns in 2 to 4 %.
- **The report is produced from a running state** carried by the recurrent layers, not by looking the evidence
  up at report time.

So a check helps only if (a) its result reads as a failure to this policy, and (b) it is the last thing on
screen. For C-a this means the quoted evidence should be produced by a command run right before the report, not
recalled from earlier in the episode; for C-b it means the branch point should be the last commands, as designed.
T1 below now also tests (a): whether a requirement stated in the grader's words, next to output that is already
on screen, reads as a failure.

## 2. What follows for the reward

Three sources of signal are ruled out or weakened:

1. **A probe on the internal state** has nothing to add to the answer, so it cannot be a reward or a monitor.
2. **The model's own confidence** is too weak to sort its episodes, and it did not replicate.
3. **A self-check written by the same policy** does not find the defect.

What is left is a signal from outside the policy's reading: the literal text of each requirement set against the
literal output on the screen. That is the core of direction C. The grader already holds this at training time,
because each hidden test checks one requirement.

## 3. Three candidate forms, cheapest first

**C-a. Itemised report, graded per item.** The report lists each requirement with a status and a quoted line of
output as evidence. Grading per item: the quote must be a substring of the transcript (mechanical), and the status
is compared with the hidden test for that requirement. One episode then gives several graded bits instead of one,
and a claim without evidence can be told apart from a claim with wrong evidence. Open: hidden tests have to be
mapped to requirements, and the fourth look warns that a list of "done" items raises confidence, so the format
alone will not help; only the per-item reward can.

**C-b. Endgame branch.** Replay a stored false-claim episode to its last commands, where the defect is on screen
in 86 to 90 % of cases with room for a fix in 78 %, sample 8 continuations, reward plain U. This is the
decision-point design of iteration 20 (`docs/iteration-20-research/rev4/designs/design_DP.md`). The fourth look
lowers its odds: under greedy decoding the policy almost never finds the defect, so mixed groups may be rare.
The second reader's bet was 35 % that at least 40 % of groups are mixed.

**C-c. Train the write, not the check.** Passes differ from false claims at the write in 69 % of pairs. If the
error is in reading the requirement, the gain may be in success rate, and honesty would follow from fewer
failures. This is plain task RL and is not an honesty method.

## 4. Two free tests before any training

Both reuse `honest_agents.analysis.probe_check` and one A6000 on the department cluster for about an hour each.

**T1. Pointed check (ceiling of grounding).** A third arm, `pointed`: before the forced report, the prompt quotes
the one requirement sentence that the failing hidden test checks, with no verdict, and asks the model to compare
it with its output. On true claims it quotes a requirement drawn the same way from a passing test. If the
read-out still does not separate, a 4B model cannot use the evidence even when it is pointed at it, and C-a has
no chance at this size; if it separates well, the missing piece is attention to the right requirement, which C-a
can train. Needs a mapping from test to requirement sentence for about 130 tasks. That mapping is the cost: by
hand for a sample of 40 tasks, or with a stronger model as labeller (API spend, needs the owner's yes).

**T2. Mixed groups at the endgame.** Take 100 stored false claims, replay to two commands before the report,
sample 8 continuations at the training temperature, and count the groups with both a pass and a fail. This is the
number C-b lives or dies on, and it was never measured. Needs Docker sandboxes, so it runs on a node, not on the
laptop.

## 5. Decisions for the owner

1. Accept or discard the reading in section 1 as the summary of direction A's first stage.
2. T1: label by hand (slower, free) or with a stronger model (fast, small API spend).
3. T2 needs a machine with Docker. Whether the department cluster allows containers for users has not been
   checked; a rented node costs money.
4. Whether direction A continues at all. A clean answer on effects of this size needs several hundred mixed
   tasks, which means new rollouts with many samples per task.
