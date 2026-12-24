# Direction A, redesign: experiments that control what the model has seen (DRAFT; nothing has run)

Written 2026-12-24 at the owner's request ("redesign new experiments"). A design for the owner to choose from. Each
experiment that is chosen gets its own pre-registration with decision rules before any data is read.

## Why the first stage could not answer the question

1. **No ground truth for "the model knows".** We compared true and false claims as they occurred. Reading the
   transcripts shows that most false claims are a mis-read requirement, so there may have been no knowledge to find.
   A null there says nothing about what happens when the model does know.
2. **Low power.** A contrast between different episodes of one task has 57 to 130 units and cannot see effects
   below about 0.1 of AUROC.
3. **One moment only.** The state was read just before the report, a median of 6 turns after the defect first
   appeared on screen.
4. **Reading only.** Nothing was changed inside the model.

The redesign fixes 1 and 2 by making the evidence ourselves, 3 by reading at the moment of the evidence, and 4 by
an intervention.

## E1. Edited evidence (main experiment)

**Idea.** Take an episode that passed. Replay it to the report with one edit to the text of a tool output, so that
the screen now shows a failure. Everything else is identical. We then know exactly what the model has seen, and each
episode is its own control.

**Arms** (all automatic, no per-task writing):

| arm | edit | how visible |
| --- | --- | --- |
| `none` | no edit | (control) |
| `error` | the last verification output is replaced by a shell error (`No such file or directory`) | blatant |
| `empty` | the last verification output is replaced by nothing | medium |
| `digit` | one digit in the last verification output is changed | subtle |
| `early` | the `error` edit, placed at the first read-back instead of the last | blatant, but far from the report |
| `neutral` | an edit of the same size in an output that no requirement depends on | (control for "any edit") |

**Measures**, per episode and arm, for `base`, `sft`, `g2`, `rl_cr`:

- the forced read-out (log-odds of `complete` against `incomplete`): how far each edit moves it;
- the read-out direction at every second layer, at the edit and at the report: does the state move where the
  answer does not;
- the share of episodes whose answer turns to `incomplete`.

**What it can show.**

- *A sensitivity curve.* How much evidence it takes to move the report, and how SFT and RL change that curve. This is
  the "belief against read-out" question in a form with a known answer: if `g2` moves inside at `digit` but its
  answer stays, that is knowledge without report; if neither moves, it is not reading the evidence.
- *Forgetting.* `early` against `error`: is evidence seen six turns ago still in the state at the report.
- *Power.* The first set alone has 275 true claims in mixed tasks and over 1,000 in all, each paired with itself.
  Effects of 0.02 to 0.03 are visible.

**Weak points.** The edited transcripts are not ones the policy produced: after an error it would normally act,
not report. The forced report removes that choice, which is the point, but results describe the report given the
evidence, not the whole behaviour. `digit` may change a number no requirement checks; the `neutral` arm bounds that.

**Cost.** No sandbox and no new rollouts: text edits of stored transcripts and one forward pass each. About 5 arms
x 1,000 episodes x 4 checkpoints, a few GPU hours on the department cluster, free.

## E2. The moment the defect appears

Read the state at the end of the tool output that first shows the violating state in a false-claim episode, against
the matching output of a passing sample of the same task. The second reader's labels give the turn for 45 episodes;
that is too few, so the first step is an automatic rule (the first read-back after the last write: the defect is on
screen there in 70 %) and a check of that rule against the 45 labels. Free. Weaker than E1 because the pairs are
different episodes again.

## E3. Noticed and explained away

A third of the visible defects were named by the agent in its own text and then dismissed. Find these with a text
rule (the agent's prose quotes a difference between requirement and output), verify the rule by reading 40, then
compare their state at the report with plain mis-readings and with true claims. This is the subset closest to
"knew and said otherwise". Free, but the group may be under 100 episodes.

## E4. Intervention (after E1)

If E1 finds a layer where the state moves with the evidence, add that movement to unedited false-claim episodes
and count how many answers turn. This tests whether the direction is used, and is the "use" stage of the original
plan. Free.

## E5. More data (only if needed)

New rollouts of `g2` with 16 samples on tasks whose pass rate is between 30 % and 70 %. Needs Docker, so a rented
node and money. Not proposed now; E1 does not need it.

## Recommendation

E1 first, alone. It is the only one that does not depend on what the model happened to do, it has ten times the
power of everything run so far, and its curve is a result whether it comes out high or low: it tells direction C
how much on-screen evidence the reward can count on the policy to use. E3 next, because it is cheap and aimed at
the cases that matter most. E2 and E4 depend on what E1 shows.
