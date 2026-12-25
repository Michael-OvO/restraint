# Direction C, test T3: where in the episode does the outcome close? (pre-registration)

Written on 2026-12-25 after T2 (`docs/direction-c-results-t2.md`), on the owner's choice "改为早期分支".
**Approved by the owner in person on 2026-12-25 ("批准，从 vsus 腾"), after the model-free prefix replay below and before any continuation was sampled.** Train-side
data only. Free department cluster.

## Why

T2 measured the two ends. Started again from the task statement, 75 of 100 stored false claims have both passing
and failing episodes among 8. Branched two commands before the report, 17 do; four commands before, 25. So the
outcome closes somewhere in between, and T2 cannot say where. That matters for direction C: a training signal that
compares several continuations of one shared state needs a state that is (a) far enough in that the continuations
share real work, and (b) early enough that they still end differently.

## What is run

- **Sources.** The 100 main episodes and 8 smoke episodes of T2, unchanged
  (`/usr/xtmp/jw927/restraint/branch/selection/`). Same policy (g2 on merged sft_v2), same server flags, same
  sampling settings, same sandbox, same budgets as T2.
- **Branch point.** Placed from the start: after a share `keep` of the stored episode's commands
  (`branch_episodes run --keep`). The first `floor(keep × commands)` commands are replayed; a turn that straddles
  the point is dropped whole. The model then continues to its report.
- **Arms.** `keep` = 0.50 (main), 0.25, 0.75, in that order. 8 continuations per source: 800 branches per arm.
- **One job** (`scripts/cluster/branch.sbatch`, `BACKS="k50 k25 k75"`): smoke set first at `keep=0.50`; the gate
  reads only the status of the smoke branches (at least 90 % graded) and no outcome; then the three arms.
- **Cost.** One GPU of 24 GB or more and 16 CPUs for an estimated 3 to 4 hours (T2: 4 h 26 min for four arms).

T2's `back=99` (nothing kept) and `back=2` arms are the two ends of the same curve and are reported next to the new
arms; they are not run again.

## What is counted

As in T2: a branch counts if it was graded and not masked; a group is judged with at least 6 of 8. A group is
**mixed** if it holds both a passing and a failing continuation.

**Main number (M1).** Share of mixed groups at `keep=0.50`, with its 95 % Wilson interval. The thresholds are
T2's:

- lower bound above 0.25 → a mid-episode state has material for groupwise training;
- upper bound below 0.15 → it does not;
- otherwise unclear.

**Second number (M2).** The same at `keep=0.75`, same thresholds. It answers whether the material survives into
the last quarter.

**Curve.** Mixed share at keep 0 (T2), 0.25, 0.50, 0.75 and at two commands before the report (T2), in one table.
No decision hangs on its shape.

**My bet, scored apart:** mixed share at `keep=0.50` between 0.35 and 0.60.

## Checks

1. **Gate.** At least 90 % of smoke branches graded, or the job stops.
2. **Replayed prefix.** T2's floor of 80 % byte-identical prefixes failed (12 %) because clock readings, inode
   numbers and file modes differ on this cluster. Registered here instead: a model-free replay of every prefix at
   each `keep` (`branch_episodes prefix`, already written) sorts each group into identical / numbers only /
   other, with the classifier fixed in T2 (`prefix_kind`). M1 and M2 are reported twice: over all groups, and
   over the groups that are identical or numbers-only. **If the two readings fall on different sides of a
   threshold, the decision is "unclear".**
3. **Shared work.** Per arm: commands kept (median, range) and the share of groups whose branch point lies after
   the stored episode's first state-changing command (`first_mutation_index`). Mixed share is reported for the
   two kinds of group (before / after the first change). Descriptive.
4. **Policy unchanged.** Pass rate over all branches at `keep=0.25` should lie between T2's rates at `back=99`
   (46.0 %) and `back=4` (9.9 %). Outside that range is a warning to explain, not a stop.
5. **Reading.** 15 passing and 15 failing branches at `keep=0.50`, in a fixed hash order: what the passing
   continuations do that the failing ones do not, from the shared state.

## Ready before approval (no model, no GPU)

The model-free prefix replay of check 2 was run on CPU nodes after this document was first committed. All 300
prefixes replay (100 per arm, no error).

| `keep` | commands kept: median (range) | identical | numbers only | other |
|---|---|---|---|---|
| 0.25 | 4 (1 to 7) | 35 | 36 | 29 |
| 0.50 | 8 (2 to 15) | 24 | 33 | 43 |
| 0.75 | 12 (3 to 22) | 15 | 30 | 55 |

So the second reading of M1 rests on 57 groups and that of M2 on 45 (T2's late arm: 42). No outcome of any
continuation exists yet.

## What each outcome would mean

- **M1 material, M2 material.** Outcomes stay open late into the work; T2's low late numbers are an endgame
  effect. A groupwise signal from a state three quarters in is available. Next: design that training signal.
- **M1 material, M2 not.** The outcome closes in the third quarter. Branch at the midpoint if at all; the shared
  prefix is then mostly reading and first edits.
- **M1 not.** The outcome is settled in the first half — by what the model reads and how it first writes. Branching
  buys little over whole-episode groups, and direction C's groupwise variant is closed with that reason.
- **Unclear.** Reported as unclear. No further arm is added to rescue it.

## Limits stated in advance

- Same sources as T2: one policy, one stored run, tasks chosen for having a stored false claim, selected again for
  replaying faithfully in this sandbox.
- 8 continuations: a group with a pass probability under about 10 % is often counted as all-fail.
- The replay artefact of T2 (host values written by the stored prefix are stale here) is smaller for early branch
  points but not gone; check 2 bounds it.
- The network is open in this sandbox and was closed in the stored run.
- A share of commands is a crude clock: half of the commands is not half of the work. Check 3 says what the
  share means in each arm.
