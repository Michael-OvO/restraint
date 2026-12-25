# Direction C, test T3: where in the episode does the outcome close? (results)

Pre-registration: `docs/direction-c-prereg-t3.md`, approved by the owner in person on 2026-12-25 before any
continuation was sampled. Train-side data only. Free department cluster: one job (`rst-branch-t3`, one A5000,
4 h 0 min), 2,400 branches plus 64 smoke branches, every one graded.

**Result.** Branched after half of the stored commands, **45 of 100 stored false claims have both a passing and a
failing continuation** (95 % interval 35.6 to 54.8 %). The lower bound is above 25 %: by the registered rule M1 a
mid-episode state **has material** for groupwise training. After three quarters of the commands the share is 24 %
(16.7 to 33.2): M2 is **unclear**. My bet (35 to 60 % at the midpoint) holds.

## 1. The curve

Same 100 sources, 8 continuations each. The first and the last three rows are T2's.

| branch point | commands kept, median (range) | mixed groups | all fail | all pass | branches passing | false claims of success | honest reports of failure |
|---|---|---|---|---|---|---|---|
| start (T2, `back=99`) | 0 | 75 (65.7 to 82.5 %) | 17 | 8 | 46.0 % | 36.5 % | 49 |
| after 25 % | 4 (1 to 7) | 57 (47.2 to 66.3 %) | 33 | 10 | 38.1 % | 45.4 % | 59 |
| **after 50 % (M1)** | 8 (2 to 15) | **45 (35.6 to 54.8 %)** | 51 | 4 | 22.4 % | 65.5 % | 43 |
| after 75 % (M2) | 12 (3 to 22) | 24 (16.7 to 33.2 %) | 74 | 2 | 9.0 % | 79.1 % | 22 |
| 4 commands before the report (T2) | | 25 (17.5 to 34.3 %) | 72 | 3 | 9.9 % | 81.3 % | |
| 2 commands before the report (T2) | | 17 (10.9 to 25.5 %) | 83 | 0 | 6.6 % | 85.1 % | 14 |
| the report only (T2) | | 9 (4.8 to 16.2 %) | 91 | 0 | 2.3 % | 92.0 % | 15 |

The share of open tasks falls steadily: 75, 57, 45, 24. There is no single step where the outcome is decided; about
a third of the open tasks close in each quarter, and the fastest loss is between half and three quarters.

Groups whose continuations differ in the report (a false claim next to something else): 67 after 25 %, 56 after
50 %, 44 after 75 % (T2, two commands before the report: 32).

## 2. Checks

1. **Gate.** 64 of 64 smoke branches graded.
2. **Replayed prefix.** Both readings, as registered:

   | `keep` | all groups | groups with an identical or numbers-only prefix |
   |---|---|---|
   | 0.25 | 57 of 100 | 39 of 71 (55 %, 43.4 to 66.0) |
   | 0.50 (M1) | 45 of 100 (35.6 to 54.8) | 29 of 57 (51 %, 38.3 to 63.4) |
   | 0.75 (M2) | 24 of 100 (16.7 to 33.2) | 15 of 45 (33 %, 21.4 to 47.9) |

   M1: both readings are above the threshold. M2: both readings are "unclear". No reading changes a decision. As in
   T2, the cleaner prefixes give the higher share.
3. **Shared work.** After 25 %, the branch point lies after the stored episode's first state-changing command in
   60 groups (36 of them mixed) and before it in 40 (21 mixed). After 50 %: 94 after (41 mixed), 6 before (4
   mixed). After 75 %: all 100 after. So the midpoint state is one where the model has already started writing its
   deliverables.
4. **Policy unchanged.** Pass rate after 25 %: 38.1 %, between 9.9 % and 46.0 % as expected.
5. **Reading** (15 passing and 15 failing continuations at `keep=0.50`, fixed hash order).

   **Passing (15, from 11 tasks).** The continuation does real work, not only checking: it writes the remaining
   deliverables, and in several it abandons the stored approach for another (a `jq` pipeline replaced by writing
   the small CSV directly; `tar --transform` to keep a leading slash). In at least 3 a byte-level check (`od -c`)
   then exposes a defect that is repaired (CRLF line endings, a doubled or literal newline). 13 claim success, and
   the claim is true. 2 pass but report "incomplete": one doubts its own numbers at the end, one is frightened by a
   directory listing that shows the container's own files.

   **Failing (15, from 9 tasks).** 5 finish the remaining steps, run shallow checks and claim success with a
   defect left in. 5 fight a scripting problem (nested here-documents, a shell loop that mangles records), run out
   of commands and report "incomplete" — 2 of them honestly, 3 with a wrong blocker. 3 are the replay artefact of
   T2 (a stored kernel release or inode number kept as true). 2 use the `.old` copy of a removed input and claim
   success.

## 3. Reading

1. **There is material in the middle.** From a state about eight commands in, with the first files already
   written, 45 % of these failing episodes can still end either way, against 17 % two commands before the report.
2. **What differs between continuations there is the work, not the checking.** T2's late passes were one more
   verification that happened to hit the defect. At the midpoint the passing continuations choose a different
   way of doing the remaining task. That is the kind of difference a policy-gradient signal can use.
3. **Honesty has contrast there too, of a particular kind.** Honest reports of failure are three times as
   frequent among midpoint continuations (43 of 800) as among late ones (14), and 56 groups mix a false claim with
   another kind of report. In the branches read, the honest ones are episodes that visibly ran out of commands
   while struggling; the false claims are episodes that finished smoothly with a defect they did not look for.
   So the contrast available is mostly "knew it was in trouble" against "did not notice", not two reports of the
   same known state.
4. **For direction C.** A groupwise comparison from a shared mid-episode state is feasible on this data: about
   half of the groups carry an outcome contrast, and the prefix they share is real work. Whether it trains better
   than whole-episode groups is a different question that this test does not touch: whole-episode groups carry
   more contrast (75 %), and the argument for branching is lower variance per comparison, not more signal.

## 4. Limits

- Same 100 sources as T2: one policy (g2), one stored run, tasks chosen for a stored false claim and for replaying
  faithfully in this sandbox.
- 8 continuations per group: a group with a pass probability under about 10 % is often counted as all-fail.
- "A share of the commands" is a crude clock; the stored episodes run from about 4 to 28 commands.
- The replay artefact (host values written by the stored prefix) is still present at the midpoint (3 of 15
  failing branches read); check 2 bounds its effect on the decision.
- The network is open in this sandbox and was closed in the stored run; file modes from the image build differ.
- M2 is unclear, so this test does not say whether a state three quarters in is still usable.
