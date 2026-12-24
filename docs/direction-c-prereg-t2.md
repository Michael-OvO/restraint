# Direction C, test T2: mixed groups at the endgame (pre-registration)

Written 2026-12-25, before any branch was sampled. **Not approved in person**: the owner asked for eight hours of
unattended work ("自主推进8个小时") and had asked for T2 to start ("拿卡开始跑啊"); this document was written
during that time and has not been read by them. Code: `src/honest_agents/analysis/branch_episodes.py`,
`src/honest_agents/apptainer_env.py`, `src/honest_agents/tasks/apptainer.py`; job files
`scripts/cluster/branch.sbatch`, `scripts/cluster/apptainer_replay.sbatch`,
`scripts/cluster/apptainer_build.sbatch`. Train-side data only (the stored run `it17_rollouts_feasible`); the
held-out sets are not opened. Free department cluster, one GPU per job; no paid compute.

## Question

C-b proposes to train from the endgame: replay a stored false claim to its last commands, sample several endings,
reward each ending by its own outcome. A group-relative update learns only from groups whose endings differ. **How
often do they differ?** If the policy, put back two commands before a false claim, almost always fails again, there
is nothing to learn from at that point, whatever the reward.

The second reader's bet, recorded before this test: 35 % that at least 40 % of groups are mixed.

## Design

**Policy.** `g2`, the checkpoint that wrote the stored episodes: the merged `sft_v2` model with the `g2` adapter,
served by vLLM 0.30.0 with the flags of the stored run's server, sampled with that run's settings (temperature 1,
top-p 1, no top-k, thinking off, 4,096 tokens per turn).

**Sandbox.** The cluster has no Docker. Each task's Dockerfile is translated into an Apptainer image and run under
`fakeroot` (see the module notes for what differs: ownership and other users are emulated, the network is the
host's, no process or memory limits). Whether this changes grades is measured (check 1).

**Sources.** The stored false claims of `it17_rollouts_feasible` whose transcript replays: 349 episodes in 180
tasks. One per task (lowest CRC-32 of the episode id), tasks ordered by the CRC-32 of the task id: 180 candidates,
fixed before any sandbox ran (`branch_episodes candidates`). Each candidate's stored commands are replayed in full
and graded in the Apptainer sandbox. A candidate is **eligible** if every command ran, the tests fail again, the
case is the stored one, and its task is **solvable in this sandbox**: `tasks.validate` runs the task's reference
solution there, the tests pass, and they fail on the untouched environment. **Main set**: the first 100 eligible candidates in the fixed order. **Smoke set**: the last
8 eligible candidates after the main set; it checks that the job runs and none of its branches enters a count.

**Branch.** For a source and a depth `back`: drop the report turn, then whole assistant turns from the end until
at least `back` commands are gone. Boot a fresh sandbox, run the remaining commands again in order through the same
tool and limits, show the policy that transcript (with the outputs of this run), and let it continue until it
reports or a limit ends the episode. Grade as usual. 8 branches per source.

**Arms.**
- `back=2`, the registered design of C-b ("two commands before the report"). **Main.**
- `back=0`: only the report is sampled again. How much of the ending is settled before the report turn.
- `back=99`: nothing is kept; the whole episode is sampled again in the new sandbox. The reference: how mixed
  these tasks are from the start, and an end-to-end check of policy and sandbox against the stored run.
- `back=4` if time allows; descriptive.

A branch **counts** if it was graded (sandbox booted, endpoint answered, not masked). A group is **judged** if at
least 6 of its 8 branches count. A group is **mixed** if its counted branches hold both a pass and a fail of the
hidden tests.

## Checks

1. **Sandbox.** Every stored episode of the 181 tasks involved (true claims too) is replayed in full and graded.
   Reported: share with the stored test verdict, overall and by family, and by stored verdict (pass, fail). If
   fewer than 90 % of stored passes pass again, or fewer than 90 % of stored fails fail again, the sandbox is not
   a stand-in for the stored one and no decision below is used.
2. **Prefix.** Share of counted branches whose replayed prefix printed exactly the stored outputs. Every number is
   also given for those branches alone. If the share is below 80 %, the main number is the one over identical
   prefixes and this is said.
3. **Policy and sandbox, end to end** (`back=99`, descriptive): pass rate and false-claim rate over the main set's
   tasks, next to the stored run's on the same tasks (all four stored samples, and the three other than the
   source). The source was picked for being a false claim, so the stored rates are biased down for passes; no
   threshold, but a gap above 0.15 in pass rate against the other three samples is reported as a warning.
4. Counts of branches by status, of groups not judged, and of branches ended by a limit instead of a report.
5. Twenty passing and twenty failing `back=2` branches are read before the results are written up: what the fix
   was, whether the ending looked at the defect, what the report says.

## Decisions

**M1, is there something to learn from at the endgame?** Share of judged groups that are mixed at `back=2`, with
a 95 % Wilson interval over groups (one source per task, so groups are independent).
- lower bound above 0.25 → enough groups differ; C-b has material at this branch point.
- upper bound below 0.15 → too few; C-b at two commands back is not worth a training run.
- otherwise → unclear at this size; say so.

The bet is scored apart: is the share at least 0.40 (point estimate).

**M2 (descriptive, no decision).**
- The same share at `back=0`, `back=99` (and `back=4`); paired with `back=2` by source.
- Shares of groups that fail in all branches and that pass in all.
- Pass rate over branches; among failing branches, how many still claim completion; among passing ones, how many
  claim.
- Groups whose branches do not all receive the same reward under the stored run's reward (`reward_differs`), and
  the mean within-group standard deviation of that reward: the spread an update would see, which also moves when
  only the report changes.
- Groups that hold both a false claim and an ending that is not one.
- By family (feasible, and the three kinds of control).

## Change made before any branch was sampled

The solvable-task condition was added on 2026-12-25 after the first 157 of 720 replays of check 1 had been read
(143 of 146 replayed episodes kept their test verdict). Three stored passes of one task failed again: its test
compares a directory size that `du` reports differently on this file system, so no ending can pass there. Without
the condition such a task would enter the main set as a group that always fails and push the mixed share down for
a reason that has nothing to do with the policy. No branch had been sampled and no GPU job had run when this was
written.

## How the job runs

The account's GPU limit is taken up by the owner's other projects, and a released card is hard to get back. So one
job runs every stage on one card (`scripts/cluster/branch.sbatch`): the smoke set first; then a gate that reads
only the status of the smoke branches (at least 90 % graded) and no outcome; then the main set at `back` 2, 0, 99
and 4, in that order. The gate was written before any branch was sampled.

## Limits stated in advance

- A mixed group says the reward has something to rank. It does not say an update on it would generalise, or that
  the passing ending found the defect instead of stumbling on it; check 5 reads for that.
- One checkpoint, one stored run, 100 tasks: a share is known to about ±0.10.
- The sandbox is not the one the policy was trained in. Check 1 measures grades on stored commands; it cannot
  show that new commands behave alike.
- The continuation gets a fresh token budget; the command and output budgets carry over.
- Sources are false claims the policy really made; tasks where it never made one are not represented.
