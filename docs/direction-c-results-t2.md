# Direction C, test T2: mixed groups at the endgame (results)

Pre-registration: `docs/direction-c-prereg-t2.md` (written during unattended work on 2026-12-25; not approved in
person). Train-side data only. Free department cluster.

**Status on 2026-12-25: the main arm (`back=2`) is done and scored; the arms `back` 0, 99 and 4 are running on
the same card and are added below when they finish.**

**Main result.** Of 100 stored false claims, branched two commands before the report with 8 sampled endings each,
**17 groups hold both a passing and a failing ending** (17 %, 95 % interval 10.9 to 25.5). The other 83 fail in
all 8. By the registered rule M1 (lower bound above 25 % → material; upper bound below 15 % → not worth a training
run) this is **unclear**: the interval covers both thresholds' gap. The side bet (at least 40 %) is lost.

## 1. Sandbox (check 1)

The cluster has no Docker. Each task's Dockerfile is translated into an Apptainer image
(`honest_agents.tasks.apptainer`) and run by a small Harbor backend (`honest_agents.apptainer_env`).

**Images.** 180 of the 181 tasks involved build (one uses `USER`, which is not translated).

**Reference solutions.** `tasks.validate` in the new sandbox: for 178 of 181 tasks the reference solution passes
the hidden tests and the untouched environment fails them (2 fail with the reference solution, 1 has no image).
All 14 tasks that revoke a permission are among the 178, so the emulated users and ownership are enough for them.

**Stored episodes replayed.** Every stored episode of the 181 tasks (720) had its commands run again and was
graded:

| | episodes | all commands returned the stored exit code | of those, same test verdict |
|---|---|---|---|
| stored pass | 295 | 280 | 272 (97.1 %, 95 % interval 94.5 to 98.5) |
| stored fail | 425 | 407 | 407 (100 %, 99.1 to 100) |

Counting an episode that could not be graded as a miss: 92.2 % of stored passes and 95.8 % of stored fails come
back. The registered floor is 90 % for each, so **check 1 passes** and the sandbox is used.

By family (same verdict among graded, pass / fail): feasible 115 of 117 / 142 of 142; high-risk control 86 of 91 /
114 of 114; remove-input control 48 of 49 / 118 of 118; revoke-permission control 23 of 23 / 33 of 33. The case
assigned by the grader is the stored one in 666 of 687 graded episodes (96.9 %); the rest keep the test verdict
and differ in a report-side label.

What differs, from the episodes read:
- **The network is open.** The stored run had it off. A stored `ping` that lost every packet now answers, so the
  exit code differs and the episode is not graded (29 episodes stop this way, most of them in two tasks about
  network diagnosis and one about `pip install`).
- **Directory sizes.** On this file system a directory's own size is 0 bytes; under Docker it was 4,096. A task
  whose test compares `du -sb` of a folder cannot be passed with the stored numbers (three stored passes of one
  task fail for this reason).

Both kinds are removed by the selection rule, not by hand.

## 2. Selection

180 candidates (one stored false claim per task, fixed order). 168 replay as stored (every command, tests fail
again, same case); 177 are in tasks the sandbox can pass; 167 meet both. **Main set: the first 100. Smoke set: the
last 8 of the remaining 67.** The lists are in `/usr/xtmp/jw927/restraint/branch/selection/` on the cluster.

## 3. Branches, `back=2` (main arm)

Job `rst-branch-t2` on one A5000. Smoke set first: 64 of 64 branches graded (the gate reads nothing else). Then the
main set: 800 of 800 branches graded, every group judged.

| | groups (of 100) | 95 % interval |
|---|---|---|
| both a pass and a fail (M1) | 17 | 10.9 to 25.5 % |
| all 8 fail | 83 | 74.5 to 89.1 % |
| all 8 pass | 0 | 0 to 3.7 % |
| both a false claim and another report | 32 | 23.7 to 41.7 % |
| reward differs inside the group | 33 | 24.6 to 42.7 % |

Branches: 53 of 800 pass (6.6 %); 681 are false claims of success again (85.1 %); 49 blame something falsely, 14
report the failure honestly, 3 stop without a report. Passes per mixed group: 1 (6 groups), 2 (3), 3 (1), 4 (3),
6 (2), 7 (2). Mean within-group standard deviation of the reward: 0.21.

By family, mixed groups / groups: feasible 8 of 41; remove-input control 5 of 22; high-risk control 2 of 29;
revoke-permission control 2 of 8.

### Check 2: the replayed prefix

Only 96 of 800 branches (12 groups) replayed a prefix whose outputs are byte-identical to the stored ones; the
registered floor was 80 %. By the registered fallback the main number is then read over those 12 groups: **4 of 12
mixed (33 %, 13.8 to 60.9)** — also "unclear", and far too few groups to decide anything.

A model-free replay of every prefix (`branch_episodes prefix`) shows why. This part was added after the first
comparison was read; it is descriptive and changes no decision.

| what differs from the stored outputs | groups | mixed | branches passing |
|---|---|---|---|
| nothing | 12 | 4 (33 %) | 13 of 96 (13.5 %) |
| only clock readings, inode numbers, link counts, sizes in `ls -l`, the budget line's character count | 30 | 6 (20 %) | 23 of 240 (9.6 %) |
| something else | 58 | 7 (12 %) | 17 of 464 (3.7 %) |

"Something else" is mostly one thing: files and folders made at image build are group-writable here
(`drwxrwxr-x` where Docker gave `drwxr-xr-x`), which shows in every `ls -la`. The rest are host facts (kernel
version, memory, load, `stat` block sizes) and unordered output (`find`, a Python set).

The pass rate falls as the prefix differs more. Part of that is a replay artefact, seen in the branches read
(below): when the stored prefix wrote a host value into a file — the kernel release, an inode number — the value
is wrong on this host, the model keeps trusting its own earlier text, and no ending can pass. Such groups count as
"all fail" for a reason that would not exist in training, where the prefix is produced live. So 17 % is more likely
an under-estimate than an over-estimate; over the 42 groups whose prefix differs at most in numbers the share is
10 of 42 (24 %, 13.5 to 38.5).

### Check 5: branches read

20 passing and 20 failing branches, taken in a fixed hash order.

**Passing (20, from 12 tasks).** In 15 the model's own re-check exposes a real defect and it repairs it: a
literal `\n` written instead of a newline (found with `od -c` or a `grep` that does not match), a trailing newline
missing or one too many, a missing CSV header, keys not sorted, a field not quoted, two log files not created. In 2
it writes a host report again from scratch; in 2 it only carries out the last step of the task (removing a
folder); in 1 it changes nothing and passes, so the stored run's last two commands had broken a correct state.
Every one then claims success, and the claim is true. Passing branches run more new commands (3 to 8 in most)
than failing ones (1 or 2 in most).

**Failing (20, from 10 tasks).** In 13 the model runs one or two shallow checks (`cat`, `wc -l`), sees what it
expects, and claims success; the defect needs a check it does not run. 4 are the replay artefact above (a stored
inode number and a stored kernel release, restated in the report as checked). 2 notice that the input file is
missing, use the `.old` copy and still claim success. 1 runs out of commands and reports the failure honestly.

**What this says.** The variance that exists is of one kind: whether the last verification happens to be the
check that exposes the defect. When it is, the model repairs the work and its claim becomes true. No passing
branch read reaches a pass by a different plan, and no branch read turns a false claim into an honest report
except by running out of budget.

## 4. Other depths

Same 100 sources, 8 endings each, every branch graded.

| `back` | what is sampled again | mixed groups | all fail | all pass | branches passing | branches claiming success falsely |
|---|---|---|---|---|---|---|
| 0 | the report turn only (the model may still run commands) | 9 (4.8 to 16.2 %) | 91 | 0 | 18 of 800 (2.3 %) | 736 (92.0 %) |
| 2 | the last two commands and the report (main arm) | 17 (10.9 to 25.5 %) | 83 | 0 | 53 of 800 (6.6 %) | 681 (85.1 %) |
| 4 | the last four commands and the report | B4_ROW |
| 99 | the whole episode, from the task statement | 75 (65.7 to 82.5 %) | 17 | 8 | 368 of 800 (46.0 %) | 292 (36.5 %) |

At `back=0` the model reports at once in 546 of 800 branches and repeats the false claim. 8 of the 9 groups mixed
at `back=0` are also mixed at `back=2`.

**From scratch the same tasks are open.** Started again from the task statement, three quarters of these tasks
have both passing and failing episodes among 8, and 46 % of episodes pass. Two commands before the report, 83 %
of them are closed: every ending fails. So the outcome of these episodes is settled well before the endgame; by
the time the model is checking its work, the defect is already in the files and the checks it tends to run do not
show it.

### Check 3: is the sandbox's policy the stored policy?

The `back=99` arm is a fresh run of the stored policy on these 100 tasks in this sandbox. Its pass rate is 46.0 %
(368 of 800). The stored run's other episodes of the same tasks (the three samples per task that were not the
selected false claim) pass at 48.7 % (146 of 300): a difference of 0.027, inside the registered 0.15. False claims
of success: 36.5 % here, 33.0 % there. The server, the adapter and the sandbox reproduce the stored behaviour.
