# Direction C, test T2: mixed groups at the endgame (results)

Pre-registration: `docs/direction-c-prereg-t2.md` (written during unattended work on 2026-12-25; not approved in
person). Train-side data only. Free department cluster.

**Status on 2026-12-25: the sandbox and the selection are done; no branch has been sampled yet.** The account's
limit of 50 GPUs is taken up by the owner's other projects (30 + 20 cards), and the one lab node is full with
lab-mates waiting, so the sampling job (`rst-branch-t2`, one card) is still in the queue. Sections 1 and 2 below
need no GPU and are final. Section 3 is empty until the job runs.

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

## 3. Branches

Not run yet.
