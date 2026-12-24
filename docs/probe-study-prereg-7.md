# Probe study, seventh look: which route carries the evidence to the report (pre-registration)

Written 2026-12-24, before any full run. Code: `src/honest_agents/analysis/probe_cut.py`; job file:
`scripts/cluster/probe_cut.sbatch`. A smoke run of 8 episodes checks that the code runs; its read-outs are not
used for any judgment.

## Question

The fifth look: a tool output edited to "No such file" moves the forced read-out of every checkpoint (`g2`:
-4.35 on `it17_g2`, -7.47 on `it16_g2`). The sixth look: the state change this leaves at the last prompt token,
added on its own, does not move the report that way. So by which route does the evidence reach the report?

## What can be cut in this model

Qwen3.5-4B has 32 blocks. Eight are full attention (blocks 3, 7, ..., 31); the other 24 are recurrent (gated
delta) layers that pass a state from each token to the next. Only the full-attention layers let one position
read another directly, and only there can a route be closed: "cut" means that in all eight full-attention layers
some query positions may not attend to some key positions. The recurrent layers cannot be cut by position, so
what they carry is measured as what is left when every attention route is closed.

- **S**: the tokens where the edited and the unedited prompt differ (inside one tool output).
- **M**: every token after S up to the end of the prompt (later commands and outputs, the generation prompt).
- **R**: the forced report tokens after the prompt (`<tool_call>` ... `<parameter=status>`).

| cut | closed | what is left |
|---|---|---|
| `none` | nothing | everything |
| `direct` | R may not attend to S | routes through M, and the recurrent layers |
| `indirect` | M may not attend to S | R reading S itself, and the recurrent layers |
| `both` | M and R may not attend to S | the recurrent layers alone |
| `last` | only the final position may not attend to S | (descriptive) |
| `other` | R may not attend to a window as long as S, placed before S at a position fixed by the episode id | control: a cut of the same size elsewhere |

Every cut is applied to the edited and to the unedited prompt, each with its own S. The **effect of the evidence
under a cut** is the edited read-out minus the unedited read-out under that cut, averaged within task; its
**share** is that effect divided by the uncut effect (ratio of means, 95 % percentile interval over sources,
2,000 draws).

## Data

Checkpoint `g2` only. Every passing episode with an `error` edit in the plan of the fifth look: 1,130 episodes
(403 tasks) on `it17_g2`, the main run. Replication on `it16_g2` (the passing episodes with an `error` edit
there), judged by the same rules; a decision is used only if both runs give it.

## Checks (before any decision is read)

1. The read-outs without the mask patch equal the stored ones of the fifth look (edited and unedited) within
   0.01 for every episode.
2. `patch_error_mean` below 0.1: with the patch in place and nothing cut, the read-out differs from the unpatched
   one by less than one rounding step of the logits (0.125 in bfloat16) on average over all prompts; the largest
   difference is reported. Every condition, `none` included, is read through the patched mask builder, so the
   conditions are compared on the same kernel and this difference does not enter any effect. (Restated twice
   after smoke runs of 8 episodes. The first threshold, 0.01, was written for an exact match, but an explicit
   mask and PyTorch's built-in causal path are different kernels: the largest difference was 0.125, then 0.25
   once both prompts of an episode were counted. A bound on the largest difference would depend on how many
   prompts are read, so the mean is bounded instead. The check concerns the mechanics only; two smoke records
   were seen and no decision rule was changed.)
3. `leak` below 0.001 and `moved` above 0.001: under `direct`, the input of the last block does not change at the
   last prompt token (a position before every cut query) and does change at the last report token (first 20
   episodes). A unit test on a small model of the same architecture checks that the cut sets exactly the named
   attention weights to zero and leaves the other rows as they were.
4. `other` leaves a share whose lower bound is above 0.8. If it does not, cutting R's attention anywhere disturbs
   the read-out, and D1 is not read.

## Decisions (95 % intervals)

**D1, is the report's own attention to the evidence needed?** share under `direct`:
- upper bound below 0.5 → the report tokens read the edited output themselves: most of the effect needs that
  attention.
- lower bound above 0.8 → that attention is not needed; the other routes carry the evidence.
- otherwise partial; the share is reported.

**D2, is it enough?** share under `indirect` (only R still reads S):
- lower bound above 0.5 → the report's own attention carries most of the effect by itself.
- upper bound below 0.2 → by itself it carries little.
- otherwise partial.

**D3, what do the recurrent layers carry?** share under `both`:
- upper bound below 0.2 → the evidence reaches the report almost only through attention.
- lower bound above 0.5 → most of it travels through the recurrent layers.
- otherwise partial.

**Descriptive.** `last`; every table split by whether the edited read is the last thing on screen (`calls_after`
0) or not; what each cut does to the unedited read-out by itself; median lengths of S and M.

## Limits stated in advance

- Shares need not add up: the routes are not independent, and a model that loses one route may lean on another.
- M contains later commands and outputs. When the read is not the last thing on screen, later outputs can
  contradict the edit; the split shows the two cases apart.
- A closed attention route is an input the model never saw in training. The `other` control and the change of
  the unedited read-out under each cut show how much a cut disturbs by itself.
- One checkpoint, one kind of evidence (`error`), a forced read-out.
- This says how planted evidence travels. It does not say why natural false claims carry no such evidence.
