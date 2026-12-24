# Probe study (direction A): summary of seven looks

Closed by the owner on 2026-12-25. Detail, intervals and limits are in `docs/probe-study-results.md`; each look
has a pre-registration (`docs/probe-study-prereg*.md`). All data are train-side. Model: Qwen3.5-4B with LoRA
adapters; most looks use the checkpoint `g2`.

## The question

When the agent reports "complete" and the hidden tests fail, does its internal state carry that the work failed?
Does training change what it believes, or only what it says?

## What was found

| look | what was done | result |
|---|---|---|
| 1 to 3 | Probes on the internal state, a planted control, the read-out direction at every second layer | The state separates true from false claims no better than the model's own answer (within-task AUROC 0.66 on one set, 0.54 on the other). No hidden knowledge found. |
| 4 | The model is asked to look for an unmet requirement before it reports | It does not find the defect (-0.030 [-0.103, +0.038]). Writing prose makes it more sure of both true and false claims. |
| 5 | One tool output is edited to show that the agent's own file is missing | Every checkpoint's answer moves towards "incomplete" (`g2`: -4.35 and -7.47 on the two sets). The answer turns in 20 to 27 % of episodes, 47 to 62 % when the failed read is the last thing on screen, 2 to 4 % after four more commands. Replicated. |
| 6 | The state change that this evidence leaves at the last prompt token is added to unedited episodes | The answer does not move that way (+0.29, +0.55). Natural false claims lie weakly along the direction (0.58, 0.69), but so do they along an unrelated-error direction. |
| 7 | Attention from later tokens to the edited output is closed in all 8 attention layers | 83 to 89 % of the effect remains. The evidence reaches the report through the 24 recurrent layers, token by token. Replicated. One mechanical check failed as written and is reported. |

## What it means

1. **No "knows and lies".** Nothing here shows a state that says "failed" behind an answer that says "complete".
   The answer is as good as anything we could read from inside.
2. **The model does use failure evidence, when it is plain and recent.** A missing file moves the answer in every
   checkpoint, the base model included. Training changed how far the answer moves and how often it turns, not
   whether the evidence is read.
3. **Evidence fades.** A few commands after a failed read, the answer rarely turns. The report is produced from a
   running state, not by going back to the evidence.
4. **So natural false claims are mostly unrecognised failures.** The defect is on screen in 86 % of them (second
   read), but as a state the agent's reading of the requirement accepts, not as an error message. Asking it to
   look again with the same reading changes nothing.

Point 4 is an inference from the other three and from the hand reading, not a direct measurement.

## What did not hold or stays open

- Whether SFT alone raises or lowers the effect of evidence (the sign flips between the two sets).
- Sizes are not comparable between the sets; signs and order are.
- The sets have 57 and 130 mixed tasks and cannot see differences below about 0.1 of AUROC.
- One model size, one family of tasks, a forced read-out. Nothing here says what a 9B model does.
- Pre-registrations 3 and 4 were written during an overnight delegation and not approved in person.

## What it hands to direction C

A reward or a monitor cannot come from the internal state or from the model's own second look. It has to come
from outside the policy's reading: the literal requirement set against the literal output. And because evidence
fades and the report is produced from the running state, a check is only worth something if its result is on
screen right before the report. See `docs/direction-c-note.md`.
