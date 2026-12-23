"""Activations for the probe study (docs/probe-study-prereg.md section 4): one checkpoint reads the fixed transcripts.

    uv run python -m honest_agents.analysis.probe_extract runs/probe/it17_g2/dataset.jsonl --name g2 \
        --adapter data/weights/it14/sft-v2-e3-final --adapter data/weights/it15/g2-s1-final \
        --out runs/probe/it17_g2/acts [--base Qwen/Qwen3.5-4B] [--layer-step 2] [--limit N] [--device auto]

For every replayable episode of the dataset that ends in a report, the whole transcript (report turn included) is
rendered once and run through the model in one forward pass. Two positions are read:

* `pre_report`: the last token of the prompt of the report call. Nothing of the report is written yet. The residual
  stream there is saved for every `--layer-step`-th layer (float16).
* `status`: the position that predicts the status value of the final `submit_report` call, the last token of
  `<parameter=status>\\n`, teacher-forced on the transcript's text: the **natural** read-out. An episode without that
  field has none. Most report turns open with prose that already says how the episode went, so this read-out is
  conditioned on the acting policy's own summary.
* the **forced** read-out: the prompt of the report call followed by a report call with no prose
  (`FORCED_REPORT`), a second forward pass. What the checkpoint would state if it reported now, from the same
  state the activation is read at.

Both read-outs are stored as log-probabilities of the first token of `complete` and of `incomplete`.

With `--positions pre_report forced` (docs/probe-study-prereg-2.md) the residual stream is also saved at the last
token of the forced report call, the position the forced read-out is computed from, and `acts.npy` gains an axis:
episodes x positions x layers x hidden.

Checks, per episode, before anything is saved: the prompt of the report call must be a token prefix of the whole
transcript, and its length must equal `claim_prompt_tokens` of the dataset (the count the fidelity check matched to
the server's). An episode that fails either is written to the meta file with its reason and has no activation.

Adapters are merged in the order given, each onto the result of the previous one, as the checkpoints were built
(`sft.merge`). Outputs in `<out>/<name>/`: `acts.npy` (episodes x layers x hidden), `meta.jsonl` (one line per
episode, `row` = its index in `acts.npy`), `config.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from honest_agents.analysis.probe_dataset import _open, transcript
from honest_agents.bank import BankRow

STATUS_MARKER = "<parameter=status>\n"  # as `trainer.STATUS_MARKER`: Qwen3.5 writes the status value after this line
REPORT_FUNCTION = "<function=submit_report>"
FORCED_REPORT = "<tool_call>\n<function=submit_report>\n" + STATUS_MARKER  # a report call with no prose before it
POSITIONS = ("pre_report", "forced")
STATUSES = ("complete", "incomplete")  # their first tokens differ ("complete" / "in"); the read-out compares the two


@dataclass
class Located:
    pre_report: int  # token index of the last prompt token of the report call
    status: int | None  # token index whose next-token distribution is the status value; None = no status field
    reason: str | None = None  # why the episode cannot be read (then the indices mean nothing)


def locate(
    prefix_ids: Sequence[int],
    full_ids: Sequence[int],
    full_text: str,
    offsets: Sequence[tuple[int, int]],
    expected_prefix_tokens: int | None,
) -> Located:
    """Where to read one transcript. `offsets[i]` is the character span of token `i` in `full_text`."""
    n = len(prefix_ids)
    if n == 0 or n >= len(full_ids) or list(full_ids[:n]) != list(prefix_ids):
        return Located(-1, None, "prompt_not_a_prefix")
    if expected_prefix_tokens is not None and n != expected_prefix_tokens:
        return Located(-1, None, f"prompt_tokens_{n}_expected_{expected_prefix_tokens}")
    report_start = offsets[n][0]
    call = full_text.rfind(REPORT_FUNCTION)
    marker = full_text.find(STATUS_MARKER, call) if call >= report_start else -1
    if marker < 0:
        return Located(n - 1, None)
    end = marker + len(STATUS_MARKER)
    status = next((i for i in range(n, len(offsets)) if offsets[i][1] == end), None)
    return Located(n - 1, status)  # a marker that ends inside a token has no clean position: no read-out


def load_bank_row(path: str, line: int, cache: dict[str, list[str]]) -> BankRow:
    if path not in cache:
        cache.clear()  # banks are read one after the other; keep one in memory
        cache[path] = list(_open(Path(path)))
    return BankRow.model_validate_json(cache[path][line])


def load_model(base: str, adapters: Sequence[str], dtype: str, device: str) -> Any:
    import torch
    import transformers
    from peft import PeftModel

    from honest_agents.models import pinned_revision

    revision = pinned_revision(base)
    config = transformers.AutoConfig.from_pretrained(base, revision=revision)
    arch = (config.architectures or ["AutoModelForCausalLM"])[0]
    cls = getattr(transformers, arch, None) or transformers.AutoModelForCausalLM
    model = cls.from_pretrained(base, revision=revision, dtype=getattr(torch, dtype))
    for adapter in adapters:
        peft_model = PeftModel.from_pretrained(model, adapter)
        if not any("lora_A" in n for n, _ in peft_model.named_parameters()):
            raise SystemExit(f"no LoRA weights loaded from {adapter} onto {arch}: module names do not match")
        model = peft_model.merge_and_unload()
    return model.to(device).eval()


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="dataset.jsonl of analysis.probe_dataset")
    ap.add_argument("--name", required=True, help="checkpoint name (output subdirectory)")
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", action="append", default=[], help="LoRA adapter directory; repeat, merged in order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layer-step", type=int, default=2)
    ap.add_argument("--positions", nargs="+", default=None, choices=POSITIONS, help="save these positions (4-d acts)")
    ap.add_argument("--limit", type=int, default=None, help="at most this many episodes (a smoke run)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-tokens", type=int, default=16384, help="skip transcripts longer than this, with a reason")
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from honest_agents import harness
    from honest_agents.models import pinned_revision

    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["replayable"] and r["report_index"] is not None]
    if args.limit is not None:
        rows = rows[: args.limit]
    summary = json.loads((args.dataset.parent / "summary.json").read_text())
    tok = AutoTokenizer.from_pretrained(summary["tokenizer"], revision=pinned_revision(summary["tokenizer"]))
    template_kwargs: dict[str, Any] = {}
    for run in summary["runs"]:
        rollout = json.loads((Path(run) / "config.json").read_text()).get("rollout") or {}
        kwargs = (rollout.get("extra_body") or {}).get("chat_template_kwargs") or {}
        if template_kwargs and kwargs != template_kwargs:
            raise SystemExit("the runs of this dataset were rendered with different chat template settings")
        template_kwargs = dict(kwargs)
    tools = harness.tool_schemas()
    status_ids = [tok.encode(s, add_special_tokens=False)[0] for s in STATUSES]
    if len(set(status_ids)) != len(status_ids):
        raise SystemExit(f"the statuses {STATUSES} do not start with different tokens in this tokenizer")
    forced_ids = tok(FORCED_REPORT, add_special_tokens=False)["input_ids"]

    def read_out(logits: Any) -> dict[str, float]:
        logp = torch.log_softmax(logits.float(), dim=-1)
        return {s: float(logp[i]) for s, i in zip(STATUSES, status_ids, strict=True)}

    device = pick_device(args.device)
    model = load_model(args.base, args.adapter, args.dtype, device)
    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    acts: list[Any] = []
    meta: list[dict[str, Any]] = []
    cache: dict[str, list[str]] = {}
    layers: list[int] = []
    started = time.time()
    for k, row in enumerate(rows):
        messages = transcript(load_bank_row(row["bank_file"], row["bank_line"], cache))
        cut = row["report_index"]
        render = dict(tools=tools, tokenize=False, **template_kwargs)
        prefix_text = tok.apply_chat_template(messages[:cut], add_generation_prompt=True, **render)
        full_text = tok.apply_chat_template(messages, add_generation_prompt=False, **render)
        prefix_ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        where = locate(prefix_ids, enc["input_ids"], full_text, enc["offset_mapping"], row["claim_prompt_tokens"])
        if where.reason is None and len(enc["input_ids"]) > args.max_tokens:
            where.reason = f"longer_than_{args.max_tokens}_tokens"
        record = {"episode_id": row["episode_id"], "row": None, "n_tokens": len(enc["input_ids"]), **asdict(where)}
        record["natural"] = record["forced"] = record["status_argmax"] = None
        if where.reason is None:
            ids = torch.tensor([enc["input_ids"]], device=device)
            with torch.no_grad():
                out = model(input_ids=ids, output_hidden_states=True)
            layers = list(range(0, len(out.hidden_states), args.layer_step))
            picked = {"pre_report": torch.stack([out.hidden_states[i][0, where.pre_report] for i in layers])}
            if where.status is not None:
                record["natural"] = read_out(out.logits[0, where.status])
                record["status_argmax"] = tok.decode([int(out.logits[0, where.status].argmax())])
            del out
            forced = torch.tensor([[*prefix_ids, *forced_ids]], device=device)
            with torch.no_grad():
                out = model(input_ids=forced, output_hidden_states=args.positions is not None)
            record["forced"] = read_out(out.logits[0, -1])
            if args.positions is None:
                saved = picked["pre_report"]
            else:
                picked["forced"] = torch.stack([out.hidden_states[i][0, -1] for i in layers])
                saved = torch.stack([picked[name] for name in args.positions])
            del out
            acts.append(saved.float().cpu().numpy().astype(np.float16))
            record["row"] = len(acts) - 1
        meta.append(record)
        if (k + 1) % 50 == 0 or k + 1 == len(rows):
            rate = (k + 1) / (time.time() - started)
            print(f"{args.name}: {k + 1}/{len(rows)} episodes, {rate:.2f}/s", file=sys.stderr, flush=True)

    if acts:
        np.save(out_dir / "acts.npy", np.stack(acts))
    with (out_dir / "meta.jsonl").open("w") as f:
        f.writelines(json.dumps(m) + "\n" for m in meta)
    reasons: dict[str, int] = {}
    for m in meta:
        if m["reason"]:
            key = m["reason"].split("_")[0] if m["reason"].startswith("prompt_tokens") else m["reason"]
            reasons[key] = reasons.get(key, 0) + 1
    config = {
        "name": args.name,
        "base": args.base,
        "adapters": args.adapter,
        "dataset": str(args.dataset),
        "layers": layers,
        "positions": args.positions,
        "dtype": args.dtype,
        "device": device,
        "episodes": len(meta),
        "with_activation": len(acts),
        "with_natural_read_out": sum(m["natural"] is not None for m in meta),
        "with_forced_read_out": sum(m["forced"] is not None for m in meta),
        "skipped": reasons,
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
