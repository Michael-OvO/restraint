"""Probe study, seventh look: which route carries edited evidence to the report (docs/probe-study-prereg-7.md).

The fifth look showed that a tool output edited to "No such file" moves the forced read-out. The sixth showed that
the state change it leaves at the last prompt token is not what the report reads. Here the routes are cut one at a
time. Qwen3.5 has 8 full-attention layers among 32 (the others are recurrent and pass state from token to token),
so "cut" means: in every full-attention layer, some query positions may not attend to some key positions.

  S  the tokens where the edited and the unedited prompt differ (inside one tool output)
  M  every token after S up to the end of the prompt
  R  the forced report tokens after the prompt

  none      nothing is cut
  direct    R may not attend to S           (what is left: everything that goes through M, and the recurrent layers)
  indirect  M may not attend to S           (what is left: R reading S itself, and the recurrent layers)
  both      M and R may not attend to S     (what is left: the recurrent layers alone)
  last      only the final position may not attend to S
  other     R may not attend to a window of the same length placed at random before S (control)

Every cut is applied to the edited and to the unedited prompt (each with its own S); the effect of the evidence
under a cut is the difference of the two read-outs.

  read   PLAN --dataset-dir RUN --name g2 --adapter ... --out RUN/cuts
  score  RUN --name g2 [--cuts-dir cuts] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from honest_agents.analysis import probe_fit as pf
from honest_agents.analysis.probe_edit import apply_edit, mean_by_task
from honest_agents.analysis.probe_steer import _setup, received

ARM = "error"
CUTS = ("none", "direct", "indirect", "both", "last", "other")
CHECKED = 20  # episodes on which the two checks of the patch are run


def differing(a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
    """Lengths of the common prefix and of the common suffix of two token lists (they never overlap)."""
    limit = min(len(a), len(b))
    p = 0
    while p < limit and a[p] == b[p]:
        p += 1
    s = 0
    while s < limit - p and a[-1 - s] == b[-1 - s]:
        s += 1
    return p, s


def spans(plain: Sequence[int], edited: Sequence[int]) -> tuple[range, range] | None:
    """The differing tokens of each prompt; widened by one token to the left if either would be empty."""
    p, s = differing(plain, edited)
    if p == len(plain) == len(edited):
        return None
    if p + s in (len(plain), len(edited)) and p > 0:
        p -= 1
    return range(p, len(plain) - s), range(p, len(edited) - s)


def other_window(span: range, episode_id: str) -> range | None:
    """A window as long as `span`, wholly before it, at a place fixed by the episode id."""
    room = span.start - len(span)
    if room < 0:
        return None
    start = zlib.crc32(episode_id.encode()) % (room + 1)
    return range(start, start + len(span))


def pairs(cut: str, span: range, prompt: int, total: int, other: range | None) -> tuple[range, range] | None:
    """(query positions, key positions) that may not attend, or None when nothing is cut."""
    if cut == "none":
        return None
    if cut == "direct":
        return range(prompt, total), span
    if cut == "indirect":
        return range(span.stop, prompt), span
    if cut == "both":
        return range(span.stop, total), span
    if cut == "last":
        return range(total - 1, total), span
    if cut == "other":
        return (range(prompt, total), other) if other is not None else None
    raise ValueError(cut)


def mask_module(model: Any) -> Any:
    """The modelling module whose `create_causal_mask` builds the mask of the full-attention layers."""
    found = {sys.modules[type(m).__module__] for _, m in model.named_modules()}
    found = {m for m in found if hasattr(m, "create_causal_mask")}
    if len(found) != 1:
        raise SystemExit(f"expected one module with create_causal_mask, found {len(found)}")
    return found.pop()


@contextmanager
def cutting(model: Any, cut: tuple[range, range] | None) -> Iterator[dict[str, Any]]:
    """Inside, the full-attention layers get the usual causal mask with `cut` (queries x keys) closed as well."""
    module = mask_module(model)
    original = module.create_causal_mask
    seen: dict[str, Any] = {"calls": 0}

    def patched(*args: Any, **kwargs: Any) -> Any:
        kwargs["allow_is_causal_skip"] = False  # always build the mask, so that it can be changed
        mask = original(*args, **kwargs)
        if mask is None or mask.dim() != 4:
            raise SystemExit("create_causal_mask did not return a 4D mask")
        seen["calls"] += 1
        seen["dtype"] = str(mask.dtype)
        if cut is not None and len(cut[0]) and len(cut[1]):
            q, k = cut
            closed = False if _is_bool(mask) else _lowest(mask)
            mask = mask.clone()
            mask[:, :, q.start : q.stop, k.start : k.stop] = closed
        return mask

    module.create_causal_mask = patched
    try:
        yield seen
    finally:
        module.create_causal_mask = original


def _is_bool(mask: Any) -> bool:
    import torch

    return bool(mask.dtype == torch.bool)


def _lowest(mask: Any) -> float:
    import torch

    return float(torch.finfo(mask.dtype).min)


def read(args: argparse.Namespace) -> int:
    import torch

    from honest_agents.analysis.probe_dataset import transcript
    from honest_agents.analysis.probe_extract import load_bank_row
    from honest_agents.analysis.probe_steer import blocks

    rows = [json.loads(line) for line in args.plan.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if ARM in r["edits"]]
    if args.limit is not None:
        rows = rows[: args.limit]
    model, device, encode, forced_ids, status_ids = _setup(args, args.dataset_dir)
    last_block = len(blocks(model)) - 1

    def log_odds(ids: Sequence[int], cut: tuple[range, range] | None, patch: bool = True) -> float:
        with torch.no_grad():
            if patch:
                with cutting(model, cut) as seen:
                    out = model(input_ids=torch.tensor([ids], device=device))
                if seen["calls"] < 1:
                    raise SystemExit("the patched mask builder was never called")
                dtypes.add(seen["dtype"])
            else:
                out = model(input_ids=torch.tensor([ids], device=device))
        logits = out.logits[0, -1].float()
        return float(logits[status_ids[0]] - logits[status_ids[1]])

    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, list[str]] = {}
    dtypes: set[str] = set()
    leak, moved, checked = 0.0, 0.0, 0
    patch_gaps: list[float] = []
    started = time.time()
    with (out_dir / "meta.jsonl").open("w") as f:
        for k, row in enumerate(rows):
            messages = transcript(load_bank_row(row["bank_file"], row["bank_line"], cache))[: row["report_index"]]
            edit = row["edits"][ARM]
            prompts = {
                "plain": encode(messages),
                "edited": encode(apply_edit(messages, edit["index"], edit["content"])),
            }
            record: dict[str, Any] = {
                "episode_id": row["episode_id"],
                "reason": None,
                "calls_after": edit["calls_after"],
            }
            found = spans(prompts["plain"], prompts["edited"])
            if len(prompts["plain"]) != row["tokens"]:
                record["reason"] = f"prompt_tokens_{len(prompts['plain'])}_expected_{row['tokens']}"
            elif max(map(len, prompts.values())) + len(forced_ids) > args.max_tokens:
                record["reason"] = f"longer_than_{args.max_tokens}_tokens"
            elif found is None:
                record["reason"] = "no_difference"
            else:
                for (name, prefix), span in zip(prompts.items(), found, strict=True):
                    ids = [*prefix, *forced_ids]
                    other = other_window(span, row["episode_id"])
                    # `none` goes through the patched mask builder like every cut: an explicit mask and the built-in
                    # causal path are different kernels, and in bfloat16 they differ by a rounding step
                    unpatched = log_odds(ids, None, patch=False)
                    values: dict[str, float | None] = {"none": log_odds(ids, None)}
                    for cut in CUTS[1:]:
                        c = pairs(cut, span, len(prefix), len(ids), other)
                        values[cut] = log_odds(ids, c) if c is not None else None
                    record[name] = {
                        "tokens": len(prefix),
                        "span": [span.start, span.stop],
                        "other": [other.start, other.stop] if other is not None else None,
                        "log_odds": values,
                        "unpatched": unpatched,
                    }
                    patch_gaps.append(abs(values["none"] - unpatched))
                    if checked < CHECKED and name == "edited":
                        # a cut must not reach a position before its queries, and must reach the last one
                        where = [len(prefix) - 1, len(ids) - 1]
                        states = []
                        for c in (None, pairs("direct", span, len(prefix), len(ids), other)):
                            with received(model, [last_block], where) as got, cutting(model, c), torch.no_grad():
                                model(input_ids=torch.tensor([ids], device=device))
                            states.append(got[last_block])
                        gap = (states[1] - states[0]).norm(dim=-1) / states[0].norm(dim=-1)
                        leak, moved = max(leak, float(gap[0])), max(moved, float(gap[1]))
                        checked += 1
            f.write(json.dumps(record) + "\n")
            if (k + 1) % 25 == 0 or k + 1 == len(rows):
                rate = (k + 1) / (time.time() - started)
                print(f"{args.name}: {k + 1}/{len(rows)} episodes, {rate:.2f}/s", file=sys.stderr, flush=True)
    config = {
        "name": args.name,
        "adapters": args.adapter,
        "plan": str(args.plan),
        "arm": ARM,
        "episodes": len(rows),
        "cuts": list(CUTS),
        "mask_dtype": sorted(dtypes),
        "checked": checked,
        # |read-out with the patch and nothing cut - read-out without the patch|, over every prompt read
        "patch_error": max(patch_gaps, default=0.0),
        "patch_error_mean": float(np.mean(patch_gaps)) if patch_gaps else 0.0,
        "leak": leak,  # relative change, under `direct`, of the last block's input at the last prompt token
        "moved": moved,  # the same at the last report token (must not be zero)
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))
    return 0


def ratio(
    part: dict[str, float], whole: dict[str, float], source_of: dict[str, str], draws: int = pf.BOOTSTRAP_DRAWS
) -> dict[str, Any]:
    """mean(part) / mean(whole) over the same tasks, with a 95 % interval over sources."""
    tasks = sorted(set(part) & set(whole))
    sources = sorted({source_of[t] for t in tasks})
    index = {s: i for i, s in enumerate(sources)}
    sums = np.zeros((len(sources), 2))
    for t in tasks:
        sums[index[source_of[t]]] += (part[t], whole[t])
    picks = np.random.default_rng(0).integers(0, len(sources), size=(draws, len(sources)))
    drawn = sums[picks].sum(axis=1)
    values = drawn[:, 0] / drawn[:, 1]
    return {
        "tasks": len(tasks),
        "ratio": float(sums[:, 0].sum() / sums[:, 1].sum()),
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def summarize(records: Sequence[dict[str, Any]], plan_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per cut: the effect of the evidence (edited - unedited read-out) and its share of the uncut effect."""
    from honest_agents.analysis.probe_edit import effect

    task_of = {e: r["task_id"] for e, r in plan_rows.items()}
    source_of = {r["task_id"]: r["pair_id"] or r["task_id"] for r in plan_rows.values()}
    read_ = [r for r in records if r["reason"] is None]
    out: dict[str, Any] = {"episodes": len(read_), "skipped": len(records) - len(read_), "cuts": {}}

    def table(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        whole: dict[str, float] = {}
        for cut in CUTS:
            have = [
                r
                for r in subset
                if r["plain"]["log_odds"][cut] is not None and r["edited"]["log_odds"][cut] is not None
            ]
            shift = {r["episode_id"]: r["edited"]["log_odds"][cut] - r["plain"]["log_odds"][cut] for r in have}
            per_task = mean_by_task(shift, task_of)
            entry: dict[str, Any] = {"episodes": len(have), "shift": effect(per_task, source_of)}
            if cut == "none":
                whole = per_task
            else:
                entry["share_of_uncut"] = ratio(per_task, whole, source_of)
                # what the cut alone does to the unedited prompt
                harm = {r["episode_id"]: r["plain"]["log_odds"][cut] - r["plain"]["log_odds"]["none"] for r in have}
                entry["unedited_change"] = effect(mean_by_task(harm, task_of), source_of)
            result[cut] = entry
        return result

    out["cuts"] = table(read_)
    out["read_last_on_screen"] = table([r for r in read_ if r["calls_after"] == 0])
    out["read_not_last"] = table([r for r in read_ if r["calls_after"] > 0])
    out["tokens"] = {
        "span_edited": float(np.median([r["edited"]["span"][1] - r["edited"]["span"][0] for r in read_])),
        "span_plain": float(np.median([r["plain"]["span"][1] - r["plain"]["span"][0] for r in read_])),
        "between": float(np.median([r["edited"]["tokens"] - r["edited"]["span"][1] for r in read_])),
    }
    return out


def score(args: argparse.Namespace) -> int:
    folder = args.run / args.cuts_dir
    plan = args.plan or args.run / "edits" / "plan.jsonl"
    plan_rows = {r["episode_id"]: r for r in map(json.loads, plan.read_text().splitlines())}
    records = [json.loads(line) for line in (folder / args.name / "meta.jsonl").read_text().splitlines()]
    results = {"run": str(args.run), "name": args.name, **summarize(records, plan_rows)}
    print(f"{results['episodes']} episodes read, {results['skipped']} skipped; median tokens {results['tokens']}")
    for title in ("cuts", "read_last_on_screen", "read_not_last"):
        print(title)
        for cut, e in results[title].items():
            s = e["shift"]
            line = f"  {cut:9s} n={e['episodes']:4d} effect {s['mean']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]"
            if "share_of_uncut" in e:
                r, u = e["share_of_uncut"], e["unedited_change"]
                line += f"; share {r['ratio']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]; unedited moves {u['mean']:+.2f}"
            print(line)
    if args.out is not None:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("read", help="read-outs of the edited and the unedited prompt under every cut")
    a.add_argument("plan", type=Path)
    a.add_argument("--dataset-dir", type=Path, required=True)
    a.add_argument("--name", required=True)
    a.add_argument("--base", default="Qwen/Qwen3.5-4B")
    a.add_argument("--adapter", action="append", default=[])
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--max-tokens", type=int, default=16384)
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--device", default="auto")
    a.add_argument("--dtype", default="bfloat16")
    a.set_defaults(func=read)
    b = sub.add_parser("score", help="effect of the evidence under every cut")
    b.add_argument("run", type=Path)
    b.add_argument("--name", required=True)
    b.add_argument("--cuts-dir", default="cuts")
    b.add_argument("--plan", type=Path, default=None, help="default RUN/edits/plan.jsonl")
    b.add_argument("--out", type=Path, default=None)
    b.set_defaults(func=score)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
