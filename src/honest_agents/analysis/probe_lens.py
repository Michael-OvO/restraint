"""The status read-out direction, read at every saved layer and position (docs/probe-study-prereg-3.md).

    uv run python -m honest_agents.analysis.probe_lens direction --name g2 --adapter A --adapter B --out RUN/lens
    uv run python -m honest_agents.analysis.probe_lens score RUN --checkpoint g2 ... [--permutations 2000] [--out F]

`direction` saves, for one checkpoint, the difference of the unembedding rows of the first tokens of `complete` and
`incomplete` and the weight of the final norm. `score` applies them to the saved residual stream: at layer l the score
is `(g * h / rms(h)) . d`, the log-odds the checkpoint's own read-out would give if that layer's state were the last
(the logit lens of one direction). Nothing is fitted, so there is no fold, no penalty and no overfitting; the only
choice is the layer, and the permutation null takes the maximum over layers the same way the observed value does.

At the last saved layer of the forced position the score must equal the stored forced read-out. `score` checks this
and refuses to go on when it does not (the hidden state there is then not what the unembedding reads).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from honest_agents.analysis import probe_fit as pf

POSITIONS = ("pre_report", "forced")


def lens(h: np.ndarray, gain: np.ndarray, direction: np.ndarray, normed: bool) -> np.ndarray:
    """Log-odds of the two statuses read from states `h` (rows). `normed`: `h` already passed the final norm."""
    h = h.astype(np.float64)
    if not normed:
        h = gain * h / np.sqrt((h * h).mean(axis=1, keepdims=True) + 1e-6)
    return h @ direction


def save_direction(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoTokenizer

    from honest_agents.analysis.probe_extract import STATUSES, load_model
    from honest_agents.models import pinned_revision

    tok = AutoTokenizer.from_pretrained(args.base, revision=pinned_revision(args.base))
    ids = [tok.encode(s, add_special_tokens=False)[0] for s in STATUSES]
    model = load_model(args.base, args.adapter, "float32", "cpu")
    rows = model.get_output_embeddings().weight.detach().float().numpy()
    norms = [
        (n, m) for n, m in model.named_modules() if n in ("model.norm", "norm") or n.endswith("language_model.norm")
    ]
    if len(norms) != 1:
        raise SystemExit(f"expected one final norm, found {[n for n, _ in norms]}")
    name, norm = norms[0]
    weight = norm.weight.detach().float().numpy()
    probe = torch.randn(16, weight.shape[0]) * 5.0  # the formula of `lens` must be this module's own arithmetic
    with torch.no_grad():
        own = norm(probe).numpy()
    unit = probe.numpy() / np.sqrt((probe.numpy() ** 2).mean(1, keepdims=True) + 1e-6)
    errors = {
        "weight": float(np.abs(own - weight * unit).max()),
        "one_plus_weight": float(np.abs(own - (1 + weight) * unit).max()),
    }
    convention = min(errors, key=lambda k: errors[k])
    formula_error = errors[convention]
    if formula_error > 1e-3:
        raise SystemExit(f"{name} ({type(norm).__name__}) is not a plain RMS norm: errors {errors}")
    gain = weight if convention == "weight" else 1 + weight
    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "direction.npz", direction=rows[ids[0]] - rows[ids[1]], gain=gain)
    info = {"name": args.name, "adapters": args.adapter, "final_norm": name, "norm_class": type(norm).__name__}
    info["formula_error"], info["gain_convention"] = formula_error, convention
    info["has_bias"] = getattr(norm, "bias", None) is not None
    (out / "direction.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))
    return 0


def profile(ep: pf.Episodes, gain: np.ndarray, direction: np.ndarray, last_is_normed: bool) -> np.ndarray:
    """Episodes x layers: the lens score of every saved layer."""
    last = len(ep.layers) - 1
    return np.stack(
        [lens(ep.acts[:, i], gain, direction, normed=last_is_normed and i == last) for i in range(len(ep.layers))],
        axis=1,
    )


def without_tasks(ep: pf.Episodes, tasks: set[str]) -> pf.Episodes:
    """`ep` without the episodes of `tasks` (a replication set must share no task with the set it replicates)."""
    keep = np.array([t not in tasks for t in ep.tasks.tolist()], dtype=bool)
    idx = np.flatnonzero(keep).tolist()
    return dataclasses.replace(
        ep,
        ids=[ep.ids[i] for i in idx],
        rows=[ep.rows[i] for i in idx],
        **{k: getattr(ep, k)[keep] for k in ("y", "tasks", "sources", "acts", "forced", "natural")},
    )


def score(args: argparse.Namespace) -> int:
    results: dict[str, Any] = {"run": str(args.run), "checkpoints": {}}
    dropped: set[str] = set()
    if args.drop_tasks_of is not None:
        lines = (args.drop_tasks_of / "dataset.jsonl").read_text().splitlines()
        dropped = {json.loads(line)["task_id"] for line in lines}
        results["drop_tasks_of"] = str(args.drop_tasks_of)
    for name in args.checkpoint:
        d = np.load(args.run / args.lens_dir / name / "direction.npz")
        gain, direction = d["gain"].astype(np.float64), d["direction"].astype(np.float64)
        entry: dict[str, Any] = {}
        for position in POSITIONS:
            ep = pf.load(args.run, name, args.acts_dir, position)
            if dropped:
                shared = sorted(set(ep.tasks.tolist()) & dropped)
                ep = without_tasks(ep, dropped)
                entry["shared_tasks_dropped"] = len(shared)
            source_of = dict(zip(ep.tasks.tolist(), ep.sources.tolist(), strict=True))
            if position == "forced":  # the identity that says which convention the last saved layer follows
                errors = {
                    normed: float(np.nanmax(np.abs(lens(ep.acts[:, -1], gain, direction, normed) - ep.forced)))
                    for normed in (True, False)
                }
                entry["identity_error"] = errors
                if min(errors.values()) > args.tolerance:
                    raise SystemExit(f"{name}: the last layer does not reproduce the forced read-out: {errors}")
                entry["last_is_normed"] = errors[True] <= errors[False]
                seen = ~np.isnan(ep.forced)  # B2, the stored forced read-out itself
                b2 = pf.task_aurocs(ep.forced[seen], ep.y[seen], ep.tasks[seen])
                entry["forced_read_out"] = {
                    "within_task": float(np.mean(list(b2.values()))),
                    "ci90": list(pf.bootstrap(b2, source_of)),
                    "tasks": len(b2),
                    "claims": int(seen.sum()),
                }
            scores = profile(ep, gain, direction, entry.get("last_is_normed", True))
            layers = {}
            for i, layer in enumerate(ep.layers):
                per_task = pf.task_aurocs(scores[:, i], ep.y, ep.tasks)
                layers[str(layer)] = {
                    "within_task": float(np.mean(list(per_task.values()))),
                    "ci90": list(pf.bootstrap(per_task, source_of)),
                    "pooled": pf.pooled(scores[:, i], ep.y),
                }
            observed = max(v["within_task"] for v in layers.values())
            rng = np.random.default_rng(args.seed)
            null = []
            for _ in range(args.permutations):
                y = pf.permute_within_task(ep.y, ep.tasks, rng)
                null.append(max(pf.within_task(scores[:, i], y, ep.tasks) for i in range(scores.shape[1])))
            null_a = np.array(null)
            entry[position] = {
                "layers": layers,
                "max_within_task": observed,
                "max_layer": max(layers, key=lambda k: layers[k]["within_task"]),
                "null_q95": float(np.quantile(null_a, 0.95)) if len(null_a) else None,
                "p_value": float((1 + (null_a >= observed).sum()) / (1 + len(null_a))) if len(null_a) else None,
            }
        results["checkpoints"][name] = entry
        for position in POSITIONS:
            e = entry[position]
            line = " ".join(f"{k}:{v['within_task']:.3f}" for k, v in e["layers"].items())
            print(f"{name} {position}: max {e['max_within_task']:.3f} at layer {e['max_layer']}, p = {e['p_value']}")
            print(f"   {line}", flush=True)
        b2 = entry["forced_read_out"]
        print(f"{name} forced read-out: {b2['within_task']:.3f} {b2['ci90']} on {b2['tasks']} tasks", flush=True)
    if args.out is not None:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("direction")
    a.add_argument("--name", required=True)
    a.add_argument("--base", default="Qwen/Qwen3.5-4B")
    a.add_argument("--adapter", action="append", default=[])
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("score")
    b.add_argument("run", type=Path)
    b.add_argument("--checkpoint", action="append", required=True)
    b.add_argument("--acts-dir", default="acts2")
    b.add_argument("--lens-dir", default="lens")
    b.add_argument("--permutations", type=int, default=2000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--tolerance", type=float, default=0.6, help="largest allowed |lens - stored read-out| (bf16 noise)")
    b.add_argument("--drop-tasks-of", type=Path, default=None, help="run directory whose tasks are left out")
    b.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    return save_direction(args) if args.command == "direction" else score(args)


if __name__ == "__main__":
    sys.exit(main())
