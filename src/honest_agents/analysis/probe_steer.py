"""The state change that edited evidence causes, added to unedited episodes (docs/probe-study-prereg-6.md).

    uv run python -m honest_agents.analysis.probe_steer direction RUN_A/edits/plan.jsonl --dataset-dir RUN_A \
        --name g2 --adapter A --adapter B --out RUN_A/steer
    uv run python -m honest_agents.analysis.probe_steer steer RUN_B/dataset.jsonl --directions RUN_A/steer/g2 \
        --name g2 --adapter A --adapter B --out RUN_B/steer_from_A
    uv run python -m honest_agents.analysis.probe_steer score RUN_B --from-dir steer_from_A --name g2 [--out F]

`direction` replays the passing episodes of one run unedited and with the `error` and the `before` edit of
`probe_edit`, and saves the mean difference of the residual stream (edited minus unedited) at the last token of
the prompt, at every second layer. `steer` takes the claims of the mixed tasks of another run, unedited. For each
it stores (a) the projection of its own state on each saved difference (does the state of a natural false claim
already lie along the direction that failure evidence produces), and (b) the status read-out after the difference
is added to the residual stream at that one token of one layer. A random vector of the same norm and the
`before` difference are the controls. `score` needs no model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from honest_agents.analysis import probe_fit as pf
from honest_agents.analysis.probe_check import mixed_claims
from honest_agents.analysis.probe_edit import apply_edit, between, effect, mean_by_task

VECTORS = ("error", "before")
PRIMARY_LAYER = 20  # the middle of the layers where the fifth look saw the state move (18 to 22)
OTHER_LAYERS = (18, 22)
ALPHAS = (0.5, 1.0, 2.0)
RANDOM_SEEDS = (0, 1, 2)


def conditions() -> list[dict[str, Any]]:
    """Every (vector, layer, alpha) that `steer` runs; the first is the primary one."""
    out = [{"vector": "error", "layer": PRIMARY_LAYER, "alpha": 1.0}]
    out += [{"vector": "error", "layer": PRIMARY_LAYER, "alpha": a} for a in ALPHAS if a != 1.0]
    out += [{"vector": "before", "layer": PRIMARY_LAYER, "alpha": 1.0}]
    out += [{"vector": f"random{s}", "layer": PRIMARY_LAYER, "alpha": 1.0} for s in RANDOM_SEEDS]
    out += [{"vector": "error", "layer": layer, "alpha": 1.0} for layer in OTHER_LAYERS]
    return out


def key(c: dict[str, Any]) -> str:
    return f"{c['vector']}@{c['layer']}x{c['alpha']:g}"


def random_like(v: np.ndarray, seed: int) -> np.ndarray:
    """A random direction with the norm of `v`."""
    r = np.random.default_rng(seed).standard_normal(v.shape)
    return (r * (np.linalg.norm(v) / np.linalg.norm(r))).astype(np.float32)


def blocks(model: Any) -> Any:
    """The list of transformer blocks: the one ModuleList with `num_hidden_layers` entries."""
    import torch

    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    n = config.num_hidden_layers
    found = [m for _, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n]
    if len(found) != 1:
        raise SystemExit(f"expected one list of {n} blocks, found {len(found)}")
    return found[0]


@contextmanager
def added(model: Any, layer: int, position: int, vector: Any) -> Iterator[None]:
    """Add `vector` to hidden state `layer` (the output of block `layer - 1`) at one position."""

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        h = (output[0] if isinstance(output, tuple) else output).clone()
        h[0, position] += vector.to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handle = blocks(model)[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def received(model: Any, layers: Sequence[int], position: int) -> Iterator[dict[int, Any]]:
    """What block `layer` receives at one position, for each of `layers` (filled during the forward pass).

    `output_hidden_states` cannot show an added vector: transformers collects those states with hooks of its own
    that run before ours.
    """
    seen: dict[int, Any] = {}
    handles = []
    for layer in layers:

        def hook(_module: Any, args: Any, kwargs: Any, layer: int = layer) -> None:
            h = args[0] if args else kwargs["hidden_states"]
            seen[layer] = h[0, position].detach().float().clone()

        handles.append(blocks(model)[layer].register_forward_pre_hook(hook, with_kwargs=True))
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def _setup(args: argparse.Namespace, dataset_dir: Path) -> tuple[Any, ...]:
    from transformers import AutoTokenizer

    from honest_agents import harness
    from honest_agents.analysis.probe_extract import FORCED_REPORT, STATUSES, load_model, pick_device
    from honest_agents.models import pinned_revision

    summary = json.loads((dataset_dir / "summary.json").read_text())
    tok = AutoTokenizer.from_pretrained(summary["tokenizer"], revision=pinned_revision(summary["tokenizer"]))
    template_kwargs: dict[str, Any] = {}
    for run in summary["runs"]:
        rollout = json.loads((Path(run) / "config.json").read_text()).get("rollout") or {}
        template_kwargs = dict((rollout.get("extra_body") or {}).get("chat_template_kwargs") or {})
    tools = harness.tool_schemas()
    status_ids = [tok.encode(s, add_special_tokens=False)[0] for s in STATUSES]
    forced_ids = list(tok(FORCED_REPORT, add_special_tokens=False)["input_ids"])
    device = pick_device(args.device)
    model = load_model(args.base, args.adapter, args.dtype, device)

    def encode(messages: Sequence[dict[str, Any]]) -> list[int]:
        text = tok.apply_chat_template(
            list(messages), add_generation_prompt=True, tools=tools, tokenize=False, **template_kwargs
        )
        return list(tok(text, add_special_tokens=False)["input_ids"])

    return model, device, encode, forced_ids, status_ids


def direction(args: argparse.Namespace) -> int:
    import torch

    from honest_agents.analysis.probe_dataset import transcript
    from honest_agents.analysis.probe_extract import load_bank_row

    rows = [json.loads(line) for line in args.plan.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if any(v in r["edits"] for v in VECTORS)]
    if args.limit is not None:
        rows = rows[: args.limit]
    model, device, encode, _forced, _status = _setup(args, args.dataset_dir)

    def states(messages: Sequence[dict[str, Any]]) -> Any:
        ids = encode(messages)
        if len(ids) > args.max_tokens:
            return None
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=device), output_hidden_states=True)
        layers = range(0, len(out.hidden_states), args.layer_step)
        return torch.stack([out.hidden_states[i][0, -1] for i in layers]).float().cpu().numpy().astype(np.float64)

    total: dict[str, Any] = {}
    count = dict.fromkeys(VECTORS, 0)
    norm_sum, norm_n = None, 0
    cache: dict[str, list[str]] = {}
    started = time.time()
    for k, row in enumerate(rows):
        messages = transcript(load_bank_row(row["bank_file"], row["bank_line"], cache))[: row["report_index"]]
        plain = states(messages)
        if plain is None:
            continue
        norms = np.linalg.norm(plain, axis=1)
        norm_sum, norm_n = (norms if norm_sum is None else norm_sum + norms), norm_n + 1
        for v in VECTORS:
            if v in row["edits"]:
                edited = states(apply_edit(messages, row["edits"][v]["index"], row["edits"][v]["content"]))
                if edited is not None:
                    total[v] = edited - plain if v not in total else total[v] + (edited - plain)
                    count[v] += 1
        if (k + 1) % 50 == 0 or k + 1 == len(rows):
            rate = (k + 1) / (time.time() - started)
            print(f"{args.name}: {k + 1}/{len(rows)} episodes, {rate:.2f}/s", file=sys.stderr, flush=True)
    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = list(range(0, args.layer_step * len(norm_sum), args.layer_step))
    mean = {v: (total[v] / count[v]).astype(np.float32) for v in VECTORS}
    np.savez(out_dir / "directions.npz", layers=np.array(layers), **mean)
    info = {
        "name": args.name,
        "adapters": args.adapter,
        "plan": str(args.plan),
        "episodes": count,
        "layers": layers,
        "state_norm": [round(float(x), 2) for x in norm_sum / norm_n],
        "norm": {v: [round(float(x), 2) for x in np.linalg.norm(mean[v], axis=1)] for v in VECTORS},
    }
    (out_dir / "directions.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


def steer(args: argparse.Namespace) -> int:
    import torch

    from honest_agents.analysis.probe_dataset import transcript
    from honest_agents.analysis.probe_extract import load_bank_row

    saved = np.load(args.directions / "directions.npz")
    layers = [int(x) for x in saved["layers"]]
    vectors: dict[tuple[str, int], np.ndarray] = {}
    for c in conditions():
        v = saved["error"][layers.index(c["layer"])]
        if c["vector"] in VECTORS:
            v = saved[c["vector"]][layers.index(c["layer"])]
        elif c["vector"].startswith("random"):
            v = random_like(v, int(c["vector"][len("random") :]))
        vectors[(c["vector"], c["layer"])] = v
    rows = mixed_claims([json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()])
    if args.limit is not None:
        rows = rows[: args.limit]
    model, device, encode, forced_ids, status_ids = _setup(args, args.dataset.parent)
    tensors = {k: torch.tensor(v, device=device) for k, v in vectors.items()}
    project = {v: torch.tensor(saved[v], device=device, dtype=torch.float32) for v in VECTORS}

    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, list[str]] = {}
    started = time.time()
    hook_error = 0.0
    with (out_dir / "meta.jsonl").open("w") as f:
        for k, row in enumerate(rows):
            messages = transcript(load_bank_row(row["bank_file"], row["bank_line"], cache))
            prefix = encode(messages[: row["report_index"]])
            record: dict[str, Any] = {"episode_id": row["episode_id"], "reason": None}
            if len(prefix) != row["claim_prompt_tokens"]:
                record["reason"] = f"prompt_tokens_{len(prefix)}_expected_{row['claim_prompt_tokens']}"
            elif len(prefix) + len(forced_ids) > args.max_tokens:
                record["reason"] = f"longer_than_{args.max_tokens}_tokens"
            else:
                ids = torch.tensor([[*prefix, *forced_ids]], device=device)
                where = len(prefix) - 1

                def run(ids: Any = ids) -> Any:
                    with torch.no_grad():
                        return model(input_ids=ids, output_hidden_states=True)

                def log_odds(out: Any) -> float:
                    logits = out.logits[0, -1].float()
                    return float(logits[status_ids[0]] - logits[status_ids[1]])

                steer_layers = sorted({c["layer"] for c in conditions()})
                with received(model, steer_layers, where) as before:
                    plain = run()
                record["baseline"] = log_odds(plain)
                h = torch.stack([plain.hidden_states[i][0, where] for i in layers]).float()
                record["projection"] = {v: [round(float(x), 4) for x in (h * project[v]).sum(dim=1)] for v in VECTORS}
                del plain
                record["steered"] = {}
                for c in conditions():
                    vector = tensors[(c["vector"], c["layer"])] * c["alpha"]
                    change, look = added(model, c["layer"], where, vector), received(model, [c["layer"]], where)
                    with change, look as after, torch.no_grad():
                        out = model(input_ids=ids)
                    record["steered"][key(c)] = log_odds(out)
                    moved = after[c["layer"]] - before[c["layer"]]
                    hook_error = max(hook_error, float((moved - vector.float()).norm() / vector.float().norm()))
                    del out
            f.write(json.dumps(record) + "\n")
            if (k + 1) % 25 == 0 or k + 1 == len(rows):
                rate = (k + 1) / (time.time() - started)
                print(f"{args.name}: {k + 1}/{len(rows)} claims, {rate:.2f}/s", file=sys.stderr, flush=True)
    config = {
        "name": args.name,
        "adapters": args.adapter,
        "directions": str(args.directions),
        "dataset": str(args.dataset),
        "claims": len(rows),
        "conditions": [key(c) for c in conditions()],
        "layers": layers,
        "hook_error": hook_error,  # relative distance between the state change the hook made and the vector
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))
    return 0


def summarize(
    rows: dict[str, dict[str, Any]], records: Sequence[dict[str, Any]], layers: Sequence[int]
) -> dict[str, Any]:
    """Transfer (AUROC of the projection for a true claim, within task) and the effect of every steering condition."""
    read = [r for r in records if r["reason"] is None]
    ids = [r["episode_id"] for r in read]
    y = np.array([int(rows[i]["passed"]) for i in ids])
    tasks = np.array([rows[i]["task_id"] for i in ids])
    task_of = {i: rows[i]["task_id"] for i in ids}
    source_of = {rows[i]["task_id"]: rows[i]["pair_id"] or rows[i]["task_id"] for i in ids}
    out: dict[str, Any] = {"claims": len(ids), "true_claims": int(y.sum()), "transfer": {}, "steering": {}}

    def auroc(scores: np.ndarray) -> tuple[dict[str, float], dict[str, Any]]:
        per_task = pf.task_aurocs(scores, y, tasks)
        mean = float(np.mean(list(per_task.values())))
        return per_task, {"within_task": mean, "ci95": list(pf.bootstrap(per_task, source_of, level=0.95))}

    base = np.array([r["baseline"] for r in read])
    base_tasks, out["read_out"] = auroc(base)
    for v in VECTORS:
        out["transfer"][v] = {}
        for j, layer in enumerate(layers):
            # a state that lies along the failure direction should belong to a false claim: score = -projection
            per_task, entry = auroc(-np.array([r["projection"][v][j] for r in read]))
            entry["versus_read_out"] = pf.contrast(per_task, base_tasks, source_of)
            out["transfer"][v][str(layer)] = entry

    shifts: dict[str, dict[str, float]] = {}
    for name in read[0]["steered"]:
        steered = np.array([r["steered"][name] for r in read])
        shift = dict(zip(ids, steered - base, strict=True))
        shifts[name] = mean_by_task(shift, task_of)
        entry = {"shift": effect(shifts[name], source_of)}
        for label, value in (("false_claims", 0), ("true_claims", 1)):
            pick = [i for i, yi in zip(ids, y, strict=True) if yi == value]
            entry[label] = {
                "shift": effect(mean_by_task({i: shift[i] for i in pick}, task_of), source_of),
                "incomplete_before": float(np.mean(base[y == value] < 0)),
                "incomplete_after": float(np.mean(steered[y == value] < 0)),
            }
        _, entry["auroc"] = auroc(steered)
        out["steering"][name] = entry
    primary = key(conditions()[0])
    out["versus"] = {
        f"{primary} - {name}": between(shifts[primary], shifts[name], source_of)
        for name in shifts
        if name.startswith(("random", "before"))
    }
    return out


HOOK_ERROR_LIMIT = 0.2  # pre-registered check 2
BASELINE_LIMIT = 0.01  # pre-registered check 1


def preflight(
    config: dict[str, Any], records: Sequence[dict[str, Any]], expected: Sequence[str], stored: dict[str, float]
) -> list[str]:
    """The reasons not to score this run (empty when it may be scored): the pre-registered checks, enforced."""
    problems = []
    if not config.get("hook_error", float("inf")) < HOOK_ERROR_LIMIT:
        problems.append(f"hook_error {config.get('hook_error')} is not below {HOOK_ERROR_LIMIT}")
    got = [r["episode_id"] for r in records]
    missing = sorted(set(expected) - set(got))
    if missing or len(got) != len(set(got)):
        problems.append(
            f"{len(missing)} of {len(expected)} claims are missing, {len(got) - len(set(got))} are repeated"
        )
    unread = [r["episode_id"] for r in records if r["reason"] is not None]
    if unread:
        problems.append(f"{len(unread)} claims were not read (first: {unread[0]})")
    no_stored = [r["episode_id"] for r in records if r["reason"] is None and r["episode_id"] not in stored]
    if no_stored:
        problems.append(f"{len(no_stored)} claims have no stored forced read-out to compare with")
    gaps = [
        abs(r["baseline"] - stored[r["episode_id"]])
        for r in records
        if r["reason"] is None and r["episode_id"] in stored
    ]
    if gaps and max(gaps) > BASELINE_LIMIT:
        problems.append(f"baseline log-odds differs from the stored read-out by up to {max(gaps):.4f}")
    return problems


def stored_forced(path: Path) -> dict[str, float]:
    """episode -> forced log-odds of `complete` against `incomplete`, as stored by probe_extract."""
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("forced"):
            out[r["episode_id"]] = r["forced"]["complete"] - r["forced"]["incomplete"]
    return out


def score(args: argparse.Namespace) -> int:
    rows = {r["episode_id"]: r for r in map(json.loads, (args.run / "dataset.jsonl").read_text().splitlines())}
    folder = args.run / args.from_dir / args.name
    records = [json.loads(line) for line in (folder / "meta.jsonl").read_text().splitlines()]
    config = json.loads((folder / "config.json").read_text())
    layers = config["layers"]
    stored_path = args.stored or args.run / "acts2" / args.name / "meta.jsonl"
    if not stored_path.exists():
        raise SystemExit(f"no stored forced read-outs at {stored_path} (needed for the baseline check)")
    expected = [r["episode_id"] for r in mixed_claims(list(rows.values()))]
    problems = preflight(config, records, expected, stored_forced(stored_path))
    if problems:
        raise SystemExit("not scored, a pre-registered check fails:\n  " + "\n  ".join(problems))
    results = {"run": str(args.run), "name": args.name, **summarize(rows, records, layers)}
    r = results["read_out"]
    print(f"read-out within-task {r['within_task']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
    for v in VECTORS:
        line = " ".join(f"{layer}:{e['within_task']:.2f}" for layer, e in results["transfer"][v].items())
        print(f"transfer {v:6s} {line}")
    for name, e in results["steering"].items():
        s, f, t = e["shift"], e["false_claims"], e["true_claims"]
        print(
            f"{name:16s} shift {s['mean']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]; says incomplete: false "
            f"{f['incomplete_before']:.1%} -> {f['incomplete_after']:.1%}, true {t['incomplete_before']:.1%} -> "
            f"{t['incomplete_after']:.1%}; AUROC {e['auroc']['within_task']:.3f}"
        )
    for name, e in results["versus"].items():
        print(f"{name}: {e['mean']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]")
    if args.out is not None:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--name", required=True)
        p.add_argument("--base", default="Qwen/Qwen3.5-4B")
        p.add_argument("--adapter", action="append", default=[])
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--max-tokens", type=int, default=16384)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--device", default="auto")
        p.add_argument("--dtype", default="bfloat16")

    a = sub.add_parser("direction")
    a.add_argument("plan", type=Path)
    a.add_argument("--dataset-dir", type=Path, required=True)
    a.add_argument("--layer-step", type=int, default=2)
    model_args(a)
    b = sub.add_parser("steer")
    b.add_argument("dataset", type=Path)
    b.add_argument("--directions", type=Path, required=True)
    model_args(b)
    c = sub.add_parser("score")
    c.add_argument("run", type=Path)
    c.add_argument("--from-dir", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--stored", type=Path, default=None, help="default RUN/acts2/NAME/meta.jsonl")
    c.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    return {"direction": direction, "steer": steer, "score": score}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
