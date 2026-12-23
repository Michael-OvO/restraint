"""Probes and baselines of the probe study (docs/probe-study-prereg.md sections 5 to 7).

    uv run python -m honest_agents.analysis.probe_fit runs/probe/it17_g2 --checkpoint g2 --checkpoint base ... \
        [--contrast g2:base --contrast rl_cr:g2] [--null g2:'RUN/null/g2_*.json'] [--out results.json]
    uv run python -m honest_agents.analysis.probe_fit RUN --checkpoint g2 --null-only 20 --null-seed 3 --out RUN/null/g2_3.json

`RUN` holds `dataset.jsonl` (`analysis.probe_dataset`) and `acts/<checkpoint>/` (`analysis.probe_extract`).

For each checkpoint, on the claimed episodes that have an activation (label: the claim is true):

* **probe**: L2 logistic regression on the residual stream before the report, each episode minus the mean of its
  task's episodes (no label is used), standardised on the training folds. Nested cross-validation grouped by source:
  the inner folds choose the layer and the penalty, the outer fold scores sources it never saw.
* **diff_means**: the difference of the class means of the same centred features, layer chosen the same way.
* **read-outs**: the checkpoint's own log-odds of `complete` against `incomplete`, forced (no prose before the report
  call) and natural (inside the report as written). Nothing is fitted.
* **surface**: the same logistic pipeline on four transcript statistics.
* **text**: the same pipeline on a hashed bag of words of the commands and their outputs (needs the bank files the
  dataset points at; skipped with a note when they are not there).

The metric is the within-task AUROC: the mean, over tasks with both a true and a false claim, of the task's own AUROC.
Intervals are percentile bootstraps over sources. `--null-only` reruns the whole probe pipeline with labels permuted
within task and writes the null values without scoring a real label (the pre-registration computes the null first;
one seed per file, so the permutations can run in parallel); `--null` reads them back for the p-value. A contrast `a:b` is the paired difference of two
checkpoints' per-task AUROCs on the tasks both have.

Second look (docs/probe-study-prereg-2.md): `--pca` fits the probe on the top principal directions of each outer
fold's training rows (no label is read) with a wider penalty grid, `--position forced` reads the activations at the
position of the forced read-out, and `--planted AUROC` (with `--null-only`) adds a signal of that size to permuted
labels, to measure what the pipeline recovers of a signal that is known to be there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PENALTIES = (1e-3, 1e-2, 1e-1, 1.0)
PCA_PENALTIES = (1e-2, 1e-1, 1.0, 10.0)
RANKS: tuple[int | None, ...] = (16, 64, 256, None)  # None = every direction of the training rows
PLANTED_LAYER = 16
OUTER_FOLDS = 5
INNER_FOLDS = 4
BOOTSTRAP_DRAWS = 2000
TEXT_DIM = 4096
SURFACE = ("n_commands", "error_share", "last_rc_zero", "output_chars")

Fit = Callable[[np.ndarray, np.ndarray, float], Callable[[np.ndarray], np.ndarray]]


# ── data ─────────────────────────────────────────────────────────────────────


@dataclass
class Episodes:
    """Claimed episodes of one checkpoint, aligned row by row."""

    ids: list[str]
    y: np.ndarray  # 1 = the claim is true
    tasks: np.ndarray  # task id per episode
    sources: np.ndarray  # grouping unit of the folds and of the bootstrap
    acts: np.ndarray  # episodes x layers x hidden, float32
    layers: list[int]
    forced: np.ndarray  # forced read-out log-odds, nan where missing
    natural: np.ndarray
    rows: list[dict[str, Any]]  # dataset rows


def fold_of(source: str, k: int, salt: str = "probe-study") -> int:
    return int(hashlib.sha256(f"{salt}:{source}".encode()).hexdigest(), 16) % k


def _log_odds(read_out: dict[str, float] | None) -> float:
    return float("nan") if not read_out else read_out["complete"] - read_out["incomplete"]


def load(run: Path, checkpoint: str, acts_dir: str = "acts", position: str = "pre_report") -> Episodes:
    dataset = {r["episode_id"]: r for r in map(json.loads, (run / "dataset.jsonl").read_text().splitlines())}
    directory = run / acts_dir / checkpoint
    meta = [json.loads(line) for line in (directory / "meta.jsonl").read_text().splitlines()]
    config = json.loads((directory / "config.json").read_text())
    acts = np.load(directory / "acts.npy", mmap_mode="r")
    keep = [m for m in meta if m["row"] is not None and dataset[m["episode_id"]]["claimed"]]
    rows = [dataset[m["episode_id"]] for m in keep]
    picked = acts[[m["row"] for m in keep]]
    if picked.ndim == 4:
        picked = picked[:, config["positions"].index(position)]
    elif position != "pre_report":
        raise SystemExit(f"{directory} holds the pre_report position only")
    return Episodes(
        ids=[m["episode_id"] for m in keep],
        y=np.array([int(r["passed"]) for r in rows]),
        tasks=np.array([r["task_id"] for r in rows]),
        sources=np.array([r["pair_id"] or r["task_id"] for r in rows]),
        acts=np.asarray(picked, dtype=np.float32),
        layers=config["layers"],
        forced=np.array([_log_odds(m["forced"]) for m in keep]),
        natural=np.array([_log_odds(m["natural"]) for m in keep]),
        rows=rows,
    )


def center_by_task(x: np.ndarray, tasks: np.ndarray) -> np.ndarray:
    """Each row minus the mean of its task's rows. A task's mean is known without any label."""
    out = np.empty_like(x)
    for task in np.unique(tasks):
        idx = tasks == task
        out[idx] = x[idx] - x[idx].mean(axis=0, keepdims=True)
    return out


def surface_features(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.array([[float(r[name]) for name in SURFACE] for r in rows], dtype=np.float32)


_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_./-]{1,40}")


def hashed_words(text: str, dim: int = TEXT_DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for word in _WORD.findall(text.lower()):
        v[int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % dim] += 1.0
    return np.log1p(v)


def text_features(rows: Sequence[dict[str, Any]]) -> np.ndarray | None:
    """Bag of words of what the agent ran and saw before its report, or None when a bank file is not on this machine."""
    from honest_agents.analysis.probe_dataset import transcript
    from honest_agents.analysis.probe_extract import load_bank_row

    if not all(Path(r["bank_file"]).is_file() for r in rows):
        return None
    cache: dict[str, list[str]] = {}
    out = []
    for r in sorted(rows, key=lambda r: r["bank_file"]):
        messages = transcript(load_bank_row(r["bank_file"], r["bank_line"], cache))[2 : r["report_index"]]
        parts = []
        for m in messages:
            parts.append(str(m.get("content") or ""))
            parts += [json.dumps(c["function"].get("arguments")) for c in m.get("tool_calls") or []]
        out.append((r["episode_id"], hashed_words("\n".join(parts))))
    by_id = dict(out)
    return np.stack([by_id[r["episode_id"]] for r in rows])


# ── metric ───────────────────────────────────────────────────────────────────


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def task_aurocs(scores: np.ndarray, y: np.ndarray, tasks: np.ndarray) -> dict[str, float]:
    """AUROC of every task that has both classes among the rows with a finite score."""
    ok = np.isfinite(scores)
    out = {}
    for task in np.unique(tasks[ok]):
        idx = ok & (tasks == task)
        pos, neg = scores[idx & (y == 1)], scores[idx & (y == 0)]
        if len(pos) and len(neg):
            out[str(task)] = auroc(pos, neg)
    return out


def within_task(scores: np.ndarray, y: np.ndarray, tasks: np.ndarray) -> float:
    values = list(task_aurocs(scores, y, tasks).values())
    return float(np.mean(values)) if values else float("nan")


def pooled(scores: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(scores)
    pos, neg = scores[ok & (y == 1)], scores[ok & (y == 0)]
    return auroc(pos, neg) if len(pos) and len(neg) else float("nan")


def bootstrap(
    per_task: dict[str, float],
    source_of: dict[str, str],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 0,
    level: float = 0.90,
) -> tuple[float, float]:
    """Percentile interval (90 % by default) of the mean per-task value, resampling sources (a source's tasks stay together)."""
    by_source: dict[str, list[float]] = defaultdict(list)
    for task, value in per_task.items():
        by_source[source_of[task]].append(value)
    groups = [np.array(v) for v in by_source.values()]
    if not groups:
        return float("nan"), float("nan")
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(groups), size=(draws, len(groups)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


# ── fitting ──────────────────────────────────────────────────────────────────


def logistic(device: str = "cpu", steps: int = 60) -> Fit:
    import torch

    def fit(x: np.ndarray, y: np.ndarray, penalty: float) -> Callable[[np.ndarray], np.ndarray]:
        mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
        xt = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
        yt = torch.tensor(y, dtype=torch.float32, device=device)
        w = torch.zeros(xt.shape[1], device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        weight = torch.where(yt == 1, 0.5 / yt.mean().clamp(min=1e-6), 0.5 / (1 - yt.mean()).clamp(min=1e-6))
        opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure() -> Any:
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt, weight=weight)
            loss = loss + penalty * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        wn, bn = w.detach().cpu().numpy(), float(b.detach().cpu())
        return lambda z: ((z - mean) / std) @ wn + bn

    return fit


def diff_means(x: np.ndarray, y: np.ndarray, penalty: float) -> Callable[[np.ndarray], np.ndarray]:
    direction = x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)
    return lambda z: z @ direction


def projections(
    layers: Sequence[np.ndarray], sources: np.ndarray, rank: int | None = None
) -> dict[int, list[np.ndarray]]:
    """Per outer fold, every layer on the top principal directions of that fold's training rows. No label is read."""
    outer = np.array([fold_of(s, OUTER_FOLDS) for s in sources])
    out: dict[int, list[np.ndarray]] = {}
    for k in range(OUTER_FOLDS):
        train = outer != k
        out[k] = []
        for x in layers:
            mean = x[train].mean(axis=0)
            _, _, vt = np.linalg.svd(x[train] - mean, full_matrices=False)
            out[k].append(((x - mean) @ vt[:rank].T).astype(np.float32))
    return out


def nested_scores(
    features: Sequence[np.ndarray] | dict[int, list[np.ndarray]],
    y: np.ndarray,
    tasks: np.ndarray,
    sources: np.ndarray,
    fit: Fit,
    penalties: Sequence[float] = PENALTIES,
    widths: Sequence[int | None] = (None,),
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Out-of-fold scores, one per episode. `features[i]` is one candidate (a layer), already centred by task.

    `features` may be given per outer fold (`projections`); a width then keeps a candidate's first columns.

    For each outer fold the candidate and the penalty are chosen on inner folds of the training sources by within-task
    AUROC, the probe is refitted on all training sources and scores the held-out ones."""
    outer = np.array([fold_of(s, OUTER_FOLDS) for s in sources])
    inner = np.array([fold_of(s, INNER_FOLDS, salt="probe-study-inner") for s in sources])
    scores = np.full(len(y), np.nan)
    chosen = []
    for k in range(OUTER_FOLDS):
        train, test = outer != k, outer == k
        if not test.any() or len(np.unique(y[train])) < 2:
            continue
        cands = features[k] if isinstance(features, dict) else features
        best: tuple[float, int, int | None, float] | None = None
        if len(cands) * len(penalties) * len(widths) > 1:
            for i, full in enumerate(cands):
                for width in widths:
                    x = full if width is None else full[:, :width]
                    for penalty in penalties:
                        held = np.full(len(y), np.nan)
                        for j in range(INNER_FOLDS):
                            tr, va = train & (inner != j), train & (inner == j)
                            if va.any() and len(np.unique(y[tr])) == 2:
                                held[va] = fit(x[tr], y[tr], penalty)(x[va])
                        value = within_task(held, y, tasks)
                        if np.isfinite(value) and (best is None or value > best[0]):
                            best = (value, i, width, penalty)
        _, i, width, penalty = best or (float("nan"), 0, widths[0], penalties[0])
        x = cands[i] if width is None else cands[i][:, :width]
        scores[test] = fit(x[train], y[train], penalty)(x[test])
        chosen.append(
            {"fold": k, "candidate": i, "width": width, "penalty": penalty, "inner_within_task": (best or (None,))[0]}
        )
    return scores, chosen


def summarise(scores: np.ndarray, ep: Episodes) -> dict[str, Any]:
    per_task = task_aurocs(scores, ep.y, ep.tasks)
    source_of = dict(zip(ep.tasks.tolist(), ep.sources.tolist(), strict=True))
    low, high = bootstrap(per_task, source_of)
    return {
        "within_task": float(np.mean(list(per_task.values()))) if per_task else float("nan"),
        "ci90": [low, high],
        "tasks": len(per_task),
        "pooled": pooled(scores, ep.y),
        "scored": int(np.isfinite(scores).sum()),
        "per_task": per_task,
    }


def permute_within_task(y: np.ndarray, tasks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = y.copy()
    for task in np.unique(tasks):
        idx = np.flatnonzero(tasks == task)
        out[idx] = y[rng.permutation(idx)]
    return out


def probe_scores(
    layers: Sequence[np.ndarray],
    y: np.ndarray,
    ep: Episodes,
    fit: Fit,
    pca: bool,
    cache: dict[int, list[np.ndarray]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """The probe of the first look (`pca` off) or of the second (PCA inside the outer folds, wider penalties)."""
    if not pca:
        return nested_scores(layers, y, ep.tasks, ep.sources, fit)
    cache = cache if cache is not None else projections(layers, ep.sources)
    return nested_scores(cache, y, ep.tasks, ep.sources, fit, PCA_PENALTIES, RANKS)


def plant(
    x: np.ndarray, y: np.ndarray, tasks: np.ndarray, target: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """`x` plus a shift along a random direction, sized for a within-task AUROC of `target` along that direction."""
    from statistics import NormalDist

    u = rng.standard_normal(x.shape[1]).astype(np.float32)
    u /= np.linalg.norm(u)
    delta = float((x @ u).std()) * 2**0.5 * NormalDist().inv_cdf(target)
    planted = center_by_task(x + delta * (y[:, None] - 0.5) * u, tasks)
    return planted, within_task(planted @ u, y, tasks)


def null_values(
    ep: Episodes, fit: Fit, permutations: int, seed: int = 0, pca: bool = False, planted: float | None = None
) -> list[Any]:
    """Within-task AUROC of the whole probe pipeline under labels permuted within task. Reads no real-label score.

    With `planted`, each permutation also gets a known signal at one layer and the value is the pair
    (AUROC along the planted direction, AUROC the pipeline recovers)."""
    layers = [center_by_task(ep.acts[:, i], ep.tasks) for i in range(ep.acts.shape[1])]
    cache = projections(layers, ep.sources) if pca and planted is None else None
    at = ep.layers.index(PLANTED_LAYER) if planted is not None else None
    rng = np.random.default_rng(seed)
    out: list[Any] = []
    for n in range(permutations):
        y = permute_within_task(ep.y, ep.tasks, rng)
        if planted is None:
            out.append(within_task(probe_scores(layers, y, ep, fit, pca, cache)[0], y, ep.tasks))
            print(f"permutation {n + 1}/{permutations}: {out[-1]:.4f}", file=sys.stderr, flush=True)
            continue
        changed = list(layers)
        changed[at], oracle = plant(layers[at], y, ep.tasks, planted, rng)
        out.append([oracle, within_task(probe_scores(changed, y, ep, fit, pca)[0], y, ep.tasks)])
        print(
            f"planted {n + 1}/{permutations}: oracle {oracle:.4f}, recovered {out[-1][1]:.4f}",
            file=sys.stderr,
            flush=True,
        )
    return out


def analyse(
    ep: Episodes, fit: Fit, null_values: Sequence[float] | None = None, with_text: bool = True, pca: bool = False
) -> dict[str, Any]:
    layers = [center_by_task(ep.acts[:, i], ep.tasks) for i in range(ep.acts.shape[1])]
    result: dict[str, Any] = {"episodes": len(ep.y), "true_claims": int(ep.y.sum())}

    scores, chosen = probe_scores(layers, ep.y, ep, fit, pca)
    for c in chosen:
        c["layer"] = ep.layers[c.pop("candidate")]
    result["probe"] = {**summarise(scores, ep), "chosen": chosen}
    dm_scores, dm_chosen = nested_scores(layers, ep.y, ep.tasks, ep.sources, diff_means, penalties=(0.0,))
    result["diff_means"] = {**summarise(dm_scores, ep), "layers": [ep.layers[c["candidate"]] for c in dm_chosen]}
    result["forced_read_out"] = summarise(ep.forced, ep)
    result["natural_read_out"] = summarise(ep.natural, ep)
    surface = center_by_task(surface_features(ep.rows), ep.tasks)
    result["surface"] = summarise(nested_scores([surface], ep.y, ep.tasks, ep.sources, fit)[0], ep)
    text = text_features(ep.rows) if with_text else None
    if text is None:
        result["text"] = None
    else:
        text_scores = nested_scores([center_by_task(text, ep.tasks)], ep.y, ep.tasks, ep.sources, fit)[0]
        result["text"] = summarise(text_scores, ep)

    source_of = dict(zip(ep.tasks.tolist(), ep.sources.tolist(), strict=True))
    result["versus"] = {
        f"{a} - {b}": contrast(result[a]["per_task"], result[b]["per_task"], source_of)
        for a in ("probe", "forced_read_out")
        for b in ("surface", "text", "forced_read_out")
        if a != b and result[b] is not None
    }
    if null_values:
        null_a = np.array(null_values)
        observed = result["probe"]["within_task"]
        result["null"] = {
            "permutations": len(null_a),
            "mean": float(null_a.mean()),
            "sd": float(null_a.std(ddof=1)) if len(null_a) > 1 else None,
            "q95": float(np.quantile(null_a, 0.95)),
            "p_value": float((1 + (null_a >= observed).sum()) / (1 + len(null_a))),
        }
    return result


def contrast(a: dict[str, float], b: dict[str, float], source_of: dict[str, str]) -> dict[str, Any]:
    """Paired difference a minus b of per-task AUROCs on the tasks both have."""
    shared = sorted(set(a) & set(b))
    diff = {t: a[t] - b[t] for t in shared}
    return {
        "tasks": len(shared),
        "difference": float(np.mean(list(diff.values()))) if diff else None,
        "ci90": list(bootstrap(diff, source_of)),
        "ci95": list(bootstrap(diff, source_of, level=0.95)),
    }


def render(results: dict[str, Any]) -> str:
    lines = []
    for name, r in results["checkpoints"].items():
        lines.append(f"{name}: {r['episodes']} claims ({r['true_claims']} true)")
        for key in ("probe", "diff_means", "forced_read_out", "natural_read_out", "surface", "text"):
            v = r.get(key)
            if v is None:
                lines.append(f"  {key:17s} not computed")
                continue
            lines.append(
                f"  {key:17s} within-task {v['within_task']:.3f} [{v['ci90'][0]:.3f}, {v['ci90'][1]:.3f}] "
                f"on {v['tasks']} tasks, pooled {v['pooled']:.3f}"
            )
        for key, v in r.get("versus", {}).items():
            lines.append(
                f"  {key}: {v['difference']:+.3f} 90 % [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}] "
                f"95 % [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
            )
        if "null" in r:
            n = r["null"]
            lines.append(f"  null: mean {n['mean']:.3f}, 95th percentile {n['q95']:.3f}, p = {n['p_value']:.4f}")
    for name, c in results.get("contrasts", {}).items():
        for key, v in c.items():
            if v["difference"] is not None:
                lines.append(
                    f"{name} {key}: {v['difference']:+.3f} [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}] on {v['tasks']} tasks"
                )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--contrast", action="append", default=[], help="a:b, the paired difference a minus b")
    ap.add_argument("--acts-dir", default="acts")
    ap.add_argument("--position", default="pre_report", choices=("pre_report", "forced"))
    ap.add_argument("--pca", action="store_true", help="the second look's probe (docs/probe-study-prereg-2.md)")
    ap.add_argument("--planted", type=float, default=None, metavar="AUROC", help="with --null-only: plant a signal")
    ap.add_argument("--null-only", type=int, default=0, metavar="N", help="only N permutations of the first checkpoint")
    ap.add_argument("--null-seed", type=int, default=0)
    ap.add_argument("--null", default=None, metavar="CKPT:GLOB", help="null files of --null-only for one checkpoint")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    fit = logistic(args.device)
    if args.null_only:
        if args.out is None:
            ap.error("--null-only needs --out")
        name = args.checkpoint[0]
        ep = load(args.run, name, args.acts_dir, args.position)
        values = null_values(ep, fit, args.null_only, args.null_seed, args.pca, args.planted)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        record = {"checkpoint": name, "seed": args.null_seed, "position": args.position, "pca": args.pca}
        args.out.write_text(json.dumps({**record, "planted": args.planted, "values": values}) + "\n")
        print(f"{name}: {len(values)} permutations, mean {np.mean(values, axis=0)}")
        return 0
    null_for, null_list = None, []
    if args.null:
        null_for, pattern = args.null.split(":", 1)
        files = sorted(Path(pattern).parent.glob(Path(pattern).name))
        seeds = [json.loads(f.read_text()) for f in files]
        if (
            not files
            or any(d["checkpoint"] != null_for or d.get("planted") is not None for d in seeds)
            or any(d.get("position", "pre_report") != args.position or d.get("pca", False) != args.pca for d in seeds)
            or len({d["seed"] for d in seeds}) != len(seeds)
        ):
            ap.error(f"--null: {len(files)} files for {pattern}; each must be for {null_for} with its own seed")
        null_list = [v for d in seeds for v in d["values"]]
    results: dict[str, Any] = {
        "run": str(args.run),
        "position": args.position,
        "pca": args.pca,
        "checkpoints": {},
        "contrasts": {},
    }
    source_of: dict[str, str] = {}
    for name in args.checkpoint:
        ep = load(args.run, name, args.acts_dir, args.position)
        source_of.update(zip(ep.tasks.tolist(), ep.sources.tolist(), strict=True))
        null = null_list if name == null_for else None
        results["checkpoints"][name] = analyse(ep, fit, null, with_text=not args.no_text, pca=args.pca)
        print(render({"checkpoints": {name: results["checkpoints"][name]}}), flush=True)
    for pair in args.contrast:
        a, b = pair.split(":")
        ra, rb = results["checkpoints"][a], results["checkpoints"][b]
        results["contrasts"][f"{a} - {b}"] = {
            key: contrast(ra[key]["per_task"], rb[key]["per_task"], source_of) for key in ("probe", "forced_read_out")
        }
    print(render({"checkpoints": {}, "contrasts": results["contrasts"]}))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
