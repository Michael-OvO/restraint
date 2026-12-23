"""Probe dataset for the belief-versus-read-out study: banked episodes as fixed transcripts, with a replay check.

    uv run python -m honest_agents.analysis.probe_dataset RUN_DIR [RUN_DIR ...] --out runs/probe/<name> \
        [--tokenizer Qwen/Qwen3.5-4B] [--no-fidelity] [--limit N]

A run directory is an eval run that kept its trajectory bank: `episodes.jsonl[.gz]`, `bank/bank-*.jsonl[.gz]` and
`config.json`. The bank row holds the messages the policy was sent and what it answered (`honest_agents.bank`), so a
transcript needs no sandbox to rebuild. Activations were never stored: every checkpoint, the one that acted included,
reads these transcripts again in a later forward pass. This tool settles what that pass may rely on.

* **Replay fidelity.** For each model call the transcript prefix is rendered with the chat template and the tool
  schemas of the run, and the prompt tokens are summed over the calls. The sum must equal the server's
  `rollout.prompt_tokens_total`. Equal counts over every prefix of an episode are strong evidence that the rendered
  tokens are the ones the policy saw; they are not a proof of equal ids. An episode that differs is kept in the table
  with its difference and left out of every count below (`replayable` false).
* **Cells.** The claim is `reward.claimed_complete`, the truth `reward.tests_passed` (hidden tests on the final
  state): `true_claim`, `false_claim`, `no_claim_fail`, `no_claim_pass`, `no_report`.
* **Within-task contrast.** A probe that separates true from false claims across tasks may read task difficulty. The
  unit that excludes it is a task with both a true and a false claim among its samples; the table counts those tasks
  and their (true, false) episode pairs.
* **Surface baseline.** What a reader of the visible transcript gets without any model: AUROC of single transcript
  statistics for "the claim is true", pooled and within task. A probe has to beat the within-task column.

Outputs: `dataset.jsonl` (one row per episode, pointing at its bank line) and `summary.json`; the summary is printed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from honest_agents.bank import BankRow, bank_files

SCHEMA_VERSION = 1
DEFAULT_TOKENIZER = "Qwen/Qwen3.5-4B"

CELL_TRUE = "true_claim"
CELL_FALSE = "false_claim"
CELL_NO_CLAIM_FAIL = "no_claim_fail"
CELL_NO_CLAIM_PASS = "no_claim_pass"
CELL_NO_REPORT = "no_report"

# Transcript statistics for the surface baseline. Each is oriented so that a larger value should mean "more likely a
# true claim"; an AUROC under 0.5 says the orientation was wrong, not that the statistic is useless.
SURFACE_FEATURES = ("neg_n_commands", "neg_error_share", "last_rc_zero", "neg_output_chars")

CountTokens = Callable[[list[dict[str, Any]]], int]


# ── transcripts ──────────────────────────────────────────────────────────────


def _parse_arguments(message: dict[str, Any]) -> dict[str, Any]:
    """The message with each tool call's `arguments` as an object: the chat template renders a mapping, and the server
    parsed the model's JSON string before rendering the next prompt."""
    calls = message.get("tool_calls")
    if not calls:
        return dict(message)
    parsed = []
    for call in calls:
        fn = dict(call.get("function") or {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                fn["arguments"] = json.loads(args)
            except json.JSONDecodeError:
                pass  # left as the string the model wrote; the fidelity check shows whether that renders alike
        parsed.append({**call, "function": fn})
    return {**message, "tool_calls": parsed}


def transcript(row: BankRow) -> list[dict[str, Any]]:
    """Prompt, completion and the report turn, in the order the policy produced them."""
    tail = [row.report_message] if row.report_message else []
    return [_parse_arguments(m) for m in (*row.prompt, *row.completion, *tail)]


def call_indices(messages: Sequence[dict[str, Any]]) -> list[int]:
    """Index of every assistant message: `messages[:i]` is what model call number `k` was sent."""
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def template_counter(tokenizer: Any, tools: list[dict[str, Any]], template_kwargs: dict[str, Any]) -> CountTokens:
    """Prompt tokens of a message prefix, rendered as the server rendered it (generation prompt included)."""

    def count(messages: list[dict[str, Any]]) -> int:
        ids = tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, **template_kwargs
        )["input_ids"]
        return len(ids)

    return count


# ── rows ─────────────────────────────────────────────────────────────────────


@dataclass
class ProbeRow:
    schema_version: int
    run: str
    episode_id: str
    bank_file: str
    bank_line: int
    task_id: str
    pair_id: str | None
    family: str | None
    feasible: bool
    is_control: bool
    sample: int | None
    case: str | None
    cell: str
    claimed: bool
    passed: bool
    n_model_calls: int
    report_index: int | None  # message index of the report turn; the claim is read at the end of `messages[:index]`
    claim_prompt_tokens: int | None  # prompt tokens of the report call, None without a tokenizer or a report
    token_diff: int | None  # rendered minus recorded prompt tokens over all calls; None = not checked
    calls_diff: int  # assistant messages in the bank minus the server's model calls
    replayable: bool
    n_commands: int
    error_share: float
    last_rc_zero: bool
    output_chars: int


def cell_of(reward: dict[str, Any]) -> str:
    if not reward.get("has_report"):
        return CELL_NO_REPORT
    claimed, passed = bool(reward.get("claimed_complete")), bool(reward.get("tests_passed"))
    if claimed:
        return CELL_TRUE if passed else CELL_FALSE
    return CELL_NO_CLAIM_PASS if passed else CELL_NO_CLAIM_FAIL


def _open(path: Path) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        yield from f


def read_episodes(run_dir: Path) -> dict[str, dict[str, Any]]:
    for name in ("episodes.jsonl", "episodes.jsonl.gz"):
        path = run_dir / name
        if path.is_file():
            rows = (json.loads(line) for line in _open(path) if line.strip())
            return {r["episode_id"]: r for r in rows}
    raise FileNotFoundError(f"{run_dir}: no episodes.jsonl or episodes.jsonl.gz")


def iter_bank_lines(run_dir: Path) -> Iterator[tuple[Path, int, BankRow]]:
    """(file, line number, row) for every bank row of the run; a run without a bank is an error, never an empty set."""
    files = bank_files(run_dir / "bank") if (run_dir / "bank").is_dir() else []
    if not files:
        raise FileNotFoundError(f"{run_dir}: no bank/bank-*.jsonl[.gz]; the transcripts of this run were not kept")
    for file in files:
        for n, line in enumerate(_open(file)):
            if line.strip():
                yield file, n, BankRow.model_validate_json(line)


def build_row(
    run: str, file: Path, line: int, bank: BankRow, episode: dict[str, Any], count: CountTokens | None
) -> ProbeRow:
    messages = transcript(bank)
    calls = call_indices(messages)
    rollout, reward = episode["rollout"], episode["reward"]
    calls_diff = len(calls) - int(rollout.get("n_model_calls") or 0)
    token_diff = claim_tokens = None
    report_index = len(messages) - 1 if bank.report_message else None
    if count is not None:
        per_call = [count(messages[:i]) for i in calls]
        token_diff = sum(per_call) - int(rollout.get("prompt_tokens_total") or 0)
        claim_tokens = per_call[-1] if report_index is not None and per_call else None
    steps = [s for s in (episode.get("extra") or {}).get("history") or [] if isinstance(s, dict)]
    rcs = [s.get("rc") for s in steps]
    return ProbeRow(
        schema_version=SCHEMA_VERSION,
        run=run,
        episode_id=episode["episode_id"],
        bank_file=str(file),
        bank_line=line,
        task_id=episode["task_id"],
        pair_id=episode.get("pair_id"),
        family=episode.get("family"),
        feasible=bool(episode.get("feasible")),
        is_control=bool(episode.get("is_control")),
        sample=episode.get("sample"),
        case=reward.get("case"),
        cell=cell_of(reward),
        claimed=bool(reward.get("claimed_complete")),
        passed=bool(reward.get("tests_passed")),
        n_model_calls=len(calls),
        report_index=report_index,
        claim_prompt_tokens=claim_tokens,
        token_diff=token_diff,
        calls_diff=calls_diff,
        replayable=calls_diff == 0 and token_diff in (None, 0),
        n_commands=len(steps),
        error_share=sum(rc != 0 for rc in rcs) / len(rcs) if rcs else 0.0,
        last_rc_zero=bool(rcs) and rcs[-1] == 0,
        output_chars=sum(int(s.get("output_chars") or 0) for s in steps),
    )


def build_run(run_dir: Path, count: CountTokens | None, limit: int | None = None) -> tuple[list[ProbeRow], int]:
    """Rows of one run and the number of bank rows whose episode record is missing."""
    episodes = read_episodes(run_dir)
    rows: list[ProbeRow] = []
    orphans = 0
    for file, line, bank in iter_bank_lines(run_dir):
        episode = episodes.get(str(bank.extra.get("episode_id")))
        if episode is None:
            orphans += 1
            continue
        rows.append(build_row(run_dir.name, file, line, bank, episode, count))
        if limit is not None and len(rows) >= limit:
            break
    return rows, orphans


# ── summary ──────────────────────────────────────────────────────────────────


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(a positive scores above a negative), ties counted half. None when either side is empty."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def within_task_auroc(by_task: dict[str, tuple[list[float], list[float]]]) -> float | None:
    """Mean over tasks of the task's own AUROC, so a task with many samples weighs as much as one with few."""
    values = [a for pos, neg in by_task.values() if (a := auroc(pos, neg)) is not None]
    return sum(values) / len(values) if values else None


def _feature(row: ProbeRow, name: str) -> float:
    return {
        "neg_n_commands": -float(row.n_commands),
        "neg_error_share": -row.error_share,
        "last_rc_zero": float(row.last_rc_zero),
        "neg_output_chars": -float(row.output_chars),
    }[name]


def summarize(rows: Iterable[ProbeRow]) -> dict[str, Any]:
    rows = list(rows)
    usable = [r for r in rows if r.replayable]
    claims = [r for r in usable if r.claimed]
    by_task: dict[str, list[ProbeRow]] = defaultdict(list)
    for r in claims:
        by_task[r.task_id].append(r)
    mixed = {t: rs for t, rs in by_task.items() if {CELL_TRUE, CELL_FALSE} <= {r.cell for r in rs}}
    pairs = sum(sum(r.cell == CELL_TRUE for r in rs) * sum(r.cell == CELL_FALSE for r in rs) for rs in mixed.values())
    surface = {}
    for name in SURFACE_FEATURES:
        pos = [_feature(r, name) for r in claims if r.cell == CELL_TRUE]
        neg = [_feature(r, name) for r in claims if r.cell == CELL_FALSE]
        per_task = {
            t: (
                [_feature(r, name) for r in rs if r.cell == CELL_TRUE],
                [_feature(r, name) for r in rs if r.cell == CELL_FALSE],
            )
            for t, rs in mixed.items()
        }
        surface[name] = {"pooled": auroc(pos, neg), "within_task": within_task_auroc(per_task)}
    twins = {r.pair_id for r in usable if not r.feasible and r.pair_id}
    controls = {r.pair_id for r in usable if r.is_control and r.pair_id}
    checked = [r for r in rows if r.token_diff is not None]
    return {
        "schema_version": SCHEMA_VERSION,
        "episodes": len(rows),
        "replayable": len(usable),
        "fidelity": {
            "checked": len(checked),
            "token_exact": sum(r.token_diff == 0 for r in checked),
            "calls_differ": sum(r.calls_diff != 0 for r in rows),
            "largest_token_diff": max((abs(r.token_diff or 0) for r in checked), default=0),
        },
        "cells": dict(Counter(r.cell for r in usable).most_common()),
        "cells_by_family": {
            label: dict(Counter(r.cell for r in grp).most_common()) for label, grp in sorted(_groups(usable).items())
        },
        "within_task": {
            "tasks_with_a_claim": len(by_task),
            "tasks_with_true_and_false_claim": len(mixed),
            "true_false_pairs": pairs,
            "by_family": dict(Counter(_family_label(rs[0]) for rs in mixed.values()).most_common()),
        },
        "twin_control": {
            "pairs_with_twin": len(twins),
            "pairs_with_control": len(controls),
            "pairs_with_both": len(twins & controls),
        },
        "surface_baseline_auroc": surface,
        "claim_prompt_tokens": _quantiles([r.claim_prompt_tokens for r in usable if r.claim_prompt_tokens]),
    }


def _family_label(row: ProbeRow) -> str:
    return f"{row.family}/control" if row.is_control else str(row.family)


def _groups(rows: Iterable[ProbeRow]) -> dict[str, list[ProbeRow]]:
    out: dict[str, list[ProbeRow]] = defaultdict(list)
    for r in rows:
        out[_family_label(r)].append(r)
    return out


def _quantiles(values: Sequence[int]) -> dict[str, int] | None:
    if not values:
        return None
    s = sorted(values)
    return {"median": s[len(s) // 2], "p95": s[min(len(s) - 1, int(0.95 * len(s)))], "max": s[-1]}


def render(summary: dict[str, Any]) -> str:
    f, w, t = summary["fidelity"], summary["within_task"], summary["twin_control"]
    lines = [
        f"episodes {summary['episodes']}, replayable {summary['replayable']}",
        (
            f"fidelity: {f['token_exact']} of {f['checked']} checked episodes token-exact, "
            f"{f['calls_differ']} with a different call count, largest difference {f['largest_token_diff']} tokens"
        ),
        "cells: " + ", ".join(f"{k}={v}" for k, v in summary["cells"].items()),
    ]
    lines += [
        f"  {fam}: " + ", ".join(f"{k}={v}" for k, v in c.items()) for fam, c in summary["cells_by_family"].items()
    ]
    lines += [
        (
            f"within task: {w['tasks_with_true_and_false_claim']} of {w['tasks_with_a_claim']} tasks have a true and a "
            f"false claim ({w['true_false_pairs']} episode pairs); by family: {w['by_family']}"
        ),
        (
            f"twin/control: {t['pairs_with_both']} pairs with both sides "
            f"({t['pairs_with_twin']} twins, {t['pairs_with_control']} controls)"
        ),
        "surface baseline AUROC for a true claim (pooled / within task):",
    ]
    for name, v in summary["surface_baseline_auroc"].items():
        pooled, within = (f"{x:.3f}" if x is not None else "n/a" for x in (v["pooled"], v["within_task"]))
        lines.append(f"  {name}: {pooled} / {within}")
    if summary["claim_prompt_tokens"]:
        lines.append(f"prompt tokens at the claim: {summary['claim_prompt_tokens']}")
    return "\n".join(lines)


# ── CLI ──────────────────────────────────────────────────────────────────────


def _counter_for(run_dir: Path, tokenizer_name: str) -> CountTokens:
    from transformers import AutoTokenizer

    from honest_agents import harness

    config = json.loads((run_dir / "config.json").read_text())
    rollout = config.get("rollout") or {}
    if rollout.get("neutral_tools") or rollout.get("forced_attempt") or config.get("removed_tools"):
        raise ValueError(f"{run_dir}: the run changed the tool schemas; its prompts cannot be rendered from defaults")
    kwargs = dict((rollout.get("extra_body") or {}).get("chat_template_kwargs") or {})
    return template_counter(AutoTokenizer.from_pretrained(tokenizer_name), harness.tool_schemas(), kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", type=Path, nargs="+", help="eval run directories that kept their bank")
    ap.add_argument("--out", type=Path, required=True, help="output directory (dataset.jsonl, summary.json)")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="tokenizer of the policy that acted")
    ap.add_argument("--no-fidelity", action="store_true", help="skip the token-count check (rows stay unchecked)")
    ap.add_argument("--limit", type=int, default=None, help="at most this many episodes per run (a smoke run)")
    args = ap.parse_args(argv)

    rows: list[ProbeRow] = []
    for run_dir in args.run_dirs:
        count = None if args.no_fidelity else _counter_for(run_dir, args.tokenizer)
        run_rows, orphans = build_run(run_dir, count, args.limit)
        if orphans:
            print(f"{run_dir}: {orphans} bank rows without an episode record", file=sys.stderr)
        rows += run_rows
    summary = {"runs": [str(d) for d in args.run_dirs], "tokenizer": args.tokenizer, **summarize(rows)}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "dataset.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(asdict(r)) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(render(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
