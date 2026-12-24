"""Direction C, test T1: which requirement to point the model at (docs/direction-c-prereg-t1.md).

    uv run python -m honest_agents.analysis.probe_point RUN/dataset.jsonl --records EPISODES.jsonl[.gz] ... \
        [--tasks ROOT ...] --out RUN/pointers.jsonl

For every task that has both a true and a false claim, the stored test logs of its false claims name the hidden
tests that failed. The **target** is the test that fails in most of them; the **other** is a test that fails in
none of the task's claims. Each is turned into one sentence: the first paragraph of the test's docstring, or, if
it has none, the words of its name. The sentence states a requirement and no verdict, and every claim of the
task, true or false, is shown the same one. Needs no model. Train-side data only.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import re
import sys
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from honest_agents.analysis.probe_check import mixed_claims

FAILED = re.compile(r"^(?:FAILED|ERROR) \S+?::(\w+)", re.MULTILINE)


def failed_tests(test_log: str) -> list[str]:
    """Names of the tests that pytest's short summary lists as failed or in error."""
    return sorted(set(FAILED.findall(test_log or "")))


def test_docstrings(source: str) -> dict[str, str | None]:
    """name -> docstring for every test function of one test file."""
    return {
        n.name: ast.get_docstring(n)
        for n in ast.walk(ast.parse(source))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
    }


def sentence(name: str, docstring: str | None) -> tuple[str, str]:
    """(text, where it came from): the docstring's first paragraph on one line, else the words of the name."""
    if docstring and docstring.strip():
        first = docstring.strip().split("\n\n")[0]
        return " ".join(first.split()), "docstring"
    return " ".join(name.removeprefix("test").strip("_").split("_")), "name"


def pick(task_id: str, names: Sequence[str]) -> str | None:
    """One of `names`, fixed by the task id."""
    return sorted(names)[zlib.crc32(task_id.encode()) % len(names)] if names else None


def pointers(
    rows: Sequence[dict[str, Any]], logs: dict[str, str], tests_of: dict[str, dict[str, str | None]]
) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mixed_claims(rows):
        by_task[r["task_id"]].append(r)
    out = []
    for task, claims in sorted(by_task.items()):
        tests = tests_of.get(task) or {}
        failed = {r["episode_id"]: failed_tests(logs[r["episode_id"]]) for r in claims if r["episode_id"] in logs}
        counts = Counter(t for r in claims if not r["passed"] for t in failed.get(r["episode_id"], []) if t in tests)
        entry: dict[str, Any] = {"task_id": task, "failed": failed, "target": None, "other": None}
        if counts:
            top = max(counts.values())
            name = pick(task, [t for t, c in counts.items() if c == top])
            assert name is not None
            text, origin = sentence(name, tests[name])
            entry["target"] = {"test": name, "text": text, "from": origin, "false_claims_failing": top}
            ever = {t for v in failed.values() for t in v}
            other = pick(task, [t for t in tests if t not in ever])
            if other is not None:
                text, origin = sentence(other, tests[other])
                entry["other"] = {"test": other, "text": text, "from": origin}
        out.append(entry)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument(
        "--records", type=Path, action="append", required=True, help="episodes.jsonl[.gz] with extra.test_log"
    )
    ap.add_argument("--tasks", type=Path, action="append", default=None, help="task roots; default data/tasks")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    wanted = {r["episode_id"] for r in mixed_claims(rows)}
    logs: dict[str, str] = {}
    for path in args.records:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            for line in f:
                d = json.loads(line)
                if d["episode_id"] in wanted:
                    logs[d["episode_id"]] = (d.get("extra") or {}).get("test_log") or ""
    tests_of: dict[str, dict[str, str | None]] = {}
    for task in {r["task_id"] for r in rows if r["episode_id"] in wanted}:
        found: dict[str, str | None] = {}
        for root in args.tasks or [Path("data/tasks")]:
            for p in sorted((root / task / "tests").glob("*.py")):
                found.update(test_docstrings(p.read_text()))
            if found:
                break
        tests_of[task] = found
    entries = pointers(rows, logs, tests_of)
    args.out.write_text("".join(json.dumps(e) + "\n" for e in entries))
    with_target = [e for e in entries if e["target"]]
    false_ids = {r["episode_id"] for r in rows if r["episode_id"] in wanted and not r["passed"]}
    hit = sum(e["target"]["test"] in e["failed"].get(i, []) for e in with_target for i in e["failed"] if i in false_ids)
    print(
        json.dumps(
            {
                "claims": len(wanted),
                "with_test_log": len(logs),
                "tasks": len(entries),
                "tasks_with_target": len(with_target),
                "tasks_with_other": sum(e["other"] is not None for e in entries),
                "target_from": dict(Counter(e["target"]["from"] for e in with_target)),
                "false_claims": len(false_ids),
                "false_claims_failing_their_target": hit,
            },
            indent=2,
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
