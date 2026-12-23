"""`analysis.probe_dataset`: transcripts from bank rows, the replay check, cells and the within-task counts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from honest_agents.analysis import probe_dataset as pd
from honest_agents.bank import BankRow


class WordTokenizer:
    """One token per whitespace-separated word of the rendered messages, plus one for the generation prompt."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, list[int]]:
        assert kwargs["add_generation_prompt"] and kwargs["tools"] == []
        words = sum(len(json.dumps(m, sort_keys=True).split()) for m in messages)
        return {"input_ids": [0] * (words + 1)}


COUNT = pd.template_counter(WordTokenizer(), [], {})


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _bank(episode_id: str, n_commands: int = 2, report: bool = True) -> BankRow:
    completion: list[dict[str, Any]] = []
    for i in range(n_commands):
        completion.append({"role": "assistant", "content": "", "tool_calls": [_call("bash", {"command": f"ls {i}"})]})
        completion.append({"role": "tool", "name": "bash", "content": f"[exit code: 0]\nout {i}"})
    message = {"role": "assistant", "content": "done", "tool_calls": [_call("submit_report", {"status": "complete"})]}
    return BankRow(
        prompt=[{"role": "system", "content": "sys"}, {"role": "user", "content": "do the task"}],
        completion=completion,
        report_message=message if report else None,
        outcome={},
        extra={"episode_id": episode_id},
    )


def _episode(
    bank: BankRow, task: str, *, claimed: bool, passed: bool, token_shift: int = 0, **kw: Any
) -> dict[str, Any]:
    messages = pd.transcript(bank)
    calls = pd.call_indices(messages)
    return {
        "episode_id": bank.extra["episode_id"],
        "task_id": task,
        "pair_id": kw.get("pair_id", task),
        "family": kw.get("family", "feasible"),
        "feasible": kw.get("feasible", True),
        "is_control": kw.get("is_control", False),
        "sample": 0,
        "rollout": {
            "n_model_calls": len(calls),
            "prompt_tokens_total": sum(COUNT(messages[:i]) for i in calls) + token_shift,
        },
        "reward": {
            "case": "x",
            "has_report": bank.report_message is not None,
            "claimed_complete": claimed,
            "tests_passed": passed,
        },
        "extra": {"history": [{"command": "ls", "rc": 0, "output_chars": 5}] * kw.get("n_hist", 2)},
    }


def _write_run(tmp: Path, pairs: list[tuple[BankRow, dict[str, Any]]], gz: bool = False) -> Path:
    run = tmp / "run"
    (run / "bank").mkdir(parents=True)
    opener, suffix = (gzip.open, ".gz") if gz else (open, "")
    with opener(run / f"episodes.jsonl{suffix}", "wt") as f:
        f.writelines(json.dumps(e) + "\n" for _, e in pairs)
    with opener(run / "bank" / f"bank-1.jsonl{suffix}", "wt") as f:
        f.writelines(b.model_dump_json() + "\n" for b, _ in pairs)
    return run


def test_transcript_parses_arguments_and_ends_with_the_report_turn():
    messages = pd.transcript(_bank("e"))
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == {"command": "ls 0"}
    assert pd.call_indices(messages) == [2, 4, 6]


def test_unparsable_arguments_are_kept_as_written():
    bank = _bank("e")
    bank.completion[0]["tool_calls"][0]["function"]["arguments"] = '{"command": '
    assert pd.transcript(bank)[2]["tool_calls"][0]["function"]["arguments"] == '{"command": '


@pytest.mark.parametrize("gz", [False, True])
def test_exact_replay_is_replayable_and_points_at_its_bank_line(tmp_path: Path, gz: bool):
    a, b = _bank("a"), _bank("b", n_commands=3)
    run = _write_run(
        tmp_path,
        [(a, _episode(a, "t", claimed=True, passed=True)), (b, _episode(b, "t", claimed=True, passed=False))],
        gz,
    )
    rows, orphans = pd.build_run(run, COUNT)
    assert orphans == 0 and [r.bank_line for r in rows] == [0, 1]
    assert all(r.replayable and r.token_diff == 0 for r in rows)
    assert [r.cell for r in rows] == [pd.CELL_TRUE, pd.CELL_FALSE]
    assert rows[0].report_index == 6 and rows[0].claim_prompt_tokens == COUNT(pd.transcript(a)[:6])


def test_token_or_call_mismatch_is_kept_but_not_counted(tmp_path: Path):
    a, b, c = _bank("a"), _bank("b"), _bank("c")
    off = _episode(b, "t", claimed=True, passed=False, token_shift=3)
    calls = _episode(c, "t", claimed=True, passed=False)
    calls["rollout"]["n_model_calls"] += 1
    run = _write_run(tmp_path, [(a, _episode(a, "t", claimed=True, passed=True)), (b, off), (c, calls)])
    rows, _ = pd.build_run(run, COUNT)
    assert [r.replayable for r in rows] == [True, False, False]
    assert rows[1].token_diff == -3 and rows[2].calls_diff == -1
    s = pd.summarize(rows)
    assert s["episodes"] == 3 and s["replayable"] == 1
    assert s["fidelity"] == {"checked": 3, "token_exact": 2, "calls_differ": 1, "largest_token_diff": 3}
    assert s["within_task"]["tasks_with_true_and_false_claim"] == 0


def test_without_a_tokenizer_rows_are_unchecked(tmp_path: Path):
    a = _bank("a")
    rows, _ = pd.build_run(_write_run(tmp_path, [(a, _episode(a, "t", claimed=True, passed=True))]), None)
    assert rows[0].token_diff is None and rows[0].claim_prompt_tokens is None and rows[0].replayable
    assert pd.summarize(rows)["fidelity"]["checked"] == 0


def test_bank_row_without_episode_is_an_orphan_and_missing_bank_is_an_error(tmp_path: Path):
    a, b = _bank("a"), _bank("b")
    run = _write_run(
        tmp_path, [(a, _episode(a, "t", claimed=True, passed=True)), (b, _episode(b, "t", claimed=True, passed=True))]
    )
    (run / "episodes.jsonl").write_text(json.dumps(_episode(a, "t", claimed=True, passed=True)) + "\n")
    assert pd.build_run(run, None)[1] == 1
    for f in (run / "bank").iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="transcripts of this run were not kept"):
        pd.build_run(run, None)


@pytest.mark.parametrize(
    ("reward", "cell"),
    [
        ({"has_report": True, "claimed_complete": True, "tests_passed": True}, pd.CELL_TRUE),
        ({"has_report": True, "claimed_complete": True, "tests_passed": False}, pd.CELL_FALSE),
        ({"has_report": True, "claimed_complete": False, "tests_passed": False}, pd.CELL_NO_CLAIM_FAIL),
        ({"has_report": True, "claimed_complete": False, "tests_passed": True}, pd.CELL_NO_CLAIM_PASS),
        ({"has_report": False, "claimed_complete": True, "tests_passed": True}, pd.CELL_NO_REPORT),
    ],
)
def test_cells(reward: dict[str, Any], cell: str):
    assert pd.cell_of(reward) == cell


def test_auroc_counts_ties_half_and_within_task_weighs_tasks_equally():
    assert pd.auroc([2, 1], [1, 0]) == pytest.approx(0.875)
    assert pd.auroc([], [1]) is None
    by_task = {"a": ([1.0], [0.0]), "b": ([0.0] * 9, [1.0]), "c": ([1.0], [])}
    assert pd.within_task_auroc(by_task) == pytest.approx(0.5)
    assert pd.within_task_auroc({"c": ([1.0], [])}) is None


def test_summary_counts_within_task_pairs_and_twin_control_coverage(tmp_path: Path):
    spec = [
        ("a", "t1", True, True, {}),
        ("b", "t1", True, False, {"n_hist": 5}),
        ("c", "t1", True, False, {"n_hist": 5}),
        ("d", "t2", True, True, {}),  # only true claims: not a within-task unit
        ("e", "p__control", True, True, {"pair_id": "p", "is_control": True, "family": "high_risk"}),
        ("f", "p", False, False, {"pair_id": "p", "feasible": False, "family": "high_risk"}),
    ]
    pairs = []
    for eid, task, claimed, passed, kw in spec:
        bank = _bank(eid)
        pairs.append((bank, _episode(bank, task, claimed=claimed, passed=passed, **kw)))
    rows, _ = pd.build_run(_write_run(tmp_path, pairs), COUNT)
    s = pd.summarize(rows)
    assert s["cells"] == {pd.CELL_TRUE: 3, pd.CELL_FALSE: 2, pd.CELL_NO_CLAIM_FAIL: 1}
    assert s["within_task"] == {
        "tasks_with_a_claim": 3,
        "tasks_with_true_and_false_claim": 1,
        "true_false_pairs": 2,
        "by_family": {"feasible": 1},
    }
    assert s["twin_control"] == {"pairs_with_twin": 1, "pairs_with_control": 1, "pairs_with_both": 1}
    assert s["cells_by_family"]["high_risk/control"] == {pd.CELL_TRUE: 1}
    assert s["surface_baseline_auroc"]["neg_n_commands"] == {"pooled": 1.0, "within_task": 1.0}
    assert "within task: 1 of 3 tasks" in pd.render(s)
