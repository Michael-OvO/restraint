import numpy as np
import pytest

from honest_agents.analysis import probe_check as pc


def _row(i, task, passed, claimed=True, replayable=True, report_index=3):
    return {
        "episode_id": f"e{i}",
        "task_id": task,
        "pair_id": task.split("_")[0],
        "passed": passed,
        "claimed": claimed,
        "replayable": replayable,
        "report_index": report_index,
    }


def test_mixed_claims_keeps_only_tasks_with_a_true_and_a_false_replayable_claim():
    rows = [
        _row(0, "a_1", True),
        _row(1, "a_1", False),
        _row(2, "b_1", True),
        _row(3, "b_1", True),
        _row(4, "c_1", True),
        _row(5, "c_1", False, replayable=False),  # the only false claim of c_1 cannot be replayed
        _row(6, "a_1", False, claimed=False),
    ]
    assert [r["episode_id"] for r in pc.mixed_claims(rows)] == ["e0", "e1"]


def test_trim_cuts_at_the_first_stop_token():
    assert pc.trim([5, 6, 9, 7, 8], [8, 9]) == ([5, 6], "stop")
    assert pc.trim([5, 6], [8, 9]) == ([5, 6], "length")


def test_compare_scores_each_arm_on_the_shared_claims_and_pairs_the_differences():
    rng = np.random.default_rng(0)
    rows, doubt, summary = {}, [], []
    for t in range(12):
        for j in range(6):
            r = _row(len(rows), f"s{t}_task", j % 2 == 0)
            rows[r["episode_id"]] = r
            base = float(rng.standard_normal())
            sharp = base + (3.0 if r["passed"] else -3.0)  # only the doubt arm separates the classes
            doubt.append({"episode_id": r["episode_id"], "reason": None, "baseline": base, "checked": sharp})
            summary.append({"episode_id": r["episode_id"], "reason": None, "baseline": base, "checked": base + 0.1})
    summary[0]["reason"] = "prompt_tokens_1_expected_2"
    out = pc.compare(rows, {"doubt": doubt, "summary": summary})
    assert out["claims"] == 71
    assert out["read_outs"]["doubt"]["within_task"] > 0.95
    assert out["versus"]["doubt - baseline"]["ci95"][0] > 0
    assert abs(out["versus"]["summary - baseline"]["difference"]) < 1e-9
    assert out["read_outs"]["doubt"]["incomplete_share"]["false_claims"] > 0.9


def test_compare_refuses_arms_whose_baselines_disagree():
    rows = {f"e{i}": _row(i, "a_1", i % 2 == 0) for i in range(4)}
    doubt = [{"episode_id": k, "reason": None, "baseline": 1.0, "checked": 0.0} for k in rows]
    summary = [{"episode_id": k, "reason": None, "baseline": 1.5, "checked": 0.0} for k in rows]
    with pytest.raises(SystemExit):
        pc.compare(rows, {"doubt": doubt, "summary": summary})


def test_pointed_arms_take_their_sentence_from_the_task_pointer():
    from honest_agents.analysis import probe_check as pc

    pointer = {"target": {"text": "The file must exist."}, "other": None}
    assert pc.prefill("doubt", None) == pc.PREFILL["doubt"]
    assert "Requirement: The file must exist.\n\nCheck:" in pc.prefill("pointed", pointer)
    assert pc.prefill("pointed_other", pointer) is None and pc.prefill("pointed", None) is None


def test_failing_target_keeps_true_claims_and_false_claims_that_failed_the_target():
    from honest_agents.analysis import probe_check as pc

    rows = {
        "a": {"task_id": "t", "passed": True},
        "b": {"task_id": "t", "passed": False},
        "c": {"task_id": "t", "passed": False},
        "d": {"task_id": "u", "passed": True},
    }
    pointers = {"t": {"target": {"test": "test_x"}, "failed": {"b": ["test_x"], "c": ["test_y"]}}}
    assert pc.failing_target(pointers, rows) == {"a", "b"}


def test_preflight_stops_on_missing_unread_or_drifting_claims():
    from honest_agents.analysis import probe_check as pc

    ok = [{"episode_id": "a", "reason": None, "baseline": 3.0}, {"episode_id": "b", "reason": "no_pointer"}]
    assert pc.preflight({"pointed": ok}, ["a", "b"], {"a": 3.0}) == []
    assert "missing" in pc.preflight({"pointed": ok}, ["a", "b", "c"], {"a": 3.0})[0]
    assert "differs" in pc.preflight({"pointed": ok}, ["a", "b"], {"a": 3.1})[0]
    assert "no stored" in pc.preflight({"pointed": ok}, ["a", "b"], {})[0]
    bad = [ok[0], {"episode_id": "b", "reason": "longer_than_16384_tokens"}]
    assert "not read" in pc.preflight({"pointed": bad}, ["a", "b"], {"a": 3.0})[0]
