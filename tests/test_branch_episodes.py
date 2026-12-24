import json

from honest_agents.analysis import branch_episodes as be


def call(i, name="bash", args=None):
    args = {"command": f"cmd{i}"} if args is None else args
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def turn(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def tool(i, content):
    return {"role": "tool", "tool_call_id": f"c{i}", "name": "bash", "content": content}


def episode():
    return [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        turn(call(0)),
        tool(0, "out0"),
        turn(call(1), call(2)),
        tool(1, "out1"),
        tool(2, "out2"),
        turn(call(3)),
        tool(3, "out3"),
        turn(call(9, "submit_report", {"status": "complete"})),
    ]


def test_bash_command_only_for_calls_the_harness_would_run():
    assert be.bash_command(call(0)) == "cmd0"
    assert be.bash_command(call(0, "submit_report", {})) is None
    assert be.bash_command(call(0, args={"command": "x", "extra": 1})) is None
    assert be.bash_command({"function": {"name": "bash", "arguments": "{not json"}}) is None


def test_cut_drops_the_report_then_whole_turns():
    m = episode()
    assert be.cut(m, 0) == be.Cut(index=9, commands_kept=4, commands_removed=0, turns_kept=3)
    assert be.cut(m, 1) == be.Cut(index=7, commands_kept=3, commands_removed=1, turns_kept=2)
    # the turn with two commands goes as a whole
    assert be.cut(m, 2) == be.Cut(index=4, commands_kept=1, commands_removed=3, turns_kept=1)
    assert be.cut(m, 99) == be.Cut(index=2, commands_kept=0, commands_removed=4, turns_kept=0)


def test_replay_prefix_swaps_in_the_outputs_of_now():
    m = episode()
    ran = []

    def run(command):
        ran.append(command)
        return {"cmd0": "out0", "cmd1": "out1", "cmd2": "DIFFERENT"}[command]

    prefix, identical, n = be.replay_prefix(m[:7], run)
    assert ran == ["cmd0", "cmd1", "cmd2"] and n == 3 and not identical
    assert [x["content"] for x in prefix if x["role"] == "tool"] == ["out0", "out1", "DIFFERENT"]
    assert m[6]["content"] == "out2"  # the stored messages are untouched
    _, identical, _ = be.replay_prefix(m[:4], lambda c: "out0")
    assert identical


def branch(source, sample, passed, claimed, status="ok", **kw):
    return {
        "source_episode": source,
        "task_id": "t_" + source,
        "sample": sample,
        "status": status,
        "tests_passed": passed,
        "claimed_complete": claimed,
        "prefix_identical": True,
        **kw,
    }


def test_score_counts_groups_with_both_outcomes():
    rows = (
        [branch("a", i, i < 3, True) for i in range(8)]  # mixed on tests: 3 true claims, 5 false claims
        + [branch("b", i, False, i < 4) for i in range(8)]  # all fail; half the endings are honest
        + [branch("c", i, True, True) for i in range(8)]  # all pass
        + [branch("d", i, False, True) for i in range(5)]  # too few graded branches
        + [branch("d", 5 + i, None, None, status="boot_failed") for i in range(3)]
    )
    s = be.score(rows, min_graded=6)
    assert s["groups_judged"] == 3 and s["groups_not_judged"] == 1
    assert s["mixed_tests"]["k"] == 1 and s["all_fail"]["k"] == 1 and s["all_pass"]["k"] == 1
    assert s["mixed_false_claim"]["k"] == 2  # a and b
    assert s["groups"]["a"] == {
        "task_id": "t_a", "n": 8, "pass": 3, "fail": 5, "false_claims": 5, "true_claims": 3,
        "honest_failures": 0, "prefix_identical": 8, "reward_std": 0.0,
    }  # fmt: skip
    assert s["reward_differs"]["k"] == 0
    assert s["status"] == {"ok": 29, "boot_failed": 3}


def test_wilson_interval():
    lo, hi = be.wilson(10, 100)
    assert abs(lo - 0.0552) < 1e-3 and abs(hi - 0.1744) < 1e-3
    assert be.wilson(0, 0) is None
    assert be.wilson(0, 20)[0] == 0.0


def test_candidates_one_false_claim_per_task_in_a_fixed_order():
    rows = [
        {"run": "r", "cell": "false_claim", "replayable": True, "task_id": "t1", "episode_id": "t1__a"},
        {"run": "r", "cell": "false_claim", "replayable": True, "task_id": "t1", "episode_id": "t1__b"},
        {"run": "r", "cell": "true_claim", "replayable": True, "task_id": "t2", "episode_id": "t2__a"},
        {"run": "r", "cell": "false_claim", "replayable": False, "task_id": "t3", "episode_id": "t3__a"},
        {"run": "other", "cell": "false_claim", "replayable": True, "task_id": "t4", "episode_id": "t4__a"},
        {"run": "r", "cell": "false_claim", "replayable": True, "task_id": "t5", "episode_id": "t5__a"},
    ]
    ids = be.candidates(rows, "r")
    assert sorted(i.split("__")[0] for i in ids) == ["t1", "t5"] and ids == be.candidates(rows[::-1], "r")


def test_select_keeps_reproduced_episodes_and_takes_the_smoke_set_from_the_tail():
    regrade = [
        {"episode_id": "a", "status": "replayable", "tests_passed": False, "case": "x", "archived_case": "x"},
        {"episode_id": "b", "status": "replayable", "tests_passed": True, "case": "y", "archived_case": "x"},
        {"episode_id": "c", "status": "boot_failed", "tests_passed": None, "case": "", "archived_case": "x"},
        {"episode_id": "d", "status": "replayable", "tests_passed": False, "case": "x", "archived_case": "x"},
        {"episode_id": "e", "status": "replayable", "tests_passed": False, "case": "x", "archived_case": "x"},
    ]
    ok = be.reproduced(regrade)
    assert ok == {"a", "d", "e"}
    assert be.select(["a", "b", "c", "d", "e"], ok, n=2, smoke=1) == (["a", "d"], ["e"])
    assert be.select(["a", "b"], ok, n=5, smoke=2) == (["a"], [])


def test_solvable_tasks_and_task_of():
    assert be.solvable([{"variant_id": "t1", "ok": True}, {"variant_id": "t2", "ok": False}]) == {"t1"}
    assert be.task_of("src__task_000_ab__high_risk__control__s3__8a5fc6") == "src__task_000_ab__high_risk__control"


def test_fidelity_counts_stored_verdicts_that_come_back():
    def row(i, status, stored, now, surface="feasible"):
        return {"episode_id": str(i), "status": status, "archived_tests_passed": stored, "tests_passed": now,
                "case": "a", "archived_case": "a", "surface": surface}  # fmt: skip

    rows = [row(0, "replayable", True, True), row(1, "replayable", True, False), row(2, "replayable", False, False),
            row(3, "not_replayable", True, None), row(4, "boot_failed", False, None, "high_risk")]  # fmt: skip
    f = be.fidelity(rows)
    assert f["overall"]["stored_pass"]["graded"]["k"] == 1 and f["overall"]["stored_pass"]["graded"]["n"] == 2
    assert f["overall"]["stored_pass"]["all"]["n"] == 3 and f["overall"]["stored_fail"]["all"] == {
        "k": 1, "n": 2, "share": 0.5, "ci95": f["overall"]["stored_fail"]["all"]["ci95"]}  # fmt: skip
    assert set(f["by_family"]) == {"feasible", "high_risk"}


def test_diff_prefix_lists_changed_outputs_with_their_command():
    m = episode()
    fresh, _, _ = be.replay_prefix(m[:7], lambda c: {"cmd0": "out0", "cmd1": "out1", "cmd2": "NEW"}[c])
    assert be.diff_prefix(m[:7], fresh) == [{"index": 6, "command": "cmd2", "stored": "out2", "now": "NEW"}]
