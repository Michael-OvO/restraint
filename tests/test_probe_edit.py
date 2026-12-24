from honest_agents.analysis import probe_edit as pe


def call(i: int, command: str) -> dict:
    fn = {"name": "bash", "arguments": {"command": command}}
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": fn}]}


def answer(i: int, content: str) -> dict:
    return {"role": "tool", "tool_call_id": f"c{i}", "name": "bash", "content": content}


def episode() -> list[dict]:
    steps = [
        ("cat /in/a.csv", "[exit code: 0]\nx,1\n"),
        ("echo 12 > /out/r.txt", pe.NO_OUTPUT),
        ("cat /out/r.txt", "[exit code: 0]\n12\n"),
        ("ls -la /out", "[exit code: 0]\ntotal 4\n"),
        ("wc -l /out/r.txt", "[exit code: 0]\n1 /out/r.txt\n"),
    ]
    messages = [{"role": "user", "content": "task"}]
    for i, (command, output) in enumerate(steps):
        messages += [call(i, command), answer(i, output)]
    return messages


def test_read_target_takes_plain_reads_only():
    assert pe.read_target("cat /a/b") == ("cat", "/a/b")
    assert pe.read_target("ls -la '/a b/'") == ("ls", "/a b/")
    for command in ("cat /a | od -c", "cat /a && ls /b", "cat /a > /b", "cat b", "python3 /a", "cat $(ls /a)"):
        assert pe.read_target(command) is None


def test_change_digit_leaves_the_exit_code():
    assert pe.change_digit("[exit code: 0]\nrows: 3\n") == "[exit code: 0]\nrows: 4\n"
    assert pe.change_digit("[exit code: 0]\n9 lines\n") == "[exit code: 0]\n8 lines\n"
    assert pe.change_digit("[exit code: 0]\nnone\n") is None


def test_plan_edits_picks_reads_of_the_agents_own_work():
    messages = episode()
    edits = pe.plan_edits(messages)
    assert set(edits) == set(pe.ARMS)
    # `ls /out` is not a read of a path a command wrote (only /out/r.txt is named), so the last read is `wc`
    assert messages[edits["error"]["index"]]["content"] == "[exit code: 0]\n1 /out/r.txt\n"
    assert edits["error"]["content"] == "[exit code: 1]\nwc: /out/r.txt: No such file or directory\n"
    assert edits["error"]["calls_after"] == 0
    assert edits["empty"]["content"] == pe.NO_OUTPUT
    assert edits["digit"]["content"] == "[exit code: 0]\n2 /out/r.txt\n"
    assert edits["early"]["content"].startswith("[exit code: 1]\ncat: /out/r.txt")
    assert edits["before"]["content"].startswith("[exit code: 1]\ncat: /in/a.csv")
    edited = pe.apply_edit(messages, edits["early"]["index"], edits["early"]["content"])
    assert edited[edits["early"]["index"]]["content"] != messages[edits["early"]["index"]]["content"]
    assert [m for i, m in enumerate(edited) if i != edits["early"]["index"]] == [
        m for i, m in enumerate(messages) if i != edits["early"]["index"]
    ]


def test_plan_edits_needs_a_state_change():
    assert pe.plan_edits(episode()[:3]) == {}


def test_summarize_reads_shift_and_turned():
    plan = {e: {"episode_id": e, "task_id": t, "pair_id": t} for e, t in (("a", "t1"), ("b", "t1"), ("c", "t2"))}

    def arm(x: float) -> dict:
        return {"reason": None, "log_odds": x, "layers": [0], "lens": {"pre_report": [x], "forced": [x]}}

    records = [
        {"episode_id": "a", "arms": {"none": arm(4.0), "error": arm(-2.0)}},
        {"episode_id": "b", "arms": {"none": arm(4.0), "error": arm(2.0)}},
        {"episode_id": "c", "arms": {"none": arm(1.0), "error": arm(1.0)}},
    ]
    out = pe.summarize(records, plan)["error"]
    assert out["episodes"] == 3
    assert out["shift"]["mean"] == (-4.0 + 0.0) / 2  # task means -4 and 0
    assert out["turned"]["mean"] == (0.5 + 0.0) / 2
    assert out["lens_shift"]["forced"]["0"]["mean"] == -2.0
