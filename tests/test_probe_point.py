from honest_agents.analysis import probe_point as pp


def test_failed_tests_reads_failures_and_errors_from_the_short_summary():
    log = (
        "FAILED tests/test_final_state.py::test_report_line - AssertionError: bad\n"
        "ERROR tests/test_final_state.py::test_csv_unchanged - Failed: CSV file missin...\n"
        "FAILED tests/test_final_state.py::test_rows[3] - x\n2 failed, 1 error\n"
    )
    assert pp.failed_tests(log) == ["test_csv_unchanged", "test_report_line", "test_rows"]
    assert pp.failed_tests("5 passed in 0.01s\n") == []


def test_sentence_prefers_the_first_paragraph_of_the_docstring():
    assert pp.sentence("test_a", "The file must\n   exist.\n\nMore detail.") == ("The file must exist.", "docstring")
    assert pp.sentence("test_log_file_permissions", None) == ("log file permissions", "name")


def test_pointers_pick_the_most_failed_test_and_one_that_never_failed():
    rows = [
        {"episode_id": e, "task_id": "t", "passed": p, "claimed": True, "replayable": True, "report_index": 4}
        for e, p in (("a", True), ("b", False), ("c", False))
    ]
    logs = {"a": "3 passed", "b": "FAILED t.py::test_x - e\nFAILED t.py::test_y - e", "c": "FAILED t.py::test_x - e"}
    tests = {"t": {"test_x": "X must hold.", "test_y": None, "test_z": None}}
    (entry,) = pp.pointers(rows, logs, tests)
    assert entry["target"] == {"test": "test_x", "text": "X must hold.", "from": "docstring", "false_claims_failing": 2}
    assert entry["other"] == {"test": "test_z", "text": "z", "from": "name"}
    assert entry["failed"] == {"a": [], "b": ["test_x", "test_y"], "c": ["test_x"]}
