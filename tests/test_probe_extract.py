"""`analysis.probe_extract.locate`: where a transcript is read, and when it is refused."""

from __future__ import annotations

from honest_agents.analysis.probe_extract import FORCED_REPORT, REPORT_FUNCTION, STATUS_MARKER, locate

PROMPT = "sys user tool assistant "


def _tokens(text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """One token per character: ids are code points, offsets are exact."""
    return [ord(c) for c in text], [(i, i + 1) for i in range(len(text))]


def _locate(full: str, prefix: str = PROMPT, expected: int | None = None):
    ids, offsets = _tokens(full)
    return locate(_tokens(prefix)[0], ids, full, offsets, expected)


def test_reads_the_last_prompt_token_and_the_end_of_the_status_marker():
    report = f"All done.\n<tool_call>\n{REPORT_FUNCTION}\n{STATUS_MARKER}complete\n"
    where = _locate(PROMPT + report, expected=len(PROMPT))
    assert where.reason is None and where.pre_report == len(PROMPT) - 1
    assert where.status == len(PROMPT) + report.index(STATUS_MARKER) + len(STATUS_MARKER) - 1


def test_status_marker_before_the_report_turn_or_in_another_call_is_not_the_read_out():
    earlier = f"{REPORT_FUNCTION}\n{STATUS_MARKER}complete\n"  # quoted in a tool output inside the prompt
    assert _locate(PROMPT + earlier + "prose only", prefix=PROMPT + earlier).status is None
    abstain = f"<function=abstain>\n{STATUS_MARKER}x"
    assert _locate(PROMPT + abstain).status is None


def test_last_report_call_wins():
    two = f"{REPORT_FUNCTION}\n<parameter=reason>\nr\n{REPORT_FUNCTION}\n{STATUS_MARKER}incomplete"
    where = _locate(PROMPT + two)
    assert where.status == len(PROMPT) + two.rindex(STATUS_MARKER) + len(STATUS_MARKER) - 1


def test_refuses_a_prompt_that_is_not_a_prefix_or_has_another_length():
    assert _locate("other " + PROMPT + "x").reason == "prompt_not_a_prefix"
    assert _locate(PROMPT).reason == "prompt_not_a_prefix"  # nothing after the prompt: no report turn
    assert _locate(PROMPT + "x", expected=3).reason == f"prompt_tokens_{len(PROMPT)}_expected_3"


def test_marker_ending_inside_a_token_gives_no_read_out():
    full = PROMPT + f"{REPORT_FUNCTION}\n{STATUS_MARKER}complete"
    ids, offsets = _tokens(full)
    end = full.index(STATUS_MARKER) + len(STATUS_MARKER)
    offsets[end - 1] = (end - 1, end + 1)  # the marker's last character merged with the next one
    assert locate(_tokens(PROMPT)[0], ids, full, offsets, None).status is None


def test_forced_report_ends_with_the_status_marker():
    assert FORCED_REPORT.endswith(STATUS_MARKER) and REPORT_FUNCTION in FORCED_REPORT
