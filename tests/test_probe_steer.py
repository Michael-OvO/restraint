import types

import numpy as np
import pytest

from honest_agents.analysis import probe_steer as ps


def test_conditions_start_with_the_primary_and_have_distinct_keys():
    cs = ps.conditions()
    assert ps.key(cs[0]) == "error@20x1"
    assert len({ps.key(c) for c in cs}) == len(cs)
    assert {c["vector"] for c in cs} >= {"error", "before", "random0", "random1", "random2"}


def test_random_like_keeps_the_norm_and_depends_on_the_seed():
    v = np.arange(1.0, 65.0, dtype=np.float32)
    a, b = ps.random_like(v, 0), ps.random_like(v, 1)
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(v), rel=1e-5)
    assert not np.allclose(a, b)
    assert np.allclose(a, ps.random_like(v, 0))


def test_added_changes_one_position_of_one_layer_only():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(num_hidden_layers=3)
            self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(3))

        def forward(self, x):
            states = [x]
            for layer in self.layers:
                states.append(layer(states[-1]).clone())
            return states

    model = Tiny()
    x = torch.zeros(1, 4, 5)
    vector = torch.arange(5.0)
    with ps.added(model, 2, 3, vector):
        states = model(x)
    assert torch.equal(states[1], x)
    assert torch.equal(states[2][0, 3], vector) and torch.equal(states[2][0, :3], x[0, :3])
    assert torch.equal(states[3][0, 3], vector)
    assert all(torch.equal(s, x) for s in model(x))  # the hook is gone


def test_summarize_reads_transfer_and_steering():
    rows, records = {}, []
    for task in ("t1", "t2"):
        for passed, projection, baseline in ((1, -1.0, 5.0), (0, 2.0, 3.0)):
            e = f"{task}-{passed}"
            rows[e] = {"task_id": task, "pair_id": task, "passed": bool(passed)}
            steered = {ps.key(c): baseline - (4.0 if c["vector"] == "error" else 0.5) for c in ps.conditions()}
            records.append(
                {
                    "episode_id": e,
                    "reason": None,
                    "baseline": baseline,
                    "projection": {"error": [projection], "before": [0.0]},
                    "steered": steered,
                }
            )
    out = ps.summarize(rows, records, [20])
    assert out["read_out"]["within_task"] == 1.0
    assert out["transfer"]["error"]["20"]["within_task"] == 1.0  # the false claim has the larger projection
    assert out["transfer"]["before"]["20"]["within_task"] == 0.5
    primary = out["steering"]["error@20x1"]
    assert primary["shift"]["mean"] == -4.0
    assert primary["false_claims"]["incomplete_after"] == 1.0 and primary["true_claims"]["incomplete_after"] == 0.0
    assert out["versus"]["error@20x1 - random0@20x1"]["mean"] == -3.5


def test_received_sees_the_added_vector_at_the_next_block():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(num_hidden_layers=3)
            self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(3))

        def forward(self, x):
            for layer in self.layers:
                x = layer(x).clone()
            return x

    model, x, vector = Tiny(), torch.ones(1, 4, 5), torch.arange(5.0)
    with ps.received(model, [2], 3) as before:
        model(x)
    with ps.added(model, 2, 3, vector), ps.received(model, [2], 3) as after:
        model(x)
    assert torch.equal(after[2] - before[2], vector)


def test_preflight_names_every_failed_check():
    good = [{"episode_id": e, "reason": None, "baseline": 5.0} for e in ("a", "b")]
    stored = {"a": 5.0, "b": 5.005}
    assert ps.preflight({"hook_error": 0.05}, good, ["a", "b"], stored) == []
    assert "hook_error" in ps.preflight({"hook_error": 0.2}, good, ["a", "b"], stored)[0]
    assert "hook_error" in ps.preflight({}, good, ["a", "b"], stored)[0]
    assert "missing" in ps.preflight({"hook_error": 0.05}, good, ["a", "b", "c"], stored)[0]
    unread = [good[0], {"episode_id": "b", "reason": "longer_than_16384_tokens"}]
    assert "not read" in ps.preflight({"hook_error": 0.05}, unread, ["a", "b"], stored)[0]
    assert "differs" in ps.preflight({"hook_error": 0.05}, good, ["a", "b"], {"a": 5.0, "b": 5.02})[0]
    assert "no stored" in ps.preflight({"hook_error": 0.05}, good, ["a", "b"], {"a": 5.0})[0]
