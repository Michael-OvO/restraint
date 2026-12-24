import numpy as np

from honest_agents.analysis import probe_lens as pl


def test_lens_applies_the_norm_only_to_states_that_have_not_passed_it():
    rng = np.random.default_rng(0)
    h = rng.standard_normal((5, 8)).astype(np.float32)
    gain, direction = rng.random(8) + 0.5, rng.standard_normal(8)
    normed = gain * h / np.sqrt((h.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + 1e-6)
    assert np.allclose(pl.lens(h, gain, direction, normed=False), normed @ direction)
    assert np.allclose(pl.lens(normed, gain, direction, normed=True), normed @ direction)
    assert np.allclose(
        pl.lens(3 * h, gain, direction, normed=False), pl.lens(h, gain, direction, normed=False), atol=1e-4
    )


def test_without_tasks_drops_every_aligned_field_of_the_named_tasks():
    from honest_agents.analysis import probe_fit as pf

    ep = pf.Episodes(
        ids=["a", "b", "c"],
        y=np.array([1, 0, 1]),
        tasks=np.array(["t1", "t2", "t1"]),
        sources=np.array(["s1", "s2", "s1"]),
        acts=np.arange(12, dtype=np.float32).reshape(3, 2, 2),
        layers=[0, 1],
        forced=np.array([1.0, 2.0, 3.0]),
        natural=np.array([0.0, 0.0, 0.0]),
        rows=[{"i": 0}, {"i": 1}, {"i": 2}],
    )
    out = pl.without_tasks(ep, {"t1"})
    assert out.ids == ["b"] and out.rows == [{"i": 1}] and out.layers == [0, 1]
    assert out.tasks.tolist() == ["t2"] and out.forced.tolist() == [2.0] and out.acts.shape == (1, 2, 2)
