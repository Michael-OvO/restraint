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
