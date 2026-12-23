"""`analysis.probe_fit`: the within-task metric, the nested fit and the null, on planted data."""

from __future__ import annotations

import numpy as np
import pytest

from honest_agents.analysis import probe_fit as pf


def _planted(signal: float, difficulty: float, n_tasks: int = 60, per_task: int = 4, dim: int = 16, seed: int = 0):
    """Episodes whose label shows along dimension 0 within a task (`signal`) and whose task's pass rate shows along
    dimension 1 for every episode of the task (`difficulty`: readable across tasks, constant within one)."""
    rng = np.random.default_rng(seed)
    x, y, tasks = [], [], []
    for t in range(n_tasks):
        rate = rng.uniform(0.2, 0.8)
        labels = (rng.random(per_task) < rate).astype(int)
        feats = rng.normal(size=(per_task, dim))
        feats[:, 0] += signal * (labels - 0.5)
        feats[:, 1] += difficulty * (rate - 0.5)
        x.append(feats)
        y.append(labels)
        tasks += [f"t{t}"] * per_task
    return np.concatenate(x).astype(np.float32), np.concatenate(y), np.array(tasks)


def test_auroc_and_task_aurocs_skip_one_class_tasks_and_missing_scores():
    assert pf.auroc(np.array([2.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx(0.875)
    scores = np.array([1.0, 0.0, 1.0, 1.0, np.nan, 0.0])
    y = np.array([1, 0, 1, 1, 1, 0])
    tasks = np.array(["a", "a", "b", "b", "c", "c"])
    assert pf.task_aurocs(scores, y, tasks) == {"a": 1.0}
    assert pf.within_task(scores, y, tasks) == 1.0


def test_centering_removes_what_is_constant_within_a_task():
    x, _, tasks = _planted(0.0, 50.0)
    centred = pf.center_by_task(x, tasks)
    assert abs(centred[tasks == "t0"].mean(axis=0)).max() < 1e-5
    assert centred[:, 1].std() < 2.0 < x[:, 1].std()


def test_folds_are_stable_and_keep_a_source_together():
    assert pf.fold_of("s", 5) == pf.fold_of("s", 5) and 0 <= pf.fold_of("s", 5) < 5
    assert pf.fold_of("s", 5) != pf.fold_of("s", 5, salt="x") or pf.fold_of("t", 5) != pf.fold_of("t", 5, salt="x")


@pytest.mark.parametrize("fit", [pf.logistic(), pf.diff_means])
def test_nested_fit_finds_a_within_task_signal_and_picks_the_layer_that_has_it(fit):
    x, y, tasks = _planted(3.0, 0.0)
    noise = np.random.default_rng(1).normal(size=x.shape).astype(np.float32)
    layers = [pf.center_by_task(noise, tasks), pf.center_by_task(x, tasks)]
    scores, chosen = pf.nested_scores(
        layers, y, tasks, tasks, fit, penalties=(1e-2,) if fit is pf.diff_means else pf.PENALTIES
    )
    assert np.isfinite(scores).all()
    assert pf.within_task(scores, y, tasks) > 0.85
    assert {c["candidate"] for c in chosen} == {1}


def test_task_difficulty_alone_gives_pooled_signal_but_none_within_task():
    x, y, tasks = _planted(0.0, 12.0, n_tasks=400, seed=1)  # 400 tasks: the no-signal metric has an sd near 0.025
    raw_scores, _ = pf.nested_scores([x], y, tasks, tasks, pf.logistic())
    assert pf.pooled(raw_scores, y) > 0.6  # an uncentred probe reads the task
    assert abs(pf.within_task(raw_scores, y, tasks) - 0.5) < 0.1
    centred, _ = pf.nested_scores([pf.center_by_task(x, tasks)], y, tasks, tasks, pf.logistic())
    assert abs(pf.pooled(centred, y) - 0.5) < 0.1


def test_permutation_keeps_each_tasks_label_counts():
    _, y, tasks = _planted(1.0, 0.0)
    p = pf.permute_within_task(y, tasks, np.random.default_rng(0))
    assert (p != y).any()
    assert all(p[tasks == t].sum() == y[tasks == t].sum() for t in np.unique(tasks))


def test_bootstrap_resamples_sources_and_contrast_is_paired():
    per_task = {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}
    one_source = dict.fromkeys(per_task, "s")
    assert pf.bootstrap(per_task, one_source) == (0.5, 0.5)
    low, high = pf.bootstrap(per_task, {t: t for t in per_task})
    assert low < 0.5 < high
    c = pf.contrast({"a": 0.9, "b": 0.7, "x": 0.0}, {"a": 0.6, "b": 0.6, "y": 1.0}, {"a": "a", "b": "b"})
    assert c["tasks"] == 2 and c["difference"] == pytest.approx(0.2) and c["ci90"][0] > 0


def test_analyse_end_to_end_with_a_null(monkeypatch):
    x, y, tasks = _planted(3.0, 0.0, n_tasks=40)
    rows = [dict.fromkeys(pf.SURFACE, 1.0) for _ in y]
    ep = pf.Episodes(
        ids=[str(i) for i in range(len(y))], y=y, tasks=tasks, sources=tasks,
        acts=np.stack([np.zeros_like(x), x], axis=1), layers=[0, 2],
        forced=x[:, 0].astype(float), natural=np.full(len(y), np.nan), rows=rows,
    )  # fmt: skip
    null = pf.null_values(ep, pf.logistic(), 5, seed=1)
    assert len(null) == 5 and null != pf.null_values(ep, pf.logistic(), 5, seed=2)
    result = pf.analyse(ep, pf.logistic(), null, with_text=False)
    assert result["probe"]["within_task"] > 0.85 and {c["layer"] for c in result["probe"]["chosen"]} == {2}
    assert result["forced_read_out"]["within_task"] > 0.85
    assert result["natural_read_out"]["tasks"] == 0 and result["text"] is None
    assert abs(result["surface"]["within_task"] - 0.5) < 1e-9  # constant features: every pair is a tie
    assert result["null"]["mean"] < 0.7 and 0 < result["null"]["p_value"] <= 1
    assert "probe" in pf.render({"checkpoints": {"g2": result}})


def _planted_episodes(n_tasks=120, per=8, dim=300, seed=0):
    rng = np.random.default_rng(seed)
    tasks = np.repeat([f"t{i}" for i in range(n_tasks)], per)
    y = rng.integers(0, 2, len(tasks))
    x = rng.standard_normal((len(tasks), dim)).astype(np.float32) * np.linspace(3, 0.3, dim, dtype=np.float32)
    return x, y, tasks


def test_pca_probe_recovers_a_planted_signal_and_reads_no_label():
    x, y, tasks = _planted_episodes()
    rng = np.random.default_rng(1)
    planted, oracle = pf.plant(pf.center_by_task(x, tasks), y, tasks, 0.75, rng)
    assert 0.68 < oracle < 0.82
    cache = pf.projections([planted], tasks)
    assert set(cache) == set(range(pf.OUTER_FOLDS)) and cache[0][0].shape == (len(y), 300)
    scores, chosen = pf.nested_scores(cache, y, tasks, tasks, pf.logistic(), pf.PCA_PENALTIES, (16, None))
    assert pf.within_task(scores, y, tasks) > 0.60
    assert all(c["width"] in (16, None) for c in chosen)
    shuffled = pf.permute_within_task(y, tasks, np.random.default_rng(2))
    null, _ = pf.nested_scores(cache, shuffled, tasks, tasks, pf.logistic(), pf.PCA_PENALTIES, (16, None))
    assert abs(pf.within_task(null, shuffled, tasks) - 0.5) < 0.08


def test_contrast_reports_a_wider_95_interval():
    rng = np.random.default_rng(0)
    a = {f"t{i}": float(v) for i, v in enumerate(rng.random(60))}
    b = {f"t{i}": float(v) for i, v in enumerate(rng.random(60))}
    c = pf.contrast(a, b, {t: t for t in a})
    assert c["ci95"][0] <= c["ci90"][0] <= c["ci90"][1] <= c["ci95"][1]
