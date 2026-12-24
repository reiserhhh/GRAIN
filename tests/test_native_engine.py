"""Differential tests: public Python calls, including lineage, not just kernel timing."""

import pickle

import numpy as np
import pandas as pd
import pytest
from grain_core.byte_evidence import byte_return_profile
from grain_core.factor_discovery import _pooled_path_descriptors
from grain_core.liquid_instrument import _distances, call
from grain_core.measurement import (
    Panel,
    combine,
    estimate_many,
    fit_reference,
    liquid_step,
)
from grain_core.ml_prepare import encode_batch
from grain_core.open_cohort import decompose_open_cohort_panel
from grain_core.riccati_mobius import ConstrainedRiccatiCell

from examples.benchmark_native import compare
from examples.measurement_study import simulated
from grain_core import native, suica


@pytest.fixture
def rust():
    pytest.importorskip("grain_native")
    with native.use_engine("rust"):
        yield native.engine()


def same(fn, atol=1e-10):
    with native.use_engine("python"):
        wanted = fn()
    with native.use_engine("rust"):
        got = fn()
    compare(wanted, got, atol)


@pytest.mark.parametrize("span", [9, 1000000])
def test_group_codes_and_first_rows(rust, span):
    from grain_core.measurement.panel import codes

    rng = np.random.default_rng(971)
    cols = (rng.integers(0, span, 500)[::-2], rng.choice([0, 2, 3], 250))
    _, first, expected = np.unique(
        np.column_stack(cols), axis=0, return_inverse=True, return_index=True
    )
    for mode in ("python", "rust"):
        with native.use_engine(mode):
            got, rows = codes(*cols, return_first=True)
            np.testing.assert_array_equal(rows, first)
            np.testing.assert_array_equal(got, expected.ravel())
            np.testing.assert_array_equal(codes(*cols), got)


def test_native_group_bounds_and_order(rust):
    for key, span in [(-1, 3), (3, 3), (1, 10**9)]:
        with pytest.raises(ValueError):
            rust.dense_groups(np.array([key], np.int64), span, True)
    for high in (2, np.iinfo(np.int64).max):
        p = np.array([high, 0, high, high, 0, high], np.int64)
        t = np.array([1, 0, 1, 1, 1, 0], np.int64)
        e = np.array([0, 1, 0, 0, 0, 0], np.int64)
        x = np.array([1e20, 6.0, -1e20, 3.0, 4.0, 5.0])[:, None]
        means, first, n = rust.cells(x, p, t, e, np.zeros((2, 1)))
        np.testing.assert_array_equal(first, [1, 4, 5, 0])
        np.testing.assert_array_equal(n, [1, 1, 1, 3])
        np.testing.assert_array_equal(means[:, 0], [6, 4, 5, 1])


def test_dispatch(monkeypatch):
    monkeypatch.setattr(native, "_load", lambda: None)
    with native.use_engine("auto"):
        assert native.runtime() == {"engine": "python"}
        with pytest.raises(RuntimeError, match="requires"), native.use_engine("rust"):
            pytest.fail()
        assert native.engine() is None
    with pytest.raises(ValueError), native.use_engine("unknown"):
        pytest.fail()


def test_nesting(rust):
    from suica_core import native as legacy

    with native.use_engine("python"):
        assert native.engine() is None
        assert legacy.engine() is None
        with native.use_engine("auto"):
            assert native.engine() is rust
    assert native.runtime()["threads"] >= 1


@pytest.mark.parametrize("calendar", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_measurement_matches_oracle_and_pickle(rust, calendar, ragged):
    def run():
        data = simulated(people=56, noise=(0.1, 0.5, 1.5))
        ref = fit_reference(
            data.take(data.person.astype(int) < 40), shared_calendar=calendar
        )
        keep = data.person.astype(int) >= 40
        if ragged:
            keep &= data.item.astype(int) % 11 > 2
        panel = data.take(keep)
        point, var = estimate_many(ref, panel)
        compare(
            (point, var), estimate_many(ref, pickle.loads(pickle.dumps(panel))), 1e-12
        )
        with pytest.raises(ValueError, match="overlap"):
            estimate_many(ref, data)
        return ref.dumps(), point, var

    same(run)


@pytest.mark.parametrize("dtype", [np.int8, np.uint16, np.int32, np.int64, np.uint64])
def test_extreme_identifiers(rust, dtype):
    bounds = np.iinfo(dtype)
    ids = np.array([bounds.min, bounds.max, 2, 10, 5], dtype=dtype)

    def run():
        p = Panel(np.ones((5, 2)), ids, ids, ids, ids, "test")
        return p.person, p.item

    same(run)


def test_unicode_and_duplicate_lineage(rust):
    names = ["abc", "ab", "a\x00z", "東京", "é", "e\u0301", "東京"]

    def run():
        p = Panel(np.ones((len(names), 2)), names, names, names, names, "test")
        from grain_core.measurement.reference import _keys

        return p.person, p.item, _keys(p)

    same(run)
    with pytest.raises(ValueError, match="conflicting"):
        Panel([[1], [2]], [0, 0], [0, 0], [0, 0], ["a", "a"], "test")
    with pytest.raises(ValueError, match="missing"):
        Panel([[1]], [0], [0], [0], ["   "], "test")


def test_canonical_guard_cache_is_local_to_immutable_ids(rust):
    data = simulated(people=36, noise=(0.1, 0.5, 1.5))
    ref = fit_reference(data, shared_calendar=True)
    baseline = ref.dumps()
    assert fit_reference(data, shared_calendar=True).dumps() == baseline
    assert type(ref).loads(baseline).dumps() == baseline
    assert pickle.loads(pickle.dumps(ref)).dumps() == baseline
    ref.keys["item"] = frozenset()
    assert ref.dumps() != baseline
    with pytest.raises(ValueError, match="reference changed"):
        type(ref).loads(ref.dumps())
    assert fit_reference(data, shared_calendar=True).dumps() == baseline


def test_control_bytes_and_punctuation(rust):
    rng = np.random.default_rng(3)
    for s in (
        bytes(range(128)),
        b"don't-a-b'c abc_z \n" * 12,
        "日付 a-b".encode(),
        b"",
        rng.bytes(401),
    ):
        same(lambda s=s: suica.tokenize(s.decode(errors="replace")))
        same(lambda s=s: byte_return_profile(s, lags=(1, 2, 3, 13, 500)), 1e-12)


@pytest.mark.parametrize("d", [1, 7, 8, 13, 16, 32])
def test_atlas_codebook_and_ties(rust, d):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, d)).astype("f")[::-1]
    c = x[:35].copy()
    c[-1] = c[0]
    same(lambda: encode_batch(x, c))
    assert encode_batch(x, c)[1][0] == 0
    v = c.astype(float) ** 2 + 0.2
    for var in [None, v]:
        same(lambda var=var: _distances(x.astype(float), c.astype(float), var))


def test_nodes_and_dynamic_factors(rust):
    rng = np.random.default_rng(9)
    df = pd.DataFrame({"user_id": ["甲", "abc", "ab", "甲", "丙"] * 27, "noise": 0})
    take = np.arange(len(df)) % 4 != 0
    probs = rng.dirichlet(np.ones(4), size=len(df))
    names = list("abcd")
    same(lambda: suica.hard_node_scores(df, probs.argmax(1), names, row_mask=take))
    same(lambda: suica.soft_node_scores(df, probs, names, row_mask=take))
    for lengths in [[2, 3], [1, 3, 4, 11, 5], [2, 3, 4, 5], [1, 1], [33] * 65]:
        paths = [rng.normal(size=(n, 7)) for n in lengths]
        for a in paths:
            a[:, 2] = 0.0
        same(lambda paths=paths: _pooled_path_descriptors(paths))


def test_irregular_paths_and_signed_decisions(rust):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(7, 43, 2))
    for v in [1.0, rng.uniform(0.2, 2.0, size=x.shape)]:
        same(lambda v=v: combine(x, v))
    same(
        lambda: liquid_step(
            x, [-1.0, 0.2], x[::-1], leak=0.01, conductance=0.8, omega=-0.87
        )
    )
    cell = ConstrainedRiccatiCell(2, 17)
    same(lambda: cell.rollout_sequential(x, np.linspace(0.05, 0.35, 43)))


def test_worker_override(rust, monkeypatch):
    from grain_core import liquid_instrument as reader

    monkeypatch.setenv("GRAIN_LTC", "worker")

    def expected(*args, **kwargs):
        raise RuntimeError("legacy worker selected")

    monkeypatch.setattr(reader.subprocess, "run", expected)
    with pytest.raises(RuntimeError, match="legacy worker selected"):
        call({"mode": "score"}, "local")


def test_frozen_ltc_without_torch(rust):
    d = 2
    w = {"head.weight": np.zeros((d, 8)), "head.bias": [0.0, 1.0]}
    for a in ["gleak", "vleak", "cm"]:
        w["cell." + a] = np.zeros(24)
    for p, n in [("", 24), ("sensory_", d + 1)]:
        for a in ["w", "sigma", "mu", "erev", "sparsity_mask"]:
            w["cell." + p + a] = np.zeros((n, 24))
    for s in ["w", "b"]:
        w["cell.input_" + s] = np.zeros(d + 1)
        w["cell.output_" + s] = np.zeros(8)
    req = {"mode": "score", "paths": [[[0.0, 1.0]] * 5], "weights": w}
    out = call(req, "local")["paths"][0]
    np.testing.assert_allclose(
        out["readout"][0], [1 / (1 + np.e), np.e / (1 + np.e)], atol=1e-7
    )
    assert not np.any(out["missing_effect"])
    with pytest.raises(ValueError):
        call(dict(req, paths=[[[1.0, 1.0]]]), "local")
    with pytest.raises(ValueError):
        call(dict(req, weights={}), "local")


def test_actual_ncps_against_native(rust):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ncps")
    from grain_core.liquid_worker import Reader, process

    torch.manual_seed(431)
    weights = {k: v.detach().tolist() for k, v in Reader(5).state_dict().items()}
    rng = np.random.default_rng(145)
    paths = [rng.dirichlet(np.ones(5), size=n).tolist() for n in [1, 2, 4, 13, 26]]
    req = {"mode": "score", "weights": weights, "paths": paths}
    compare(process(req), call(req, "local"), 2e-6)


@pytest.mark.parametrize("weighted", [True, False])
def test_open_cohort_order_and_gap(rust, weighted):
    rng = np.random.default_rng(31)
    days = rng.choice([-1, 0, 1, 3, 4, 5, 6], size=700)
    actors = rng.integers(0, 60, size=len(days))
    conditions = rng.choice(["甲", "乙"], size=len(days))
    x = rng.normal(size=(len(days), 9))

    def run():
        return decompose_open_cohort_panel(
            days,
            actors,
            conditions,
            x,
            window_edges=np.arange(7),
            weight_by_events=weighted,
        )

    same(run)
    assert [r["window_index"] for r in run()] == [1, 4, 5] * 2


def test_invalid_extents(rust):
    with pytest.raises(ValueError):
        rust.descriptors(np.ones((3, 8)), [2, 2])
    with pytest.raises(ValueError):
        rust.histogram(np.arange(3), np.arange(3), 2)
    with pytest.raises(ValueError):
        rust.nearest(np.ones((3, 8)), np.zeros((2, 7)))
