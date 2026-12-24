#!/usr/bin/env python3
from itertools import product

import numpy as np
import pytest
from suica_core.replicated_crossing import (
    additive_chart,
    exchangeable_repeat,
    repeated_condition_axis,
    repeated_condition_link,
    replicated_field_ledger,
)


def test_preserves_both_margins_and_removes_interaction():
    x = np.random.default_rng(19).normal(size=(6, 4, 2, 5))
    _, clean = additive_chart(x)
    d, _ = additive_chart(clean)
    np.testing.assert_allclose(d, 0, atol=1e-14)
    for group in ([0, 1], [2, 3], [0, 2], [1, 3]):
        np.testing.assert_allclose(clean[:, group].sum(1), x[:, group].sum(1))


def test_nonlinear_reader_can_create_entire_interaction():
    x = np.broadcast_to(
        np.array([0.0, 1.0, 2.0, 3.0])[None, :, None, None], (1, 4, 2, 1)
    )
    d, clean = additive_chart(x)
    np.testing.assert_array_equal(d, 0)
    y, _ = additive_chart(x**2)
    cy, _ = additive_chart(clean**2)
    led = replicated_field_ledger(y, cy)
    assert led["observed_repeat"] == led["additive_input_contribution"] == 1
    assert led["residual_contribution"] == led["cross_contribution"] == 0
    assert replicated_field_ledger(d, d)["observed_repeat"] is None
    with pytest.raises(ValueError):
        replicated_field_ledger(y, cy, weights=[-1])


def test_signed_cross_terms_are_not_an_energy_share():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(9, 2, 4))
    led = replicated_field_ledger(x, 2 * x)
    pieces = sum(
        led[k]
        for k in (
            "additive_input_contribution",
            "residual_contribution",
            "cross_contribution",
        )
    )
    assert (
        np.isclose(pieces, led["observed_repeat"])
        and led["numerator_identity_error"] < 1e-12
    )


def test_exchangeable_is_all_assignments_without_pseudoreplication():
    x = np.random.default_rng(11).normal(size=(4, 4, 2, 3))
    w = np.arange(1, 5, dtype=float)
    n, e = 0.0, 0.0
    for flips in product((0, 1), repeat=4):
        z = x.copy()
        for c, flip in enumerate(flips):
            if flip:
                z[:, c] = x[:, c, ::-1]
        d, _ = additive_chart(z)
        n += w @ (d[:, 0] * d[:, 1]).sum(1)
        e += w @ (d**2).sum((1, 2)) / 2
    assert exchangeable_repeat(x, weights=w) == pytest.approx(n / e)
    assert exchangeable_repeat(x * 0) is None


def test_person_link_equals_exhaustive_independent_cell_exchanges():
    rng = np.random.default_rng(923)
    x, y = rng.normal(size=(2, 3, 2, 2, 1))
    ns = ex = ey = 0.0
    for switches in product((0, 1), repeat=6):
        a, b = x.copy(), y.copy()
        for i, on in enumerate(switches):
            if on:
                u, c = divmod(i, 2)
                a[u, :, c] = x[u, ::-1, c]
                b[u, :, c] = y[u, ::-1, c]
        v = a[:, :, 1] - a[:, :, 0]
        v -= v.mean(0)
        w = b[:, :, 1] - b[:, :, 0]
        w -= w.mean(0)
        ns += np.sum(v[:, 0] * w[:, 1] + v[:, 1] * w[:, 0]) / 2
        ex += np.square(v).sum() / 2
        ey += np.square(w).sum() / 2
    assert repeated_condition_link(x, y) == pytest.approx(ns / (ex * ey) ** 0.5)
    assert repeated_condition_link(x * 0, y) is None
    with pytest.raises(ValueError):
        repeated_condition_link(x, y[:2])


def test_person_axis_rejects_universal_condition_shift_and_transports_private_one():
    x = np.zeros((8, 2, 2, 74))
    x[:, :, 1, 1] = 3
    assert repeated_condition_axis(x) is None
    x[:, :, 1, 2] = np.arange(8)[:, None]
    axis = repeated_condition_axis(x)
    assert abs(axis[2]) == pytest.approx(1)
    assert repeated_condition_link(x, x) == pytest.approx(1)
    np.testing.assert_allclose(axis, repeated_condition_axis(x * 1e-8), atol=1e-12)
