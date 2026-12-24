#!/usr/bin/env python3
import itertools

import numpy as np
import pytest
from suica_core.byte_evidence import (
    ByteAddress,
    ByteWarmStart,
    byte_episode_dispersion,
    byte_evidence,
    byte_return_null_variance,
    byte_return_profile,
    byte_uncertainty,
    window_geometry,
)
from suica_core.evidence_panel import EvidencePanel
from suica_core.liquid_independent_series import score


def test_return_null_matches_complete_permutation_orbit_including_across_words():
    raw = b"aab.ab!XX\xc3\xa4"
    lags = (1, 2, 3, 4, 8)
    bank = [
        bytes(a) + b"." + bytes(b) + b"!XX\xc3\xa4"
        for a, b in itertools.product(
            itertools.permutations(b"aab"), itertools.permutations(b"ab")
        )
    ]
    result = byte_return_profile(raw, lags)
    brute = [
        [sum(q[i] == q[i + k] for i in range(len(q) - k)) / (len(q) - k) for k in lags]
        for q in bank
    ]
    np.testing.assert_allclose(result["expected"], np.mean(brute, axis=0))
    for q in bank:
        np.testing.assert_allclose(
            byte_return_profile(q, lags)["expected"], result["expected"]
        )
    np.testing.assert_array_equal(result["support"], len(raw) - np.array(lags))


def test_return_missing_pairs_are_not_zero_correlations():
    p = byte_return_profile(b"aa", (1, 2, 3))
    assert p["observed"][0] == p["expected"][0] == 1
    np.testing.assert_array_equal(p["support"], [1, 0, 0])
    assert np.isnan(p["excess"][1:]).all()
    with pytest.raises(ValueError):
        byte_return_profile(b"x", (1, 1))


def test_null_variance_matches_enumeration_and_signed_negative_is_retained():
    # aab has adjacent equality in 2/3 of its permutations (rate 1/2 then).
    v = byte_return_null_variance(b"aab", (1, 4), draws=8192)
    assert v["variance"][0] == pytest.approx(1 / 18, abs=0.003)
    assert np.isnan(v["variance"][1])
    p = byte_episode_dispersion([b"aab", b"bba", b"."], (1, 4))
    np.testing.assert_array_equal(p["responses_at_lag"], [2, 0])
    assert p["observed_variance"][0] == 0 and p["excess_variance"][0] < 0
    assert np.isnan(p["excess_variance"][1])
    with pytest.raises(ValueError):
        byte_return_null_variance(b"abc", draws=3)


def test_reader_initialization_changes_event_not_target_and_preserves_legacy_id():
    import hashlib
    import json

    a = ByteAddress("s", "a" * 64, 58, 24, 48)
    right = ByteAddress("s", "a" * 64, 58, 0, 24)
    wrong = ByteAddress("other", "b" * 64, 30, 2, 26)

    def make(init=None):
        return byte_evidence(
            a,
            actor="p",
            context="c",
            window="w",
            channel="byte",
            reader="r",
            basis="b",
            input_start=24,
            input_end=48,
            available_at=48,
            input_sha256="c" * 64,
            values=[0.0],
            initialization=init,
        )[1]

    legacy = hashlib.sha256(
        json.dumps(
            [a.identity, "byte", "r", "b", 24, 48, 48, "c" * 64], separators=(",", ":")
        ).encode()
    ).hexdigest()
    records = [
        make(),
        make(ByteWarmStart("reset")),
        make(ByteWarmStart("source_prefix", right)),
        make(ByteWarmStart("control_prefix", wrong)),
    ]
    assert records[0]["event_id"] == legacy and "initialization" not in records[0]
    assert len({r["observation_id"] for r in records}) == 1
    assert len({r["event_id"] for r in records}) == 4
    with pytest.raises(ValueError, match="contiguous"):
        make(ByteWarmStart("source_prefix", wrong))
    with pytest.raises(ValueError, match="overlapping"):
        make(ByteWarmStart("source_prefix", ByteAddress("s", "a" * 64, 58, 1, 25)))
    with pytest.raises(ValueError, match="revision"):
        make(ByteWarmStart("source_prefix", ByteAddress("s", "b" * 64, 58, 0, 24)))


def test_common_source_address_and_distinct_inputs():
    addr = ByteAddress("turn:1", "a" * 64, 18, 6, 12)

    def event(ch, start, end, available):
        return byte_evidence(
            addr,
            actor="A",
            context="B",
            window="w",
            channel=ch,
            reader="frozen",
            basis="source",
            input_start=start,
            input_end=end,
            available_at=available,
            input_sha256="c" * 64,
            values=[0.0],
        )

    e, p = event("isolated", 6, 12, 12)
    g, q = event("context", 0, 13, 13)
    assert p["observation_id"] == q["observation_id"] and p["event_id"] != q["event_id"]
    EvidencePanel({"isolated": ["x"], "context": ["x"]}, [e, g])
    with pytest.raises(ValueError, match="unavailable"):
        event("future", 0, 13, 12)
    with pytest.raises(ValueError, match="half-open"):
        ByteAddress("turn", "a" * 64, 12, 0, 13)


def test_relative_geometry_batch_rotation_and_window_identity():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 3, 9))
    q = np.linalg.qr(rng.normal(size=(9, 9)))[0]
    arr = window_geometry(x)
    assert arr.shape == (8, 6)
    np.testing.assert_allclose(arr, window_geometry(x @ q), atol=1e-12)
    np.testing.assert_allclose(arr[:, 3], (x[:, 0] * x[:, 1]).sum(1))
    assert not np.allclose(arr, window_geometry(x[:, ::-1]))
    with pytest.raises(ValueError):
        window_geometry([[np.nan]])


def test_entropy_and_pre_byte_availability():
    z = np.zeros((2, 256))
    z[1, 17] = 100
    got = byte_uncertainty(z, [0, 3], 5, 4)
    np.testing.assert_allclose(got["entropy_bits"], [8, 0], atol=1e-12)
    assert got["boundary"].tolist() == [True, False]
    with pytest.raises(ValueError, match="opportunities"):
        byte_uncertainty(z, [1, 5], 5, 4)
    with pytest.raises(ValueError, match="256"):
        byte_uncertainty(z[:, :100], [0, 1], 2, 4)


@pytest.mark.parametrize("other", ["actor", "partner"])
def test_independent_transfer_checks_both_roles_before_worker(other):
    with pytest.raises(ValueError, match="shared"):
        score(
            {"series": [{"people": ["novel", other]}]},
            {"mode": "independent-people-v1", "source_people": ["actor", "partner"]},
        )


def test_swap_tracks_original_utf8_payload_and_is_invertible():
    from suica_core.byte_evidence import exchange_byte_spans

    a, b = "女".encode(), b"I"
    raw = b"<" + a + b"-" + b + b">"
    new, (was_a, was_b) = exchange_byte_spans(raw, (1, 4), (5, 6))
    assert new == b"<I-" + a + b">"
    assert new[slice(*was_a)] == a and new[slice(*was_b)] == b
    assert exchange_byte_spans(new, was_b, was_a)[0] == raw
    assert exchange_byte_spans(b"ab", (0, 1), (1, 2))[0] == b"ba"
    import pytest

    with pytest.raises(ValueError):
        exchange_byte_spans(raw, (1, 4), (3, 6))


def test_observation_floor_distinguishes_aliasing_from_unique_examples():
    import pytest
    from suica_core.byte_evidence import binary_observation_floor

    mixed = binary_observation_floor([[3, 1], [0, 4]])
    assert mixed["minimum_error_fraction"] == 1 / 8
    assert 0.40 < mixed["conditional_entropy_bits"] < 0.41
    assert binary_observation_floor([[0.5, 0.5]])["conditional_entropy_bits"] == 1
    assert binary_observation_floor([[2, 0], [0, 1]])["minimum_error_fraction"] == 0
    for x in ([], [[0, 0]], [[-1, 2]], [[float("nan"), 1]]):
        with pytest.raises(ValueError):
            binary_observation_floor(x)
