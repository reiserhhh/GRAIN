#!/usr/bin/env python3
"""Numeric-only byte-addressed readers on a common immutable source observation."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from .evidence_panel import EvidenceEvent
from .native import engine


def _id(parts):
    return hashlib.sha256(
        json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def exchange_byte_spans(raw: bytes, left, right):
    """Exchange two ordered, disjoint nonempty byte ranges, retaining their new addresses.

    The first returned range tracks the original left payload (now later);
    the second tracks the original right payload (now earlier). Outside the
    exchanged envelope offsets are unchanged. No implicit Unicode repair.
    """
    if not isinstance(raw, bytes):
        raise TypeError("expected original bytes")
    a, b = left
    c, d = right
    if any(type(i) is not int for i in (a, b, c, d)) or not 0 <= a < b <= c < d <= len(
        raw
    ):
        raise ValueError("expected ordered disjoint nonempty half-open byte ranges")
    return (
        raw[:a] + raw[c:d] + raw[b:c] + raw[a:b] + raw[d:],
        ((d - (b - a), d), (a, a + d - c)),
    )


def binary_observation_floor(class_masses):
    """Finite-panel ambiguity of a binary outcome given exact observation classes.

    Each row holds negative and positive mass for one indistinguishable class.
    A label-symmetric exact tie can allocate half its mass to each orientation.
    Zero floors on singleton classes do not imply out-of-sample identification.
    """
    x = np.asarray(class_masses, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not len(x)
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("expected finite nonnegative mass pairs")
    total = x.sum()
    weights = x.sum(axis=1)
    if not np.isfinite(total) or not total > 0 or not np.all(weights > 0):
        raise ValueError("every represented class needs positive finite mass")
    probabilities = x / weights[:, None]
    supported = x > 0
    return {
        "minimum_error_fraction": float(x.min(axis=1).sum() / total),
        "conditional_entropy_bits": float(
            -((x[supported] / total) * np.log2(probabilities[supported])).sum()
        ),
    }


def byte_return_profile(raw: bytes, lags=(1, 2, 4, 8)):
    """Observed equality rates versus exact within-ASCII-run permutation expectations.

    Lowercase and uppercase runs shuffle independently, holding every other byte
    fixed. A lag with no eligible pair has zero support and NaN, not rate zero.
    """
    if not isinstance(raw, bytes):
        raise TypeError("expected original bytes")
    lags = tuple(lags)
    if (
        not lags
        or any(type(k) is not int or k <= 0 for k in lags)
        or len(set(lags)) != len(lags)
    ):
        raise ValueError("expected distinct positive integer lags")
    ext = engine()
    if ext is not None and max(lags) <= np.iinfo(np.intp).max:
        obs, null = np.asarray(ext.byte_rates(raw, lags)).T
        return {
            "lags": lags,
            "support": np.maximum(0, len(raw) - np.asarray(lags)),
            "observed": obs,
            "expected": null,
            "excess": obs - null,
        }
    blocks = [m.group() for m in re.finditer(rb"[a-z]+|[A-Z]+|.", raw, re.DOTALL)]
    groups = [i for i, b in enumerate(blocks) for _ in b]
    counts = [Counter(b) for b in blocks]
    cache = {}

    def chance(i, j):
        if (i, j) not in cache:
            a, b = counts[i], counts[j]
            n, m = len(blocks[i]), len(blocks[j])
            if i == j:
                cache[i, j] = sum(v * (v - 1) for v in a.values()) / (n * (n - 1))
            else:
                cache[i, j] = sum(v * b.get(k, 0) for k, v in a.items()) / (n * m)
        return cache[i, j]

    support = np.maximum(0, len(raw) - np.asarray(lags))
    obs, null = [], []
    for k, n in zip(lags, support, strict=True):
        obs.append(sum(raw[i] == raw[i + k] for i in range(n)) / n if n else np.nan)
        null.append(
            sum(chance(groups[i], groups[i + k]) for i in range(n)) / n if n else np.nan
        )
    obs, null = np.array(obs), np.array(null)
    return {
        "lags": lags,
        "support": support,
        "observed": obs,
        "expected": null,
        "excess": obs - null,
    }


def byte_return_null_variance(raw: bytes, lags=(1, 2, 4, 8), *, draws=128):
    """Estimate finite-response variance under the same conditional shuffle as byte_return_profile."""
    if type(draws) is not int or draws < 4 or draws % 2:
        raise ValueError("need an even draw count >= 4 for split estimates")
    if not isinstance(raw, bytes):
        raise TypeError("expected original bytes")
    lags = tuple(lags)
    if (
        not lags
        or any(type(k) is not int or k <= 0 for k in lags)
        or len(set(lags)) != len(lags)
    ):
        raise ValueError("expected distinct positive integer lags")
    if draws * max(1, len(raw), len(lags)) > 32_000_000:
        raise ValueError(
            "shuffle workspace exceeds limit; use a bounded observation or fewer draws"
        )
    seed = int.from_bytes(hashlib.sha256(b"var/v1" + raw).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    x = np.tile(np.frombuffer(raw, dtype=np.uint8), (draws, 1))
    for m in re.finditer(rb"[a-z]+|[A-Z]+", raw):
        i, j = m.span()
        if j - i > 1:
            x[:, i:j] = rng.permuted(x[:, i:j], axis=1)
    support = np.maximum(0, len(raw) - np.array(lags))
    full = np.full((3, len(lags)), np.nan)
    for i, (k, n) in enumerate(zip(lags, support, strict=True)):
        if n:
            vals = np.mean(x[:, k:] == x[:, :-k], axis=1)
            full[:, i] = [v.var(ddof=1) for v in (vals, *np.split(vals, 2))]
    return {
        "lags": lags,
        "draws": draws,
        "support": support,
        "variance": full[0],
        "split_variance": full[1:],
    }


def byte_episode_dispersion(responses, lags=(1, 2, 4, 8), *, draws=128):
    """For separately elicited answers, keep observed, expected, and signed excess variance.

    Each lag uses only answers with a real pair. The expected term assumes
    independent shuffles, not independent psychological states or sessions.
    """
    if isinstance(responses, (bytes, str)):
        raise TypeError("expected a sequence of separate byte responses")
    lags = tuple(lags)
    pairs = [
        (byte_return_profile(b, lags), byte_return_null_variance(b, lags, draws=draws))
        for b in responses
    ]
    if not pairs:
        raise ValueError("need at least one response")
    rates = np.stack([p["excess"] for p, _ in pairs])
    variances = np.stack([v["variance"] for _, v in pairs])
    valid = np.isfinite(rates)
    count = valid.sum(0)
    observed, expected = np.full((2, len(lags)), np.nan)
    for j in np.flatnonzero(count >= 2):
        observed[j] = rates[valid[:, j], j].var(ddof=1)
        expected[j] = variances[valid[:, j], j].mean()
    return {
        "lags": lags,
        "responses_at_lag": count,
        "observed_variance": observed,
        "expected_variance": expected,
        "excess_variance": observed - expected,
    }


def window_geometry(states):
    """Squared norms then pairwise inner products, invariant to a shared orthogonal basis change.

    The last two dimensions are ordered windows and coordinates. This function
    does not align unrelated readers, center or whiten their evidence, infer
    missing windows, or treat zero norms as defined angles.
    """
    x = np.asarray(states, dtype=float)
    if x.ndim < 2 or min(x.shape[-2:]) < 1 or not np.isfinite(x).all():
        raise ValueError("expected finite windows by coordinates")
    g = x @ np.swapaxes(x, -1, -2)
    i, j = np.triu_indices(x.shape[-2], 1)
    return np.concatenate([np.diagonal(g, axis1=-2, axis2=-1), g[..., i, j]], axis=-1)


def byte_uncertainty(logits, available_at, source_bytes, threshold_bits):
    """Continuous next-byte entropy and its binary cut on a single stream.

    Row i must come from bytes [0, available_at[i]); no implicit EOS or special
    classes. Future-reading rows are not stream observations. A reader with a
    larger vocabulary must marginalize onto bytes explicitly before calling.
    """
    z = np.asarray(logits, dtype=float)
    t = np.asarray(available_at)
    if z.ndim != 2 or z.shape[1] != 256 or not np.isfinite(z).all():
        raise ValueError("expected finite logits on 256 raw bytes")
    if (
        type(source_bytes) is not int
        or source_bytes < 0
        or t.shape != (len(z),)
        or t.dtype.kind not in "iu"
    ):
        raise ValueError("expected one integer cutoff per row")
    if len(t) and (t[0] < 0 or t[-1] >= source_bytes or np.any(t[1:] <= t[:-1])):
        raise ValueError("not strictly increasing available next-byte opportunities")
    if not np.isfinite(threshold_bits) or not 0 <= threshold_bits <= 8:
        raise ValueError("threshold must use bits per byte")
    shifted = z - z.max(axis=1, keepdims=True)
    mass = np.exp(shifted)
    mass /= mass.sum(axis=1, keepdims=True)
    entropy = -np.sum(mass * np.log2(np.maximum(mass, np.finfo(float).tiny)), axis=1)
    return {
        "available_at": t.copy(),
        "entropy_bits": entropy,
        "boundary": entropy >= threshold_bits,
    }


@dataclass(frozen=True, slots=True)
class ByteAddress:
    source_id: str
    source_sha256: str
    source_bytes: int
    start: int
    end: int

    def __post_init__(self):
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("missing source instance")
        if not re.fullmatch("[a-f0-9]{64}", self.source_sha256):
            raise ValueError("invalid source digest")
        if (
            any(type(i) is not int for i in (self.start, self.end, self.source_bytes))
            or not 0 <= self.start < self.end <= self.source_bytes
        ):
            raise ValueError("invalid half-open byte observation")

    @property
    def identity(self):
        return _id(
            [
                "grain.byte.v1",
                self.source_id,
                self.source_sha256,
                self.source_bytes,
                self.start,
                self.end,
            ]
        )


@dataclass(frozen=True, slots=True)
class ByteWarmStart:
    """Reader initialization immediately before input_start (not a speaker state)."""

    mode: str
    prefix: ByteAddress | None = None
    state_sha256: str | None = None

    def __post_init__(self):
        if self.mode not in ("reset", "source_prefix", "control_prefix"):
            raise ValueError("unknown reader initialization")
        if self.mode == "reset" and (
            self.prefix is not None or self.state_sha256 is not None
        ):
            raise ValueError("a reset has no warmed prefix or imported state")
        if self.mode != "reset" and not isinstance(self.prefix, ByteAddress):
            raise ValueError("a warm start needs an explicit source interval")
        if self.state_sha256 is not None and not re.fullmatch(
            "[a-f0-9]{64}", self.state_sha256
        ):
            raise ValueError("invalid imported state digest")

    def validate_for(self, address, start):
        if self.prefix is None:
            return
        p = self.prefix
        same_source = p.source_id == address.source_id
        if same_source and (
            p.source_sha256 != address.source_sha256
            or p.source_bytes != address.source_bytes
        ):
            raise ValueError("changed source revision or byte length")
        if same_source and p.end > start:
            raise ValueError("future or overlapping initialization bytes")
        contiguous = same_source and p.end == start
        if contiguous != (self.mode == "source_prefix"):
            raise ValueError(
                "natural history must be the contiguous source prefix; label other history as a control"
            )


def byte_evidence(
    address: ByteAddress,
    *,
    actor: str,
    context: str,
    window: str,
    channel: str,
    reader: str,
    basis: str,
    input_start: int,
    input_end: int,
    available_at: int,
    input_sha256: str,
    values: Sequence[float],
    initialization: ByteWarmStart | None = None,
):
    """An evidence-panel event plus provenance; context and readout spans need not coincide."""
    for s in (actor, context, window, channel, reader, basis):
        if not isinstance(s, str) or not s.strip():
            raise ValueError("empty evidence metadata")
    if (
        any(type(i) is not int for i in (input_start, input_end, available_at))
        or not 0
        <= input_start
        <= address.start
        < address.end
        <= input_end
        <= available_at
        <= address.source_bytes
    ):
        raise ValueError("reader uses unavailable or misaligned bytes")
    if not re.fullmatch("[a-f0-9]{64}", input_sha256):
        raise ValueError("actual model-input digest required")
    vec = np.asarray(values, dtype=float)
    if vec.ndim != 1 or not len(vec) or not np.isfinite(vec).all():
        raise ValueError("expected finite numeric coordinates")
    obs = address.identity
    parts = [
        obs,
        channel,
        reader,
        basis,
        input_start,
        input_end,
        available_at,
        input_sha256,
    ]
    extra = {}
    if initialization is not None:
        if not isinstance(initialization, ByteWarmStart):
            raise ValueError("expected ByteWarmStart")
        initialization.validate_for(address, input_start)
        extra["initialization"] = asdict(initialization)
        parts.extend(["grain.reader.init.v1", extra["initialization"]])
    uid = _id(parts)
    return (
        EvidenceEvent(uid, window, actor, context, channel, vec.tolist(), obs),
        {
            "address": asdict(address),
            "observation_id": obs,
            "event_id": uid,
            "channel": channel,
            "basis": basis,
            "reader": reader,
            "input_bytes": [input_start, input_end],
            "available_at": available_at,
            "input_sha256": input_sha256,
            **extra,
        },
    )
