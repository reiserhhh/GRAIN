#!/usr/bin/env python3
"""Compare two people in two contexts on independent repeated observations."""

import numpy as np


def additive_chart(values):
    """Return the mixed difference and the chart with its pure interaction removed.

    Layout: (rectangle, four cells, two replicates, coordinate). Cell order:
    (person U, context C), (U,D), (V,C), (V,D). Inputs must be complete;
    a missing opportunity must not be represented by an imputed zero.
    """
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 4
        or x.shape[1:3] != (4, 2)
        or min(x.shape) < 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite complete four-cell replicated charts")
    signs = np.array([1.0, -1.0, -1.0, 1.0])
    d = np.einsum("c,rcpd->rpd", signs, x)
    return d, x - signs[None, :, None, None] * d[:, None] / 4


def replicated_field_ledger(observed, additive_input_effect, *, weights=None):
    """Split cross-replicate agreement, not just size, into two effects and their overlap."""
    x, a = (np.asarray(v, dtype=float) for v in (observed, additive_input_effect))
    if x.shape != a.shape or x.ndim != 3 or x.shape[1] != 2 or min(x.shape) == 0:
        raise ValueError("expected aligned pairs of vectors")
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(a).all()
        or w.shape != (len(x),)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or w.sum() <= 0
    ):
        raise ValueError("invalid values or rectangle weights")
    w = w / w.sum()
    r = x - a

    def dot(l, p):
        return float(w @ np.einsum("ij,ij->i", l[:, 0], p[:, 1]))

    def energy(v):
        return float(w @ np.square(v).sum(axis=(1, 2)) / 2)

    xx, aa, rr, ar, ra = dot(x, x), dot(a, a), dot(r, r), dot(a, r), dot(r, a)
    den = energy(x)

    def share(v):
        return v / den if den > 0 else None

    return {
        "observed_energy": den,
        "additive_input_energy": energy(a),
        "residual_energy": energy(r),
        "observed_repeat": share(xx),
        "additive_input_contribution": share(aa),
        "residual_contribution": share(rr),
        "cross_contribution": share(ar + ra),
        "numerator_identity_error": abs(xx - aa - rr - ar - ra),
    }


def exchangeable_repeat(values, *, weights=None):
    """Ratio of averaged numerator to averaged energy over all 16 replicate labellings."""
    x = np.asarray(values, dtype=float)
    d, _ = additive_chart(x)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(x),) or not np.isfinite(w).all() or (w < 0).any() or not w.any():
        raise ValueError("invalid rectangle weights")
    center = np.square(d.mean(axis=1)).sum(axis=1)
    scatter = np.square((x[:, :, 0] - x[:, :, 1]) / 2).sum(axis=(1, 2))
    den = w @ (center + scatter)
    return None if den == 0 else float(w @ (center - scatter) / den)


def _person_parts(values):
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 4
        or x.shape[1:3] != (2, 2)
        or len(x) < 2
        or not x.shape[-1]
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "expected people x two replicates x two conditions x coordinates"
        )
    m = (x[:, :, 1] - x[:, :, 0]).mean(axis=1)
    return m - m.mean(axis=0), (x[:, 0] - x[:, 1]) / 2


def repeated_condition_axis(values):
    """Fit a direction on source people only, independent of within-cell repeat order."""
    m, d = _person_parts(values)
    n = len(m)
    a = np.vstack([m, d[:, 0], d[:, 1]])
    q = np.linalg.qr(a.T, mode="reduced")[0] if len(a) < a.shape[1] else None
    if q is not None:
        a = a @ q
    cov = a[:n].T @ a[:n] - (1 - 1 / n) * (a[n:].T @ a[n:])
    eig, v = np.linalg.eigh(cov)
    if eig[-1] <= 64 * np.finfo(float).eps * np.square(a).sum():
        return None
    out = v[:, -1] if q is None else q @ v[:, -1]
    return out * np.sign(out[np.argmax(abs(out))])


def repeated_condition_link(text, behavior):
    """Across-person association of differences, with same-event products excluded.

    Inputs have equal shape (people, 2 independent repeats, 2 conditions, dimensions).
    Swap replicate labels independently per person and condition, but always swap text
    and behavior together. Return normalized expected cross product, not rank correlation.
    Using the same input twice gives signed repeat agreement.
    """
    m, d = _person_parts(text)
    p, e = _person_parts(behavior)
    if m.shape != p.shape:
        raise ValueError("unmatched people or coordinates")
    k = 1 - 1 / len(m)
    den = np.sqrt(np.square(m).sum() + k * np.square(d).sum()) * np.sqrt(
        np.square(p).sum() + k * np.square(e).sum()
    )
    return float(((m * p).sum() - k * (d * e).sum()) / den) if den else None
