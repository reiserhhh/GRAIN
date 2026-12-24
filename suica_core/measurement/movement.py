"""Estimation at shared opportunities, separate from exposure composition."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from .estimate import _card
from .reference import cells
from ..native import engine


def decompose(before, after, n0, n1):
    """Rows are scenes. Only positive-count rows require defined means."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    c, d = np.asarray(n0, float), np.asarray(n1, float)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or c.shape != d.shape
        or c.shape != (len(a),)
        or not np.isfinite([c, d]).all()
        or min(c.min(), d.min()) < 0
        or min(c.sum(), d.sum()) <= 0
        or not np.isfinite(a[c > 0]).all()
        or not np.isfinite(b[d > 0]).all()
    ):
        raise ValueError("invalid scene moments")
    w, z = c / c.sum(), d / d.sum()
    j = (w > 0) & (z > 0)
    enter = (w == 0) & (z > 0)
    leave = (w > 0) & (z == 0)
    return {
        "within": ((w[j] + z[j]) @ (b[j] - a[j]) / 2).tolist(),
        "selection": ((z[j] - w[j]) @ (b[j] + a[j]) / 2).tolist(),
        "entries": (z[enter] @ b[enter]).tolist(),
        "exits": (-w[leave] @ a[leave]).tolist(),
        "overlap_mass": float(np.minimum(w, z).sum()),
    }


def combine(deltas, variance, *, alpha=0.025, critical=None):
    """Vectorized matched-scene GLS; final two axes are scene and coordinate."""
    x = np.asarray(deltas, float)
    if x.ndim < 2 or not min(x.shape) or not 0 < alpha < 1:
        raise ValueError("expected paired differences and family alpha")
    v = np.broadcast_to(np.asarray(variance, float), x.shape)
    if not np.isfinite(x).all() or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("invalid movements or measurement variance")
    ext = engine()
    if ext is not None and v.flags.c_contiguous:
        width = x.shape[-1]
        flat = (-1, x.shape[-2] * width)
        out = x.shape[:-2] + (width,)
        point, se = (
            a.reshape(out)
            for a in ext.combine(
                np.ascontiguousarray(x).reshape(flat), v.reshape(flat), width
            )
        )
    else:
        precision = 1 / v
        se = 1 / np.sqrt(precision.sum(-2))
        point = (x * precision).sum(-2) * se**2
    bound = norm.isf(alpha / (2 * x.shape[-1])) if critical is None else critical
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("invalid calibrated cutoff")
    return (
        point,
        se,
        np.where(abs(point) > bound * se, np.sign(point), 0),
        se * (bound + norm.ppf(0.8)),
    )


def power_curve(
    ref,
    designs,
    endpoints,
    amplitudes=(0, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2),
    *,
    alpha=0.025,
    critical=None,
):
    """Conditional signed power per coordinate for prespecified equal-cost plans.

    Input effects are multiples of the reference SD. For zero, return the
    two-sided per-coordinate false alarm probability, not a directional hit.
    """
    from .estimate import plan_design

    effects = np.asarray(amplitudes, float)
    ends = tuple(endpoints)
    if (
        len(ends) != 2
        or effects.ndim != 1
        or not effects.size
        or not np.isfinite(effects).all()
        or not 0 < alpha < 1
    ):
        raise ValueError("provide two visits, a finite dose vector and family alpha")
    bound = (
        norm.isf(alpha / (2 * len(ref.prior))) if critical is None else float(critical)
    )
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("invalid critical value")
    out = []
    for row in plan_design(ref, designs, endpoints=ends):
        if row["variance"] is None:
            out.append(dict(**row, status="unmatched"))
            continue
        se = np.sqrt(np.asarray(row["variance"]) / ref.prior)
        power = norm.cdf(abs(effects[:, None]) / se - bound)
        power[effects == 0] = 2 * norm.sf(bound)
        out.append(
            dict(
                **row,
                status="model_only",
                standardized_mde80=((bound + norm.ppf(0.8)) * se).tolist(),
                doses=effects.tolist(),
                per_coordinate=power.tolist(),
            )
        )
    return out


def _replicated_geometry(ref, panel, a, b, matched):
    """Estimate squared lengths and dot products, removing same-draw self-noise."""
    from .reference import blocks

    x, _, t, e = blocks(panel)
    visits = np.unique(panel.occasion)
    scenes = np.unique(panel.scene)
    vectors = []
    labels = []
    for name in matched:
        cells = []
        for k in (a, b):
            rows = x[
                (t == np.searchsorted(visits, k)) & (e == np.searchsorted(scenes, name))
            ]
            if len(rows) < 2:
                break
            means = np.stack([rows[::2].mean(0), rows[1::2].mean(0)])
            if ref.clock:
                means -= ref.clock[k][name]
            cells.append(means)
        if len(cells) == 2:
            vectors.append(cells[1] - cells[0])
            labels.append(name)
    if not labels:
        return {"scenes": [], "cross_gram": None}
    u, v = np.stack(vectors).transpose(1, 0, 2)
    g = u @ v.T
    # Negative diagonal entries are possible for weak signals. Preserve them.
    return {"scenes": labels, "cross_gram": ((g + g.T) / 2).tolist()}


def track(ref, panel, start, end, *, alpha=0.025, critical=None):
    """One prespecified contrast. The estimand includes the actual occasion shift."""
    a, b = str(start), str(end)
    if a == b:
        raise ValueError("need distinct endpoints")
    y, t, e, n = cells(ref, panel)
    out = dict(**_card(ref, panel, n, t, e), scope="matched_change", endpoints=[a, b])
    if a not in t or b not in t:
        return dict(**out, decision="insufficient", reason="missing endpoint")
    raw = np.zeros((2, *ref.center.shape))
    delta = raw.copy()
    count = np.zeros(raw.shape[:2])
    for j, k in enumerate((a, b)):
        rows = t == k
        s = e[rows]
        count[j, s] = n[rows]
        delta[j, s] = y[rows]
        raw[j, s] = y[rows] + ref.center[s]
        if ref.clock:
            raw[j, s] += np.array([ref.clock[k][ref.scenes[h]] for h in s])
    out["composition"] = decompose(*raw, *count)
    paired = count.min(0) > 0
    if not paired.any():
        return dict(**out, decision="insufficient", reason="no shared scene")
    # Both stable person and person x scene cancel; shared endpoints are not independent.
    diff = (delta[1] - delta[0])[paired]
    v = ref.noise[paired] * (1 / count[:, paired]).sum(0)[:, None]
    point, se, sign, mde = combine(diff, v, alpha=alpha, critical=critical)
    decision = "adjusted_shift" if ref.clock else "observed_shift"
    names = [k for k, ok in zip(ref.scenes, paired) if ok]
    return dict(
        **out,
        decision=decision if sign.any() else "unresolved",
        attributed_to_person=False,
        matched=names,
        by_scene=diff.tolist(),
        scene_error=np.sqrt(v).tolist(),
        replicated_geometry=_replicated_geometry(ref, panel, a, b, names),
        point=point.tolist(),
        error=se.tolist(),
        direction=sign.tolist(),
        mde80=mde.tolist(),
        standardized_mde80=(mde / np.sqrt(ref.prior)).tolist(),
        uncertainty="conditional on occasion, shared scene effects and frozen reference",
        critical=float(
            critical if critical is not None else norm.isf(alpha / (2 * len(point)))
        ),
        cancellation=(np.average(np.abs(diff), axis=0, weights=1 / v) - abs(point))
        .clip(min=0)
        .tolist(),
    )


def liquid_step(x, rest, target, *, leak, conductance, omega, dt=1.0, variance=1.0):
    """Exact two-dimensional frozen-conductance step, not a fit of personal decay."""
    if (
        not np.isfinite([leak, conductance, omega, dt, variance]).all()
        or leak <= 0
        or min(conductance, dt, variance) < 0
    ):
        raise ValueError("invalid liquid parameters")
    x, r, u = np.broadcast_arrays(*[np.asarray(a, float) for a in (x, rest, target)])
    if (
        x.ndim == 0
        or x.shape[-1] != 2
        or not all(np.isfinite(z).all() for z in (x, r, u))
    ):
        raise ValueError("expected finite 2-D charts")
    rate = leak + conductance
    c, s = np.cos(omega * dt), np.sin(omega * dt)
    ext = engine()
    if ext is not None:
        a = ext.flow(
            *(np.ascontiguousarray(z).reshape(-1, 2) for z in (x, r, u)),
            (leak, conductance),
            (c, s),
            np.exp(-rate * dt),
        )
        return a.reshape(x.shape), -variance * np.expm1(-2 * rate * dt)
    m = (leak * r + conductance * u) / rate
    return m + np.exp(-rate * dt) * (x - m) @ np.array(
        [[c, s], [-s, c]]
    ), -variance * np.expm1(-2 * rate * dt)


def trajectory(a, b, times):
    """Two independent environments, same visits. No shared endpoint for fourth moments."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    t = np.asarray(times, float)
    if (
        x.ndim != 2
        or x.shape != y.shape
        or t.shape != (len(x),)
        or len(t) < 4
        or not np.isfinite([x, y]).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("need >=4 ordered paired visits")
    h = t - t.mean()
    h /= np.linalg.norm(h)
    x = x - x.mean(0)
    y = y - y.mean(0)

    def agreement(x, y):
        den = (x * x + y * y).sum()
        return float(2 * (x * y).sum() / den) if den > 0 else None

    sx, sy = h @ x, h @ y
    z = (np.diff(x, axis=0) * np.diff(y, axis=0)).sum(1) / np.diff(t)
    return dict(
        trend=agreement(sx, sy),
        local=agreement(x - np.outer(h, sx), y - np.outer(h, sy)),
        concurrent=z.tolist(),
        separated_product=float((z[:-2] * z[2:]).mean()),
        lagged_asymmetry=float((x[:-1] * y[1:] - y[:-1] * x[1:]).sum() / (len(x) - 1)),
    )
