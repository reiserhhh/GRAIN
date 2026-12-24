"""Repeated-material evidence for subspaces. A dimension is not a construct."""

from __future__ import annotations

import numpy as np
from .panel import averages, codes


def direction_support(a, b, *, draws=199, seed=41):
    """Paired independent measurements. One row per independent person.

    The bootstrap radius describes sampling sensitivity, not a finite-sample
    test of a latent construct. Never supply an expected number of axes.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.ndim != 2
        or a.shape != b.shape
        or not a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or draws < 20
    ):
        raise ValueError("aligned, finite replicate matrices and >=20 draws required")
    n, d = a.shape
    if n < 12:
        return dict(people=n, decision="insufficient", axes=[], rank_range=[0, d])
    rng = np.random.default_rng(seed)

    def moment(x, y):
        c = (x - x.mean(0)).T @ (y - y.mean(0)) / (len(x) - 1)
        return (c + c.T) / 2

    c = moment(a, b)
    val, u = np.linalg.eigh(c)
    val, u = val[::-1], u[:, ::-1]
    u *= np.where(u[np.argmax(abs(u), axis=0), np.arange(d)] < 0, -1.0, 1.0)
    err, alignment, subspaces = [], [], []
    for _ in range(draws):
        ix = rng.integers(n, size=n)
        cb = moment(a[ix], b[ix])
        err.append(np.max(abs(np.linalg.eigvalsh(cb - c))))
        dots = (u.T @ np.linalg.eigh(cb)[1][:, ::-1]) ** 2
        alignment.append(np.diag(dots))
        subspaces.append(np.diag(dots.cumsum(0).cumsum(1)) / np.arange(1, d + 1))
    radius = float(np.quantile(err, 0.95))
    k = int((val > radius).sum())
    cone = np.degrees(
        np.arccos(np.sqrt(np.clip(np.quantile(alignment, 0.05, axis=0), 0, 1)))
    )
    axes = []
    for j in range(k):
        z1, z2 = a @ u[:, j], b @ u[:, j]
        scale = np.sqrt(val[j])
        tails = [
            float(
                np.mean(
                    (sign * (z1 - z1.mean()) > scale)
                    & (sign * (z2 - z2.mean()) > scale)
                )
            )
            for sign in (-1, 1)
        ]
        gap = min(
            val[j - 1] - val[j] if j else np.inf,
            val[j] - val[j + 1] if j + 1 < d else np.inf,
        )
        axes.append(
            dict(
                vector=u[:, j].tolist(),
                cone_deg=float(cone[j]),
                paired_tails=tails,
                status="resolved"
                if gap > 2 * radius and cone[j] < 30 and min(tails) >= 0.025
                else "span_only",
            )
        )
    return dict(
        people=n,
        decision="replicated" if k else "unresolved",
        axes=axes,
        eigenvalues=val.tolist(),
        radius=radius,
        rank_range=[k, int((val + radius > 0).sum())],
        projection_overlap=float(np.quantile(subspaces, 0.05, axis=0)[k - 1])
        if k
        else None,
    )


def scan(panel, *, order=None, draws=199, seed=41):
    """Use two independent blocks in each cell; never rank visits lexically."""
    from .reference import blocks

    x, p, t, e = blocks(panel)
    m, _ = averages(x, e)
    x = x - m[e]
    c = codes(p, t, e)
    ix = np.argsort(c, kind="stable")
    n = np.bincount(c)
    start = np.cumsum(n) - n
    keep = n >= 2
    if not keep.any():
        return {"position": None, "movement": None, "reason": "no replicated cells"}
    half = (np.arange(len(c)) - start[c[ix]]) % 2
    y = averages(x[ix], 2 * c[ix] + half)[0]
    first = ix[start[keep]]
    pairs = y[np.flatnonzero(keep)[:, None] * 2 + np.arange(2)].reshape(len(first), -1)
    a = averages(pairs, codes(p[first]))[0]
    result = {
        "position": direction_support(*np.split(a, 2, axis=1), draws=draws, seed=seed),
        "movement": None,
    }
    if order is not None:
        seq = list(map(str, order))
        if (
            len(seq) < 2
            or len(set(seq)) != len(seq)
            or not set(panel.occasion) <= set(seq)
        ):
            raise ValueError("supply the full ordered list of distinct occasions")
        lookup = {s: j for j, s in enumerate(seq)}
        tt = np.array([lookup[v] for v in np.unique(panel.occasion)])[t[first]]
        groups = codes(p[first], e[first])
        i = np.lexsort((tt, groups))
        j = np.r_[0, 1 + np.flatnonzero(np.diff(groups[i]))]
        l = i[j]
        r = i[np.r_[j[1:], len(i)] - 1]
        good = l != r
        if good.any():
            a = averages(pairs[r[good]] - pairs[l[good]], codes(p[first[l[good]]]))[0]
            result["movement"] = direction_support(
                *np.split(a, 2, axis=1), draws=draws, seed=seed + 1
            )
    return result
