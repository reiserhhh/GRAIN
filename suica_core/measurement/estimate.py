"""Information in correlated texts, conditional on a frozen reference."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import norm
from .reference import cells
from ..native import engine


def marginal_gain(V, A, omega, a, noise, cross, target):
    """Schur complement of a new observation after its shared noise is removed."""
    V, A, O, a, c, b = map(
        lambda v: np.asarray(v, float), (V, A, omega, a, cross, target)
    )
    if A.ndim != 2:
        raise ValueError("expected an observation matrix")
    n, d = A.shape
    if (
        V.shape != (d, d)
        or O.shape != (n, n)
        or a.shape != (d,)
        or c.shape != (n,)
        or b.shape != (d,)
        or not np.isfinite(noise)
        or noise < 0
        or not all(np.isfinite(x).all() for x in (V, A, O, a, c, b))
    ):
        raise ValueError("incompatible moments")
    if (
        not np.allclose(V, V.T)
        or not np.allclose(O, O.T)
        or np.linalg.eigvalsh(V).min() < -1e-10
    ):
        raise ValueError("invalid covariance")
    np.linalg.cholesky(O)
    w = np.linalg.solve(O, c)
    loading = a - A.T @ w
    r = noise - c @ w
    if r < -1e-10 * max(1, noise):
        raise ValueError("impossible residual covariance")
    den = max(r, 0.0) + loading @ V @ loading
    return float((b @ V @ loading) ** 2 / den) if den > 0 else 0.0


def _crossed(ref, t, e, n, *, use_prior=True):
    """GLS sufficient weights. Eliminate the larger of day/scene blocks first.

    In the common case of many days and few scenes this is linear in days,
    with a single small solve per coordinate instead of an events x events matrix.
    """
    _, day = np.unique(t, return_inverse=True)
    day = day.ravel()
    scene, code = np.unique(e, return_inverse=True)
    code = code.ravel()
    d = ref.prior.size
    u = np.broadcast_to(ref.day, (day.max() + 1, d))
    v = ref.center_var[scene] + ref.context
    w = n[:, None] / ref.noise[e]
    if len(u) < len(v):
        day, code, u, v = code, day, v, u
    k = len(v)
    ext = engine()
    if ext is not None and k <= 128:
        return ext.crossed(
            day,
            code,
            np.ascontiguousarray(u),
            np.ascontiguousarray(v),
            np.ascontiguousarray(w),
            np.ascontiguousarray(ref.prior),
            use_prior,
        )
    # Woodbury for diagonal + block intercepts, then the crossed effect.
    total = np.zeros_like(u)
    np.add.at(total, day, w)
    factor = u / (1 + total * u)
    root = np.sqrt(v)
    z = root[code]
    b = w / (1 + total[day] * u[day])
    r = np.zeros_like(v)
    np.add.at(r, code, b * z)
    M = np.zeros_like(v)
    np.add.at(M, code, w * v[code])
    system = np.broadcast_to(np.eye(k), (d, k, k)).copy()
    system[:, np.arange(k), np.arange(k)] += M.T
    # Avoid a dense days x scenes x features design for sparse panels.
    for j in range(k):
        mask = code == j
        tmp = np.zeros_like(u)
        np.add.at(tmp, day[mask], w[mask] * z[mask])
        correction = np.zeros_like(v)
        np.add.at(correction, code, w * z * factor[day] * tmp[day])
        system[:, :, j] -= correction.T
    coef = np.linalg.solve(system, r.T[..., None])[..., 0].T
    rhs = w * z * coef[code]
    tmp = np.zeros_like(u)
    np.add.at(tmp, day, rhs)
    precision = b - rhs + w * factor[day] * tmp[day]
    var = 1 / (precision.sum(0) + (1 / ref.prior if use_prior else 0))
    return precision * var, var


def _card(ref, panel, n, t, e):
    return dict(
        reference_version=ref.version,
        reader_version=ref.reader,
        unit="reader coordinates",
        source_counts=dict(
            observed=len(panel.x),
            missing=panel.missing,
            blocks=int(n.sum()),
            occasions=len(set(t)),
            scenes=len(set(e)),
            sources=None if panel.source is None else len(set(panel.source)),
        ),
        support=list(ref.components),
        shared_calendar=bool(ref.clock),
    )


def estimate(ref, panel):
    """One newcomer. Model intervals for a stable level, not future text intervals."""
    y, t, e, n = cells(ref, panel)
    w, var = _crossed(ref, t, e, n)
    point = (w * y).sum(0)
    err = np.sqrt(var)
    width = norm.ppf(0.95) * err
    return dict(
        **_card(ref, panel, n, t, e),
        scope="position",
        decision="estimated",
        point=point.tolist(),
        standardized=(point / np.sqrt(ref.prior)).tolist(),
        variance=var.tolist(),
        interval90=np.stack([point - width, point + width], axis=-1).tolist(),
        uncertainty="conditional diagonal Gaussian; frozen variance components",
        information_bits=(0.5 * np.log2(ref.prior / var)).tolist(),
    )


def estimate_many(ref, panel):
    """Score many people sharing a design, solving each distinct design once.

    Returns rows ordered by np.unique(panel.person). Calendar-corrected designs
    are grouped after correction. No refitting or cross-person pooling occurs.
    """
    from .reference import blocks
    from .panel import averages, codes

    ref.check(panel, single=False)
    x, p, t, e = blocks(panel)
    ext = engine()
    scenes = panel._native_index["scene"][0] if ext else np.unique(panel.scene)
    e = np.array([ref.scenes.index(s) for s in scenes])[e]
    if ext is None or ref.clock:
        x = x - ref.center[e]
    if ref.clock:
        dates = np.unique(panel.occasion)
        try:
            x -= np.array([ref.clock[dates[d]][ref.scenes[s]] for d, s in zip(t, e)])
        except KeyError as exc:
            raise ValueError("calendar correction unavailable") from exc
    if ext is not None:
        center = np.zeros_like(ref.center) if ref.clock else ref.center
        y, ix, n = ext.cells(
            np.ascontiguousarray(x), p, t, e, np.ascontiguousarray(center)
        )
    else:
        keys = codes(p, t, e)
        y, n = averages(x, keys)
        ix = np.unique(keys, return_index=True)[1]
    owner, day, scene = p[ix], t[ix], e[ix]
    people = panel._native_index["person"][0] if ext else np.unique(panel.person)
    point = np.empty((len(people), x.shape[1]))
    variance = np.empty_like(point)
    edges = np.r_[0, np.cumsum(np.bincount(owner))]
    designs = {}
    # Calendar offsets were already removed. Only equality within each
    # person's ordered dates affects the crossed design, not the date labels.
    local_day = np.cumsum(
        np.r_[True, (owner[1:] != owner[:-1]) | (day[1:] != day[:-1])]
    )
    local_day -= local_day[edges[owner]]
    if ext is not None and np.all(np.diff(edges) == edges[1]):
        k = edges[1]
        if all((a.reshape(-1, k) == a[:k]).all() for a in (local_day, scene, n)):
            weight, v = _crossed(ref, local_day[:k], scene[:k], n[:k])
            np.einsum("nkd,kd->nd", y.reshape(len(people), k, -1), weight, out=point)
            variance[:] = v
            return point, variance
    for j, (lo, hi) in enumerate(zip(edges, edges[1:])):
        key = (tuple(local_day[lo:hi]), tuple(scene[lo:hi]), tuple(n[lo:hi]))
        designs.setdefault(key, []).append(j)
    for (d, s, count), rows in designs.items():
        weight, v = _crossed(ref, np.array(d), np.array(s), np.array(count))
        index = edges[rows, None] + np.arange(len(s))
        point[rows] = np.einsum("nkd,kd->nd", y[index], weight)
        variance[rows] = v
    return point, variance


@dataclass(frozen=True)
class Candidate:
    occasion: str
    scene: str
    cost: float = 1.0
    count: int = 1


def _motion_variance(ref, t, e, n, endpoints):
    a, b = map(str, endpoints)
    if a == b:
        raise ValueError("need two distinct occasions")
    count = np.zeros((2, len(ref.scenes)))
    for row, k in enumerate((a, b)):
        np.add.at(count[row], e[t == k], n[t == k])
    use = (count > 0).all(0)
    if not use.any():
        return None
    precision = 1 / (ref.noise[use] * (1 / count[:, use]).sum(0)[:, None])
    return 1 / precision.sum(0)


def plan_evidence(ref, panel, candidates, *, direction=None, endpoints=None):
    """Compare metadata-only, independent-block additions before seeing any text."""
    _, t, e, n = cells(ref, panel)
    if endpoints is not None:
        endpoints = tuple(map(str, endpoints))
        if len(endpoints) != 2:
            raise ValueError("need exactly two endpoints")
    weights = (
        1 / ref.prior if direction is None else np.square(np.asarray(direction, float))
    )
    if (
        weights.shape != ref.prior.shape
        or not np.isfinite(weights).all()
        or not weights.any()
    ):
        raise ValueError("invalid target")

    def value(t, e, n):
        if endpoints is not None:
            return _motion_variance(ref, t, e, n, endpoints)
        return _crossed(ref, t, e, n)[1]

    base = value(t, e, n)
    out = []
    for c in candidates:
        if (
            not np.isfinite(c.cost)
            or c.cost <= 0
            or type(c.count) is not int
            or c.count < 1
            or not str(c.occasion).strip()
        ):
            raise ValueError("invalid block count, occasion or total cost")
        k = str(c.occasion)
        if str(c.scene) not in ref.scenes or (
            ref.clock and str(c.scene) not in ref.clock.get(k, {})
        ):
            out.append(dict(**vars(c), status="unbridged", gain_per_cost=None))
            continue
        if endpoints is not None and k not in endpoints:
            out.append(dict(**vars(c), status="not_an_endpoint", gain_per_cost=None))
            continue
        if k not in t and endpoints is None and "occasion" not in ref.components:
            out.append(dict(**vars(c), status="no_time_reference", gain_per_cost=None))
            continue
        after = value(
            np.append(t, k),
            np.append(e, ref.scenes.index(str(c.scene))),
            np.append(n, c.count),
        )
        if base is None or after is None:
            out.append(
                dict(
                    **vars(c),
                    status="creates_bridge" if after is not None else "unmatched",
                    gain_per_cost=None,
                )
            )
        else:
            gain = base - after
            out.append(
                dict(
                    **vars(c),
                    status="comparable",
                    variance_reduction=gain.tolist(),
                    gain_per_cost=float(weights @ gain / c.cost),
                )
            )
    return sorted(
        out,
        key=lambda row: (
            -(row["gain_per_cost"] if row["gain_per_cost"] is not None else -1)
        ),
    )


def reference_budget(sizes, errors, *, additions, population):
    """Extrapolate only the reference contribution from *training* subsamples."""
    n, x = np.asarray(sizes, float), np.asarray(errors, float)
    if (
        n.ndim != 1
        or n.shape != x.shape
        or len(np.unique(n)) < 3
        or not np.isfinite([n, x]).all()
        or (n <= 0).any()
        or (x < 0).any()
        or not np.isfinite([population, additions]).all()
        or population < n.max()
        or additions <= 0
    ):
        raise ValueError("need a nonnegative training learning curve at >=3 sizes")
    slope, base = np.polyfit(1 / n, x, 1)
    return dict(
        gain=float(max(slope, 0) * (1 / population - 1 / (population + additions))),
        inverse_n_slope=float(slope),
        floor=float(base),
        scope="reference_only",
    )


def plan_design(ref, designs, *, direction=None, endpoints=None):
    """Rank complete same-cost designs without assuming single-block gains add."""
    w = 1 / ref.prior if direction is None else np.square(np.asarray(direction, float))
    if w.shape != ref.prior.shape or not np.isfinite(w).all() or not w.any():
        raise ValueError("invalid target")
    out = []
    total = None
    for name, blocks in designs.items():
        counts = {}
        cost = 0.0
        for block in blocks:
            if (
                type(block.count) is not int
                or block.count < 1
                or not np.isfinite(block.cost)
                or block.cost <= 0
            ):
                raise ValueError("invalid cost/count")
            t, s = str(block.occasion), str(block.scene)
            if (
                not t.strip()
                or s not in ref.scenes
                or (ref.clock and s not in ref.clock.get(t, {}))
            ):
                raise ValueError("unknown observation cell")
            k = (t, ref.scenes.index(s))
            counts[k] = counts.get(k, 0) + block.count
            cost += block.cost
        if not counts or (total is not None and not np.isclose(cost, total)):
            raise ValueError("compare nonempty equal-cost plans")
        total = cost
        t, e = map(np.array, zip(*counts))
        n = np.array(list(counts.values()))
        if endpoints is None:
            if len(set(t)) > 1 and "occasion" not in ref.components:
                raise ValueError("need an occasion reference")
            v = _crossed(ref, t, e, n)[1]
        else:
            v = _motion_variance(ref, t, e, n, endpoints)
        out.append(
            dict(
                design=name,
                cost=cost,
                variance=None if v is None else v.tolist(),
                risk=None if v is None else float(v @ w),
            )
        )
    return sorted(out, key=lambda r: np.inf if r["risk"] is None else r["risk"])
