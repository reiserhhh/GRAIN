"""Train-only crossed variance components in a common frozen coordinate system."""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
import numpy as np
from .panel import averages, codes
from ..native import engine


def _id(value):
    return sha256(str(value).encode()).hexdigest()


def _keys(panel):
    if engine() is not None:
        return panel._native_keys.copy()
    return {
        k: frozenset(map(_id, set(getattr(panel, k))))
        for k in ("item", "person", "thread")
        if getattr(panel, k) is not None
    }


def blocks(panel):
    if engine() is not None:
        p, t, e = (panel._native_index[k][1] for k in ("person", "occasion", "scene"))
    else:
        p, t, e = (
            np.unique(k, return_inverse=True)[1].ravel()
            for k in (panel.person, panel.occasion, panel.scene)
        )
    if panel.thread is None:
        return panel.x, p, t, e
    thread = codes(p, panel.thread)
    if len(np.unique(panel.thread)) != int(thread.max()) + 1:
        raise ValueError("a shared thread cannot count as independent people")
    k = codes(p, t, e, thread)
    if k.max() != thread.max():
        raise ValueError(
            "a thread crosses cells: provide one independent reading per thread"
        )
    first = np.unique(k, return_index=True)[1]
    return averages(panel.x, k)[0], p[first], t[first], e[first]


@dataclass(frozen=True)
class Reference:
    reader: str
    version: str
    scenes: tuple
    center: np.ndarray
    noise: np.ndarray
    day: np.ndarray
    context: np.ndarray
    prior: np.ndarray
    center_var: np.ndarray
    people: int
    components: tuple
    keys: dict
    clock: dict

    def check(self, panel, *, single=True):
        if self.reader != panel.reader or panel.x.shape[1] != len(self.prior):
            raise ValueError("different reader, basis or width")
        index = panel._native_index if engine() is not None else None
        if (
            single
            and (len(index["person"][0]) if index else len(set(panel.person))) != 1
        ):
            raise ValueError("one newcomer per estimate")
        if not set(index["scene"][0] if index else panel.scene) <= set(self.scenes):
            raise ValueError("no bridge to this scene")
        if ("thread" in self.keys) != (panel.thread is not None):
            raise ValueError(
                "reference and observations need matching block conventions"
            )
        for name, ids in _keys(panel).items():
            if not ids.isdisjoint(self.keys[name]):
                raise ValueError(f"reference {name} overlaps target")

    def dumps(self):
        """Local reference only: includes pseudonymous overlap guards."""
        args = {f.name: getattr(self, f.name) for f in fields(self)}
        args["keys"] = {k: sorted(v) for k, v in self.keys.items()}
        return json.dumps(
            args, default=lambda x: x.tolist(), allow_nan=False, sort_keys=True
        )

    @classmethod
    def loads(cls, value):
        d = json.loads(value)
        d["keys"] = {k: frozenset(v) for k, v in d["keys"].items()}
        d["scenes"] = tuple(d["scenes"])
        d["components"] = tuple(d["components"])
        for k in ("center", "noise", "day", "context", "prior", "center_var"):
            d[k] = np.array(d[k], float)
        if _fingerprint(d) != d["version"]:
            raise ValueError("reference changed")
        for v in d.values():
            if isinstance(v, np.ndarray):
                v.flags.writeable = False
        return cls(**d)


def _fingerprint(args):
    content = {k: v for k, v in args.items() if k != "version"}
    content["keys"] = {k: sorted(v) for k, v in args["keys"].items()}
    return "power-v1:" + _id(
        json.dumps(
            content, default=lambda x: x.tolist(), sort_keys=True, allow_nan=False
        )
    )


def _within(v, key, sampling):
    m, n = averages(v, key)
    df = len(v) - len(m)
    if not df:
        return None
    return (
        ((v - m[key]) ** 2).sum(0) - ((1 - 1 / n[key])[:, None] * sampling).sum(0)
    ) / df


def fit_reference(panel, *, shared_calendar=False, min_people=8):
    """Moment estimates for additive scene, person, occasion and person x scene.

    Repeated measurements within a cell estimate its residual scatter.
    The diagonal model operates in the supplied axes, not in arbitrary labels.
    """
    x, p, t, e = blocks(panel)
    scenes = tuple(np.unique(panel.scene).tolist())
    people = int(p.max() + 1)
    if people < max(min_people, 3):
        raise ValueError("too few reference people")
    pe = codes(p, e)
    first = np.unique(pe, return_index=True)[1]
    center, count = averages(averages(x, pe)[0], e[first])
    if min(count) < 3:
        raise ValueError("need at least three independent people per scene")
    if len(scenes) > 1:
        linked = {0}
        while True:
            new = set(e[np.isin(p, p[np.isin(e, list(linked))])])
            if new == linked:
                break
            linked = new
        if len(linked) != len(scenes):
            raise ValueError("unconnected scene populations")
    x = x - center[e]
    clock = {}
    if shared_calendar:
        days = np.unique(panel.occasion)
        k = codes(t, e)
        pte = codes(p, t, e)
        idx = np.unique(pte, return_index=True)[1]
        a, n = averages(averages(x, pte)[0], k[idx])
        if n.min() < min_people:
            raise ValueError("insufficient reference people in a calendar cell")
        for j in np.unique(k, return_index=True)[1]:
            clock.setdefault(str(days[t[j]]), {})[scenes[e[j]]] = a[k[j]].tolist()
        x = x - a[k]
    cell = codes(p, t, e)
    y, n = averages(x, cell)
    ix = np.unique(cell, return_index=True)[1]
    ss = averages((x - y[cell]) ** 2, e)[0] * np.bincount(e)[:, None]
    df = np.bincount(e) - np.bincount(e[ix])
    if (df <= 0).any():
        raise ValueError("each scene needs independent within-occasion replicates")
    floor = np.maximum(x.var(0) * 1e-9, 1e-12)
    noise = np.maximum(ss / df[:, None], floor)
    sampling = noise[e[ix]] / n[:, None]
    # A noisy scene should not dictate the day variance of a quiet scene.
    # Pool within-scene estimators by residual degrees of freedom and
    # inverse squared observed variance (variance of a sample variance).
    raw_day = _within(y, codes(p[ix], e[ix]), sampling)
    if raw_day is not None and len(scenes) > 1:
        numer, denom = np.zeros_like(raw_day), np.zeros_like(raw_day)
        for j in range(len(scenes)):
            mask = e[ix] == j
            key = codes(p[ix][mask])
            day_j = _within(y[mask], key, sampling[mask])
            if day_j is not None:
                weight = (len(key) - key.max() - 1) / np.maximum(
                    np.maximum(raw_day, 0) + sampling[mask].mean(0), floor
                ) ** 2
                numer += weight * day_j
                denom += weight
        raw_day = numer / denom
    raw_scene = _within(y, codes(p[ix], t[ix]), sampling)
    if raw_scene is not None:
        # Paired days allow averaging *before* squaring. This avoids trying to
        # subtract a large single-day sampling variance from each contrast.
        pt = codes(p[ix], t[ix])
        if np.all(np.bincount(pt) == len(scenes)):
            pair = codes(p[ix], e[ix])
            pm, pn = averages(y, pair)
            se = averages(sampling, pair)[0] / pn[:, None]
            owners = p[ix][np.unique(pair, return_index=True)[1]]
            raw_scene = _within(pm, owners, se)
    day = np.maximum(raw_day, 0) if raw_day is not None else np.zeros(x.shape[1])
    context = (
        np.maximum(raw_scene, 0) if raw_scene is not None else np.zeros(x.shape[1])
    )
    if len(scenes) > 1 and raw_scene is None:
        raise ValueError("no paired occasions to separate scene from time")
    means, visits = averages(y, p[ix])
    freq = 1 / visits[p[ix]]
    correction = (sampling * freq[:, None] ** 2).sum(0)
    for tags, var in ((t, day), (e, context)):
        group = codes(p[ix], tags[ix])
        correction += var * (np.bincount(group, weights=freq) ** 2).sum()
    prior = np.maximum(means.var(0, ddof=1) - correction / people, floor)
    pm = averages(x, pe)[0]
    center_var = averages(pm**2, e[first])[0] / (count[:, None] - 1)
    args = dict(
        reader=panel.reader,
        scenes=scenes,
        center=center,
        noise=noise,
        prior=prior,
        day=day,
        context=context,
        center_var=center_var,
        people=people,
        components=tuple(
            k for k, v in [("occasion", raw_day), ("scene", raw_scene)] if v is not None
        ),
        keys=_keys(panel),
        clock=clock,
    )
    for v in args.values():
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
    return Reference(version=_fingerprint(args), **args)


def cells(ref, panel):
    ref.check(panel)
    x, _, t, e = blocks(panel)
    e = np.array([ref.scenes.index(s) for s in np.unique(panel.scene)])[e]
    y = x - ref.center[e]
    days = np.unique(panel.occasion)
    if ref.clock:
        try:
            y -= np.array([ref.clock[d][ref.scenes[j]] for d, j in zip(days[t], e)])
        except KeyError as exc:
            raise ValueError("calendar correction unavailable") from exc
    k = codes(t, e)
    ix = np.unique(k, return_index=True)[1]
    means, n = averages(y, k)
    return means, days[t[ix]], e[ix], n
