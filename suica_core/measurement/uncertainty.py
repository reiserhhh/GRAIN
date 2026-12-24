"""Reference resampling and simultaneous null thresholds for independent people."""

from dataclasses import replace
import numpy as np
from .estimate import estimate
from .panel import Panel, disjoint
from .reference import fit_reference


def reference_error(training, target, *, draws=99, seed=72, shared_calendar=False):
    """Resample complete people including all of their environmental histories."""
    disjoint(training, target)
    if training.thread is not None:
        from .reference import blocks

        blocks(training)
    if type(draws) is not int or draws < 2:
        raise ValueError("need at least two resamples")
    rng = np.random.default_rng(seed)
    _, index = np.unique(training.person, return_inverse=True)
    order = np.argsort(index, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(index))[:-1])
    values = []
    for _ in range(draws):
        blocks = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        ii = np.concatenate(blocks)
        people = np.repeat(np.arange(len(blocks)), list(map(len, blocks)))
        x = Panel(
            training.x[ii],
            ["boot-p:" + str(i) for i in people],
            training.occasion[ii],
            training.scene[ii],
            ["boot-i:" + str(i) for i in range(len(ii))],
            training.reader,
            thread=None
            if training.thread is None
            else [f"{i}:{v}" for i, v in zip(people, training.thread[ii])],
        )
        ref = fit_reference(x, shared_calendar=shared_calendar)
        # Center variation is in the between-reference term, not twice in both terms.
        values.append(
            estimate(replace(ref, center_var=np.zeros_like(ref.center_var)), target)
        )
    points = np.array([v["point"] for v in values])
    inside = np.mean([v["variance"] for v in values], axis=0)
    outside = points.var(axis=0, ddof=1)
    return dict(
        conditional=inside.tolist(),
        reference=outside.tolist(),
        total=(inside + outside).tolist(),
        draws=draws,
    )


def null_cutoff(null_z, *, alpha=0.025):
    """Rows must be independent zero-change calibration people, all looks included."""
    a = np.asarray(null_z, float)
    if a.ndim < 2 or not min(a.shape) or not np.isfinite(a).all() or not 0 < alpha < 1:
        raise ValueError("invalid null panel")
    k = int(np.ceil((len(a) + 1) * (1 - alpha)))
    if k > len(a):
        raise ValueError("not enough independent null people")
    maxima = np.abs(a).reshape(len(a), -1).max(1)
    cut = float(np.partition(maxima, k - 1)[k - 1])
    if cut <= 0:
        raise ValueError("degenerate null panel")
    return cut
