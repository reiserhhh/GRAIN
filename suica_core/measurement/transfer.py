"""Cross-environment prediction of independent *observable* vectors."""

from dataclasses import dataclass, replace
import numpy as np
from .reference import _id


def _people(person, n):
    p = np.asarray(person)
    if p.shape != (n,) or len(np.unique(p.astype(str))) != n:
        raise ValueError("one pair of vectors per independent person")
    return frozenset(map(_id, p))


@dataclass(frozen=True)
class Bridge:
    center: np.ndarray
    scale: np.ndarray
    baseline: np.ndarray
    operator: np.ndarray
    calibration: np.ndarray
    people: frozenset
    reader: str
    target: str

    def project(self, x, person, *, reader):
        """Point estimates only. Transport of intervals needs a separate check."""
        y = np.asarray(x, float)
        if (
            reader != self.reader
            or y.ndim != 2
            or y.shape[1] != len(self.center)
            or not np.isfinite(y).all()
        ):
            raise ValueError("unexpected predictor space")
        if not self.people.isdisjoint(_people(person, len(y))):
            raise ValueError(
                "a prediction subject was used to fit or calibrate the bridge"
            )
        return self.baseline + ((y - self.center) / self.scale) @ self.operator

    def predict(self, x, person, *, reader, target):
        """Require the target environment for marginal prediction intervals."""
        if target != self.target:
            raise ValueError(
                "recalibrate in the target environment before transferring intervals"
            )
        point = self.project(x, person, reader=reader)
        return point, point - self.calibration, point + self.calibration

    def recalibrate(self, x, y, person, *, reader, target, alpha=0.10):
        """Use a disjoint local cohort; preserve the operator in the same coordinate basis."""
        point = self.project(x, person, reader=reader)
        y = np.asarray(y, float)
        if (
            not target
            or y.shape != point.shape
            or not np.isfinite(y).all()
            or not 0 < alpha < 1
        ):
            raise ValueError("expected aligned target observations")
        k = int(np.ceil((len(y) + 1) * (1 - alpha)))
        if k > len(y):
            raise ValueError("insufficient target calibration people")
        radius = np.partition(abs(point - y), k - 1, axis=0)[k - 1]
        return replace(
            self,
            target=target,
            calibration=radius,
            people=self.people | _people(person, len(y)),
        )


def fit_bridge(
    x,
    y,
    person,
    training,
    calibration,
    *,
    reader,
    target,
    penalty=1.0,
    alpha=0.10,
    anchor=None,
):
    """Ridge transfer. Both input cohorts need disjoint physical materials upstream."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    tr, ca = map(np.asarray, (training, calibration))
    if (
        not reader
        or not target
        or x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or min(x.shape[1], y.shape[1]) < 1
        or not all(np.isfinite(z).all() for z in (x, y))
        or not np.isfinite(penalty)
        or penalty <= 0
        or not 0 < alpha < 1
    ):
        raise ValueError("invalid paired matrices or regularization")
    if any(
        k.ndim != 1
        or k.dtype.kind not in "iu"
        or not len(k)
        or k.min() < 0
        or k.max() >= len(x)
        for k in (tr, ca)
    ):
        raise ValueError("invalid cohort indices")
    _people(person, len(x))
    used = np.r_[tr, ca]
    if len(np.unique(used)) != len(used):
        raise ValueError("overlap in bridge calibration")
    rank = int(np.ceil((len(ca) + 1) * (1 - alpha)))
    if rank > len(ca) or len(tr) < 3:
        raise ValueError("insufficient independent calibration or reference people")
    center = x[tr].mean(0)
    base = y[tr].mean(0)
    scale = x[tr].std(0)
    scale[scale == 0] = 1
    a = (x[tr] - center) / scale
    prior = (
        np.zeros((x.shape[1], y.shape[1]))
        if anchor is None
        else np.asarray(anchor, float)
    )
    if prior.shape != (x.shape[1], y.shape[1]) or not np.isfinite(prior).all():
        raise ValueError("expected frozen input-to-target map")
    shrink = penalty * len(a)
    m = np.linalg.solve(
        a.T @ a + shrink * np.eye(a.shape[1]),
        a.T @ (y[tr] - base) + shrink * scale[:, None] * prior,
    )
    error = abs(y[ca] - base - ((x[ca] - center) / scale) @ m)
    radius = np.partition(error, rank - 1, axis=0)[rank - 1]
    return Bridge(
        center,
        scale,
        base,
        m,
        radius,
        _people(np.asarray(person)[used], len(used)),
        reader,
        target,
    )
