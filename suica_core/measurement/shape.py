"""Optional non-unimodality check, separate from continuous placement."""

import numpy as np
from . import _shape_v1
from .reference import _keys


def _inputs(panel):
    if panel.writer is None or panel.source is None or panel.part is None:
        raise ValueError("shape requires source, writer and environment part")
    if panel.thread is not None and len(set(panel.thread)) != len(panel.x):
        raise ValueError("provide independent thread summaries")
    return dict(
        X=panel.x,
        person=panel.person,
        scene=panel.scene,
        occasion=panel.occasion,
        writer=panel.writer,
        part=panel.part,
    )


def analyse(panel, *, seed=1):
    args = _inputs(panel)
    if len(set(panel.part)) != 2:
        raise ValueError("shape requires two environment parts")
    owner = np.unique(panel.person, return_inverse=True)[1]
    rows = _shape_v1.first_seen(panel.x, owner)
    if len(set(zip(panel.person[rows], panel.part[rows]))) < 2 * len(set(panel.person)):
        return {
            "decision": "insufficient",
            "reason": "incomplete environment crossing",
        }, None
    if not panel.x.var(0).any():
        return {"decision": "insufficient", "reason": "constant evidence"}, None
    report, model = _shape_v1.analyse(**args, seed=seed)
    report["decision"] = (
        "non_unimodal_candidate"
        if report["called"]
        else "insufficient"
        if report["verdict"].startswith("cannot")
        else "not_excluded"
    )
    for group in report["groups"]:
        group.pop("of_what", None)
    model.update(
        reader=panel.reader,
        width=panel.x.shape[1],
        guards=_keys(panel),
        sources=set(panel.source),
    )
    return report, model


def place(model, panel):
    """Return conditional group codes only for supported, stable, in-range directions."""
    args = _inputs(panel)
    if model is None or not len(model["power"]):
        return {"decision": "insufficient"}
    if panel.reader != model["reader"] or model["width"] != panel.x.shape[1]:
        raise ValueError("reader mismatch")
    if ("thread" in model["guards"]) != (panel.thread is not None):
        raise ValueError("inconsistent block convention")
    if any(
        not k.isdisjoint(model["guards"].get(name, ()))
        for name, k in _keys(panel).items()
    ):
        raise ValueError("overlap in shape placement")
    if not set(zip(panel.scene, panel.writer)) <= model["scenes"].keys():
        return {"decision": "insufficient", "reason": "unknown scene/writer"}
    v = _shape_v1.place(model, **args)
    eligible = np.array(
        [g["called"] and g["same"] >= 0.9 for g in model["groups"]], bool
    )
    ok = eligible[None, :] & ~v["far"]
    return dict(
        decision="conditional_placement",
        position=v["position"],
        error=v["error"],
        candidate_group=np.where(ok, v["group"], 0),
        eligible=ok,
        notes=v["notes"],
    )


def confirm(model, panel, independent, *, axis=0):
    """Check one frozen candidate with a prespecified scalar in another source.

    Count abstentions against coverage. Never trim the validation distribution
    to just the people with confident assignments.
    """
    if model is None:
        return {"decision": "insufficient"}
    if independent.x.shape[1] != 1 or not np.isfinite(independent.x).all():
        raise ValueError("one independent, prespecified readout required")
    if (
        independent.source is None
        or panel.source is None
        or (
            "thread" in model["guards"]
            and (independent.thread is None or panel.thread is None)
        )
        or set(independent.source) & (set(panel.source) | model["sources"])
        or set(panel.person) != set(independent.person)
    ):
        raise ValueError("expected same newcomers and separate source")
    keys = _keys(independent)
    guard = _keys(panel)
    for k in ("item", "thread"):
        if keys.get(k, set()) & (model["guards"].get(k, set()) | guard.get(k, set())):
            raise ValueError("validation overlaps placement or discovery materials")
    placed = place(model, panel)
    if (
        "candidate_group" not in placed
        or axis < 0
        or axis >= placed["candidate_group"].shape[1]
    ):
        return {"decision": "insufficient"}
    labels = placed["candidate_group"][:, axis]
    # Re-evaluate the partition using *all* newcomers, not only its easy cases.
    raw = _shape_v1.place(model, **_inputs(panel))
    side = raw["probability"][:, axis] > 0.5
    _, ix = np.unique(independent.person, return_inverse=True)
    y = np.bincount(ix, weights=independent.x[:, 0]) / np.bincount(ix)
    n = len(y)
    coverage = float((labels != 0).mean())
    if min(side.sum(), (~side).sum()) < 20 or not y.var() or coverage < 0.8:
        return {"decision": "insufficient", "coverage": coverage}
    z = y - y.mean()
    fit = np.where(side, z[side].mean(), z[~side].mean())
    kept = float(fit @ fit / (z @ z))
    # Influence of a single independent person on explained variance.
    influence = (2 * z * fit - fit**2 - kept * z**2) / np.mean(z**2)
    floor = kept - 2.58 * influence.std(ddof=1) / np.sqrt(n)
    # Conservative common ceiling for unequal splits (larger share <= 1).
    return dict(
        decision="replicated_shape" if floor > 8 / 9 else "not_replicated",
        coverage=coverage,
        retained=kept,
        lower_diagnostic=float(floor),
    )
