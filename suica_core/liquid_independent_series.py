#!/usr/bin/env python3
"""Transport the released signed-axis clock to separate participants, not to a later date."""

from pathlib import Path

import numpy as np

from . import liquid_axis_series as axis
from . import liquid_instrument as li
from .liquid_frozen_bank import mix


def _people(doc):
    people = set()
    for s in doc["series"]:
        ids = s["people"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(p, str) or not p.strip() for p in ids)
        ):
            raise ValueError(
                "every actor/partner in a calibration or transfer episode must be declared"
            )
        people.update(ids)
    return people


def fit(doc, transport="ssh"):
    people = _people(doc)
    ref = axis.fit(doc, transport, encoding="bipolar_origin")
    return {
        "mode": "independent-people-v1",
        "source_people": sorted(people),
        "calibration": ref,
        "clock_worker_digest": li.digest(_worker()),
    }


def _worker():
    return (
        li.WORKER.read_text().split('if __name__ == "__main__":')[0]
        + Path(axis.__file__).with_name("liquid_clock_worker.py").read_text()
    )


def score(doc, bank, transport="ssh"):
    if bank.get("mode") != "independent-people-v1" or not bank.get("source_people"):
        raise ValueError("missing cohort calibration")
    if _people(doc) & set(bank["source_people"]):
        raise ValueError("shared calibration or test participant")
    paths = axis.inputs(doc)
    ref = bank["calibration"]
    if (
        ref.get("version") != axis.VERSION
        or ref.get("encoding") != "bipolar_origin"
        or ref["axes"] != doc["axes"]
        or ref["coordinate_system"] != doc["coordinate_system"]
        or ref["worker_digest"] != li.digest(li.WORKER.read_text())
    ):
        raise ValueError("incompatible frozen axis or worker")
    worker = _worker()
    if bank.get("clock_worker_digest") != li.digest(worker):
        raise ValueError("signed clock implementation differs from calibration")
    ans = li.call(
        {
            "paths": [axis.encode(x, ref).tolist() for _, x in paths.values()],
            "weights": ref["weights"],
        },
        transport,
        worker_code=worker,
    )
    result = {}
    for (name, (ts, x)), carry in zip(paths.items(), ans["paths"], strict=True):
        result[name] = {
            "time": ts,
            "static": x.tolist(),
            "fixed_half": mix(x, np.full((len(x), 1), 0.5)).tolist(),
            "liquid": mix(x, carry).tolist(),
            "cell_carry": carry,
        }
    return {
        "mode": bank["mode"],
        "calibration_digest": li.digest(bank),
        "input_digest": li.digest(doc),
        "series": result,
        "official_state_max_error": ans["official_state_max_error"],
    }
