"""Run a complete local example: python -m examples.measurement_study."""

import json
import numpy as np
from grain_core.measurement import (
    Panel,
    Candidate,
    estimate,
    fit_reference,
    plan_evidence,
    scan,
    track,
    power_curve,
)


def simulated(seed=71, people=90, noise=(0.2, 1.2), repeats=4):
    rng = np.random.default_rng(seed)
    p, t, e, r = np.indices((people, 4, len(noise), repeats)).reshape(4, -1)
    traits = rng.normal(size=(people, 2)) * [1, 0.35]
    state = rng.normal(size=(people, 4, 2)) * [0.15, 0.35]
    x = (
        traits[p]
        + state[p, t]
        + e[:, None] * [3, -2]
        + rng.normal(size=(len(p), 2)) * np.asarray(noise)[e, None]
    )
    return Panel(
        x, p, t, e, np.arange(len(p)), "demo:xy-v1", source=e, writer=e, part=t % 2
    )


def main():
    panel = simulated()
    source = panel.take(panel.person != "0")
    target = panel.take(panel.person == "0")
    ref = fit_reference(source)
    designs = {
        name: [
            Candidate(t, s, count=count, cost=count)
            for t in (0, 3)
            for s, count in enumerate(counts)
        ]
        for name, counts in [("balanced", (4, 4)), ("quiet", (7, 1))]
    }
    result = dict(
        support=scan(source, order=range(4)),
        position=estimate(ref, target),
        planned_power=power_curve(ref, designs, (0, 3)),
        movement=track(ref, target, 0, 3),
        more=plan_evidence(
            ref, target, [Candidate(0, 0), Candidate(1, 1), Candidate(4, 0)]
        ),
    )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
