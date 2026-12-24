"""Local-only JSON report: python -m grain_core.measurement input.json"""

import argparse
import json
from pathlib import Path

from . import (
    Candidate,
    Panel,
    estimate,
    fit_reference,
    plan_evidence,
    plan_design,
    power_curve,
    scan,
    track,
)
from ..evidence_text import TextRecord


def run(doc):
    def read(block):
        if "records" in block:
            return Panel.from_text(
                (TextRecord(**r) for r in block["records"]),
                atlas=doc["atlas"],
                **block.get("metadata", {}),
            )
        return Panel(**block)

    training = read(doc["reference"])
    observed = read(doc["target"])
    ref = fit_reference(training, shared_calendar=doc.get("shared_calendar", False))
    result = {"position": estimate(ref, observed)}
    ends = doc.get("endpoints")
    if ends is not None:
        if len(ends) != 2:
            raise ValueError("supply a pair of visits")
        result["motion"] = track(ref, observed, *ends)
    if doc.get("scan"):
        result["reference_support"] = scan(training, order=doc.get("order"))
    if "designs" in doc:
        designs = {
            name: [Candidate(**r) for r in rows]
            for name, rows in doc["designs"].items()
        }
        result["position_designs"] = plan_design(ref, designs)
        if ends is not None:
            result["motion_designs"] = power_curve(ref, designs, ends)
    if "candidates" in doc:
        options = [Candidate(**r) for r in doc["candidates"]]
        result["next_position"] = plan_evidence(ref, observed, options)
        if ends is not None:
            result["next_motion"] = plan_evidence(
                ref, observed, options, endpoints=ends
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(json.loads(args.input.read_text(encoding="utf-8"))),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
