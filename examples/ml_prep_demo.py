#!/usr/bin/env python3
"""Write two fabricated numeric evidence streams and an explicit preparation manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from grain_core.evidence_panel import Coverage, EvidenceEvent, Opportunity
from grain_core.evidence_stream import write_stream
from grain_core.ml_prepare import VERSION


def make_example(folder, people=120):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    views = {
        "meaning": {"coordinates": ["m0", "m1"], "basis": "sim-semantic-v1"},
        "action": {"coordinates": ["a0"], "basis": "sim-observed-action-v1"},
    }
    cfg = {
        "schema_version": VERSION,
        "seed": 31,
        "split_percent": [40, 35, 25],
        "history_through": 0,
        "history_contexts": ["writing"],
        "train_contexts": ["negotiation"],
        "eval_contexts": ["independent-task"],
        "measures": ["verify"],
        "criteria": {"verify": "sim-task-log:verification-v1"},
        "views": views,
        "sources": [],
    }
    rng = np.random.default_rng(7)

    def history():
        yield Coverage("before", True)
        for i in range(people):
            for j in range(4):
                obs = f"obs-{i}-{j}"
                p = (-1.0) ** i
                yield EvidenceEvent(
                    obs + ":m",
                    "before",
                    f"pen{i}",
                    "essay",
                    "meaning",
                    [p + rng.normal(0, 0.1), rng.normal()],
                    obs,
                )
                yield EvidenceEvent(
                    obs + ":a",
                    "before",
                    f"pen{i}",
                    "essay",
                    "action",
                    [p] if j % 2 else None,
                    obs,
                )

    def actions():
        for i in range(people):
            for ctx in ("table", "lab"):
                for j, outcome in enumerate((i % 2 == 0, i % 2 == 0, None)):
                    yield Opportunity(
                        f"choice-{ctx}-{i}-{j}",
                        "after",
                        f"player{i}",
                        ctx,
                        "verify",
                        True,
                        outcome,
                    )

    for name, schema, basis, contexts, windows, prefix, generator in (
        (
            "prose",
            {v: s["coordinates"] for v, s in views.items()},
            {v: s["basis"] for v, s in views.items()},
            {"essay": "writing"},
            {"before": 0},
            "pen",
            history,
        ),
        (
            "tasks",
            {},
            {},
            {"table": "negotiation", "lab": "independent-task"},
            {"after": 1},
            "player",
            actions,
        ),
    ):
        filename = name + ".jsonl"
        with (root / filename).open("x") as f:
            write_stream(f, schema, generator())
        cfg["sources"].append(
            {
                "name": name,
                "path": filename,
                "basis": basis,
                "criteria": cfg["criteria"] if name == "tasks" else {},
                "contexts": contexts,
                "windows": windows,
                "actor_links": {f"{prefix}{i}": f"p{i}" for i in range(people)},
            }
        )
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(cfg, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--people", type=int, default=120)
    a = p.parse_args()
    print(make_example(a.folder, a.people))
