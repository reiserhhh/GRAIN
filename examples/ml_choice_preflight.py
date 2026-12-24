#!/usr/bin/env python3
"""Real-data interface replay: count usable opportunities in an existing local Dorfman Exp1 CSV, with no fit."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

from grain_core.evidence_panel import EvidenceEvent, Opportunity
from grain_core.evidence_stream import write_stream
from grain_core.ml_prepare import VERSION, prepare


def audit(path):
    view = "recorded-choice"
    dims = ["left-button", "left-offer-probability"]
    basis = "dorfman-exp1-choice-menu-v1"
    criteria = {"choose-70": "recorded-button-selects-offer-with-probability-.7/v1"}
    windows = {}

    def records():
        with Path(path).open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                actor = hashlib.sha256(row["subject"].encode()).hexdigest()
                w, c = row["block_num"], row["condition"]
                windows[w] = int(w)
                id_ = f"{actor}/{w}/{row['trial_num']}"
                button = int(row["subj_choice"])
                menu = [
                    float(row[k]) for k in ("mine_prob_win_left", "mine_prob_win_right")
                ]
                if (
                    button not in (1, 2)
                    or sorted(menu) != [0.3, 0.7]
                    or menu[button - 1] != float(row["chosen_mine_prob"])
                ):
                    raise ValueError("inconsistent observed action/menu")
                yield EvidenceEvent(id_, w, actor, c, view, [int(button == 1), menu[0]])
                yield Opportunity(
                    id_, w, actor, c, "choose-70", True, menu[button - 1] == 0.7
                )

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with (root / "stream.jsonl").open("x") as f:
            write_stream(f, {view: dims}, records())
        cfg = {
            "schema_version": VERSION,
            "seed": 31,
            "split_percent": [40, 35, 25],
            "history_through": 1,
            "history_contexts": ["condition-1"],
            "train_contexts": ["condition-2"],
            "eval_contexts": ["condition-3"],
            "views": {view: {"basis": basis, "coordinates": dims}},
            "measures": list(criteria),
            "criteria": criteria,
            "sources": [
                {
                    "name": "task",
                    "path": "stream.jsonl",
                    "basis": {view: basis},
                    "criteria": criteria,
                    "windows": windows,
                    "contexts": {str(i): f"condition-{i}" for i in (1, 2, 3)},
                }
            ],
        }
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps(cfg))
        return prepare(manifest, root / "audit", backend="continuous", preflight=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    print(json.dumps(audit(p.parse_args().csv), indent=2))
