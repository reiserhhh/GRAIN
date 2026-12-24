#!/usr/bin/env python3
"""Streaming training adapters and a small, fixed-budget matched-history check."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby, islice
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier

from .ml_prepare import VERSION


class PreparedBundle:
    def __init__(self, path):
        self.path = Path(path)
        self.report = json.loads((self.path / "report.json").read_text())
        if self.report["schema_version"] != VERSION or self.report["preflight_only"]:
            raise ValueError("need a prepared training bundle, not a preflight report")
        self.views = sorted(self.report["views"])

    def centers(self):
        with np.load(self.path / "centers.npz", allow_pickle=False) as f:
            out = {v: f[f"v{i}"] for i, v in enumerate(self.views)}
        for v, c in out.items():
            if (
                hashlib.sha256(c.tobytes()).hexdigest()
                != self.report["centers_digest"][v]
            ):
                raise ValueError(f"centers digest mismatch for {v}")
        return out

    def _rows(self, filename):
        with (self.path / filename).open() as f:
            for line in f:
                yield json.loads(line)

    def events(self, split):
        if split not in ("discovery", "train", "eval"):
            raise ValueError("unknown event split")
        return self._rows(f"events-{split}.jsonl")

    def masked_view(self, split, *, given, target):
        """Yield aligned numeric evidence only; omit rows missing either named reader."""
        if given == target or not {given, target} <= set(self.views):
            raise ValueError("need two distinct declared views")
        for row in self.events(split):
            obs = row["views"]
            if given in obs and target in obs:
                yield np.asarray(obs[given]["x"], dtype=np.float32), obs[target]

    def windows(self, split):
        """Yield ((actor, declared order), event iterator); consume each bag before advancing."""
        return groupby(
            (r for r in self.events(split) if r["actor"] is not None),
            key=lambda r: (r["actor"], r["window_order"]),
        )

    def cells(self, split):
        if split not in ("train", "eval"):
            raise ValueError("opportunities are available only in train or eval")
        return self._rows(f"{split}.jsonl")

    def features(self, history, mode):
        if mode not in ("context", "continuous", "prototype", "joint"):
            raise ValueError("unknown history representation")
        if mode in ("prototype", "joint") and not self.report["k"]:
            raise ValueError("prototype features require a fitted codebook")
        values = []
        if mode != "context":
            for v in self.views:
                part = history.get(v)
                values.append(float(part is not None))
                d = len(self.report["views"][v]["coordinates"])
                for key, width, include in (
                    ("continuous", d, mode in ("continuous", "joint")),
                    ("frequency", self.report["k"], mode in ("prototype", "joint")),
                    ("residual", d, mode == "joint"),
                ):
                    if include:
                        values.extend(part[key] if part else [0.0] * width)
        return values


def _design(bundle, row, mode, history):
    # Fixed context-only baseline; never feed actor, donor, outcome or observation IDs.
    x = [0.0] * 64
    for key in ("source", "context", "measure"):
        index = int.from_bytes(
            hashlib.sha256((key + ":" + row[key]).encode()).digest()[:4], "big"
        ) % len(x)
        x[index] += 1
    return x + bundle.features(row[history], mode)


def check(bundle, *, mode="continuous", batch=128, max_train_cells=None):
    """Descriptive action check, identical evaluation cells and weights for all three arms."""
    if batch < 1 or (max_train_cells is not None and max_train_cells < 1):
        raise ValueError("invalid fit budget")
    b = PreparedBundle(bundle)
    b.features({}, mode)
    arms = {"context": "context", "own": mode}
    models = {
        a: SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=0.02,
            shuffle=False,
            random_state=b.report["seed"],
        )
        for a in arms
    }
    train = (r for r in b.cells("train") if r["donor"] is not None)
    if max_train_cells is not None:
        train = islice(train, max_train_cells)
    nfit, pos, neg = 0, 0, 0
    while rows := list(islice(train, batch)):
        nfit += len(rows)
        pos += sum(r["yes"] for r in rows)
        neg += sum(r["no"] for r in rows)
        for a, m in arms.items():
            x = np.asarray([_design(b, r, m, "history") for r in rows])
            weights = np.asarray([(r["no"], r["yes"]) for r in rows]).ravel()
            use = weights > 0
            models[a].partial_fit(
                np.repeat(x, 2, axis=0)[use],
                np.tile([0, 1], len(x))[use],
                classes=[0, 1],
                sample_weight=weights[use].astype(float),
            )
    if not pos or not neg:
        return {
            "status": "insufficient_matched_training_or_action_variation",
            "train_cells": nfit,
        }
    losses = Counter()
    cells = outcomes = 0
    test = (r for r in b.cells("eval") if r["donor"] is not None)
    while rows := list(islice(test, batch)):
        cells += len(rows)
        yes = np.array([r["yes"] for r in rows])
        no = np.array([r["no"] for r in rows])
        outcomes += int(sum(yes + no))
        for a, base, hist in (
            ("context", "context", "history"),
            ("own", "own", "history"),
            ("swapped", "own", "other"),
        ):
            x = [_design(b, r, arms[base], hist) for r in rows]
            p = models[base].predict_proba(x)[:, 1]
            losses[a] += float(yes @ ((1 - p) ** 2) + no @ (p**2))
    if not outcomes:
        return {"status": "no_matched_evaluation", "train_cells": nfit}
    return {
        "status": "ok",
        "mode": mode,
        "matched_train_cells": nfit,
        "matched_eval_cells": cells,
        "matched_eval_opportunities": outcomes,
        "brier": {a: x / outcomes for a, x in losses.items()},
        "swapped_minus_own_brier": (losses["swapped"] - losses["own"]) / outcomes,
    }


def compare_bundles(paths, *, batch=128, max_train_cells=None):
    """Reject comparisons that vary source, split, target denominator or prototype budget."""
    result, reference, cluster_budget = {}, None, None
    for path in paths:
        b = PreparedBundle(path)
        r = b.report
        key = (r["manifest_sha256"], r["input_sha256"], r["matched_support"])
        if reference is not None and key != reference:
            raise ValueError(
                "cross-backend comparison requires identical sources, policy and matched support"
            )
        reference = key
        if r["backend"] in result:
            raise ValueError("duplicate backend")
        if r["k"]:
            budget = (r["k"], r["discovery_cap_per_view"], r["fit_rows"])
            if cluster_budget is not None and cluster_budget != budget:
                raise ValueError("different prototype fit budgets")
            cluster_budget = budget
            b.centers()
        result[r["backend"]] = {
            mode: check(path, mode=mode, batch=batch, max_train_cells=max_train_cells)
            for mode in (
                ("continuous", "prototype", "joint") if r["k"] else ("continuous",)
            )
        }
    if len(result) < 2:
        raise ValueError("compare two or more distinct backends")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument(
        "--compare-with",
        nargs="+",
        help="additional prepared bundles using identical observations",
    )
    p.add_argument(
        "--mode",
        choices=("context", "continuous", "prototype", "joint"),
        default="continuous",
    )
    p.add_argument("--max-train-cells", type=int)
    a = vars(p.parse_args())
    others = a.pop("compare_with")
    result = (
        compare_bundles([a["bundle"], *others], max_train_cells=a["max_train_cells"])
        if others
        else check(**a)
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
