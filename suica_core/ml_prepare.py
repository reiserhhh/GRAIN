#!/usr/bin/env python3
"""Offline ML preparation from numeric GRAIN evidence streams. No scoring changes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import tempfile
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby, islice
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from .evidence_panel import Coverage, EvidenceEvent
from .evidence_stream import iter_stream, namespace_source
from .native import engine

VERSION = "grain.ml-prep.v1"
BACKENDS = ("continuous", "minibatch", "emeans")


def _string(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("expected a nonempty identifier")
    return s


def _names(xs):
    if not isinstance(xs, list) or not xs or len(set(map(_string, xs))) != len(xs):
        raise ValueError("expected a nonempty list of distinct names")
    return set(xs)


def _dump(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _hash(x):
    return hashlib.sha256(_dump(x).encode()).hexdigest()


def author_split(actor, cfg):
    bucket = int(_hash([cfg["seed"], actor])[:16], 16) % 100
    d, t = cfg["split_percent"][:2]
    return "discovery" if bucket < d else "train" if bucket < d + t else "eval"


def _policy(cfg):
    if (
        cfg["schema_version"] != VERSION
        or type(cfg["seed"]) is not int
        or not 0 <= cfg["seed"] < 2**32
    ):
        raise ValueError("invalid manifest version or seed")
    parts = cfg["split_percent"]
    if (
        len(parts) != 3
        or any(type(i) is not int or i < 1 for i in parts)
        or sum(parts) != 100
    ):
        raise ValueError("split_percent must divide 100 across discovery/train/eval")
    h, t, e = (
        (
            set()
            if cfg["measures"] == [] and key != "history_contexts" and cfg[key] == []
            else _names(cfg[key])
        )
        for key in ("history_contexts", "train_contexts", "eval_contexts")
    )
    if h & t or h & e or t & e or type(cfg["history_through"]) is not int:
        raise ValueError(
            "history, train and eval contexts must be disjoint; supply a cutoff"
        )
    _names([s["name"] for s in cfg["sources"]])
    _names(list(cfg["views"]))
    if cfg["measures"] != []:
        _names(cfg["measures"])
    if set(cfg["criteria"]) != set(cfg["measures"]):
        raise ValueError("each target must declare an independently recorded criterion")
    for definition in cfg["criteria"].values():
        _string(definition)
    for spec in cfg["views"].values():
        _names(spec["coordinates"])
        _string(spec["basis"])
    return h, t, e


def _setup(db):
    db.executescript("""
        CREATE TABLE seen(kind, id, PRIMARY KEY(kind,id)) WITHOUT ROWID;
        CREATE TABLE address(obs PRIMARY KEY, win, actor, ctx) WITHOUT ROWID;
        CREATE TABLE readers(obs, channel, PRIMARY KEY(obs,channel)) WITHOUT ROWID;
        CREATE TABLE history(actor, fold, source, ctx, win, obs, view, x,
                             PRIMARY KEY(actor,view,obs)) WITHOUT ROWID;
        CREATE INDEX by_discovery ON history(fold,view,actor,obs);
        CREATE TABLE targets(actor, fold, source, ctx, win, measure, yes INTEGER, no INTEGER,
                             PRIMARY KEY(actor,source,ctx,win,measure)) WITHOUT ROWID;
        CREATE TABLE profiles(actor PRIMARY KEY, signature, features) WITHOUT ROWID;
        CREATE TABLE clock(source,win,ordinal INTEGER,PRIMARY KEY(source,win)) WITHOUT ROWID;
    """)


class _DigestReader:
    def __init__(self, stream, hasher):
        self.stream, self.hasher = stream, hasher

    def readline(self, n):
        line = self.stream.readline(n)
        self.hasher.update(line.encode())
        return line


def _ingest(db, path, cfg):
    h, t, e = _policy(cfg)
    diagnostics = Counter()
    digests = {}
    for source in cfg["sources"]:
        name = source["name"]
        role = source.get("role", "linked_or_local")
        if role not in ("linked_or_local", "reference_only"):
            raise ValueError("unknown source role")
        anonymous = role == "reference_only"
        if anonymous and (
            not isinstance(source.get("independence_note"), str)
            or not source["independence_note"].strip()
            or source.get("actor_links")
            or source["criteria"]
        ):
            raise ValueError(
                "reference_only requires documented independence and no actor links or targets"
            )
        basis, contexts, windows = (
            source[key] for key in ("basis", "contexts", "windows")
        )
        criteria = source["criteria"]
        if any(
            cfg["criteria"].get(m) != definition for m, definition in criteria.items()
        ):
            raise ValueError("source criterion definition differs from the manifest")
        if any(type(v) is not int for v in windows.values()):
            raise ValueError("window orders must be comparable integers")
        db.executemany(
            "INSERT INTO clock VALUES(?,?,?)",
            ((name, w, o) for w, o in windows.items()),
        )
        for ctx in contexts.values():
            _string(ctx)
        hasher = hashlib.sha256()
        with (path.parent / source["path"]).open(encoding="utf8", newline="") as inp:
            channels, rows = iter_stream(_DigestReader(inp, hasher))
            if set(basis) != set(channels):
                raise ValueError(
                    "each source channel needs an encoder/basis declaration"
                )
            for view, dims in channels.items():
                if cfg["views"].get(view) != {
                    "coordinates": dims,
                    "basis": basis[view],
                }:
                    raise ValueError(f"incompatible coordinates or basis: {view}")
            _, scoped = namespace_source(
                name,
                channels,
                rows,
                actor_aliases=source.get("actor_links", {}),
                shared_channels=list(channels),
                shared_measures=criteria,
            )
            prefix = name + ":"
            for row in scoped:
                win = row.window.removeprefix(prefix)
                if win not in windows:
                    raise ValueError(f"undeclared window in {name}: {win}")
                ctx = (
                    None
                    if row.context is None
                    else contexts[row.context.removeprefix(prefix)]
                )
                if isinstance(row, Coverage):
                    if type(row.complete) is not bool:
                        raise ValueError("invalid coverage flag")
                    diagnostics["coverage_declarations"] += 1
                    continue  # coverage alone never supplies an action label
                event = isinstance(row, EvidenceEvent)
                db.execute(
                    "INSERT INTO seen VALUES(?,?)",
                    ("event" if event else "opportunity", row.id),
                )
                if anonymous and not event:
                    raise ValueError(
                        "reference_only streams may not supply opportunities"
                    )
                fold = "discovery" if anonymous else author_split(row.actor, cfg)
                early = windows[win] <= cfg["history_through"]
                if event:
                    obs = row.observation_id or row.id
                    addr = (row.window, row.actor, row.context)
                    db.execute(
                        "INSERT OR IGNORE INTO address VALUES(?,?,?,?)", (obs, *addr)
                    )
                    if (
                        db.execute(
                            "SELECT win,actor,ctx FROM address WHERE obs=?", (obs,)
                        ).fetchone()
                        != addr
                    ):
                        raise ValueError(
                            "one observation reused at a different address"
                        )
                    db.execute("INSERT INTO readers VALUES(?,?)", (obs, row.channel))
                    if row.values is None:
                        diagnostics["unscored_view_records"] += 1
                        continue
                    x = np.asarray(row.values, dtype="<f4")
                    if (
                        x.shape != (len(channels[row.channel]),)
                        or not np.isfinite(x).all()
                    ):
                        raise ValueError("invalid vector width or nonfinite value")
                    if early and ctx in h:
                        db.execute(
                            "INSERT INTO history VALUES(?,?,?,?,?,?,?,?)",
                            (
                                f"reference:{name}" if anonymous else row.actor,
                                fold,
                                name,
                                ctx,
                                win,
                                obs,
                                row.channel,
                                x.tobytes(),
                            ),
                        )
                    else:
                        diagnostics["nonhistory_view_records"] += 1
                else:
                    if any(
                        z is not None and type(z) is not bool
                        for z in (row.eligible, row.outcome)
                    ):
                        raise ValueError("opportunity flags must be booleans or null")
                    if row.eligible is not True and row.outcome is not None:
                        raise ValueError("outcome without a known opportunity")
                    if row.measure not in criteria:
                        diagnostics["other_measures"] += 1
                        continue
                    if early or not (
                        (fold == "train" and ctx in t) or (fold == "eval" and ctx in e)
                    ):
                        diagnostics["outside_target_split"] += 1
                        continue
                    if row.eligible is not True or row.outcome is None:
                        key = (
                            "eligibility_unknown"
                            if row.eligible is None
                            else "ineligible"
                            if not row.eligible
                            else "outcome_unknown"
                        )
                        diagnostics[f"{fold}_{key}"] += 1
                        continue
                    db.execute(
                        """INSERT INTO targets VALUES(?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET
                                  yes=yes+excluded.yes,no=no+excluded.no""",
                        (
                            row.actor,
                            fold,
                            name,
                            ctx,
                            win,
                            row.measure,
                            int(row.outcome),
                            int(not row.outcome),
                        ),
                    )
        digest = hasher.hexdigest()
        if digest in digests.values():
            raise ValueError(
                "identical evidence stream supplied as independent sources"
            )
        digests[name] = digest
    db.commit()
    return {"input_sha256": digests, "accounting": dict(diagnostics)}


def _matrix(rows):
    return np.stack([np.frombuffer(blob, dtype="<f4") for blob in rows])


def _reservoir(db, view, cap, d, seed):
    rng = np.random.default_rng(seed)
    buf = np.empty((cap, d), dtype=np.float32)
    n = 0
    for n, (blob,) in enumerate(
        db.execute(
            "SELECT x FROM history WHERE fold='discovery' AND view=? ORDER BY actor,obs",
            (view,),
        ),
        1,
    ):
        j = n - 1 if n <= cap else rng.integers(n)
        if j < cap:
            buf[j] = np.frombuffer(blob, dtype="<f4")
    return buf[: min(cap, n)]


def _fit(x, backend, k, seed):
    if backend == "continuous":
        return np.empty((0, x.shape[1]), dtype=np.float32)
    if len(x) < k:
        raise ValueError("insufficient discovery vectors for requested prototypes")
    if backend == "emeans":
        try:
            from faiss.contrib.e_means import NumpyEmeans
        except ImportError as exc:
            raise RuntimeError(
                "emeans requires faiss.contrib.e_means.NumpyEmeans; no fallback"
            ) from exc
        centers, _ = NumpyEmeans(x.shape[1], k, nepochs=5, seed=seed).train(x)
    else:
        centers = (
            MiniBatchKMeans(n_clusters=k, n_init=3, random_state=seed)
            .fit(x)
            .cluster_centers_
        )
    c = np.asarray(centers, dtype="<f4")
    if c.shape != (k, x.shape[1]) or not np.isfinite(c).all():
        raise ValueError("invalid fitted centers")
    return c


def encode_batch(x, centers):
    """Continuous values stay available; callers can also train on per-event codes/residuals."""
    x = np.asarray(x, dtype="<f4")
    if x.ndim != 2 or x.shape[1] != centers.shape[1] or not np.isfinite(x).all():
        raise ValueError("incompatible input for frozen centers")
    if not len(centers):
        return x, None, None
    ext = engine()
    if ext is not None and x.shape[1] and np.isfinite(centers).all():
        labels = ext.nearest(
            np.ascontiguousarray(x, dtype=float),
            np.ascontiguousarray(centers, dtype=float),
        )
    else:
        labels = cdist(x, centers, metric="sqeuclidean").argmin(axis=1)
    return x, labels, x - centers[labels]


def _profiles(db, cfg, books, batch):
    order = sorted(cfg["views"])
    support = {v: Counter() for v in order}
    rows = db.execute(
        "SELECT actor,view,source,ctx,win,x,fold FROM history ORDER BY actor,view,obs"
    )
    for actor, data in groupby(rows, key=lambda r: r[0]):
        channels, exposures = {}, set()
        for view, records in groupby(data, key=lambda r: r[1]):
            c = books[view]
            sums = np.zeros(c.shape[1])
            residual = np.zeros_like(sums)
            hist = np.zeros(len(c), dtype=np.int64)
            n = 0
            while block := list(islice(records, batch)):
                if not actor.startswith("reference:"):
                    exposures.update((view, *r[2:5]) for r in block)
                x, z, delta = encode_batch(_matrix(r[5] for r in block), c)
                n += len(x)
                sums += x.sum(axis=0, dtype=np.float64)
                if z is not None:
                    hist += np.bincount(z, minlength=len(c))
                    residual += delta.sum(axis=0, dtype=np.float64)
                    if block[0][6] == "discovery":
                        support[view].update(z.tolist())
            channels[view] = {
                "n": n,
                "continuous": (sums / n).tolist(),
                "frequency": (hist / n).tolist(),
                "residual": (residual / n).tolist() if len(c) else [],
            }
        if actor.startswith("reference:"):
            continue
        db.execute(
            "INSERT INTO profiles VALUES(?,?,?)",
            (actor, _dump(sorted(exposures)), _dump(channels)),
        )
    return {view: [support[view][i] for i in range(len(books[view]))] for view in order}


def _export(db, out, seed):
    # Derange distinct authors within identical target cell and observed history exposures.
    db.create_function(
        "lot", 1, lambda actor: _hash(["donor", seed, actor]), deterministic=True
    )
    query = """WITH paired AS (
        SELECT t.*, p.features, p.signature,
            COALESCE(LEAD(actor) OVER w, FIRST_VALUE(actor) OVER w) donor
        FROM targets t JOIN profiles p USING(actor)
        WINDOW w AS (PARTITION BY fold,source,ctx,win,measure,signature ORDER BY lot(actor),actor)
        ) SELECT a.*, b.features FROM paired a JOIN profiles b ON b.actor=a.donor
        ORDER BY fold,source,ctx,win,measure,actor"""
    counts = Counter()
    with (
        (out / "train.jsonl").open("x") as train,
        (out / "eval.jsonl").open("x") as test,
    ):
        for (
            actor,
            fold,
            source,
            ctx,
            win,
            measure,
            yes,
            no,
            own,
            sig,
            donor,
            other,
        ) in db.execute(query):
            matched = donor != actor
            row = {
                "actor": actor,
                "source": source,
                "context": ctx,
                "window": win,
                "measure": measure,
                "yes": yes,
                "no": no,
                "history": json.loads(own),
                "history_exposure": json.loads(sig),
                "donor": donor if matched else None,
                "other": json.loads(other) if matched else None,
            }
            (train if fold == "train" else test).write(_dump(row) + "\n")
            counts[f"{fold}_cells"] += 1
            counts[f"{fold}_matched_cells"] += int(matched)
            counts[f"{fold}_matched_opportunities"] += (yes + no) * matched
    return dict(counts)


def _event_exports(db, out, books, batch):
    """One observation, multiple readers. SQL order is for grouping, never an event clock."""
    cur = db.execute(
        "SELECT fold,actor,obs,source,ctx,win,ordinal,view,x FROM history JOIN clock USING(source,win) "
        "ORDER BY fold,actor,ordinal,obs,view"
    )
    counts = Counter()
    with ExitStack() as files:
        writers = {
            f: files.enter_context((out / f"events-{f}.jsonl").open("x"))
            for f in ("discovery", "train", "eval")
        }
        grouped = groupby(cur, key=lambda r: r[:7])
        while True:
            block = [
                (key, {r[7]: r[8] for r in records})
                for key, records in islice(grouped, batch)
            ]
            if not block:
                break
            encoded = [{} for _ in block]
            for view, centers in books.items():
                ids = [i for i, (_, obs) in enumerate(block) if view in obs]
                if not ids:
                    continue
                x, codes, residual = encode_batch(
                    _matrix(block[i][1][view] for i in ids), centers
                )
                for j, i in enumerate(ids):
                    encoded[i][view] = {
                        "x": x[j].tolist(),
                        "code": int(codes[j]) if codes is not None else None,
                        "residual": residual[j].tolist()
                        if residual is not None
                        else None,
                    }
            for ((fold, actor, obs, source, ctx, win, ordinal), _), views in zip(
                block, encoded, strict=True
            ):
                writers[fold].write(
                    _dump(
                        {
                            "actor": None if actor.startswith("reference:") else actor,
                            "observation": obs,
                            "source": source,
                            "context": ctx,
                            "window": win,
                            "window_order": ordinal,
                            "views": views,
                        }
                    )
                    + "\n"
                )
                counts[fold] += 1
    return dict(counts)


def _support(db):
    """Count available matched supervision before fitting or importing optional backends."""
    rows = db.execute(
        "SELECT DISTINCT actor,view,source,ctx,win FROM history WHERE fold != 'discovery' ORDER BY actor,view,source,ctx,win"
    )
    db.execute("CREATE TEMP TABLE exposure(actor PRIMARY KEY, sig) WITHOUT ROWID")
    for actor, rs in groupby(rows, key=lambda r: r[0]):
        db.execute(
            "INSERT INTO exposure VALUES(?,?)", (actor, _dump([r[1:] for r in rs]))
        )
    query = """SELECT fold,count(*),count(DISTINCT actor),sum(yes),sum(no),sum(n>1),
        count(DISTINCT CASE WHEN n>1 THEN actor END),sum((n>1)*yes),sum((n>1)*no)
        FROM (SELECT t.*,count(*) OVER
        (PARTITION BY fold,source,ctx,win,measure,sig) n FROM targets t JOIN exposure USING(actor))
        GROUP BY fold"""
    keys = (
        "supported_cells",
        "supported_actors",
        "yes",
        "no",
        "matched_cells",
        "matched_actors",
        "matched_yes",
        "matched_no",
    )
    return {
        fold: dict(zip(keys, counts, strict=True))
        for fold, *counts in db.execute(query)
    }


def prepare(
    manifest,
    output,
    *,
    backend="continuous",
    k=8,
    cap=10000,
    batch=256,
    budget_mib=512,
    preflight=False,
):
    """Build a new directory atomically. Preflight only indexes and counts; it never fits."""
    path, dest = Path(manifest), Path(output)
    if dest.exists() or backend not in BACKENDS or min(k, cap, batch, budget_mib) < 1:
        raise ValueError(
            "need a new destination, supported backend and positive limits"
        )
    cfg = json.loads(path.read_text())
    _policy(cfg)
    if backend != "continuous" and cap < k:
        raise ValueError("discovery cap smaller than k")
    dims = [len(v["coordinates"]) for v in cfg["views"].values()]
    # Guard our dense arrays (not an RSS promise for third-party fitters or SQLite).
    estimate = (
        (sum(dims) * k * 4 + cap * max(dims) * 4 + batch * (sum(dims) * 16 + k * 8))
        if backend != "continuous"
        else batch * sum(dims) * 12
    )
    if estimate > budget_mib * 1024**2:
        raise ValueError("dense array estimate exceeds budget")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "bundle"
        out.mkdir(mode=0o700)
        db = sqlite3.connect(Path(tmp) / "stage.sqlite")
        try:
            _setup(db)
            report = _ingest(db, path, cfg)
            report.update(
                schema_version=VERSION,
                backend=backend,
                k=k if backend != "continuous" else 0,
                discovery_cap_per_view=cap,
                seed=cfg["seed"],
                views=cfg["views"],
                manifest_sha256=_hash(cfg),
                dense_array_bytes_estimate=estimate,
                preflight_only=preflight,
                fit_rows={},
                history={},
                targets={},
            )
            report["policy"] = {
                key: cfg[key]
                for key in (
                    "split_percent",
                    "history_through",
                    "history_contexts",
                    "train_contexts",
                    "eval_contexts",
                    "measures",
                    "criteria",
                )
            }
            report["versions"] = {}
            for pkg in ("numpy", "scipy", "scikit-learn", "faiss-cpu"):
                try:
                    report["versions"][pkg] = version(pkg)
                except PackageNotFoundError:
                    report["versions"][pkg] = None
            report["stage_disk_bytes"] = (Path(tmp) / "stage.sqlite").stat().st_size
            report["scratch_free_bytes"] = shutil.disk_usage(tmp).free
            for fold, view, n, people, anonymous in db.execute(
                """SELECT fold,view,count(*),count(DISTINCT CASE WHEN actor NOT LIKE 'reference:%' THEN actor END),
                sum(actor LIKE 'reference:%') FROM history GROUP BY fold,view"""
            ):
                report["history"].setdefault(fold, {})[view] = {
                    "rows": n,
                    "actors": people,
                    "anonymous_reference_rows": anonymous,
                }
            for fold, n, people, outcomes in db.execute(
                "SELECT fold,count(*),count(DISTINCT actor),sum(yes+no) FROM targets GROUP BY fold"
            ):
                report["targets"][fold] = {
                    "cells": n,
                    "actors": people,
                    "known_eligible": outcomes,
                }
            report["matched_support"] = support = _support(db)
            report["readiness_issues"] = []
            if backend == "emeans":
                try:
                    from faiss.contrib.e_means import NumpyEmeans

                    report["backend_available"] = callable(NumpyEmeans)
                except ImportError:
                    report["backend_available"] = False
            else:
                report["backend_available"] = True
            if not report["backend_available"]:
                report["readiness_issues"].append("missing_emeans_backend")
            for v in cfg["views"]:
                n = report["history"].get("discovery", {}).get(v, {}).get("rows", 0)
                if n < (1 if backend == "continuous" else k):
                    report["readiness_issues"].append(f"insufficient_discovery:{v}")
            report["representation_ready"] = not report["readiness_issues"]
            for fold in ("train", "eval"):
                if not support.get(fold, {}).get("matched_cells"):
                    report["readiness_issues"].append(f"no_matched_cells:{fold}")
            if not all(
                support.get("train", {}).get(c) for c in ("matched_yes", "matched_no")
            ):
                report["readiness_issues"].append("no_matched_training_variation")
            if not preflight:
                books = {}
                with threadpool_limits(limits=1):
                    for view, spec in sorted(cfg["views"].items()):
                        d = len(spec["coordinates"])
                        if not report["history"].get("discovery", {}).get(view):
                            raise ValueError(f"no discovery support for view: {view}")
                        x = (
                            _reservoir(db, view, cap, d, cfg["seed"])
                            if backend != "continuous"
                            else np.empty((0, d), dtype=np.float32)
                        )
                        books[view] = _fit(x, backend, k, cfg["seed"])
                        report["fit_rows"][view] = len(x)
                    report["discovery_cluster_counts"] = _profiles(
                        db, cfg, books, batch
                    )
                # Numbered slots avoid using external channel names as archive paths.
                np.savez(
                    out / "centers.npz",
                    **{f"v{i}": c for i, c in enumerate(books.values())},
                )
                report["centers_digest"] = {
                    view: hashlib.sha256(c.tobytes()).hexdigest()
                    for view, c in books.items()
                }
                report["event_observations"] = _event_exports(db, out, books, batch)
                report["export"] = _export(db, out, cfg["seed"])
                for fold in ("train", "eval"):
                    usable = report["export"].get(f"{fold}_cells", 0)
                    report["export"][f"{fold}_cells_without_history"] = (
                        report["targets"].get(fold, {}).get("cells", 0) - usable
                    )
                    if report["export"].get(f"{fold}_matched_cells", 0) != support.get(
                        fold, {}
                    ).get("matched_cells", 0):
                        raise RuntimeError(
                            "preflight/export matched denominator mismatch"
                        )
            report["matched_contrast_ready"] = not report["readiness_issues"]
            (out / "report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            )
        finally:
            db.close()
        if dest.exists():
            raise FileExistsError(dest)
        out.rename(dest)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("output")
    p.add_argument("--backend", choices=BACKENDS, default="continuous")
    for arg, default in [("k", 8), ("cap", 10000), ("batch", 256), ("budget-mib", 512)]:
        p.add_argument("--" + arg, type=int, default=default)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    print(json.dumps(prepare(**vars(a)), indent=2))


if __name__ == "__main__":
    main()
