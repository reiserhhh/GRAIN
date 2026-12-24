"""Paired CPU benchmark. Run python -m examples.benchmark_native --help."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from grain_core.byte_evidence import byte_return_profile
from grain_core.factor_discovery import _pooled_path_descriptors
from grain_core.liquid_instrument import _distances
from grain_core.measurement import (
    Panel,
    combine,
    estimate_many,
    fit_reference,
    liquid_step,
)
from grain_core.ml_prepare import encode_batch
from grain_core.riccati_mobius import ConstrainedRiccatiCell
from threadpoolctl import threadpool_limits

from grain_core import native, suica


def compare(a, b, atol):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((compare(a[k], b[k], atol) for k in a), default=0.0)
    if isinstance(a, (tuple, list)):
        return max(
            (compare(i, j, atol) for i, j in zip(a, b, strict=True)), default=0.0
        )
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a.iloc[:, :2], b.iloc[:, :2], check_exact=True)
        assert a.columns.equals(b.columns)
        return compare(a.iloc[:, 2:].to_numpy(), b.iloc[:, 2:].to_numpy(), atol)
    if isinstance(a, np.ndarray):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.dtype.kind not in "fc":
            np.testing.assert_array_equal(a, b)
            return 0.0
        np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=True)
        return float(np.max(np.abs(a - b), initial=0, where=np.isfinite(a)))
    if isinstance(a, float):
        assert abs(a - b) <= atol
        return abs(a - b)
    assert a == b
    return 0.0


def measure(fn, repeats, atol=1e-10):
    modes = ("python", "rust")
    times = {m: [] for m in modes}
    maximum = 0.0
    for i in range(repeats + 1):
        results = {}
        for m in modes if i % 2 == 0 else modes[::-1]:
            with native.use_engine(m):
                start = perf_counter()
                results[m] = fn()
                elapsed = perf_counter() - start
            if i:
                times[m].append(elapsed * 1000)
        maximum = max(maximum, compare(results["python"], results["rust"], atol))
    med = {k: float(np.median(v)) for k, v in times.items()}
    return {
        "max_abs": maximum,
        "median_ms": med,
        "speedup": med["python"] / med["rust"],
        "samples_ms": times,
    }


def cohort(v, tr, te):
    def panel(ix):
        p, e, j = np.indices((len(ix), 2, 16)).reshape(3, -1)
        return Panel(
            v[ix].reshape(-1, v.shape[-1]),
            ix[p],
            np.zeros(len(p), int),
            e,
            ix[p] * 32 + 16 * e + j,
            "benchmark:32",
        )

    with native.use_engine("python"):
        ref = fit_reference(panel(tr))
        target = panel(te)
    with native.use_engine("rust"):
        assert fit_reference(panel(tr)).dumps() == ref.dumps()

    def pipeline():
        r = fit_reference(panel(tr))
        return r.version, estimate_many(r, panel(te))

    return {
        "fit_and_estimate": pipeline,
        "estimate_new_panel": lambda: estimate_many(ref, panel(te)),
        "estimate_reuse": lambda: estimate_many(ref, target),
    }


def grouped():
    """Dense but unordered grids, measured separately from panel construction."""
    from grain_core.measurement.panel import codes

    rng = np.random.default_rng(491)
    p, t, e, _ = np.indices((1300, 8, 3, 3)).reshape(4, -1)
    ix = rng.permutation(len(p))
    p, t, e = p[ix], t[ix], e[ix]
    panel = Panel(rng.normal(size=(len(p), 8)), p, t, e, ix, "benchmark:8")
    # Materialize immutable indexes before timing the repeated-reference path.
    with native.use_engine("rust"):
        fit_reference(panel, shared_calendar=True)
    return {
        "group_index": lambda: codes(p, t, e),
        "fit_calendar": lambda: fit_reference(panel, shared_calendar=True).dumps(),
    }


def synthetic():
    rng = np.random.default_rng(431)
    v = rng.normal(size=(2372, 2, 16, 32)) + rng.normal(size=(2372, 1, 1, 32))
    cases = cohort(v, np.arange(907), np.arange(907, 2372))
    s = "The second pair didn't go back-to-back. More notes? " * 1000
    raw = s[:10000].encode()
    x = rng.normal(size=(8192, 64)).astype("f")
    c = rng.normal(size=(128, 64)).astype("f")
    cases["codebook"] = lambda: encode_batch(x, c)
    reduced = np.ascontiguousarray(x[:, :16], float)
    centers = np.ascontiguousarray(c[:32, :16], float)
    scale = centers**2 + 0.25
    cases["atlas"] = lambda: _distances(reduced, centers, scale)
    cases["slices"] = lambda: suica.fixed_token_slices_for_text(
        s, slice_tokens=64, stride=64, min_slice_tokens=1, max_slices=0
    )
    cases["bytes"] = lambda: byte_return_profile(raw)
    frame = pd.DataFrame({"user_id": rng.integers(0, 320, len(x)).astype(str)})
    ids = list(map(str, range(32)))
    probs = rng.dirichlet(np.ones(32), size=len(x))
    labels = probs.argmax(1)
    cases["nodes"] = lambda: (
        suica.hard_node_scores(frame, labels, ids),
        suica.soft_node_scores(frame, probs, ids),
    )
    paths = [rng.normal(size=(n, 64)) for n in rng.integers(2, 65, 400)]
    cases["dynamic"] = lambda: _pooled_path_descriptors(paths)
    a = rng.normal(size=(8192, 4, 32))
    variance = rng.uniform(0.1, 1.0, a.shape)
    cases["combine"] = lambda: combine(a, variance)
    states = rng.normal(size=(3, 200000, 2))
    cases["flow"] = lambda: liquid_step(*states, leak=0.4, conductance=0.2, omega=0.38)
    cell = ConstrainedRiccatiCell(4, 16)
    signals = rng.normal(size=(4, 1024, 4))
    cases["riccati"] = lambda: cell.rollout_sequential(signals, 0.1)
    return cases


def ltc():
    import torch
    from grain_core.liquid_instrument import call
    from grain_core.liquid_worker import Reader, process

    torch.manual_seed(431)
    weights = {k: v.detach().tolist() for k, v in Reader(5).state_dict().items()}
    paths = np.random.default_rng(431).dirichlet(np.ones(5), size=(8, 16)).tolist()
    req = {"mode": "score", "weights": weights, "paths": paths}
    # Use the old worker in process: don't attribute subprocess startup to the kernel.
    return lambda: process(req) if native.engine() is None else call(req, "local")


def workflow():
    """Score the handbook corpus, including factor projections, without training a net."""
    from unittest.mock import patch

    import torch
    from grain_core.liquid_worker import Reader, process

    from examples.handbook_study import corpus
    from grain_core import liquid_instrument as li

    torch.manual_seed(431)
    weights = {k: v.detach().tolist() for k, v in Reader(5).state_dict().items()}
    source = corpus("discovery", 16)
    texts = [s for e in source["episodes"] for s in e["events"]]
    with native.use_engine("python"):
        ref = {
            "version": li.VERSION,
            "worker": li.digest(li.WORKER.read_text()),
            "width": 0,
            "conditions": ["departure", "detour"],
            "atlas": li.fit_atlas(texts, 4, "gmm_soft"),
            "weights": weights,
        }
        items = li.episodes(source, 0)
        paths = li.native_paths(ref["atlas"], items)
        obs = process({"mode": "score", "weights": weights, "paths": paths})["paths"]
        li._finish(source, ref, items, paths, obs, True)
    target = corpus("calibration", 12)

    def score():
        if native.engine() is None:
            # Route only the transport in process. Use the actual reference worker.
            with patch.object(li, "call", lambda req, transport: process(req)):
                return li.score_batch([target], ref)
        return li.score_batch([target], ref)

    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", action="store_true", help="Measure unordered crossed panels")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--cohort",
        type=Path,
        help="Local only: NPZ with V[...,2,16,32], tr and te; replaces synthetic cases",
    )
    parser.add_argument(
        "--ltc", action="store_true", help="Include optional torch + ncps oracle"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--workflow",
        action="store_true",
        help="Run the separate synthetic raw-text to frozen factor comparison (torch + ncps)",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    if sum(map(bool, (args.workflow, args.cohort, args.groups))) > 1:
        parser.error("choose only one of --workflow, --groups, and --cohort")
    with threadpool_limits(limits=1):
        with native.use_engine("rust"):
            meta = native.runtime()
        if args.groups:
            cases = grouped()
        elif args.workflow:
            cases = {"text_to_factors": workflow()}
        elif args.cohort:
            with np.load(args.cohort, allow_pickle=False) as f:
                cases = cohort(f["V"], f["tr"], f["te"])
                meta.update(train=len(f["tr"]), test=len(f["te"]))
        else:
            cases = synthetic()
        if args.ltc:
            cases["ltc"] = ltc()
        limits = {"ltc": 2e-6, "text_to_factors": 2e-4}
        results = {
            k: measure(fn, args.repeats, limits.get(k, 1e-10))
            for k, fn in cases.items()
        }
    out = json.dumps(
        {
            "runtime": meta,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.system(),
            "cases": results,
        },
        allow_nan=False,
        indent=2,
    )
    if args.out:
        args.out.write_text(out + "\n")
    else:
        print(out)


if __name__ == "__main__":
    main()
