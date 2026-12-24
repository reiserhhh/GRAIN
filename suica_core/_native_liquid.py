"""Convert the existing frozen ncps reader protocol, without torch or retraining."""

import numpy as np


def frozen_score(req, ext):
    paths = [np.ascontiguousarray(p, dtype=np.float32) for p in req["paths"]]
    if not paths or paths[0].ndim != 2:
        raise ValueError("empty or invalid liquid batch")
    d = paths[0].shape[1]
    if any(
        a.ndim != 2
        or len(a) == 0
        or a.shape[1] != d
        or not np.isfinite(a).all()
        or (a < 0).any()
        or not np.allclose(a.sum(1), 1.0, atol=1e-5)
        for a in paths
    ):
        raise ValueError("expected complete sequences of native node memberships")
    shapes = {"head.weight": (d, 8), "head.bias": (d,)}
    for key in ("gleak", "vleak", "cm"):
        shapes["cell." + key] = (24,)
    for prefix, n in (("", 24), ("sensory_", d + 1)):
        for key in ("w", "sigma", "mu", "erev", "sparsity_mask"):
            shapes["cell." + prefix + key] = (n, 24)
    for suffix in ("w", "b"):
        shapes["cell.input_" + suffix] = (d + 1,)
        shapes["cell.output_" + suffix] = (8,)
    params = {k: np.asarray(v, dtype=np.float32) for k, v in req["weights"].items()}
    if {k: v.shape for k, v in params.items()} != shapes:
        raise ValueError("expected frozen GRAIN 24-state reader weights")
    raw = ext.ltc({k: v.ravel().tolist() for k, v in params.items()}, paths)
    out = []
    for p, row in zip(paths, raw, strict=True):
        n = len(p)
        v = row.reshape(-1, d)
        out.append(
            {
                "readout": v[:n].tolist(),
                "reset": v[n : 2 * n].tolist(),
                "all_missing": v[2 * n : 3 * n].tolist(),
                "reverse_endpoint": v[3 * n].tolist(),
                "middle_swap_endpoint": v[3 * n + 1].tolist() if n >= 4 else None,
                "missing_effect": v[3 * n + 2 :].reshape(n, n, d).tolist(),
            }
        )
    return {"paths": out}
