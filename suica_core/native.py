"""Optional GRAIN CPU engine; the Python path is also the numerical oracle."""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache

from suica_core import _engine_override as _backend


@lru_cache(maxsize=1)
def _load():
    try:
        import grain_native
    except ModuleNotFoundError as e:
        if e.name != "grain_native":
            raise
        return None
    if getattr(grain_native, "API_VERSION", None) != 1:
        raise ImportError("incompatible grain-native wheel; rebuild from native/")
    return grain_native


def engine():
    mode = _backend.get() or os.environ.get("GRAIN_ENGINE", "auto")
    if mode == "python":
        return None
    if mode not in ("auto", "rust"):
        raise ValueError("GRAIN_ENGINE must be auto, python or rust")
    module = _load()
    if mode == "rust" and module is None:
        raise RuntimeError("GRAIN_ENGINE=rust requires the wheel built from native/")
    return module


@contextmanager
def use_engine(name):
    """Temporarily change engines in this context, including nested studies."""
    if name not in ("auto", "python", "rust"):
        raise ValueError("unknown GRAIN engine")
    token = _backend.set(name)
    try:
        engine()
        yield
    finally:
        _backend.reset(token)


def runtime():
    module = engine()
    if module is None:
        return {"engine": "python"}
    arch, threads, neon, avx2, fma = module.info()
    return {
        "engine": "rust",
        "api": module.API_VERSION,
        "arch": arch,
        "threads": threads,
        "neon": neon,
        "avx2": avx2,
        "fma": fma,
    }


if __name__ == "__main__":
    print(runtime())
