"""A single versioned reading space, keyed by physical material, not row number."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import numpy as np
from ..native import engine


class _GuardIds(frozenset):
    """Sort the immutable overlap guard once, only when it is serialized."""

    @cached_property
    def ordered(self):
        return tuple(sorted(self))


def _ucs4(x):
    return np.ascontiguousarray(x).view(np.uint32).reshape(len(x), -1)


def _column(values, size, name):
    x = np.asarray(values)
    if x.shape != (size,) or x.dtype.kind not in "iuUS":
        raise ValueError(f"{name}: supply one string or integer per row")
    ext = engine()
    if ext is not None and (
        x.dtype.kind == "i" or (x.dtype.kind == "u" and x.itemsize < 8)
    ):
        dtype = np.empty(0, dtype=x.dtype).astype(str).dtype
        raw = ext.decimal_ids(
            np.ascontiguousarray(x, dtype=np.int64), dtype.itemsize // 4
        )
        return raw.view(dtype).ravel()
    x = x.astype(str)
    if (
        not np.all(np.char.str_len(np.char.strip(x)))
        or np.isin(x, ["None", "nan"]).any()
    ):
        raise ValueError(f"{name}: missing key")
    return x


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    person: np.ndarray
    occasion: np.ndarray
    scene: np.ndarray
    item: np.ndarray
    reader: str
    source: np.ndarray | None = None
    part: np.ndarray | None = None
    writer: np.ndarray | None = None
    thread: np.ndarray | None = None
    missing: int = 0

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        if x.ndim != 2 or not min(x.shape) or not np.isfinite(x).all():
            raise ValueError("need a nonempty finite rows x coordinates matrix")
        if not isinstance(self.reader, str) or not self.reader.strip():
            raise ValueError("declare a frozen reader/basis version")
        fields = {}
        for key in (
            "person",
            "occasion",
            "scene",
            "item",
            "source",
            "part",
            "writer",
            "thread",
        ):
            v = getattr(self, key)
            if key in ("person", "occasion", "scene", "item") or v is not None:
                fields[key] = _column(v, len(x), key)
        ext = engine()
        if ext is not None:
            first, inverse = ext.intern(_ucs4(fields["item"]))
        else:
            _, first, inverse = np.unique(
                fields["item"], return_index=True, return_inverse=True
            )
        if len(first) < len(x):
            row = first[inverse.ravel()]
            if not np.array_equal(x, x[row]) or any(
                not np.array_equal(v, v[row]) for v in fields.values()
            ):
                raise ValueError("conflicting evidence or provenance for the same item")
        for key, v in {"x": x, **fields}.items():
            a = v[first]
            if key != "x":
                # Underlying ID bytes must be immutable for a reusable index.
                a = np.frombuffer(a.tobytes(), dtype=a.dtype)
            a.flags.writeable = False
            object.__setattr__(self, key, a)

    @cached_property
    def _native_index(self):
        ext = engine()
        out = {}
        for k in ("person", "occasion", "scene", "thread"):
            col = getattr(self, k)
            if col is None:
                continue
            first, ids = ext.intern(_ucs4(col))
            names = col[first]
            names.flags.writeable = ids.flags.writeable = False
            out[k] = (names, ids)
        return out

    @cached_property
    def _native_keys(self):
        ext = engine()
        unique = {"item": self.item, "person": self._native_index["person"][0]}
        if self.thread is not None:
            unique["thread"] = self._native_index["thread"][0]
        return {k: _GuardIds(ext.digest_ids(_ucs4(v))) for k, v in unique.items()}

    def _levels(self, column):
        if engine() is not None:
            return self._native_index[column][0]
        return np.unique(getattr(self, column))

    def __reduce__(self):
        # Revalidate lineage in the receiving process; don't pickle native caches.
        return (type(self), tuple(getattr(self, k) for k in self.__dataclass_fields__))

    @classmethod
    def from_events(cls, events, *, reader, **metadata):
        """Consume one channel of EvidenceEvents. Metadata follows input row order."""
        rows = list(events)
        if any(row.channel != reader for row in rows):
            raise ValueError("mixed or unknown reader")
        mask = np.array([row.values is not None for row in rows], bool)
        observed = [row for row in rows if row.values is not None]
        return cls(
            [r.values for r in observed],
            [r.actor for r in observed],
            [r.window for r in observed],
            [r.context for r in observed],
            [r.observation_id or r.id for r in observed],
            reader,
            missing=int((~mask).sum()),
            **{k: np.asarray(v)[mask] for k, v in metadata.items() if v is not None},
        )

    def take(self, rows):
        return Panel(
            self.x[rows],
            self.person[rows],
            self.occasion[rows],
            self.scene[rows],
            self.item[rows],
            self.reader,
            **{
                k: getattr(self, k)[rows]
                for k in ("source", "part", "writer", "thread")
                if getattr(self, k) is not None
            },
        )

    @classmethod
    def from_text(
        cls,
        records,
        *,
        atlas=None,
        encoder=None,
        basis=None,
        coordinates=None,
        **metadata,
    ):
        """Read native TextRecords or an explicitly versioned local encoder."""
        from ..evidence_text import (
            iter_encoded_text_evidence,
            iter_native_text_evidence,
        )

        if (atlas is None) == (encoder is None):
            raise ValueError("provide exactly one frozen reader")
        if atlas is not None:
            schema, events = iter_native_text_evidence(atlas, records)
        else:
            import json

            if coordinates is None or isinstance(coordinates, str):
                raise ValueError("supply ordered encoder coordinates")
            labels = list(coordinates)
            channel = json.dumps(
                [basis, labels], ensure_ascii=True, separators=(",", ":")
            )
            schema, events = iter_encoded_text_evidence(
                records,
                channel=channel,
                basis=basis,
                coordinates=labels,
                encode=encoder,
            )
        return cls.from_events(events, reader=next(iter(schema)), **metadata)


def disjoint(*panels):
    """Verify independent cohorts; use global, not per-person, thread/item keys."""
    if len({(p.reader, p.x.shape[1]) for p in panels}) != 1:
        raise ValueError("incompatible reader or feature dimensions")
    if len({panel.thread is not None for panel in panels}) > 1:
        raise ValueError("inconsistent thread conventions")
    for k in ("person", "item", "thread"):
        seen = set()
        for p in panels:
            if getattr(p, k) is not None:
                keys = set(getattr(p, k))
                if not seen.isdisjoint(keys):
                    raise ValueError(f"{k} overlap across cohorts")
                seen.update(keys)
    return True


def codes(*columns, return_first=False):
    # Ordered integer cell IDs without the structured-array sort on every row.
    flat = None
    if all(a.dtype.kind in "iu" for a in columns):
        dims = tuple(int(a.max()) + 1 for a in columns)
        span = np.prod(dims, dtype=object)
        if span <= np.iinfo(np.intp).max:
            flat = np.ravel_multi_index(columns, dims)
            if flat.ndim == 1 and flat.dtype == np.int64 and span <= 4 * flat.size:
                group = getattr(engine(), "dense_groups", None)
                if group is not None:
                    ids, first = group(flat, span, return_first)
                    return (ids, first) if return_first else ids
    result = np.unique(
        np.column_stack(columns) if flat is None else flat,
        axis=0 if flat is None else None,
        return_inverse=True,
        return_index=return_first,
    )
    ids = result[-1].ravel()
    return (ids, result[1]) if return_first else ids


def averages(x, keys):
    ext = engine()
    if (
        ext is not None
        and len(x)
        and x.ndim == 2
        and x.shape[1]
        and keys.dtype.kind in "iu"
        and keys.max() <= 2 * len(keys)
    ):
        return ext.averages(
            np.ascontiguousarray(x, dtype=float),
            np.ascontiguousarray(keys, dtype=np.int64),
        )
    n = np.bincount(keys)
    sums = np.zeros((len(n), x.shape[1]))
    np.add.at(sums, keys, x)
    return sums / n.clip(min=1)[:, None], n
