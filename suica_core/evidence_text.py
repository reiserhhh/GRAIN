#!/usr/bin/env python3
"""Frozen native GRAIN text adapter for the common observation panel."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

import numpy as np

from .evidence_panel import EvidenceEvent
from .liquid_instrument import _AtlasLocator, digest


@dataclass(frozen=True, slots=True)
class TextRecord:
    id: str
    window: str
    actor: str
    context: str
    text: str


def native_text_evidence(atlas: dict, records: Iterable[TextRecord]):
    """Return channel definitions and records, with no text in the output."""
    schema, rows = iter_native_text_evidence(atlas, records)
    return schema, list(rows)


def iter_native_text_evidence(
    atlas: dict, records: Iterable[TextRecord], *, batch_size: int = 512
):
    """Yield native readings in bounded batches from a single compiled reference."""
    if type(batch_size) is not int or not 1 <= batch_size <= 512:
        raise ValueError("batch_size must be an integer between 1 and 512")
    channel = f"native-text:{digest(atlas)}"
    schema = {channel: tuple(atlas["labels"])}

    def stream():
        pending = iter(records)
        locator = None
        while rows := list(islice(pending, batch_size)):
            if locator is None:
                locator = _AtlasLocator(atlas)
            vectors, covered = locator.locate([row.text for row in rows])
            for row, v, ok in zip(rows, vectors, covered, strict=True):
                yield EvidenceEvent(
                    row.id,
                    row.window,
                    row.actor,
                    row.context,
                    channel,
                    v.tolist() if ok else None,
                )

    return schema, stream()


def iter_encoded_text_evidence(
    records, *, channel, basis, coordinates, encode, batch_size=128
):
    """Adapt a caller-owned frozen local encoder; encode(texts) returns one vector or None per row."""
    if not all(isinstance(k, str) and k.strip() for k in (channel, basis)):
        raise ValueError("declare a channel and an immutable encoder/basis identifier")
    if isinstance(coordinates, str):
        raise TypeError("coordinates must be an ordered sequence")
    labels = list(coordinates)
    if (
        not labels
        or not all(isinstance(k, str) and k.strip() for k in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("expected unique coordinate names")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    def stream():
        pending = iter(records)
        while batch := list(islice(pending, batch_size)):
            for row, v in zip(batch, encode([r.text for r in batch]), strict=True):
                if v is not None:
                    v = np.asarray(v, dtype=np.float32)
                    if v.shape != (len(labels),) or not np.isfinite(v).all():
                        raise ValueError("encoder returned invalid vector")
                    v = v.tolist()
                yield EvidenceEvent(
                    f"encoded:{len(channel)}:{channel}:{row.id}",
                    row.window,
                    row.actor,
                    row.context,
                    channel,
                    v,
                    observation_id=row.id,
                )

    return {channel: {"basis": basis, "coordinates": labels}}, stream()
