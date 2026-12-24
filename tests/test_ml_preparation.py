#!/usr/bin/env python3
import json
import sqlite3
import sys

import numpy as np
import pytest
from grain_core.evidence_text import TextRecord, iter_encoded_text_evidence
from grain_core.ml_training import PreparedBundle, check, compare_bundles

from examples.ml_prep_demo import make_example
from grain_core import ml_prepare as mp


@pytest.fixture
def manifest(tmp_path):
    return make_example(tmp_path / "input")


def modify(p, f):
    d = json.loads(p.read_text())
    f(d)
    p.write_text(json.dumps(d))


@pytest.mark.parametrize("backend", ["continuous", "minibatch", "emeans"])
def test_real_backends_and_samples(manifest, tmp_path, backend):
    if backend == "emeans":
        pytest.importorskip("faiss.contrib.e_means")
    bundle = tmp_path / "out"
    r = mp.prepare(manifest, bundle, backend=backend, k=3, cap=80, batch=7)
    assert r["matched_contrast_ready"]
    b = PreparedBundle(bundle)
    centers = b.centers()
    authors = [
        {row["actor"] for row in b.events(f)} for f in ("discovery", "train", "eval")
    ]
    assert sum(map(len, authors)) == len(set.union(*authors)) == 120
    assert r["event_observations"]["train"] == 4 * len(authors[1])
    assert len(
        list(b.masked_view("train", given="meaning", target="action"))
    ) == 2 * len(authors[1])
    for row in b.events("eval"):
        for v, part in row["views"].items():
            if backend != "continuous":
                np.testing.assert_allclose(
                    centers[v][part["code"]] + part["residual"], part["x"], atol=1e-6
                )
    for j, f in enumerate(("train", "eval"), 1):
        cells = list(b.cells(f))
        assert {c["actor"] for c in cells} == authors[j] == {c["donor"] for c in cells}
        assert all(c["actor"] != c["donor"] for c in cells)
        assert {c["context"] for c in cells} == (
            {"negotiation"} if f == "train" else {"independent-task"}
        )
        assert all(
            c["yes"] + c["no"] == 2 for c in cells
        )  # third eligible outcome unknown
        assert r["accounting"][f + "_outcome_unknown"] == len(cells)
        by_id = {c["actor"]: c for c in cells}
        assert all(c["other"] == by_id[c["donor"]]["history"] for c in cells)
    for mode in (
        ["continuous"]
        if backend == "continuous"
        else ["continuous", "prototype", "joint"]
    ):
        q = check(bundle, mode=mode)
        assert q["status"] == "ok" and q["matched_eval_opportunities"] == 2 * len(
            authors[2]
        )
    assert check(bundle, mode="context")["swapped_minus_own_brier"] == pytest.approx(0)


def test_preflight_and_unlinked_ids(manifest, tmp_path, monkeypatch):
    monkeypatch.setattr(
        mp, "_fit", lambda *a: pytest.fail("preflight fitted a codebook")
    )
    modify(manifest, lambda cfg: cfg["sources"][1].pop("actor_links"))
    folder = tmp_path / "out"
    r = mp.prepare(manifest, folder, preflight=True)
    assert not r["matched_contrast_ready"] and not r["matched_support"]
    assert "no_matched_cells:eval" in r["readiness_issues"]
    assert sorted(p.name for p in folder.iterdir()) == ["report.json"]
    with pytest.raises(ValueError, match="preflight"):
        PreparedBundle(folder)


def test_no_future_or_eval_fit(manifest, tmp_path):
    a = mp.prepare(manifest, tmp_path / "one", backend="minibatch", k=2, cap=80)
    data = manifest.parent / "prose.jsonl"
    cfg = json.loads(manifest.read_text())
    lines = data.read_text().splitlines()
    extra = []
    for i in range(1, len(lines)):
        row = json.loads(lines[i])
        if row["type"] != "event" or row["values"] is None:
            continue
        linked = "linked:" + cfg["sources"][0]["actor_links"][row["actor"]]
        if mp.author_split(linked, cfg) == "eval":
            row["values"][0] += 123
            lines[i] = json.dumps(row)
        extra.append(
            json.dumps(
                dict(
                    row,
                    id="later" + row["id"],
                    observation_id="later" + row["observation_id"],
                    window="late",
                )
            )
        )
    modify(manifest, lambda cfg: cfg["sources"][0]["windows"].update(late=5))
    data.write_text("\n".join(lines + extra) + "\n")
    b = mp.prepare(manifest, tmp_path / "two", backend="minibatch", k=2, cap=80)
    assert a["centers_digest"] == b["centers_digest"]
    assert a["input_sha256"] != b["input_sha256"]
    assert (tmp_path / "one/train.jsonl").read_bytes() == (
        tmp_path / "two/train.jsonl"
    ).read_bytes()
    assert (tmp_path / "one/eval.jsonl").read_bytes() != (
        tmp_path / "two/eval.jsonl"
    ).read_bytes()


@pytest.mark.parametrize(
    "fault", ["axes", "clock", "duplicate", "scope", "budget", "missing_optional"]
)
def test_fail_closed(manifest, tmp_path, monkeypatch, fault):
    opts = {}
    if fault == "axes":
        modify(manifest, lambda d: d["sources"][0]["basis"].update(action="different"))
    if fault == "clock":
        modify(manifest, lambda d: d["sources"][0]["windows"].clear())
    if fault == "scope":
        modify(manifest, lambda d: d["eval_contexts"].extend(d["history_contexts"]))
    if fault == "duplicate":
        p = manifest.parent / "tasks.jsonl"
        line = p.read_text().splitlines()[1]
        with p.open("a") as stream:
            stream.write(line + "\n")
    if fault == "budget":
        opts = {"cap": 10**9, "backend": "minibatch", "budget_mib": 1}
    if fault == "missing_optional":
        monkeypatch.setitem(sys.modules, "faiss.contrib.e_means", None)
        opts = {"backend": "emeans"}
    dest = tmp_path / "out"
    with pytest.raises((ValueError, sqlite3.IntegrityError, RuntimeError)):
        mp.prepare(manifest, dest, **opts)
    assert not dest.exists()


def test_frozen_encoder_ingress():
    records = [TextRecord(str(i), "w", "a", "c", "private sample") for i in range(3)]
    batches = []

    def encoder(texts):
        batches.append(len(texts))
        return [[1.0, 2.0]] * len(texts)

    spec, stream = iter_encoded_text_evidence(
        records,
        channel="sem",
        basis="fixed",
        coordinates=["x", "y"],
        encode=encoder,
        batch_size=2,
    )
    events = list(stream)
    assert (
        spec["sem"]["basis"] == "fixed"
        and batches == [2, 1]
        and [x.observation_id for x in events] == ["0", "1", "2"]
    )
    assert all(
        "private sample" not in repr(x) and x.id != x.observation_id for x in events
    )
    _, bad = iter_encoded_text_evidence(
        records, channel="sem", basis="x", coordinates=["x"], encode=lambda _: []
    )
    with pytest.raises(ValueError):
        list(bad)


def test_anonymous_reference_without_fabricated_people(manifest, tmp_path):
    def anon(cfg):
        cfg["sources"] = cfg["sources"][:1]
        src = cfg["sources"][0]
        src.pop("actor_links")
        src.update(
            role="reference_only", independence_note="Independent fabricated reference."
        )
        cfg.update(measures=[], criteria={}, train_contexts=[], eval_contexts=[])

    modify(manifest, anon)
    dest = tmp_path / "reference"
    r = mp.prepare(manifest, dest, backend="minibatch", k=3, cap=50)
    assert r["representation_ready"] and not r["matched_contrast_ready"]
    h = r["history"]["discovery"]["meaning"]
    assert h["actors"] == 0 and h["anonymous_reference_rows"] == 480
    b = PreparedBundle(dest)
    assert all(row["actor"] is None for row in b.events("discovery"))
    assert not list(b.windows("discovery")) and not list(b.cells("eval"))
    assert (
        len(list(b.masked_view("discovery", given="action", target="meaning"))) == 240
    )
    modify(manifest, lambda cfg: cfg["sources"][0].pop("independence_note"))
    with pytest.raises(ValueError, match="documented independence"):
        mp.prepare(manifest, tmp_path / "bad-ref", preflight=True)


def test_window_clock_not_record_id_and_singleton(manifest, tmp_path):
    cfg = json.loads(manifest.read_text())
    ev = next(
        actor
        for actor, alias in cfg["sources"][0]["actor_links"].items()
        if mp.author_split("linked:" + alias, cfg) == "eval"
    )
    cfg["sources"][0]["windows"]["earlier"] = -1
    manifest.write_text(json.dumps(cfg))
    path = manifest.parent / "prose.jsonl"
    with path.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "type": "event",
                    "id": "zzz",
                    "actor": ev,
                    "window": "earlier",
                    "context": "essay",
                    "channel": "meaning",
                    "values": [1, 0],
                }
            )
            + "\n"
        )
    dest = tmp_path / "bundle"
    r = mp.prepare(manifest, dest)
    b = PreparedBundle(dest)
    person = "linked:" + cfg["sources"][0]["actor_links"][ev]
    bags = [
        (order, len(list(items)))
        for (actor, order), items in b.windows("eval")
        if actor == person
    ]
    assert bags == [(-1, 1), (0, 4)]
    single = next(row for row in b.cells("eval") if row["actor"] == person)
    assert single["other"] is None and single["donor"] is None
    assert r["matched_support"]["eval"]["matched_actors"] == 36


def test_same_material_comparison(manifest, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    mp.prepare(manifest, a)
    mp.prepare(manifest, b, backend="minibatch", k=3)
    result = compare_bundles([a, b])
    assert result["continuous"]["continuous"] == result["minibatch"]["continuous"]
    modify(manifest, lambda cfg: cfg.update(seed=1))
    mp.prepare(manifest, tmp_path / "new")
    with pytest.raises(ValueError, match="identical sources"):
        compare_bundles([b, tmp_path / "new"])


def test_wrong_criterion_and_ineligible(manifest, tmp_path):
    modify(
        manifest, lambda d: d["sources"][1]["criteria"].update(verify="reader-guess")
    )
    with pytest.raises(ValueError, match="criterion"):
        mp.prepare(manifest, tmp_path / "bad", preflight=True)
    modify(manifest, lambda d: d["sources"][1].update(criteria=d["criteria"]))
    path = manifest.parent / "tasks.jsonl"
    lines = path.read_text().splitlines()
    r = json.loads(lines[1])
    with path.open("a") as stream:
        stream.write(
            json.dumps(dict(r, id="impossible", eligible=False, outcome=False)) + "\n"
        )
    with pytest.raises(ValueError, match="opportunity"):
        mp.prepare(manifest, tmp_path / "bad", preflight=True)
