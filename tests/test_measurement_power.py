"""Numerical oracles, material separation, independent directions and refusal."""

from dataclasses import replace
import json

import numpy as np
import pytest

from examples.measurement_study import simulated
from grain_core.evidence_panel import EvidenceEvent
from grain_core.measurement import (
    Panel,
    Reference,
    Candidate,
    fit_reference,
    estimate,
    estimate_many,
    plan_evidence,
    plan_design,
    track,
    scan,
    direction_support,
    liquid_step,
    combine,
    trajectory,
    decompose,
    fit_bridge,
    disjoint,
    reference_budget,
    marginal_gain,
)
from grain_core.measurement.reference import cells
from grain_core.measurement import shape


@pytest.fixture(scope="module")
def study():
    p = simulated(people=64)
    train = p.take(p.person != "0")
    return train, fit_reference(train), p.take(p.person == "0")


def test_compatible_events():
    ev = EvidenceEvent("id", "t", "p", "e", "basis", [0.1, 0.4], "root")
    panel = Panel.from_events(
        [ev, replace(ev, id="other"), replace(ev, id="missing", values=None)],
        reader="basis",
    )
    assert len(panel.x) == panel.missing == 1
    with pytest.raises(ValueError):
        Panel.from_events([ev], reader="other")
    with pytest.raises(ValueError):
        Panel.from_events([ev, replace(ev, values=[1, 2])], reader="basis")


def test_lineage(study):
    train, ref, p = study
    assert disjoint(train, p)
    for new in [
        replace(p, person=["1"] * len(p.x)),
        replace(p, reader="new"),
        replace(p, item=train.item[: len(p.x)]),
    ]:
        with pytest.raises(ValueError):
            estimate(ref, new)
        with pytest.raises(ValueError):
            disjoint(train, new)
    with pytest.raises(ValueError):
        estimate(ref, replace(p, scene=["novel"] * len(p.x)))
    with pytest.raises(ValueError):
        fit_reference(replace(train, thread=train.person))
    with pytest.raises(ValueError):
        fit_reference(train.take(np.arange(len(train.x)) == 0))


def test_frozen_reference(study):
    _, ref, p = study
    assert estimate(ref, p) == estimate(Reference.loads(ref.dumps()), p)
    bad = json.loads(ref.dumps())
    bad["center"][0][0] += 1
    with pytest.raises(ValueError):
        Reference.loads(json.dumps(bad))
    with pytest.raises(ValueError):
        p.x[0, 0] = 7


@pytest.mark.parametrize(
    "rows", [slice(None), slice(1, 23), slice(3, 6), slice(1, 18, 3)]
)
def test_gls_equals_dense(study, rows):
    _, ref, p = study
    p = p.take(rows)
    y, t, e, n = cells(ref, p)
    ans = estimate(ref, p)
    for j in range(y.shape[1]):
        O = np.diag(ref.noise[e, j] / n)
        O += (t[:, None] == t) * ref.day[j]
        O += (e[:, None] == e) * (ref.context[j] + ref.center_var[e, j])
        w = np.linalg.solve(O, np.ones(len(t)))
        variance = 1 / (1 / ref.prior[j] + w.sum())
        np.testing.assert_allclose(
            [variance, variance * w @ y[:, j]],
            [ans["variance"][j], ans["point"][j]],
            rtol=1e-10,
        )


@pytest.mark.parametrize("calendar", [False, True])
def test_batch_equivalence(calendar):
    panel = simulated(people=50)
    train = panel.take(panel.person.astype(int) > 24)
    test = panel.take(
        (panel.person.astype(int) <= 24) & (panel.item.astype(int) % 3 != 0)
    )
    ref = fit_reference(train, shared_calendar=calendar)
    point, var = estimate_many(ref, test)
    for i, p in enumerate(np.unique(test.person)):
        v = estimate(ref, test.take(test.person == p))
        np.testing.assert_allclose(point[i], v["point"], atol=1e-10)
        np.testing.assert_allclose(var[i], v["variance"], atol=1e-10)


def test_plus_one(study):
    _, ref, p = study
    offer = Candidate(1, 0)
    plan = plan_evidence(ref, p, [offer, Candidate(1, 3)])
    assert plan[1]["status"] == "unbridged"
    j = np.flatnonzero((p.occasion == "1") & (p.scene == "0"))[0]
    plus = Panel(
        np.vstack([p.x, p.x[j]]),
        np.append(p.person, "0"),
        np.append(p.occasion, "1"),
        np.append(p.scene, "0"),
        np.append(p.item, "independent"),
        p.reader,
    )
    got = np.array(estimate(ref, p)["variance"]) - estimate(ref, plus)["variance"]
    np.testing.assert_allclose(plan[0]["variance_reduction"], got, atol=1e-10)
    better = plan_design(ref, {"loud": [Candidate(0, 1)], "quiet": [Candidate(0, 0)]})
    assert better[0]["design"] == "quiet"
    with pytest.raises(ValueError):
        plan_design(ref, {"a": [offer], "b": [offer, offer]})


def test_schur_gain():
    V = np.array([[0.5]])
    for cross in (0, 0.5, 0.99, 1):
        g = marginal_gain(V, [[1]], [[1]], [1], 1, [cross], [1])
        assert g == pytest.approx(0.5 - 1 / (1 + 2 / (1 + cross)))
    with pytest.raises(ValueError):
        marginal_gain(V, [[1]], [[1]], [1], 1, [2], [1])
    assert reference_budget(
        [20, 40, 80], [0.4, 0.3, 0.25], population=80, additions=80
    )["gain"] == pytest.approx(0.025)


def test_endpoint_matching(study):
    _, ref, p = study
    a = track(ref, p, 0, 3)
    b = track(ref, p, 3, 0)
    np.testing.assert_allclose(a["point"], -np.array(b["point"]))
    np.testing.assert_allclose(a["error"], b["error"])
    unmatched = p.take(
        ((p.occasion == "0") & (p.scene == "1"))
        | ((p.occasion == "3") & (p.scene == "0"))
    )
    assert track(ref, unmatched, 0, 3)["decision"] == "insufficient"
    assert track(ref, p, 0, 8)["decision"] == "insufficient"
    moves = plan_evidence(ref, unmatched, [Candidate(3, 1)], endpoints=(0, 3))
    assert moves[0]["status"] == "creates_bridge"


def test_composition_and_cancellation():
    d = decompose([[5], [1], [np.nan]], [[np.nan], [4], [7]], [1, 3, 0], [0, 2, 6])
    assert sum(
        d[k][0] for k in ("within", "selection", "exits", "entries")
    ) == pytest.approx(50 / 8 - 8 / 4)
    p, se, s, mde = combine([[2], [-2]], [[1], [1]])
    assert p[0] == s[0] == 0 and se[0] < mde[0]


def test_orthogonal_repeat_support(study):
    rng = np.random.default_rng(10)
    x = rng.normal(size=(500, 2))
    x, _ = np.linalg.qr(x - x.mean(0))
    result = direction_support(x, x)
    assert len(result["axes"]) == 2
    assert {r["status"] for r in result["axes"]} == {"span_only"}
    train, _, _ = study
    assert scan(train, order=range(4), draws=29)["movement"]["people"] == 63
    with pytest.raises(ValueError):
        scan(train, order=[0, 1], draws=29)


def test_flow_and_clock():
    a = [[0, 1], [1, 0], [2, 3], [0, 5]]
    kw = dict(rest=[0, 0], target=[0.5, -0.5], leak=0.2, conductance=0.6, omega=0.8)
    b, _ = liquid_step(a, dt=1, **kw)
    c, _ = liquid_step(b, dt=1, **kw)
    d, _ = liquid_step(a, dt=2, **kw)
    np.testing.assert_allclose(c, d)
    assert trajectory(a, a, [0, 1, 3, 5])["trend"] == pytest.approx(1)
    with pytest.raises(ValueError):
        trajectory(a, a, [0, 1, 1, 4])


def test_bridge_shifts():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 2))
    y = x + 0.1 * rng.normal(size=x.shape)
    m = fit_bridge(
        x, y, np.arange(80), np.arange(40), np.arange(40, 60), reader="f", target="b"
    )
    with pytest.raises(ValueError):
        m.predict(x[:2], [0, 1], reader="f", target="b")
    with pytest.raises(ValueError):
        m.predict(x[-2:], [78, 79], reader="f", target="c")
    t = m.recalibrate(x[60:75], y[60:75], range(60, 75), reader="f", target="c")
    p, l, h = t.predict(x[-2:], [78, 79], reader="f", target="c")
    np.testing.assert_allclose(p, m.project(x[-2:], [78, 79], reader="f"))
    assert np.all(l <= p) and np.all(p <= h)
    with pytest.raises(ValueError):
        t.project(x[65:66], [65], reader="f")


def test_shape_contract(study):
    panel, _, p = study
    with pytest.raises(ValueError):
        shape.analyse(replace(panel, writer=None))
    r, m = shape.analyse(panel)
    assert r["decision"] == "insufficient"
    assert shape.place(m, p)["decision"] == "insufficient"


def test_prospective_power(study):
    from grain_core.measurement import power_curve

    _, ref, p = study
    choices = {
        "paired": [Candidate(t, e, count=4, cost=4) for t in (0, 3) for e in (0, 1)],
        "unmatched": [Candidate(0, 0, cost=16, count=16)],
    }
    forecast, missing = power_curve(ref, choices, [0, 3], [0, -0.2, 0.2, 1.2])
    got = track(ref, p, 0, 3)
    np.testing.assert_allclose(
        forecast["standardized_mde80"], got["standardized_mde80"]
    )
    a, b, c, d = np.asarray(forecast["per_coordinate"])
    np.testing.assert_allclose(a, 0.025 / 2)
    np.testing.assert_allclose(b, c)
    assert np.all(d >= c) and missing["status"] == "unmatched"


def test_text_and_missing():
    from grain_core.evidence_text import TextRecord

    rows = [
        TextRecord(str(i), "before", "a", "work", v)
        for i, v in enumerate(["yes", "no", "-"])
    ]
    panel = Panel.from_text(
        rows,
        encoder=lambda texts: [[len(t)] if t != "-" else None for t in texts],
        basis="length:v1",
        coordinates=["length"],
    )
    np.testing.assert_array_equal(panel.x, [[3], [2]])
    assert panel.missing == 1
    with pytest.raises(ValueError):
        Panel.from_text(rows)


def test_opposing_environment_motion(study):
    _, ref, p = study
    motion = np.where(p.scene == "0", 1.0, -1.0)[:, None] * np.array([2.0, 1.0])
    v = motion * (p.occasion == "3")[:, None]
    card = track(replace(ref, noise=np.ones_like(ref.noise)), replace(p, x=v), 0, 3)
    assert card["decision"] == "unresolved"
    np.testing.assert_allclose(card["point"], 0, atol=1e-12)
    np.testing.assert_allclose(
        card["replicated_geometry"]["cross_gram"], [[5, -5], [-5, 5]]
    )
    np.testing.assert_allclose(card["cancellation"], [2, 1])


def test_native_text_to_cli(tmp_path, monkeypatch, capsys):
    import sys
    from grain_core.liquid_instrument import fit_atlas
    from grain_core.measurement.__main__ import main

    corpus = [
        f"I checked the route near the {x}."
        for x in ("store", "school", "bridge", "port")
    ]
    corpus += [f"We agreed to fix the {x}." for x in ("sign", "door", "roof", "window")]
    atlas = fit_atlas(corpus, 2, "gmm_soft")

    def panel(people):
        return dict(
            records=[
                dict(
                    id=f"{p}/{t}/{r}",
                    actor=str(p),
                    window=str(t),
                    context="post",
                    text=corpus[(p + t + r) % len(corpus)],
                )
                for p in people
                for t in range(2)
                for r in range(3)
            ]
        )

    doc = dict(
        reference=panel(range(12)),
        target=panel([12]),
        atlas=atlas,
        endpoints=[0, 1],
        designs={"base": [dict(occasion=i, scene="post") for i in (0, 1)]},
    )
    file = tmp_path / "in.json"
    file.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv", ["measurement", str(file)])
    main()
    text = capsys.readouterr().out
    result = json.loads(text)
    assert result["motion"]["matched"] == ["post"]
    assert result["position"]["source_counts"]["observed"] == 6
    assert result["motion_designs"][0]["status"] == "model_only"
    assert corpus[0] not in text


def test_reference_sampling_and_maximum(study):
    from grain_core.measurement import reference_error, null_cutoff

    train, _, p = study
    report = reference_error(train, p, draws=7)
    assert min(report["reference"]) > 0
    np.testing.assert_allclose(
        report["total"], np.add(report["reference"], report["conditional"])
    )
    threaded = reference_error(
        replace(train, thread=train.item), replace(p, thread=p.item), draws=7
    )
    np.testing.assert_allclose(report["total"], threaded["total"])
    with pytest.raises(ValueError, match="shared thread"):
        fit_reference(replace(train, thread=train.occasion))
    assert null_cutoff(np.arange(200).reshape(100, 2), alpha=0.05) == 191
    with pytest.raises(ValueError):
        null_cutoff([[1, 2]])


def test_json_and_calendar(study):
    from grain_core.measurement.__main__ import run

    train, _, p = study

    def block(a):
        d = {
            k: getattr(a, k).tolist()
            for k in ("person", "x", "scene", "occasion", "item")
        }
        d["reader"] = a.reader
        return d

    def shock(a):
        return replace(a, x=a.x + 100 * (a.occasion == "3")[:, None])

    doc = dict(
        reference=block(shock(train)),
        target=block(shock(p)),
        endpoints=[0, 3],
        candidates=[{"occasion": 3, "scene": 1}],
    )
    observed = run(doc)
    assert observed["motion"]["decision"] == "observed_shift"
    adjusted = run(dict(doc, shared_calendar=True))
    assert max(abs(np.array(adjusted["motion"]["point"]))) < 5
    assert adjusted["motion"]["attributed_to_person"] is False
    json.dumps(adjusted, allow_nan=False)


def test_shape_requires_independent_instrument():
    rng = np.random.default_rng(99)
    n = 120
    i, t = np.indices((n, 16)).reshape(2, -1)

    def sample(offset):
        z = rng.choice([-4.0, 4.0], n) + rng.normal(size=n) * 0.3
        x = rng.normal(size=(len(t), 2)) * 0.75
        x[:, 0] += z[i]
        return Panel(
            x,
            i + offset,
            t,
            t // 2 % 2,
            np.arange(len(t)) + offset * 16,
            "demo",
            source=t // 2 % 2,
            writer=t % 2,
            part=t % 2,
        ), z

    training, _ = sample(0)
    test, z = sample(n)
    _, model = shape.analyse(training)
    check = Panel(
        z[:, None],
        n + np.arange(n),
        np.zeros(n, int),
        np.zeros(n, int),
        10000 + np.arange(n),
        "check",
        source=np.full(n, 2),
    )
    assert shape.confirm(model, test, check)["decision"] == "replicated_shape"
    with pytest.raises(ValueError):
        shape.confirm(model, test, replace(check, source=np.zeros(n, int)))
