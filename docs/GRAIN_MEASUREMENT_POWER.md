# Measuring position and change from repeated text

[Optional Rust CPU engine: install, replay and paired benchmarks](GRAIN_NATIVE_ENGINE.md) · `python -m grain_core.native`

**GRAIN | opt-in measurement API | power-v1 | 2026-12-24**

[Current toolchain](GRAIN_CURRENT_TOOLCHAIN.md) · [Worked example](../examples/measurement_study.py) · [Tests](../tests/test_measurement_power.py)

Use this layer when a corpus contains **multiple people, repeated material and known observation opportunities**. It estimates a location in an existing reading space, a matched change and how much additional evidence could help. Existing readers, scores and sealed releases keep their original meanings. There is no new default person classifier or named personality scale.

**中文速查。** 先固定读者和参照人群，再用 `estimate` 定位新人。用 `track` 看同环境位移、环境选择与进出，打开 `by_scene` 和 `replicated_geometry` 检查相消。用 `plan_evidence` 决定下一份材料补在哪里，或用 `power_curve` 比较同预算方案。`unresolved` 表示分辨率不足；`insufficient` 表示缺少可比观测。只想查看示例时运行下方第一条命令。

**日本語。** 参照集団の中での位置と、同じ人の変化を別々に推定します。場面の構成が変わった場合は `composition`、場面によって変化の向きが異なる場合は `by_scene` を確認します。検出力曲線は観測計画用のモデル値です。

## 1. Start with the local example

From the repository root with its main dependencies installed:

```sh
python -m examples.measurement_study
python -m pytest -q tests/test_measurement_power.py
```

The example simulates four visits and two scenes. The first person is not used to fit the reference. Nothing is downloaded or stored.

```python
import numpy as np
from examples.measurement_study import simulated
from grain_core.measurement import (
    Candidate, Reference, estimate, estimate_many, fit_reference,
    plan_design, plan_evidence, power_curve, reference_error, scan, track,
)

panel = simulated()
train = panel.take(panel.person != "0")
target = panel.take(panel.person == "0")
ref = fit_reference(train)
frozen = Reference.loads(ref.dumps())
support = scan(train, order=[0, 1, 2, 3])
position = estimate(frozen, target)
motion = track(frozen, target, 0, 3)
print(position["standardized"], position["interval90"])
print(motion["decision"], motion.get("by_scene"), motion.get("mde80"))
print(plan_evidence(ref, target, [Candidate(3, 0), Candidate(3, 1)], endpoints=(0, 3)))

designs = {
    name: [Candidate(t, e, count=n, cost=n)
           for t in (0, 3) for e, n in enumerate(counts)]
    for name, counts in [("balanced", (4, 4)), ("concentrated", (7, 1))]
}
print(plan_design(ref, designs))
print(power_curve(ref, designs, (0, 3)))
point, variance = estimate_many(ref, target)
print(np.unique(target.person), point, variance)
print(reference_error(train, target, draws=20))
```

## 2. Supply text or readings

- `Panel(x, person, occasion, scene, item, reader)` takes a finite rows-by-coordinates matrix, four aligned ID arrays and a version string covering the reader, basis and coordinate order. IDs are integers or strings and are compared as strings. Use unique **physical** material IDs across all folds, including derivatives. Exact repeats of an ID collapse, conflicting repeats fail. Different IDs do not establish independence.
- `Panel.from_events(events, reader=channel)` takes one existing evidence channel (native, bytes or other frozen readings). `observation_id`, when present, is the physical key. Never concatenate several views of one item as independent repeats.
- `Panel.from_text(records, atlas=fitted_atlas)` reads existing `grain_core.evidence_text.TextRecord(id, window, actor, context, text)` entries. Alternatively supply `encoder=batch_function, basis="model:revision", coordinates=["x","y"]` instead of `atlas`. Return one vector or `None` per text. Fit the atlas or encoder on separate training material. Missing readings are excluded and counted at ingestion; an empty observed panel fails. Keep the original opportunity ledger, since `take` subsets observed rows only.
- Optional row metadata: `thread` collapses dependent pieces of a conversation to one block in the continuous estimator. Keep one independent person/occasion/scene per thread. `source`, `writer` and `part` describe provenance for the optional shape procedure. Split authors, threads, derived samples and shared source pools upstream. `disjoint` checks supplied person/item/thread IDs, not raw content.
- `fit_reference` requires at least eight people by default, three per scene, within-cell replication for each scene and linked scenes. Use real repeated visits to identify occasion scatter. One collection occasion supports cross-sectional placement only. Save the reference privately: overlap guards are hashed IDs, not anonymization. Supply the same reader and block convention at scoring time.

The CLI accepts a JSON object with `reference` and `target`, each containing the six named Panel arguments above, using JSON arrays. Alternatively supply a top-level frozen `atlas` and put `{"records":[...],"metadata":{...}}` in each block. Optional top-level fields: `shared_calendar`, `scan`, `order`, `endpoints` (two visit IDs), `candidates` (list of Candidate objects) and `designs` (map from name to equal-cost lists). A candidate is e.g. `{"occasion":"3","scene":"0","count":2,"cost":2}`. The CLI fits a reference from the input and prints JSON; use the Python API for a previously frozen reference.

```sh
python -m grain_core.measurement input.json
```

## 3. Read each result in its own units

| Question | Entry point | Interpretation |
|---|---|---|
| Which directions recur? | `scan`, `direction_support` | Position and first-to-last changes use separate replicate cross-covariances. Provide complete visit order for movement. The empirical rank range, bootstrap cone, paired tails and projection overlap describe support. `span_only` means interpret the subspace jointly, never the arbitrary axes. A direction is not a construct. |
| Where in the reference? | `estimate` | Coordinates relative to environment centers. `point` and `interval90` are in reader units, `standardized` in reference SDs. `information_bits` is model variance reduction, not textual entropy or a count of facts. |
| How fast in bulk? | `estimate_many` | Returns points and variances in `np.unique(panel.person)` order. Reuses equal designs, not other newcomers' readings. For individual cards use `estimate`. |
| What moved? | `track` | Compare two specified endpoints. `composition` is an exact raw mean-change decomposition: within shared scenes + selection + entries + exits. Matched `point` is a different, precision-weighted estimate. Missing endpoints or no common scene yield `insufficient`. |
| Did scenes cancel? | `by_scene`, `scene_error`, `cancellation` | Matched-scene order. Weighted mean absolute change minus absolute pooled change is positive for opposing contributions. `replicated_geometry.cross_gram` uses alternate independent blocks at each endpoint; off-diagonals are cross-scene dot products. Its own scene list excludes cells without two blocks. Negative diagonals remain visible as uncertainty. |
| Is the movement collective? | `fit_reference(..., shared_calendar=True)` | Estimate contemporaneous offsets using other people in each date/scene. Unknown calendar cells fail. `observed_shift` uses raw dates; `adjusted_shift` is relative to the cohort. Neither attributes a cause. `unresolved` means no coordinate crossed the threshold. |
| Trend or local motion? | `trajectory(a,b,times)` | At least four paired, increasing visits in two independent environments. Separates linear trend agreement and local residual agreement. `liquid_step` propagates a frozen two-coordinate chart with relaxation, forcing, rotation and diffusion. These parameters are supplied, not inferred as individual traits. |

The model uses scene centers plus a person level, person-by-scene and person-by-occasion effects, and block noise. It estimates diagonal variance components by replication. For each coordinate with residual covariance `R` and reference variance `v`, posterior variance is `V = 1/(1/v + 1'R⁻¹1)` and the point estimate is `V 1'R⁻¹ y`. The solver works on the smaller crossed design, not a dense text-by-text matrix. Intervals condition on that model. `reference_error` resamples whole people and separates average conditional variance from across-reference variation. It requires sufficient coverage in the resamples.

## 4. Decide what to collect next

`plan_evidence` compares additions **before reading their contents**. A candidate's cost is the total for its independent blocks. Specify a direction in reader coordinates or use total reference-standardized variance reduction. An endpoint contrast uses only matched environments; `creates_bridge` is newly identified, not infinite gain. `plan_design` compares whole equal-cost plans. `marginal_gain` handles explicit noise correlations via a Schur complement. `reference_budget` extrapolates a training-only reference learning curve, separate from another text by this person.

`power_curve` predicts signed hits per coordinate under Gaussian errors at each specified reference-SD dose. Zero gives a two-sided false alarm probability. `track` and the curve default to a family alpha of .025 across coordinates for one contrast. `null_cutoff` can replace the threshold with a maximum over all planned looks on independent null people. These forecasts are conditional. Evaluate signed hits, false alarms, missing opportunities and uncertainty on separate trials before choosing a design.

## 5. Use optional checks separately

**Transfer.** `fit_bridge(x,y,person,training,calibration,reader=...,target=...)` takes one aligned vector pair per person, with disjoint integer row indices. `project` returns point predictions; `predict` adds coordinate-wise marginal prediction intervals for the specified observable target. A new environment needs separate people for `recalibrate`. It preserves the point operator. Intervals on future readings do not describe coverage of a person's latent psychology.

**Shape.** `from grain_core.measurement import shape`. Call `report, model = shape.analyse(train)` with two environment parts per person and known source, occasion, scene and writer. The numerical kernel is GRAIN's gr_tool_v1. A candidate departure from unimodality is not a personality type. `shape.place(model, newcomers)` gives conditional group codes (0 abstains) in sorted ID order. `shape.confirm(model, newcomers, independent, axis=0)` needs a prespecified one-coordinate reading for the same newcomers, from a separate source and disjoint materials. It checks coverage (at least 80%), both sides (at least 20 each) and explained variance on **all** newcomers. The lower diagnostic uses a first-order approximation and a conservative 8/9 screen; it is not a universal guarantee. Do not search validation instruments for a passing result.

## 6. Evaluation snapshot

- In a two-scene Gaussian benchmark with 16 blocks per person the smallest tested change clearing the joint sign and false-alarm rules went from 1.2 to 0.8 reference SD. The same design family reduced location RMSE by 8.78% versus the strongest uniform comparator, short of the prespecified 10% promotion criterion. Allocation remains advisory.
- On 46,880 previously encoded blocks from 1,465 people, median batch scoring took 0.108 s versus 0.444 s for individual cards (three repeats, one local CPU thread, excluding encoding, panel construction and reference fitting). Maximum absolute point difference was below 2e-17. Hardware and design reuse affect throughput.
- In a third-environment replay with 849 people, transferring intervals unchanged covered 74.18% of the later coordinates. Local recalibration covered 90.06% by widening the intervals. The point predictions stayed fixed. These are development replays, not independent validation of human traits.
