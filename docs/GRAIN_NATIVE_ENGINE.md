# GRAIN Native Engine 0.1.1

The CPU extension runs behind the existing Python API. Use it to process more observations per second without changing the scoring model. The old reader term “native” still denotes an atlas channel; it is not the choice of execution engine.

**中文。** 保留 Python 研究接口。在当前机器上编译一次即可自动调用 Rust。需要严格复跑时选 `GRAIN_ENGINE=python`；只让液态神经网络回到原版时用 `GRAIN_LTC=worker`。下表中的原文流程使用合成材料，真实缓存只用于参照拟合和批量估计。

**日本語。** Python の研究用 API は従来どおりです。利用するマシンごとにビルドしてください。測定値を従来の方法で再計算するには `GRAIN_ENGINE=python` を指定します。処理時間の短縮は測定精度の向上を意味しません。

[Toolchain](GRAIN_CURRENT_TOOLCHAIN.md) · [Benchmark source](../examples/benchmark_native.py) · [Paired samples and errors](../reports/performance/GRAIN_NATIVE_20261224.json) · [Parity tests](../tests/test_native_engine.py)

## Install once per host

Start in the repository root in a virtual environment with the main dependencies, pip and a current stable Rust toolchain (tested rustc 1.100.1; Python 3.12 and 3.14; NumPy 2.4.4). The optional extension requires CPython 3.11+ and NumPy 2. A compiler/linker is required on the build host. Ordinary Python-only installs do not need Cargo, Rust or PyTorch.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock-main.txt
bash scripts/build_grain_native.sh
python -m grain_core.native
python -m examples.measurement_study
```

The installer checks the lockfile and uses pip with Maturin, PyO3, rust-numpy and Rayon. Set `PYTHON` to an existing virtualenv interpreter if not activated. Standard Rust installations use PATH. An isolated rustup installation may instead set `GRAIN_RUST_HOME` to the parent of its `cargo/` and `rustup/` directories. Set `CARGO_TARGET_DIR` to a local build directory when the checkout is on removable storage. No OS-wide shell configuration is required.

**Do not distribute the resulting wheel.** Its filename describes an architecture, not its complete instruction set. `-C target-cpu=native` permits host-specific instructions. Rebuild on each host after moving machines or changing native sources. Python import does not build, download or dispatch remote jobs. Without the extension, auto mode uses Python. To remove it, run `python -m pip uninstall grain-native`.

## Switch without changing experiments

```python
from grain_core.native import runtime, use_engine
from grain_core.measurement import estimate_many

print(runtime())
# ref and panel are the same objects used by the existing measurement API.
with use_engine("python"):
    old_points, old_variances = estimate_many(ref, panel)
with use_engine("rust"):
    points, variances = estimate_many(ref, panel)
```

- `GRAIN_ENGINE=auto` uses the installed extension when available. `rust` requires a compatible extension; `python` disables it. An incompatible ABI is an error, not a silent retry. The context manager overrides the environment in the current Python context. Both public and compatibility imports share it.
- `GRAIN_NUM_THREADS` sets a process-local Rayon budget before the first call, including `runtime()`. Default up to 8, maximum 64, 1 for serial execution. Start a fresh process to change it. Forked children use serial kernels if they inherited an initialized pool. For multiprocessing, set 1 per worker or use spawn with an explicit budget. Bound BLAS separately. Parallelism is inside a call; no guarantee of concurrent Python calls.
- `GRAIN_LTC=worker` selects the original local scoring worker while leaving the other kernels enabled. The original worker needs PyTorch and ncps. For an exact archived replay use the archived dependencies and `GRAIN_ENGINE=python`. Set the environment for external child processes; a context manager is local.
- Persist runtime metadata alongside results, not in the frozen reference. Never modify inputs concurrently. The compiled wheel alone does not install the Python research package; run the checkout on PYTHONPATH.

## Where execution changes

| Path | Native work | Kept in Python or specialized libraries |
| --- | --- | --- |
| Text and bytes | ASCII token spans for strings of at least 64 characters; exact within-run byte-return expectations | Unicode and short text use the original tokenizer; slice policy and feature meanings unchanged |
| Atlas and ML | Hard node histograms, soft node aggregation, diagonal GMM and tree distances up to 16 axes, tiled nearest-code assignments | TF-IDF, SVD, softmax, fitting, Faiss E-means and training remain with their existing backends |
| Dynamics | Six per-coordinate path descriptors reset at cell boundaries; matched changes, liquid steps and sequential Riccati-Mobius recurrence | Nonfinite inputs to descriptors, custom Riccati cells, broadcast variance and specialized solvers keep their established paths |
| Frozen LTC | Local 24-state, 8-motor, six-step cell; sparse currents, shared prefixes for removals, independent resets, reverse, swap, all-missing and signed effects | Training, SSH and custom worker code keep the original protocol. The full missing-effect output is still quadratic in episode length |
| Measurement | Fixed-width IDs, ordered interning, deduplication, SHA-256 overlap guards, group reductions, crossed variance solves up to 128 on the smaller side, uniform-design batching | Calendar correction, larger dense solves, decisions, interval interpretation, coverage and study design stay in the research layer |
| Cohort turnover | One indexed pass with Rust grouped means by window, condition and author | Existing weighting, entry, departure, matched-change and empty-window conventions |

The engine keeps independent coordinates, paths or groups parallel, rather than reordering every sum. Small work stays serial. In particular, the codebook kernel processes 16 centers at once without allocating the full distance matrix. Frozen atlas comparisons retain the short-axis pairwise reduction; the separate ML codebook uses the original ordered squared distances and first-minimum rule. Immutable ID columns allow reusing indexes and hashes. Repeated calls still validate overlap and compute numerical results afresh.

## Changes in 0.1.1

Dense integer combinations use a bounded counting table instead of sorting
twice for group codes and first rows. The batch estimator likewise uses a
stable counting permutation for compact grids, preserving the within-cell
summation order. Tables are limited to four slots per input row. Sparse,
overflowing or non-integer grids retain the general grouping paths. A 0.1.0
wheel is still usable through API 1; rebuild it to enable the new kernels.

Reference fitting reuses the immutable panel's occasion and scene indexes.
Overlap guards preserve their set semantics and cache sorted IDs only on
serialization or fingerprinting. This costs one additional reference per
cached ID, not another copy of each string. New or changed guard sets are
serialized independently; no text or ID is kept in a global cache.

Run `python -m examples.benchmark_native --groups --repeats 5` for the
unordered calendar workload, or the default benchmark for new-panel and
reused-panel estimates. Results measure runtime, not statistical accuracy.

### 0.1.0 vs 0.1.1 on the same host

Median milliseconds for 93,600 shuffled observations (1,300 people, eight
occasions, three scenes, three replicates, eight numeric axes). Reference
timings include calendar correction, overlap guards, fingerprint and JSON
serialization on the **same previously indexed panel**, not ingestion.

| Work | Apple M4 | AMD EPYC 7443 |
| --- | ---: | ---: |
| Group IDs | 6.990 → 0.726 (9.63x) | 4.798 → 1.290 (3.72x) |
| Reference fit and serialization | 210.35 → 95.66 (2.20x) | 629.77 → 392.08 (1.61x) |

[Paired timings](../reports/performance/GRAIN_NATIVE_GROUPS_20261224.json)
use the same benchmark driver against checkout `2370309` and the updated
checkout, each with its own wheel. Order: old, new, new, old. Each process
alternated Python and Rust, one warm-up and five timed pairs per task.
The table pools the ten Rust samples per release. Within each host the
group IDs and serialized references were byte-identical across both versions
and agreed exactly with the Python backend. Both machines were shared; the
EPYC samples varied substantially with other workloads.

## 0.1.0 benchmarks, 2026-12-24

Wall time in **milliseconds, Python → Rust (speedup)**. One warm-up per backend, seven paired calls with alternating order, ratio of medians. BLAS and OpenMP limited to one thread. Both computers were shared with other workloads. Apple M4 used 4 Rayon workers; AMD EPYC 7443 used 6. Separate one-worker runs are in the JSON. Compiled binaries showed NEON `fmul.2d` on Apple and packed YMM arithmetic on AMD (AVX2 and FMA target features enabled). These are not isolated estimates of the gain from any one instruction.

### Real vector replay, Apple M4 only

The previous Git revision `bd6e54b` was separately loaded under its own import namespace. Same cached input and IDs: 907 reference people, 1,465 application people, two scenes, 16 blocks per scene, 32 coordinates. Building both panels, fitting the reference and calculating points **and** variances: **261.56 → 83.18 ms (3.14×)**. Reference serialization matched exactly. Maximum absolute differences: points 1.39e-17, variances 1.36e-20. Input vectors were already computed. This is not raw-text timing.

A second run used the switchable Python backend against Rust on the same cache:
- `fit_and_estimate`: 253.90 → 77.44 (3.28×).
- `estimate_new_panel`: 135.34 → 32.10 (4.22×).
- `estimate_reuse`: 110.79 → 4.67 (23.74×).

Only the last row reuses the target panel. No previous estimate is reused. No text, IDs, scores or reference artifacts are distributed with these results.

### Raw-text workflow, synthetic

With a common fitted atlas and axes, seeded untrained reader weights, 16 synthetic source writers and 12 application writers, 48 application episodes, 6 events each: Mac **256.58 → 22.55 (11.38×)**, Linux **727.06 → 68.18 (10.66×)**. Includes text handling, node assignment, traces, static/dynamic/hybrid features and available projections. Excludes source fitting, evaluation of human traits, interpreter startup and network transport. Both use the real local scoring implementation in process. This example does not assign a score to axes with no supported factors.

The largest absolute differences across these nested outputs were 9.91e-5 and 6.55e-5. Float32 gate/reduction differences can be magnified by dynamic ratios and standardization. Small changes near an axis cutoff can matter. The fixture comparison limits are 2e-4 for this workflow, 2e-6 for the LTC traces and 1e-10 for other continuous benchmarks, not universal error bounds. Discrete outputs, identities and reference versions are also checked.

### Synthetic components

| Case | Mac M4 | Linux EPYC |
| --- | ---: | ---: |
| `fit_and_estimate` | 255.86 → 80.96 (3.16×) | 648.70 → 345.71 (1.88×) |
| `estimate_new_panel` | 133.45 → 29.81 (4.48×) | 346.64 → 144.57 (2.40×) |
| `estimate_reuse` | 106.54 → 2.91 (36.56×) | 229.27 → 22.97 (9.98×) |
| `codebook` | 19.04 → 4.52 (4.21×) | 21.13 → 2.66 (7.95×) |
| `atlas` | 9.55 → 1.58 (6.04×) | 131.97 → 2.67 (49.49×) |
| `slices` | 1.60 → 0.49 (3.27×) | 2.41 → 0.70 (3.44×) |
| `bytes` | 26.67 → 0.23 (115.75×) | 33.40 → 0.60 (55.38×) |
| `nodes` | 297.04 → 4.17 (71.19×) | 370.11 → 6.26 (59.12×) |
| `dynamic` | 33.41 → 3.69 (9.06×) | 154.27 → 26.71 (5.78×) |
| `combine` | 5.50 → 4.65 (1.18×) | 109.61 → 53.41 (2.05×) |
| `flow` | 1.34 → 0.69 (1.95×) | 48.43 → 25.74 (1.88×) |
| `riccati` | 7.36 → 3.69 (2.00×) | 39.11 → 24.98 (1.57×) |
| `ltc` | 137.25 → 2.53 (54.26×) | 291.15 → 4.79 (60.72×) |

The three panel cases use the same dimensions as the vector replay. Other cases include 8,192 rows × 128 centers × 64 coordinates, 400 independent paths, 200,000 two-dimensional flow steps and 8 frozen reader paths of length 16. Node scores include both hard and soft aggregation. Do not multiply component speedups. In particular, the old single-card vs batch comparison in the [measurement guide](GRAIN_MEASUREMENT_POWER.md) is a different experiment.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
GRAIN_ENGINE=rust python -m pytest -q tests/test_native_engine.py tests/test_measurement_power.py
GRAIN_NUM_THREADS=1 python -m examples.benchmark_native --repeats 7
GRAIN_NUM_THREADS=4 python -m examples.benchmark_native --repeats 7 --out bench.json
# Optional original torch + ncps CPU oracle, using synthetic inputs only:
GRAIN_NUM_THREADS=4 python -m examples.benchmark_native --ltc --repeats 7
GRAIN_NUM_THREADS=4 python -m examples.benchmark_native --workflow --repeats 7
```

Use 6 instead of 4 for the server comparison. For an authorized local cache, `--cohort PATH` replaces the synthetic workloads with the three panel cases. Required NPZ fields: `V` (people × 2 × 16 × 32), `tr` and `te` (disjoint row indices). The benchmark emits aggregate timings and differences only.
