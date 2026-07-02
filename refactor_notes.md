# Refactor Notes — GPBO_Emulators → pip-installable package

Human-readable companion to the work of converting this research code (Carlozo, Wang &
Dowling, *"Bayesian Optimization Methods for Nonlinear Model Calibration"*, Ind. Eng. Chem.
Res. 2025) into a clean, tested, installable library. Tracks the plan, decisions, and
lessons learned, committed alongside the code. Updated as work proceeds.

Branch: `refactor_into_package` (this repo stays the full-history archive; the finished
package will be copied into a fresh clean-slate repo).

> **Current status:** Phases 0–4 DONE and committed (packaging, GP-backend abstraction, signac
> decoupling, 11 signac-free examples; golden 77/77). **Now in the CLASS REDESIGN** (combined
> restructure+rename, gated by the golden baseline + the analysis-layer net). Redesign increments
> committed: safety-net prep, **inc 1** (enum+`GPBOMethod` renames), **inc 2** (class renames),
> **inc 3** (method renames + finished analysis net), **inc 4** (analysis/plotting method renames),
> **inc 5** (`MethodName` descriptive members + dropped `Objective` enum), **inc 6** (`BOConfig`
> `@dataclass`), **inc 7a** (`CalibrationProblem` dataclass + `get_case_study`/`make_case_study_simulator`)
> — all gate-green (golden ≥9/9, analysis net 5/5). Naming settled in `naming_review.md`; the 4 design
> questions are **DECIDED** in `design_proposals.md`. **Next: emulator property/collapse renames
> (`n_theta`/`fit()`/`predict()`/`expected_improvement()`, `ObjectiveGP`/`EmulatorGP`) → `Data` typed
> split → module split (do the DEFERRED DataFrame column-string renames here, in `results.py`, with
> named constants) → `BODriver` decomposition → GP-diagnostics API.** (A separate filed task wires the
> real-calibration execution path.) See "Next increments" for the full list.
> This file is the authoritative, committed plan-of-record — read it first after any context
> compaction. Companions: `naming_review.md` (per-name), `design_proposals.md` (the 4 decisions).
> GP-diagnostics API (former Phase 4b) is folded into the redesign. Phases 5 (tests) / 6 (docs) /
> 7 (clean repo + paper split) follow the redesign. (`~/.claude/plans/*.md` is a stale mirror.)

---

## Goals & key decisions

- **Pip-installable package** with proper `src/` layout, single `pyproject.toml`, real public API.
- **Abstract the GP backend** so gpflow is swappable (not just unpinned).
- **Decouple analysis/plotting from signac** (`analyze_data.py`, `GPBO_Classes_plotters.py`
  currently take `signac.job.Job`).
- **All 11 case studies** become runnable, signac-free examples.
- **PyTest** unit + regression tests; regression anchored on the golden baseline below.
- **New repo = clean slate** (single fresh commit, no result history).

### Package vs. paper split (decided)

The installed package is the **algorithm + a general user's needs**; the **paper-reproduction
workflows are NOT part of the package** (they can live in a `paper/` subdir of the new repo,
which travels with it but is not installed). Rationale: signac (+ signac-flow + CRC templates)
was only ever *cluster job orchestration* for the paper's large study (10–11 case studies × 7
methods × {deterministic, stochastic} × 5–10 restarts × 50–75 iters, plus DFO benchmarks and ~50
figures — multi-GB results). The algorithm and normal analysis need no signac.

| Layer | signac? | Home |
|---|---|---|
| Algorithm (Simulator, GP backend, GPBO_Driver, run_bo_restarts) | no | installed package |
| Examples (11 case studies) + golden regression tests | no | installed package |
| Per-run analysis/plotting via `JobContext` | no | installed package |
| Sweep generation, cluster submission, cross-method/DFO benchmarking, stats-over-sweeps, `make_*.py` figures, FIM/estimability study | yes | `paper/` subdir (not installed) |

Consequence: the project-level classes still in `analyze_data.py` (`All_CS_Analysis`,
`LS_Analysis`, `Deriv_Free_Anlys`, `get_averages`) are paper code — they import fine without
signac but need a live signac project to run. They are **not** further decoupled (Phase 3 stops at
the per-run methods); they get physically moved to `paper/` during clean-repo assembly (Phase 7).

### Detailed classification (from the codebase reanalysis)

**PACKAGE (installed):**
- Core algorithm: Simulator, Data, GP_Emulator/Type_1/Type_2, Expected_Improvement, GPBO_Driver,
  enums (`GPBO_Classes_New.py`); case studies (`GPBO_Class_fxns.py`).
- GP diagnostics surface (already in `GP_Emulator`): `train_gp`, `set_train_test_data`,
  `eval_gp_mean_var_test/val/misc`, `trained_hyperparams`, `fit_gp_model`, `posterior`,
  `train_data`/`test_data`. Ergonomic wrapper to be ADDED (see decisions).
- Per-run analysis (`General_Analysis` per-job methods): `get_study_data_signac`,
  `analyze_obj_vals/thetas/hypers`, `analyze_parity_plot_data`, `analyze_heat_maps`,
  `get_best_error` — all signac-free via `JobContext`.
- Per-run/diagnostic plots (`Plotters`): `plot_hypers`, `plot_thetas`, `make_parity_plots`,
  `plot_hms_gp_compare`.
- Utilities: `open_file_helper`, `load_data`/`save_data`, `JobContext`, `is_job_like`.

**PAPER (`paper/`, not installed):**
- `General_Analysis` multi-job methods: `get_df_all_jobs`, `get_best/median/mean_data`,
  `get_best_all_runs`, `__get_job_list`.
- Whole classes: `All_CS_Analysis`, `LS_Analysis` (NLS), `Deriv_Free_Anlys` (GA/NM/SHGO benchmarks).
- `Plotters` paper figures: `*_all_methods`, `plot_local_min_hms`, `hist_categ_min`,
  `plot_nlr_heat_maps`; `All_CS_Plotter` (`make_bar_charts`, `make_derivfree_bar`).
- All `make_*.py`, `init_*.py`, `project_*.py`, CRC templates (confirmed: all require a populated
  signac workspace).

`General_Analysis` and `Plotters` are **split classes** — the package/paper boundary runs through
them, not between classes.

### Decisions (reanalysis)
1. **Add a user-facing GP-diagnostics API now** (new package module): a convenience GP-fit entry
   point that hides the 16-arg `Type_*_GP_Emulator` constructor; a fit report (R²/RMSE/MAPE on
   held-out data, kernel condition number, hyperparameter summary); and a parity/GP-vs-actual
   diagnostic plot. Goal: users examine a GP after initial sampling/training, before running BO.
   Builds on existing `GP_Emulator` internals. → new phase below.
2. **Split classes = base-in-package + paper-extension.** Package keeps a base class with the
   per-run/diagnostic methods; `paper/` defines a subclass/mixin adding the multi-job/benchmark/
   figure methods. The physical split happens in Phase 7 (clean-repo assembly).

## Phased plan

| Phase | Scope | Status |
|------|-------|--------|
| 0 | Stand up `gpbo-dev` env; capture golden regression baseline | **DONE** |
| 1 | Packaging skeleton (`src/` layout, single `pyproject.toml`, real `__init__.py`, drop cruft) | **DONE** |
| 2 | Modernize + abstract GP backend (gpflow behind an interface; adopt `compile=False`) | **DONE** |
| 3 | Decouple analysis/plotting from signac | **DONE** |
| 4 | Examples: all 11 case studies, signac-free | **DONE** |
| R | **Class redesign** (combined restructure+rename; PEP8; dataclass config; Data split; BODriver decomposition; GP-diagnostics API baked in) | **IN PROGRESS** (inc 1–2 done) |
| 5 | Tests: new unit tests vs new classes + regression vs golden baseline | after R |
| 6 | Docs & repo hygiene | after R |
| 7 | Clean-slate repo + package/`paper` split | after R |

### Plan detail (per phase)

Phases 0–1 are written up in their own sections below. Remaining phases:

- **Phase 2 — Modernize + abstract the GP backend** (highest risk; protected by the golden baseline)
  1. Adopt `compile=False` directly in `train_gp` (`GPBO_Classes_New.py:2058`), removing the need
     for the capture-script monkeypatch; re-verify baseline values still match.
  2. Make the heavy imports lazy so `import bo_methods_lib` works without gpflow/Tasmanian/pyomo
     (move module-top `import gpflow/tensorflow/Tasmanian` and `from pyomo.environ import *` into
     the functions/classes that use them).
  3. Define a `GPBackend` interface (build kernel, build/train GPR, predict mean+var, Cholesky path,
     trainable flags, bounded/sigmoid params) capturing what the algorithm needs from gpflow today
     (calls concentrated at `GPBO_Classes_New.py` ~1671–2092, 6412).
  4. Extract the gpflow implementation behind that interface; wire the dormant `gp_package` knob to
     select it. Re-run the full baseline; values must match (exact, deterministic).
  - A *second* backend (gpytorch/sklearn) is out of scope — the interface just makes it possible later.

- **Phase 3 — Decouple analysis/plotting from signac**
  - `analyze_data.py` / `GPBO_Classes_plotters.py` take `signac.job.Job`/`Project` today. Introduce a
    thin results-loading layer that accepts a list of `BO_Results` (or a dir of saved `.gz` + a
    statepoint dict) instead of a job. Make `pygad` a lazy import. Goal: `import bo_methods_lib.analysis`
    / `.plotting` works with **no signac installed**; then add them to the package `__init__` API.

- **Phase 4 — Examples (all 11 case studies, signac-free)**
  - One `examples/run_<case_study>.py` per study using the verified path: `simulator_helper_test_fxns`
    → `gen_exp_data`/`gen_sim_data` → `GPBO_Methods`+`Exploration_Bias`+`CaseStudyParameters` →
    `GPBO_Driver(...).run_bo_restarts(job=None)`. Small budgets/fixed seeds. Müller examples (CS2/CS3)
    need the `muller` extra + ipopt. Add `examples/README.md` mapping scripts → paper case studies.

- **Phase 4b — GP-diagnostics API (user-facing)**
  - New package module (e.g. `diagnostics.py`): (1) a convenience GP-fit entry point wrapping the
    `Type_1/Type_2_GP_Emulator` construction + `set_train_test_data` + `train_gp` (hides the 16
    positional args); (2) `gp_fit_report(...)` returning R²/RMSE/MAPE on held-out data, kernel
    condition number, and a trained-hyperparameter summary; (3) a parity / GP-vs-actual diagnostic
    plot (mean ±1.96σ). Built on existing `GP_Emulator` internals; testable on case-study data.
  - Add an `examples/inspect_gp_fit.py` showing "sample → train GP → inspect fit → then run BO".

- **Phase 5 — Tests (PyTest: unit + regression)**
  - Unit: restore the deleted suite from git `6ae4743^:bo_methods_lib/tests/` into `tests/unit/`, fix
    import/constructor drift, adapt to the backend abstraction.
  - Regression: assert `run_bo_restarts` configs reproduce the committed golden values in
    `devtools/baselines/full/` (exact match; deterministic via `compile=False`). CS12 m6 now
    passes (Phase 2d) so it is a normal config. Add `[tool.pytest.ini_options]` + coverage; fix
    `.github/workflows/CI.yml` (dead `GPBO_Classes_ci` branch trigger, wrong test path).
  - **Fail-fast ordering:** run regression configs fastest→slowest so failures surface early
    (the ~30 fast configs finish in ~10 min before the handful of multi-minute Müller/Large-Linear
    emulator configs start). Use the `wall_sec` recorded in each baseline JSON — no guessing.
    Implementation: parametrize the regression test over configs with the param list pre-sorted by
    recorded `wall_sec` ascending (pytest runs params in list order → fast-first); add `slow`
    markers (registered in `pyproject.toml`) so `pytest -m "not slow"` is the quick loop; keep
    default `addopts` WITHOUT `-x` so the whole fast tier reports at once (use `--maxfail=N` only
    while iterating). The devtools `capture_baseline_full.py --order fast` already does this for
    ad-hoc re-validation runs.

- **Phase 6 — Docs & repo hygiene**
  - Expand package `README.md` (install, quickstart, public-API overview); add `LICENSE` (MIT); note
    that the signac/CRC reproduction workflow + raw results live in the archived repo / Google Drive.

- **Phase 7 — Fresh clean-slate repo + package/paper split**
  - Copy the `bo_methods_lib/` subtree (src, examples, tests, pyproject, README, LICENSE, .github)
    into a new dir, `git init`, single initial commit. No history, no `workspace/`, no result blobs.
  - Create a `paper/` subdir (NOT installed) and move the paper-reproduction code there: the signac
    scripts (`init_*.py`, `project_*.py`), CRC templates, `make_*.py` figure scripts, and the
    project-level/benchmark analysis (`All_CS_Analysis`, `LS_Analysis`, `Deriv_Free_Anlys`).
  - Split the mixed classes (decision 2): package keeps `General_Analysis` / `Plotters` with only
    the per-run + diagnostic methods; `paper/` adds a subclass/mixin with the multi-job aggregation
    (`get_df_all_jobs`, `get_best/median/mean_data`) and paper figures (`*_all_methods`,
    `plot_local_min_hms`, `hist_categ_min`, bar charts). Installed package = signac-free per-run
    analysis + diagnostics + `JobContext`.

---

## Architecture facts (verified)

- **Core algorithm is signac-clean.** `GPBO_Classes_New.py` and `GPBO_Class_fxns.py` have no
  signac/CRC imports. `GPBO_Driver.run_bo_restarts(job=None)` runs fully without signac and
  returns results in memory — this is the entry point for examples and tests.
- **Analysis layer is signac-coupled.** `analyze_data.py` (`import signac`) and
  `GPBO_Classes_plotters.py` take `signac.job.Job`/`Project` throughout → Phase 3 work.
- **GP backend = gpflow, hardcoded.** No real backend switch despite a dormant `gp_package`
  statepoint key. gpflow calls concentrated in `GPBO_Classes_New.py` ~1671–2092, 6412.
- **Dependency split:** `Tasmanian` is core (sparse-grid EI); `pyomo` is Müller-only (CS2/CS3,
  needs `ipopt`); `pygad` is derivative-free-analysis only; `torch*` is unused by code.
- **All `make_*.py` need a populated signac `workspace/`** (multi-GB, on Google Drive) → they
  cannot become examples; examples are authored fresh from the library.
- **Deleted test suite** (12 files, ~109 tests) recoverable at git `6ae4743^:bo_methods_lib/tests/`.

---

## Phase 0 — environment & golden baseline (DONE)

### Working environment: `gpbo-dev` (macOS arm64, Python 3.10)
README pins `gpflow==2.9.1` but **not** TensorFlow; a naive install pulls TF 2.16 / Keras 3 /
TFP 0.25, which fails to import. The working stack:

| pkg | version | note |
|-----|---------|------|
| gpflow | 2.9.1 | as README |
| tensorflow-macos / tensorflow-probability / keras | 2.15.0 / 0.23.0 / 2.15.0 | TF 2.15 = last Keras-2 line |
| numpy | 1.26.4 | `<2` for TF 2.15 |
| Tasmanian | 8.2 | built from source (no arm64 wheel) |
| ipopt | 3.14 | conda-forge; needed by Müller (CS2/CS3) |
| setuptools | <81 | gpflow uses `pkg_resources` |
| scipy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.9, pyomo 6.10.1, pygad 3.7 | | |

Reproduce steps + lock: `bo_methods_lib/devtools/conda-envs/gpbo-dev-SETUP.md`,
`gpbo-dev-pip-freeze.txt`.

### Golden regression baseline
- **76/77 configs** (11 case studies × 7 methods) captured signac-free, fixed config
  (iters=3, retrain_GP=3, reoptimize_obj=3, seeds=1). Reduced knobs for speed — fidelity
  doesn't matter for a regression anchor, **determinism + coverage** do.
- Artifacts: `bo_methods_lib/devtools/baselines/full/cs<CS>_m<M>.json` (full per-iteration
  trajectories) + `BASELINE.md` (manifest/table) + `summary.json`. High-fidelity (25/25)
  partial archived in `full_hifi_partial/`.
- Determinism rechecks (CS1, CS2 Müller, CS11) all **bit-for-bit identical**.

---

## Lessons learned (Phase 0)

1. **gpflow Scipy optimizer: use `compile=False`.** The default (`compile=True`) intermittently
   raises `InvalidArgumentError: Expected tensor of type double but got type float` from inside
   the tf.function gradient (call at `GPBO_Classes_New.py:2058`). Forcing `compile=False`
   eliminates the error AND makes training bit-for-bit deterministic (4/4 + rechecks). ~3-4×
   slower (eager). **Phase 2 should bake this in** (or properly fix the float64 path).
   The baseline used a runtime monkeypatch; no repo edit yet.

2. **`bo_iter_tot == 1` crashes** with `IndexError` at `GPBO_Classes_New.py:6804`
   (result lists only populated when ≥2 iterations run). Use ≥2; candidate fix in refactor.

3. **CS12 (Yield-Loss) + method 6 (Monte Carlo) deterministically crashes** in acquisition
   optimization: `AttributeError: 'NoneType' object has no attribute 'acq'` at
   `GPBO_Classes_New.py:5797` (`__min_obj_class` never set — likely NaN/inf MC-EI on the
   large-magnitude objective). Real bug, distinct from the dtype flakiness. Baseline records
   it as a known failure (76/77).

4. **Tasmanian on arm64 macOS:** no wheel, not on conda-forge; build from source with
   `cmake<4` (CMake 4 drops policies it needs) + `--no-build-isolation`. The wheel hardcodes
   `~/.local/lib` paths in `TasmanianConfig.py`, so symlink the env's dylibs there.

5. **Müller (CS2/CS3) needs `ipopt`** (pyomo `SolverFactory("ipopt")`, `GPBO_Class_fxns.py:452`).

6. **Efficiency:** method 4 (log-independence emulator) is consistently the slowest on
   high-dimensional case studies (CS10, 5 params, ~33 min even at reduced knobs). Worth a look
   during backend work.

7. **Long unattended runs:** harness-tracked background tasks get reaped at conversation-turn
   boundaries; a **detached `nohup … & disown`** process (wrapped in `caffeinate -i`) is the
   reliable pattern. Capture scripts write per-config files incrementally + support
   `--skip-existing` so a killed run resumes instead of restarting.

8. **Env access:** the shell `conda` function is sandbox-blocked; call conda/python by absolute
   path (`/Users/adowling/opt/anaconda3/...`); shell state doesn't persist between commands.

---

## Phase 1 — packaging skeleton (DONE)

New layout (the `bo_methods_lib/` directory is the future package-repo root):
```
bo_methods_lib/
├── pyproject.toml          # single source of truth: deps + extras + versioningit
├── README.md               # minimal (expanded in Phase 6)
├── src/bo_methods_lib/      # the import package (was bo_methods_lib/bo_methods_lib/)
│   ├── __init__.py          # real public API (19 names), core only
│   ├── GPBO_Classes_New.py, GPBO_Class_fxns.py, analyze_data.py, GPBO_Classes_plotters.py
└── devtools/                # baselines, capture scripts, conda-envs
```
- Removed: inner stale `Toy_Problem`/`molecool` pyproject, root `setup.py`/`setup.cfg`, root `bo_methods_lib.egg-info/`.
- `pyproject.toml` extras: `gpflow` (pinned TF 2.15 stack), `sparsegrid` (Tasmanian),
  `muller` (Pyomo), `analysis` (signac+pygad), `dev` (pytest). Core deps = numpy/scipy/pandas/sklearn/matplotlib.
- `__init__.py` exports the core algorithm API only; `analyze_data`/`GPBO_Classes_plotters`
  are NOT imported (signac-coupled — Phase 3). So `import bo_methods_lib` works without signac.
- Install (deps already in `gpbo-dev`): `pip install -e ./bo_methods_lib --no-deps`.
- **Verified:** import works from outside the repo; CS1 m1 regression reproduces the golden
  value `0.3664014051` bit-for-bit → restructure preserved behavior.

Caveats / follow-ups:
- Importing the full algorithm still needs `[gpflow,sparsegrid]` (+`[muller]`) because
  `GPBO_Classes_New` imports gpflow/Tasmanian and `GPBO_Class_fxns` imports pyomo at module top.
  Making the core importable standalone (lazy imports) is a Phase 2 goal.
- The archive-only signac scripts (`init_*.py`, `project_*.py`, `make_*.py`) still import the old
  `bo_methods_lib.bo_methods_lib.*` path; they are not part of the package and won't be copied to
  the new repo, so they were left as-is.

## Phase 2 — modernize + abstract GP backend; fix known bugs (DONE)

- **2a (compile=False):** `train_gp` GP-hyperparameter optimization now uses gpflow
  `Scipy.minimize(compile=False)`. Investigation showed the GP data + params are already
  float64, so the intermittent "Expected double but got float" crash is a TF graph/threading
  issue under load, not a data-dtype bug; compile=True is also numerically different and would
  invalidate the baseline. compile=False is reliable + bit-for-bit deterministic.
- **2b (lazy imports):** Tasmanian and pyomo imported lazily (inside the sparse-grid methods and
  the Müller solve, respectively); removed dead sklearn imports.
- **2c (GP backend abstraction):** new `src/bo_methods_lib/gp_backend/` package — `GPBackend` ABC
  (`base.py`), `GpflowBackend` (`gpflow_backend.py`, all gpflow/TF calls moved verbatim), lazy
  `get_backend()` registry (`__init__.py`). `GP_Emulator` delegates every gpflow op to
  `self._backend` (selected via the `gp_package` attribute, default "gpflow"); orchestration
  (scaling, retrain loop, hyperparameter init) stays in the algorithm so numerics are identical.
  **`import bo_methods_lib` now imports zero heavy deps** — gpflow/TF load only when a GP model is
  built. Verified: 10/10 configs (CS1 m1-7, CS2 m1, CS13 m1/m3) reproduce golden bit-for-bit.
- **2d (bug fixes):**
  - `bo_iter_tot == 1` IndexError: `run_bo_restarts` now append-or-assigns the result lists
    (the per-iteration loop's append is skipped when the loop terminates immediately). Verified
    CS1 m1 iters=1 runs.
  - CS12 (Yield-Loss) + Monte Carlo crash: root cause was NOT the gpflow dtype issue. When every
    GP predictive variance is negative (numerically non-PSD covariance), `__calc_ei_mc` sets
    `ei_temp = 0` (scalar) and `__bootstrap` then did `np.mean(0, axis=0)` → `AxisError` (a
    ValueError subclass) silently swallowed by `__opt_with_scipy`'s `except ValueError`, leaving
    no acquisition candidate. Fixed with `np.atleast_1d` in `__bootstrap` (degenerate [0,0] CI).
    Also hardened the two LDL sampling paths (MC + sparse grid) with `np.clip(..., 0, None)` before
    `sqrt` (no-op unless entries are negative) and removed stray `np.save` debug dumps
    (covar_mc/mean_mc/covar_sg .npy). CS12 m6 now runs; its baseline is (re)captured.

A full 77-config baseline re-verification is run as the Phase 2 capstone (all working configs must
still match golden; CS12 m6 is recaptured as a now-passing config).

## Phase 3 — decouple analysis/plotting from signac (DONE)

`analyze_data.py` and `GPBO_Classes_plotters.py` no longer need signac to import or to analyze
results. Key move: signac's only *code* uses were `isinstance(job, signac.job.Job)` checks and
type hints — `find_jobs`/`open_job`/`fn` are methods on the caller's project object, so no signac
*module* import is needed. Changes:
- Removed top-level `import signac`; `import pygad` made lazy (inside the GA method).
- Added `JobContext` (in `analyze_data.py`): signac-free stand-in exposing `.sp` (statepoint,
  attr+dict access), `.fn(name)` (path into a results workspace dir), `.id`. `is_job_like(obj)`
  duck-types both a real signac job and a JobContext.
- Replaced the isinstance asserts (6 in analyze_data, 3 in plotters) with `is_job_like`.
  `General_Analysis.__init__` accepts `project=None` for signac-free per-job use.

**Boundary:** per-job methods (`get_study_data_signac`, `analyze_obj_vals/thetas/hypers`,
parity/heat-map, and the `Plotters` methods) work signac-free via a JobContext. The whole-project
methods (`get_jobs_from_criteria`, LS/Deriv-free `__get_simulator_exp_data` — they call
`project.find_jobs`) still require a live signac project supplied by the caller (the reproduction
workflow path). That's the intended split.

**Verified** (signac NOT installed in gpbo-dev): both modules import (signac/pygad absent from
`sys.modules`); `get_study_data_signac` runs end-to-end on a JobContext backed by real BO_Results
(correct dataframe + theta_true). No golden coverage exists for this layer (needs the multi-GB
workspace), so coverage is import + one representative per-job method; Phase 5 adds more.

**Open item (API placement):** analysis/plotting are exposed as submodules
(`bo_methods_lib.analyze_data`, `bo_methods_lib.GPBO_Classes_plotters`), NOT in the top-level
`__init__`, to keep `import bo_methods_lib` lean (the algorithm API). `JobContext`/`is_job_like`/
`General_Analysis`/`Plotters` are imported from those submodules. Promote to `__init__` later if
desired (trivial, but forces the heavier analysis import on every package import).

## Class redesign (IN PROGRESS)

The core classes were written by someone new to OOP. A design-map reanalysis surfaced concrete
problems (below). Agreed approach: a **single combined restructure + rename refactor**, gated the
whole way by the golden baseline + examples; **core first** (well-covered by golden), then
**analysis/plotting after adding a small regression net** for that layer. New unit tests are
written against the new design; the old (retired) tests are not restored.

### Redesign progress (committed increments)
- **Safety-net prep:** `bo_methods_lib/devtools/baselines/golden_metrics.json` (77 name-independent
  best-objective numbers) + `verify_against_golden.py` (compares current code to those numbers;
  survives class/method/column renames — only `capture_baseline_full.final_best` tracks the current
  metric column). Analysis-layer net `verify_analysis.py` (fingerprints per-run analysis outputs via
  JobContext) — now **complete** (see Inc 3).
- **Inc 1** ✅ enum + `GPBO_Methods` renames (`MethodName/Kernel/GenMethod/Objective/EpSchedule/
  GPBOMethod`) — gate 9/9.
- **Inc 2** ✅ class renames (`GPEmulator/Type1GPEmulator/Type2GPEmulator/ExpectedImprovement/
  ExplorationBias/BOResults/GPBODriver`) — gate 9/9. (Caught+reverted a `BO_Results.gz` filename
  side-effect — mechanical renames can hit data-artifact string literals; watch this for columns.)
- **Inc 3** ✅ (commit `3760a36`) pure 1:1 method renames (`Simulator.gen_*→generate_*/evaluate_model/
  to_sse_data`, `run_bo_restarts→run`, `ExplorationBias.set_ep→update`, `set_train_test_data→
  split_train_test`, `add_next_theta_to_train_data→append_training_point`) — gate 9/9. **Finished the
  analysis-layer net**: enriched the JobContext fixture statepoint (`bo_runs_in_job/bo_iter_tot/
  w_noise`) so `parameter_trajectories`+`hyperparameter_trajectories` run signac-free; excluded
  wall-clock "time" columns from the df fingerprint (deterministic across rebuilds). Net now 5/5;
  `objective_trajectories` stays pinned ok=False (its objs path needs a live signac project via
  `LS_Analysis` — the package/paper boundary).
- **Inc 4** ✅ (commit `d028247`) analysis/plotting method identifier renames
  (`get_study_data_signac→get_run_dataframe`, `get_best_error→best_error`, `analyze_*→
  objective/parameter/hyperparameter_trajectories`+`gp_parity_data`+`gp_heat_map_data`,
  `plot_hms_gp_compare→plot_gp_fit`, `make_parity_plots→plot_parity`, `plot_hypers/thetas→
  plot_hyperparameters/parameters`, `open_file_helper→load_gz`). Gated by the analysis net:
  fingerprint VALUES byte-identical (only report keys renamed) → every reader updated in lockstep.
  **DataFrame column-string renames DEFERRED** to the `results.py` extraction (module split), where
  column names can be centralized as constants — the identical English phrases (`BO Method`,
  `Max Evals`, `Termination`, `Min Obj Cum.`) also appear in the paper/LS dfs + statepoint keys, and
  the net's fingerprints are name-independent, so blind string replace is unsafe here.
- **Inc 7a** ✅ (commit `ffab424`) **`CalibrationProblem` dataclass** (design Q1; named
  `CalibrationProblem`, not `CaseStudy` — per user, these are calibration problems). `model(theta,x)`
  + `param_names`/`param_bounds` + `experimental_data` (real) XOR `true_params` (synthetic);
  `__post_init__` validation incl. a trial `model()` eval. `get_case_study(n)` → the 11 built-ins as
  `CalibrationProblem`s; `make_case_study_simulator(problem, noise_mean, noise_std, seed)` → Simulator.
  `simulator_helper_test_fxns` now DELEGATES through this path (golden gate proves equivalence).
  **Picklability:** built-in models wrap `calc_y_fxn`+args via module-level adapter classes
  (`_CaseStudyModel`, `_CalcYFromModel`), NOT closures — BO_Results pickle the Simulator; the analysis
  net caught a closure regression. `get_cs_class_from_val` kept as the internal helper (plotter/paper
  callers read CS-class attrs). Gate 11/11 (incl. CS2 Müller + CS16/17 uniquac — all 3 args-bearing
  paths); net 5/5.
- **Inc 8** ✅ (commit `2fc747f`) `Type1GPEmulator`→`ObjectiveGP`, `Type2GPEmulator`→`EmulatorGP`
  (contained to GPBO_Classes_New + __init__ exports). Gate 9/9.
- **Inc 9** ✅ (commit `413b4ae`) Data dimension getters → `@property`: `get_num_theta`→`n_theta`,
  `get_dim_theta`→`theta_dim`, `get_num_x_vals`→`n_x`, `get_dim_x_vals`→`x_dim` (30 call sites,
  parens dropped, across GPBO_Classes_New + analyze_data). Gate 9/9; net 5/5.
- **Inc 11** ✅ collapse the emulator `eval_*` sprawl into unified methods with a `target`/`data`
  argument (each sub-step golden-gated + net 5/5; bodies byte-identical to the old per-variant code):
  - **11a** (`961cf83`) `eval_gp_mean_var_{test,val,cand,misc}` → `predict(target=None, data=None,
    featurized_data=None, covar=False)` (GPEmulator base).
  - **11b** (`7e20151`) `eval_gp_sse_var_*` → `predict_sse(...)` per class (ObjectiveGP: no method/exp;
    EmulatorGP adds `method, exp_data` — signatures stay divergent, driver dispatches on is_emulator).
  - **11c** (`6687080`) `eval_ei_*` → `expected_improvement(...)` per class (EmulatorGP adds
    `method, sg_mc_samples` + sparse/MC single-covariance guard). Driver's positional `ei_args` tuple
    → kwargs dict `expected_improvement(**ei_args)`. Verified the save_data=True `**ei_args` path
    separately (golden configs use save_data=False so the gate skips it).
  - **11d** (pending-commit) 3-step GP init → `fit()` (renamed `train_gp`→`fit`; the driver's only GP
    entry point. `set_gp_model`/`set_gp_model_data` remain internal helpers — could be privatized later).
- **Inc 12** ✅ (commit `0912f32`) `ExpectedImprovement` **strategy-at-construction**: `__init__` gains
  `method=None` (None→standard EI, a `GPBOMethod`→emulator EI); single public `compute()` dispatches;
  `type_1`/`type_2` → private `__compute_standard`/`__compute_emulator`. Gate 9/9; net 5/5.
- **Phase 5 (started)** ✅ (commit `719bbda`) pytest unit suite `bo_methods_lib/tests/unit/` (imports via
  the package top-level so it survives the module split): enums/GPBOMethod properties, BOConfig
  validation, CalibrationProblem validation + all 11 built-ins, and a slow CS1/m7 end-to-end that
  reproduces the golden 12.0973745816. `[tool.pytest.ini_options]` + `slow` marker added. 40 passed.
  Additive (no src changes). NOTE: some tests will need updates after the `Data` typed split.
- **Inc 10** ✅ (commit `71d9101`) `GPBOMethod` accessors → properties: `get_emulator`+`self.emulator`
  →`is_emulator`; `get_name_long`+`self.report_name`→`report_name`; `get_sparse_mc`+`self.sparse_grid`/
  `self.mc`→`uses_sparse_grid`/`uses_monte_carlo`. `__init__` now stores only `method_name`+`log_scaled`;
  readers updated across src+devtools (`.emulator`→`.is_emulator` etc.). Gate 9/9; net 5/5.
- **Inc 7b** ✅ migrate call sites to the CalibrationProblem-first API (`get_case_study` +
  `make_case_study_simulator`): `examples/common.py`, `run_simple_linear.py`, the 4 devtools scripts,
  and the analysis-net fixture. Kept `simulator_helper_test_fxns`/`get_cs_class_from_val` as thin
  back-compat shims (per user) with `TODO(refactor): remove` reminders. Added
  `examples/run_user_defined_problem.py` ("bring your own model", synthetic mode — verified recovers
  true params). **Real-calibration execution gap found & filed** (spawned task): a
  `CalibrationProblem` with `experimental_data`/`true_params=None` VALIDATES but does NOT run — `Simulator`
  requires `theta_ref` to be a list/array (fails on None) and generates synthetic data from it rather
  than using the user's (x,y). Wiring that is a pipeline feature, not an example; documented in
  `run_user_defined_problem.py` + tracked. Gate green; net 5/5.
- **Inc 6** ✅ (commit `1aca927`) `CaseStudyParameters` → `BOConfig` `@dataclass(eq=False)`. Fields
  keep the same order+defaults (all call sites are positional → unchanged); validation + derived
  values (DateTime default, cs_name Enum→.name coercion, lenscl list→array) moved to `__post_init__`;
  `eq=False` preserves identity equality. Dropped the `set_seed` arg / `self.seed` attr mismatch (field
  is now just `seed`). Renamed globally; public API updated. Gate 9/9; net 5/5.
- **Inc 5** ✅ (commit `ca487d0`) `MethodName` members → paper-aligned descriptive
  (`CONVENTIONAL/LOG_CONVENTIONAL/INDEPENDENCE/LOG_INDEPENDENCE/SPARSE_GRID/MONTE_CARLO/EXPECTED_SSE`,
  values 1-7 unchanged, Table-1 label in comments); logic rewritten to member identity (no more
  A1/B1 string parsing). **Dropped `Objective` enum** → `GPBOMethod.log_scaled` (bool, True only for
  LOG_CONVENTIONAL to preserve the old `obj.value==2` behavior; B2 handles log inside the
  acquisition). Removed from public API. All 7 methods reproduce identical derived attributes; gate
  9/9; net 5/5.

### Agreed naming (from `naming_review.md` — the per-name record)
Modules: `GPBO_Class_fxns→case_studies`, `analyze_data→analysis`, `GPBO_Classes_plotters→plotting`;
core module split into `enums/methods/config/data/simulator/emulators/acquisition/exploration/
driver/results.py`. Classes: `CaseStudyParameters→BOConfig` (+ `@dataclass`); `Type1GPEmulator→
ObjectiveGP`, `Type2GPEmulator→EmulatorGP` (drop "Type1/2"); `GPBODriver→BODriver`; `Plotters→
Plotter`; fix typo `Deriv_Free_Anlys`. Methods (all agreed, see §5): `gen_*→generate_*`,
`eval_gp_mean_var_*→predict()`, `eval_gp_sse_var_*→predict_sse()`, `eval_ei_*→expected_improvement()`,
3-step GP init→`fit()`, `run_bo_restarts→run`, `ExplorationBias.set_ep→update`, analysis
`analyze_*→objective_trajectories/parameter_trajectories/hyperparameter_trajectories/gp_parity_data/
gp_heat_map_data`, `get_study_data_signac→get_run_dataframe`. Module fns:
`simulator_helper_test_fxns→make_case_study_simulator`, `get_cs_class_from_val→get_case_study`,
`open_file_helper→load_gz`. DataFrame columns: full snake_case scheme agreed (§7:
`Min Obj Act Cum→best_sse_actual`, etc.). `MethodName` members → **descriptive** with a paper-label
(`A1/B1/…`) comment (NOTE: members are used in string-comparison logic — update those too).
`ExpectedImprovement`: select the computation strategy **at construction** (not `type_1/type_2`).

### Design decisions — DECIDED 2026-07-01 (detail + rationale in `design_proposals.md`)
1. **Case-study interface:** a `CaseStudy` **dataclass** holding a plain `model(theta, x)` callable +
   `param_names`, `param_bounds`, and either `experimental_data=(x,y)` (real calibration) or
   `true_params` (synthetic benchmark). No subclassing required (it's the escape hatch). Built-in
   paper studies become predefined `CaseStudy` instances; `Simulator` becomes the internal engine
   built from a `CaseStudy`. **`__post_init__` validation:** `len(param_names)==len(param_bounds)`,
   each bound `lo<hi`; a trial `model()` eval at mid-bounds θ returns finite `y` of expected shape
   (catches θ-dim mismatch); if `experimental_data`, `len(y)==len(x)`; if `true_params`,
   `len==len(param_names)` and within bounds; exactly one of experimental_data/true_params.
2. **Objective enum:** DROP it; derive `method.log_scaled` (bool) and replace the 3 `obj.value==2`
   checks with it (the objective is fully determined by the method).
3. **`Data` split:** full typed split — `ExperimentalData(x,y)` / `SimulationData(theta,x,y)` /
   `ObjectiveData(theta,sse,sse_var)` / `CandidateSet(theta,x)` + a `GPPrediction(mean,var,covar)`
   result object (ends the mutate-predictions-into-Data pattern); train/test/val are subsets of the
   same type; bounds move to `CaseStudy`. Riskiest increment → do it late behind a `Data` alias shim.
4. **`General_Analysis` → `ResultsAnalyzer`.**

### Next increments (design Qs resolved), each golden-gated
DONE (all golden-gated): method renames → analysis-layer net → analysis-method renames →
`MethodName` members + drop `Objective` → `BOConfig` dataclass → `CalibrationProblem` (7a) + call-site
migration (7b) → emulator class renames `ObjectiveGP`/`EmulatorGP` (8) → Data dim properties
`n_theta`/`theta_dim`/`n_x`/`x_dim` (9) → `GPBOMethod` property accessors `is_emulator`/`report_name`/
`uses_sparse_grid`/`uses_monte_carlo` (10) → emulator `eval_*` collapse → `predict`/`predict_sse`/
`expected_improvement` (11a-c) + 3-step init → `fit()` (11d).

**Remaining:**
1. ✅ **DONE (inc 12)** `ExpectedImprovement` strategy-at-construction (drop `type_1`/`type_2`).
2. `Data` typed split (riskiest; design Q3). **STATUS 2026-07-02: parts A + B + C-part-1 DONE
   (commits `5a8d452`, `519c361`, `ecc9f52`); C-part-2 (end internal mutation) DEFERRED to a
   supervised pass by user decision.**
   - **A (done, `5a8d452`):** thin delegating subclasses `ExperimentalData`/`SimulationData`/
     `ObjectiveData`/`CandidateSet` in `data.py` (forward to `Data.__init__`; `isinstance(_, Data)`
     and all attrs identical). Migrated the golden-covered construction sites: simulator (4:
     exp synth+real, sim shell, sse), emulators (4: train/test ×2), driver (5: candidate sets).
     analysis.py sites left as raw `Data`. Golden 9/9 byte-identical; net; 61 fast tests.
   - **B (done, `519c361`):** added coverage BEFORE the return-contract change. `verify_analysis`
     net now has a Data-aware fingerprint (nansum per prediction field) and 3 new checks —
     `gp_parity_data` (predict), `gp_heat_map_data` (predict_sse), `gp_heat_map_data_ei`
     (expected_improvement); net is 8/8, deterministic (they use the SAVED trained GP). Enriching
     the fixture statepoint to match its own BOConfig shifted only the two trajectory fingerprints
     (regenerated). Also fixed a latent bug this surfaced: `gp_heat_map_data` called
     `driver._GPBO_Driver__get_best_error()` (pre-rename mangled name) → AttributeError on any
     heat-map analysis; now `_GPBODriver__get_best_error`.
   - **C-part-1 (done, `ecc9f52`):** `GPPrediction(mean, variance, covariance, as_covar)` in
     `data.py`, returned by `predict`/`predict_sse`. Backward-compatible: iterable+indexable so
     `mean, var = emulator.predict(...)` (and `covar=True` → covariance) keep working; `.mean`/
     `.variance`/`.covariance` give named access. Predictions are STILL mutated onto Data.
     Golden 9/9; net 8/8; 61 fast tests. Exported from facade + `__init__`.
   - **C-part-2 (DEFERRED — supervised, gated):** physically END the mutate-onto-Data pattern.
     GOTCHA (why it's deferred): the driver hot path threads one `sp_data` object through
     `predict → predict_sse → expected_improvement`, and `predict_sse` READS `data.gp_mean` that
     `predict` mutated — so the mutation is a load-bearing PERF optimization (predict is "the
     slowest step"; recomputing would double it). Safe mechanic: add a `prediction=GPPrediction`
     kwarg to `predict_sse` (and the EI path) so the already-computed prediction is PASSED instead
     of read off Data; then drop the `data.gp_* = ...` writes and update readers to the returned
     objects. Consumers to migrate: emulators `predict_sse`/EI (both `ObjectiveGP`/`EmulatorGP`),
     driver `sp_data`/candidate flow, analysis `gp_parity_data`/`gp_heat_map_data` (now net-covered).
     Coverage in place: golden (driver, both emulator types, byte-identical) + net 8/8 (analysis
     predict/predict_sse/EI). Do it as its own focused increment.
   **Scope analysis (original):** `Data` is constructed 18× and
   its attributes accessed 400+× across simulator/emulators/driver/analysis. Site roles: experimental
   (2: `simulator.generate_experimental_data`/`set_experimental_data`), simulation (1), objective/SSE
   (1: `to_sse_data`), train/test splits (4, in `emulators`), and ~10 candidate/query sets
   (driver + analysis) that get GP predictions **mutated onto them and read back**. The full Q3 form
   (distinct types + a `GPPrediction` result that ends the mutate-into-Data pattern) rewires the
   prediction flow everywhere incl. uncovered paper methods — do NOT big-bang it.
   **Planned incremental approach (low-risk):** (a) add thin typed subclasses of `Data` with clean
   keyword constructors — `ExperimentalData(x, y, ...)`, `SimulationData(theta, x, y, ...)`,
   `ObjectiveData(theta, sse, sse_var, ...)`, `CandidateSet(theta, x, ...)` — so `isinstance(_, Data)`
   and all inherited attribute access keep working (zero behavior change); + a `GPPrediction(mean, var,
   covar)` dataclass. (b) Migrate the 4 well-covered simulator/emulator construction sites first
   (golden+net cover them), gating each. (c) Leave the driver/analysis candidate-set sites and the
   predict→`GPPrediction` (end-mutation) change for SUPERVISED work — those touch uncovered paper code.
   **GOTCHA (found while drafting):** the synthetic `exp_data` (simulator.py) carries
   `theta_true_repeated` as `theta_vals` because `evaluate_model` reads `data.theta_vals` to GENERATE
   y — so it is NOT cleanly `ExperimentalData(x, y)` (only the real-calibration `exp_data` with
   `theta=None` is). Roles are conflated at the source, so per-site typing needs care. **Status:
   analyzed + planned but deliberately NOT executed autonomously — the entanglement (theta-for-
   generation, mutate-predictions candidate sets, paper code) makes a big-bang risky and the payoff is
   internal-only. Recommend supervised, incremental, golden+net-gated execution.**
3. ✅ **DONE (module split, commits `2eb9958`/`1305c83`/rename commit)** — the 6800-line
   `GPBO_Classes_New.py` is split into `enums/exploration/config/data/methods/simulator/acquisition/
   emulators/results/driver.py` (facade-based: `GPBO_Classes_New.py` is now 67 lines of
   `from .<mod> import ...`, kept as a compat shim so `__init__`/all call sites are unchanged).
   Peripheral modules renamed `GPBO_Class_fxns→case_studies`, `analyze_data→analysis`,
   `GPBO_Classes_plotters→plotting`. Golden 9/9; net 5/5; 43 fast + 2 slow tests.
   **STILL PENDING: the DEFERRED DataFrame column-string renames** (§7). **DECISION 2026-07-02:
   DEFER ALL column renames to the Phase-7 package/paper split** (user-confirmed), after a full
   sizing showed the surface is far larger and less coverable than the §7 map implies:
   - **~300+ literal occurrences** across `driver`/`analysis`/`plotting`: `"BO Method"` ×82,
     `"CS Name"` ×54, `"Max Evals"` ×24, `"Theta Min Obj"` ×20, `"Run Number"` ×15, etc.
   - **The §7 map (24 cols) is incomplete relative to the real column universe.** A whole sibling
     schema is unmapped — `"CS Name"`/`"CS Name Val"`, `"Run Number"`, `"Avg Evals(/Tot)"`,
     `"Median Loss"`/`"IQR Loss"`, `"L2 Norm Theta"`, `"Std Evals"`, `"Run Time"`, … — and it is
     concatenated/grouped WITH the §7 shared columns in the LS/DFO benchmark + cross-method code.
   - **Coverage is partial:** golden + net cover the per-run GPBO columns (`get_run_dataframe`,
     `best_error`, trajectories, `capture.final_best`), but NOT `plotting.py` (28× `"BO Method"`)
     and NOT the LS/DFO `groupby`/`concat` aggregation (needs a live signac project).
   So a blind rename would silently half-rename the shared schema the uncovered paper code groups
   on. Phase-7 plan: build results_df with new snake_case names in `driver.py` (or a single
   `results_df.rename(columns=RESULTS_COLUMN_MAP)` at the OUTPUT BOUNDARY, keeping the driver's
   internal termination-loop reads on old names to shrink the diff), update ALL readers
   (`analysis`/`plotting`/examples/`capture_*.final_best`), and rename the shared columns in the
   LS/DFO benchmark builders in lockstep — validating against a live signac run. Extend the §7 map
   to cover the sibling schema first. Net records column SETS so a botched per-run rename is caught;
   add a plotting smoke check to the net before renaming plotting.
   **Original BLOCKER note:** the results_df column names `"BO Method"`,
   `"Run Number"`, `"Max Evals"`, `"Termination"` (and likely others) are SHARED BY DESIGN with the
   LS/DFO benchmark dataframes — the paper code concatenates GPBO+LS+DFO results and groups by them
   (e.g. `groupby(["BO Method", "CS Name Val", "Run Number"])` in `analysis.py:3291`; `"Max Evals":
   ["mean","std"]` on `df_all_ls_best`). Renaming only the results_df would silently break that
   cross-method aggregation, which is **uncovered by the golden gate or the net** (needs a live signac
   project). So the column renames are ENTANGLED with the paper benchmark code. Recommended: do them
   together with the paper code, or AFTER the Phase-7 package/paper split severs the coupling — build
   the results_df with new snake_case names in `driver.py`, update the per-run readers
   (`analysis.py`/`plotting.py`/examples/`capture_*.final_best`), and rename the shared columns in the
   LS/DFO benchmark builders in lockstep. The safe mechanic is a `RESULTS_COLUMN_MAP` applied at the
   results_df output boundary + a matching map in the benchmark-df builders. Tracked as task #16.
4. `BODriver` decomposition (slim orchestrator + `AcquisitionOptimizer` + `ResultStore`). PARTIAL:
   the emulator build is now the reusable `build_gp_emulator(...)` factory in `emulators.py`
   (extracted from `__gen_emulator`); `AcquisitionOptimizer`/`ResultStore` still to extract.
5. ✅ **DONE + EXPANDED (user-directed)** — GP-diagnostics API (`diagnostics.py`). Now the full GP
   "best practices", easy to use (motivation: emulator BO fails when GPs are "meh"):
   - `fit_gp(...)` builds+trains the emulator holding out a test split.
   - `evaluate_gp(emulator)` → `GPDiagnostics`: accuracy (R²/RMSE/MAE/MAPE) AND uncertainty
     calibration — standardized residuals mean(z)~0 / std(z)~1, reduced χ²~1, interval coverage
     @50/90/95%, NLPD, miscalibration area — computed on the GP's native target.
   - `cross_validate_gp(...)` → `GPDiagnostics` via repeated random hold-out (leave-N-out style).
   - `GPDiagnostics.summary()` (with a calibration verdict) + `.parity_plot()`/`.calibration_plot()`/
     `.residual_plot()`/`.plot_all()`.
   - `gp_fit_report` kept as a thin alias. `bo_methods_lib.diagnostics`; `examples/inspect_gp_fit.py`.
   Verified: metric-math unit tests (perfect→R²=1; calibrated samples→std_z≈1, coverage≈nominal;
   overconfident detected) + slow end-to-end (well-trained CS1 GP → R²>0.9 for both GP types; a
   under-trained GP correctly shows R²≈0). NOTE: on near-perfect synthetic fits the GPs read as
   UNDERCONFIDENT (std_z≪1) — a real, useful signal. `build_gp_emulator` factory underpins it.
   **Refined (commit added CRPS + sharpness):** metrics now also include Gaussian **CRPS** and
   **sharpness** (mean predictive std); closed-form CRPS unit-tested (0.2337 for centered σ=1).
   **Deferred to the post-gate dive (both need edits to gated code the running 77-config gate uses):**
   (i) **kernel condition number** — needs a small `GPBackend` method returning cond(K+σ²I) [gp_backend];
   (ii) **exact k-fold CV** — needs `emulators.split_train_test` to accept explicit fold indices
   (current CV is repeated random hold-out / Monte-Carlo CV, a legitimate best-practice).
6. ✅ **DONE (inc 13, commit `524f981`)** — real-calibration execution path wired.
   `CalibrationProblem(experimental_data=(x,y), true_params=None)` now runs end-to-end: `Simulator`
   accepts `theta_ref=None` (requires all params calibrated); `evaluate_model` uses the sampled theta
   as the full vector when `theta_ref is None`; new `Simulator.set_experimental_data(x, y)` builds exp
   data from measured observations. `examples/run_real_calibration.py` recovers ~[1.00,-1.00] (SSE 5e-4)
   from 8 noisy points. Golden 9/9 (synthetic byte-identical); net 5/5; unit + slow tests pass.
   NOTE: partial real calibration (fixing some params) is intentionally unsupported for now (asserted).
7. Phases 5 (tests) / 6 (docs) / 7 (clean repo + package/`paper` split).
(Back-compat shims kept with `TODO(refactor): remove`: `get_cs_class_from_val`,
`simulator_helper_test_fxns`; internal helpers `set_gp_model`/`set_gp_model_data` could be privatized.)

### Current design problems (from the map)
- **`GPBO_Driver` is a god-class** (~1400 lines) bundling 8+ responsibilities: data prep, emulator
  build, acquisition optimization, BO loop, termination, results persistence, heat-map generation,
  run resumption.
- **Long positional constructors**: `CaseStudyParameters` (19 args + ~150 lines of validation),
  `Simulator` (12), `GP_Emulator`/`Type_*` (13/16) — fragile, unreadable call sites.
- **Overloaded `Data` class** — one class serving ~8 roles (exp / sim / sse / val / train / test /
  cand / sparse); many `None` attributes; predictions mutated in after construction.
- **3-step GP init** (`set_gp_model_data` → `set_gp_model` → `train_gp`) leaked to callers.
- **`Type_1`/`Type_2` LSP violation + duplication** — divergent `eval_*` signatures (`Type_2` adds
  `method, exp_data`), ~100 lines near-duplicate, combinatorial `eval_{sse,ei}_{misc,test,val,cand}`.
- **Acquisition coupling** — `Expected_Improvement` built inside the driver's scipy loop;
  `type_1()`/`type_2()` + internal branching instead of a selected strategy.
- **Post-construction mutation** throughout (`Exploration_Bias` state, `Data` predictions).
- **Non-PEP8 naming** — module `GPBO_Classes_New`, methods like `get_study_data_signac`, mixed
  CapWords/snake, cryptic DataFrame column names.

### Proposed structure (PEP8 modules + responsibilities)
Split the monolith into focused modules:
- `enums.py`, `methods.py` (a `GPBOMethod` descriptor), `config.py` (**dataclass** configs replacing
  the 19-arg `CaseStudyParameters`), `data.py` (typed data containers), `simulator.py` +
  `case_studies.py`, `gp/` (existing `backend/` + emulator base + objective strategies),
  `acquisition.py` (`ExpectedImprovement` with a selectable computation strategy), `exploration.py`
  (schedules), `driver.py` (slim orchestrator + extracted `AcquisitionOptimizer` / data-prep /
  `ResultStore` collaborators), `results.py`, `diagnostics.py` (new), `analysis.py` + `plotting.py`.

### Module-split EXECUTION PLAN (concrete, low-risk; ready to run)
The safe way to split the 6800-line `GPBO_Classes_New.py` without import churn or cycles: move each
class/group to its own module in **dependency order (leaf→root)**, and keep `GPBO_Classes_New.py` as a
thin **re-export facade** (`from .enums import *`, `from .data import *`, …) so every existing
`from .GPBO_Classes_New import X` and `from bo_methods_lib import X` keeps working unchanged. Each move
is one commit, golden-gated + net + `pytest -m "not slow"`.

Verified dependency DAG (who-imports-whom), so there are no cycles if extracted in this order:
1. `enums.py` — `MethodName, Kernel, GenMethod, EpSchedule` (no intra-package deps).
2. `exploration.py` — `ExplorationBias` (deps: enums, numpy).
3. `config.py` — `BOConfig` (deps: enums `Kernel`, datetime).
4. `data.py` — `Data` (deps: numpy, sklearn scalers). Used by nearly everything but depends on little.
5. `methods.py` — `GPBOMethod` (deps: enums).
6. `acquisition.py` — `ExpectedImprovement` (deps: exploration, data, methods, numpy/scipy; Tasmanian lazy).
7. `emulators.py` — `GPEmulator/ObjectiveGP/EmulatorGP` (deps: data, methods, exploration, acquisition,
   `gp_backend`). One-way: emulators→acquisition (acquisition does NOT import emulators).
8. `simulator.py` — `Simulator` (deps: data, enums, numpy/scipy).
9. `results.py` — `BOResults` (deps: minimal). **Do the DEFERRED DataFrame column renames HERE** —
   define the column names as module-level constants and update the readers in `analysis`/`plotting`
   + `capture_*.final_best` in the same commit; the analysis net's fingerprints are name-independent,
   so add a column-name-set assertion to the net first to catch a botched rename.
10. `driver.py` — `GPBODriver` (deps: all of the above).
Then the peripheral module renames (their own commits): `GPBO_Class_fxns.py→case_studies.py`
(holds `CalibrationProblem`, `get_case_study`, `make_case_study_simulator`, the `CS*`/`calc_*`),
`analyze_data.py→analysis.py`, `GPBO_Classes_plotters.py→plotting.py` (update `__init__` +
example/devtools import paths; keep old module names as re-export shims if churn is a concern).

Mechanics per step: (a) create the new module, move the class(es) verbatim, add its imports; (b) in
`GPBO_Classes_New.py` replace the moved code with `from .<mod> import <names>`; (c) run golden + net +
fast pytest. Because the facade re-exports, `__init__.py` and all call sites are untouched until the
very end, when the facade can be deleted and `__init__` pointed at the real modules. Watch: name-mangled
privates (`__eval_*`) move WITH their class (mangling is per-class, unaffected by module); module-level
helpers shared across classes (e.g. `open_file_helper`→`load_gz`) go where their primary users live.

Key moves:
1. **Dataclass configs** — keyword fields, defaults, `__post_init__` validation (kills the 19- and
   12-arg positional constructors).
2. **Decompose `GPBO_Driver`** into a slim orchestrator + `AcquisitionOptimizer` (scipy wrapper +
   start-point generation) + data-prep helper + `ResultStore` (save/resume).
3. **Typed data containers** (or one dataclass with an explicit `kind` + a `predictions` sub-object)
   to end the 8-role overloading and None-clutter.
4. **GP emulator**: single construct-and-train entry point; resolve `Type_1`/`Type_2` via an
   *objective strategy* (composition, not divergent inheritance); collapse the eval-method bloat.
5. **Acquisition**: choose the EI computation (independence / log / sparse grid / MC) at
   construction, not via `type_1`/`type_2` call-time branching.
6. **Keep the `GPBackend` seam** (done in Phase 2c).
7. **PEP8 renames** across modules/classes/methods (and cryptic DataFrame columns); update
   examples + tests + the capture harness in lockstep. The golden **values** (numbers) are the
   rename-independent invariant.

### How the new features fit
- **GP diagnostics** (`diagnostics.py`): a clean `fit → fit_report (R²/RMSE/MAPE + condition number +
  hyperparameters) → parity plot` API on the redesigned emulator (the deferred Phase 4b, designed
  into the new classes rather than bolted on).
- **Package/paper split**: `General_Analysis`/`Plotters` base (per-run, in package) + a `paper/`
  extension (multi-job aggregation + benchmark figures).

### Migration plan (each step gated by golden + examples)
- **Core (golden-covered):** proceed module-by-module in small commits. Each commit = restructure +
  rename that module, update the capture harness + examples to the new names, re-run the affected
  configs (fast subset via `capture_baseline_full.py --order fast`) + the examples; **numbers must
  match the committed golden JSON**. Full 77-config re-verify at the end of the core pass.
- **Analysis/plotting:** first add ~3 regression checks (reuse the `JobContext` fixture: save a
  small `BO_Results`, assert `analyze_obj_vals`/`analyze_thetas`/`analyze_hypers`/parity produce
  stable values) → then do the combined refactor of that layer.
- **After redesign:** write new unit tests against the new classes; then docs (Phase 6) and the
  clean-repo + package/paper split (Phase 7).

### Safety net summary
Golden baseline (77 numeric values, name-independent) + 11 examples are the behavioral gate; the
harness/examples get renamed alongside the code and must reproduce the golden numbers. New unit
tests come after the redesign; retired tests stay retired.

## How to re-run / verify the baseline

```bash
# from repo root, with gpbo-dev env
PATH="$CONDA_PREFIX/bin:$PATH" python bo_methods_lib/devtools/capture_baseline_full.py \
    --cs 1,2,3,10,11,12,13,14,15,16,17 --methods 1,2,3,4,5,6,7 \
    --iters 3 --retrain 3 --reopt 3 --patch nocompile --retries 3 --skip-existing \
    --out-dir bo_methods_lib/devtools/baselines/full
```
Re-running must reproduce the committed `best obj` values in `BASELINE.md` (exact match).
