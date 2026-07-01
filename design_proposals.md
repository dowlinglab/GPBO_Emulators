# Design Proposals — the 4 open redesign questions

> **STATUS: DECIDED (2026-07-01) — all four recommendations ACCEPTED.** See each section; the
> chosen option is the "Recommendation." Q1 additionally gets validation (see Q1). These are now
> the design spec for the redesign increments; summarized in `refactor_notes.md`.

Proposals for the open questions flagged in `naming_review.md` / `refactor_notes.md`. Each has a
recommendation + alternatives + rationale, grounded in the current code.

---

## Q1. How does a user specify a case study / their model?

**Current:** internal classes `CS1..CS17` (in `GPBO_Class_fxns.py`) bundle metadata (param names,
`theta_ref` true params, `bounds_theta`, `bounds_x`, noise) + a model callable `calc_y_fxn`.
`get_cs_class_from_val(n)` picks one; `simulator_helper_test_fxns(n,...)` unpacks it into a
`Simulator` (12 positional args). Model signature is `f(theta, x, args=None) -> y`. The design is
**synthetic-first** (true params → generate synthetic experimental data), though a user can already
pass their own `exp_data` to the driver (real-calibration path exists but is undocumented).

**Key requirement:** support BOTH (a) real calibration — user has a model + real experimental
`(x, y)` + bounds, no "true params"; and (b) synthetic benchmark — user has a model + true params
→ generate data (the paper's mode). Keep the common case dead simple.

### Recommendation: a `CaseStudy` dataclass (fill fields; a plain model function; no subclassing)
```python
@dataclass
class CaseStudy:
    model: Callable                 # model(theta, x) -> y   (the expensive model to calibrate)
    param_names: list[str]
    param_bounds: list[tuple]       # [(lo, hi), ...] per parameter
    x_bounds: list[tuple] | None = None      # experimental design domain ...
    x_values: np.ndarray  | None = None      # ... or fixed experimental conditions (e.g. VLE)
    experimental_data: tuple | None = None   # (x, y_exp) for REAL calibration
    true_params: np.ndarray | None = None    # for SYNTHETIC benchmarks (generate y_exp)
    noise: float | None = None
    name: str = ""
```
- Simplest real use: `CaseStudy(model=f, param_names=[...], param_bounds=[...], experimental_data=(x,y))`.
- Benchmark use: give `true_params` instead of `experimental_data`.
- The built-in paper studies become predefined `CaseStudy` instances in `case_studies.py`
  (`get_case_study("bod")` / `get_case_study(11)`), so examples/tests are unchanged in spirit.
- `Simulator` becomes the **internal engine** built *from* a `CaseStudy` (generates/holds data); the
  user interacts with `CaseStudy`, not the 12-arg `Simulator`.
- Models needing state/solvers (Müller→pyomo, VLE→uniquac) use a **callable object or closure** that
  still matches `model(theta, x)` — no special-casing in the interface. (Drops the `args=None`
  third parameter from the public contract; state is captured in the callable.)

**Alternative:** a `CaseStudy` **base class** with an abstract `model(self, theta, x)` to subclass.
More OO/discoverable and natural for stateful models, but more ceremony for the common case. I'd
reserve subclassing as the escape hatch and keep the dataclass as the default.

**DECIDED & IMPLEMENTED (inc 7a):** dataclass-with-callable + built-in validation (`__post_init__`).
The class is named **`CalibrationProblem`** (not `CaseStudy` — these are model-calibration problems;
"case study" was paper framing). `get_case_study(n)` returns the 11 built-ins as `CalibrationProblem`
instances; `make_case_study_simulator(problem, noise_mean, noise_std, seed)` builds the internal
`Simulator`. Validation checks (fail fast with clear messages):
- `len(param_names) == len(param_bounds)`; each bound is `(lo, hi)` with `lo < hi`.
- Consistency with the model `f(theta, x)`: a trial evaluation at a mid-bounds `theta` (and a sample
  `x`) must run and return a finite `y` of the expected shape — this catches a `theta`-dimension
  mismatch between `param_*` and what `f` expects.
- If `experimental_data=(x, y)`: `len(y) == len(x)` (one observation per condition; shapes consistent).
- If `true_params`: `len(true_params) == len(param_names)` and each within its bound.
- Exactly one of `experimental_data` / `true_params` is provided (real vs synthetic mode).

---

## Q2. Objective enum (`OBJ` / `LN_OBJ`)

**Current:** `Objective` enum {OBJ=1, LN_OBJ=2}. **It is fully derived from the method** —
`GPBOMethod.__init__` sets `self.obj = self.get_obj()`, which returns LN_OBJ for the "Log" methods
and OBJ otherwise. Code branches on `self.method.obj.value == 2` in 3 places. The user never needs
to set it independently.

### Recommendation: drop the standalone enum; expose `GPBOMethod.log_scaled` (bool)
- Replace the `Objective` enum with a boolean property `method.log_scaled` (True for the Log
  methods). Internally replace the 3 `obj.value == 2` checks with `method.log_scaled`.
- Removes a redundant enum and a possible inconsistency (today one *could* pass a mismatched
  objective). Simpler public surface.

**Alternatives:** (b) keep it as a boolean `log_scaled` field on `BOConfig` *if* we ever want
log-scaling decoupled from the method (the paper couples them, so probably not); (c) keep the enum
but rename `SSE`/`LOG_SSE`.

**DECIDED:** drop the `Objective` enum; derive `method.log_scaled` (bool) and replace the 3
`obj.value == 2` checks with it.

---

## Q3. Splitting the overloaded `Data` class

**Current:** one `Data` class (theta_vals, x_vals, y_vals, gp_mean, gp_var, sse, sse_var, acq,
gp_covar, sse_covar, bounds_theta, bounds_x, sep_fact) serves ~8 roles with many `None` fields and
predictions mutated in after construction.

### Recommendation: role-typed containers + a separate prediction result
- `ExperimentalData(x, y)` — measured conditions + observations (the calibration target; no θ).
- `SimulationData(theta, x, y)` — model outputs at sampled θ across x (Type-2 GP training data).
- `ObjectiveData(theta, sse, sse_var=None)` — SSE per θ (Type-1 GP training / objective form).
- `CandidateSet(theta, x)` — a query/acquisition set.
- `GPPrediction(mean, var, covar=None)` — a **result** returned by `predict()`, *attached* to a
  query set, NOT a data "kind" (ends the mutate-predictions-into-Data pattern).
- **train / test / val** are just subsets of the same type — `split_train_test()` returns a pair of
  `SimulationData` (or `ObjectiveData`); no dedicated classes.
- **Bounds move out of Data** into `CaseStudy`/domain (they're per-problem, not per-dataset).

**Alternative (lighter, less churn):** keep ONE `Dataset` dataclass with an explicit `kind` field +
a nested `predictions: GPPrediction | None`. Less type safety, but a much smaller migration.

**Note:** this is the **largest, riskiest** increment (Data is used everywhere) and only partially
covered by the golden gate. Do it late; use a compatibility shim (keep `Data` as a thin alias during
migration) and lean on the analysis-layer net. **DECIDED:** full typed split —
`ExperimentalData` / `SimulationData` / `ObjectiveData` / `CandidateSet` + a `GPPrediction` result;
bounds move to `CaseStudy`.

---

## Q4. Final name for `General_Analysis`

It analyzes the results of one BO run (tabulate results, objective/parameter/hyperparameter
trajectories, GP parity/heat-map diagnostics) from a `JobContext`. "General" is vague; "Run"/
"Analysis" felt generic.

### Recommendation: `ResultsAnalyzer`
- Reads clearly as "analyzes BO results"; the `-er` signals it *does* analysis (vs a data bag).
- Package keeps `ResultsAnalyzer` (per-run + diagnostics); `paper/` adds the sweep/benchmark
  subclass (multi-job aggregation, cross-method figures).

**Alternatives:** `BOAnalysis`, `RunInspector`, `CalibrationAnalysis`. **DECIDED:** `ResultsAnalyzer`.

---

## Summary of recommendations
1. `CaseStudy` **dataclass** with a plain `model(theta, x)` callable (subclassing optional).
2. **Drop** the `Objective` enum → `method.log_scaled` boolean.
3. Split `Data` into **`ExperimentalData` / `SimulationData` / `ObjectiveData` / `CandidateSet`** +
   a `GPPrediction` result (or the lighter one-`Dataset`-with-`kind` fallback).
4. `General_Analysis` → **`ResultsAnalyzer`**.
