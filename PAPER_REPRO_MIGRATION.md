# Paper-reproduction migration ledger (archive → runs on `emcal`)

**Purpose.** The final validation of the refactor is re-running the paper's full study (signac
sweeps on the CRC cluster + all figures) against the NEW `emcal` package and confirming the
published results reproduce. The paper-reproduction code lives ONLY in this archive
(`GPBO_Emulators`); it is not part of `emcal`. This is a **living** doc: every time an `emcal`
refactor lands, append its paper-code impact here — so the port is tracked incrementally, not
reverse-engineered at the end.

## Current state of the paper scripts
`make_*.py`, `init_*.py`, `GPBO_{rand,nonoise}/project_*.py`, `delete_jobs.py` are **frozen
against the ORIGINAL pre-refactor API** — they import from the nested pre-refactor path
`bo_methods_lib.bo_methods_lib.{GPBO_Classes_New,GPBO_Class_fxns,analyze_data,GPBO_Classes_plotters}`
with old symbol names, and read old DataFrame column names. They were never updated during the
refactor. So their migration delta is the ENTIRE refactor, plus the import switch, plus the
reconstitution of the analysis/figure layer that `emcal` deleted.

## Strategy — an archive-side `paper/` layer that imports `emcal`
1. `paper/` (new, archive-only) holds the reproduction pipeline: the signac scaffolding
   (`init_*`, `project_*`, `make_*`, cluster templates) updated to `import emcal`.
2. `paper/paper_analysis.py` + `paper/paper_plotting.py` **reconstitute the layer emcal
   removed** in the 7B trim (`LS_Analysis`, `All_CS_Analysis`, `Deriv_Free_Anlys`,
   `All_CS_Plotter`, `plot_*_all_methods`, and `General_Analysis`'s multi-job methods
   `get_df_all_jobs`/`get_best_all_runs`/`get_best_data`/`get_median_data`/`get_mean_data`/
   `get_jobs_from_criteria`/`sort_by_meth`/`__calc_l2_norm`/`__get_job_list`). Implement them as
   subclasses of emcal's (trimmed) `General_Analysis`/`Plotters`, re-adding the removed methods.
3. **KEY: reconstitute from `emcal`'s PRE-TRIM commit, not the ancient archive version.**
   VERIFIED 2026-07-02: emcal commit **`31184f4`** (parent of the trim `c907620`) has all three
   removed classes (`All_CS_Analysis`/`LS_Analysis`/`Deriv_Free_Anlys`) already on the NEW API
   (16 new-API symbol refs, 0 old-API refs). So the paper-layer seed is literally
   `git show 31184f4:src/emcal/analysis.py` and `:src/emcal/plotting.py` — and `paper/` only
   needs the DELTAS landing AFTER that point (§7 columns, GPPrediction) applied on top. Far less
   work than porting the original pre-refactor code.

## Per-script port scope (checklist)
Two tiers. `(none)` scripts touch no package symbols (pure signac scaffolding).

**Tier 1 — sweep engine (produces the results): renames + import switch ONLY, no removed layer.**
Highest reproduction priority — these generate the data the figures analyze.
| script | needs |
|---|---|
| `GPBO_rand/project_gpborand.py` | Exploration_Bias→ExplorationBias, GPBO_Methods→GPBOMethod, GPBO_Driver→GPBODriver, CaseStudyParameters→BOConfig, run_bo_restarts→run; shims OK (simulator_helper_test_fxns/get_cs_class_from_val); Data OK; import→emcal |
| `GPBO_nonoise/project_gpbononoise.py` | same as above |
| `make_muly0_hist.py` | GPBO_Methods→GPBOMethod; shim+Simulator+Data OK; import→emcal |
| `init_gpborand.py`, `init_gpbo_nonoise.py`, `GPBO_rand/delete_jobs.py` | no package symbols — likely just runnable as-is (verify) |

**Tier 2 — figures/benchmarks: need the reconstituted `paper/` layer + renames + §7 columns.**
| script | removed-layer deps to reconstitute |
|---|---|
| `make_full_results.py` | All_CS_Analysis + All_CS_Plotter + General_Analysis/Plotters multi-job methods (biggest) |
| `make_bar_charts.py` | All_CS_Analysis + All_CS_Plotter |
| `make_least_squares_data.py` | LS_Analysis (the LS/DFO benchmark builder) |
| `make_1obj_hms.py` | LS_Analysis + trimmed General_Analysis/Plotters methods |
| `make_1meth_hms.py`, `make_line_plots.py` | trimmed General_Analysis/Plotters multi-job methods |
| `make_cond_num_data.py` | open_file_helper→load_gz + trimmed General_Analysis/Plotters |
| `make_movies_from_hms.py` | trimmed General_Analysis methods (light) |

## Symbol migration map (what the paper scripts must change)
| Old symbol (paper uses) | # uses | emcal action |
|---|---|---|
| `Exploration_Bias` | 10 | rename -> `ExplorationBias` |
| `GPBO_Methods` | 5 | rename -> `GPBOMethod` |
| `GPBO_Driver` | 4 | rename -> `GPBODriver` |
| `CaseStudyParameters` | 4 | rename -> `BOConfig` (now a dataclass; ctor call changes) |
| `.run_bo_restarts(...)` | 2 | rename -> `.run(...)` |
| `open_file_helper` | 2 | rename -> `load_gz` |
| `Data` | 15 | name unchanged (typed subclasses exist but `Data` still valid) |
| `Simulator` | 4 | name unchanged |
| `simulator_helper_test_fxns` | 9 | kept as back-compat shim (works; TODO-remove later -> `make_case_study_simulator`) |
| `get_cs_class_from_val` | 4 | kept as shim (works; TODO-remove later -> `get_case_study`) |
| `General_Analysis` | 13 | name survives but TRIMMED — paper calls its removed multi-job methods -> reconstitute in `paper/` |
| `Plotters` | 11 | name survives but TRIMMED (`plot_*_all_methods` removed) -> reconstitute |
| `LS_Analysis` | 5 | REMOVED from emcal -> reconstitute in `paper/paper_analysis.py` |
| `All_CS_Analysis` | 4 | REMOVED -> reconstitute |
| `All_CS_Plotter` | 4 | REMOVED -> reconstitute in `paper/paper_plotting.py` |
| import path `bo_methods_lib.bo_methods_lib.<mod>` | all | -> `emcal` (top-level exports; or `emcal.<mod>`) |
| DataFrame column strings (see below) | many | apply the §7 rename map |

Also: `MethodName`/`Kernel`/`GenMethod`/`EpSchedule` — enum VALUES (1..7 etc.) are preserved, so
`MethodName(int)` construction still works; only descriptive-member access changed (verify no
paper code uses old member NAMES).

## Running delta ledger (append per emcal increment)
| emcal increment | landed | paper-code action required |
|---|---|---|
| Class renames (GPBO_Methods/CaseStudyParameters/Type1_2/GPBO_Driver/Exploration_Bias) | yes | apply symbol map above |
| Method renames (gen_*→generate_*, eval_*→predict/predict_sse/expected_improvement, run_bo_restarts→run, open_file_helper→load_gz, analyze_* renames, get_study_data_signac→get_run_dataframe) | yes | update call sites in scripts + reconstituted layer |
| MethodName descriptive members (+ drop Objective enum) | yes | values preserved; check no old member-NAME use |
| CalibrationProblem + shims | yes | shims keep paper working; optional later switch |
| 7B trim (removed analysis/plotting layer) | yes (emcal c907620) | reconstitute removed layer in `paper/` from emcal pre-trim commit |
| **7B-2 §7 column renames** | DONE (emcal dee39e0) | REQUIRED for the paper layer: emcal's driver now emits results_df with the 28 snake_case names, so the reconstituted `paper/` analysis+figure code MUST read the new names. Since the paper-layer seed (31184f4) predates this rename, apply the SAME 28-col map (PHASE7_SPLIT.md) to the reconstituted layer. Biggest figure-code touch. Note the shift also hit examples/ + tests/ + probe_flakiness — the paper scripts read the same columns and will need it too. |
| 7C GPPrediction (end mutation) | DONE (emcal 771717c/2aa6022/82d17e8) | predict/predict_sse/expected_improvement no longer mutate Data — they RETURN GPPrediction/ei and compute internally when none is passed. The reconstituted `paper/` layer must: read RETURN values (GPPrediction.mean/.variance/.covariance, ei) not Data fields; have its gp_parity-style method attach predictions to its OUTPUT Data from the GPPrediction; keep the whole GPPrediction (don't tuple-unpack) wherever covariance is needed later. Paper-layer seed 31184f4 predates 7C, so apply this threading to the reconstituted layer too. |
| shim removal (simulator_helper_test_fxns/get_cs_class_from_val) | future | switch paper to make_case_study_simulator/get_case_study |
| Phase 8 hardening (dedup + driver decomposition + docs) | DONE (emcal, Phase 8 complete) | LOW paper impact: PUBLIC signatures preserved (predict_sse/expected_improvement/etc. unchanged; GPBODriver.run unchanged). BUT the paper-layer reconstitution SEED (31184f4) now lags further behind emcal — when building paper/, still reconstitute from 31184f4 then apply the accumulated deltas: §7 columns + 7C GPPrediction (see rows above). Also: the deferred COUPLED renames (General_Analysis/Plotters/CSMuller class names; scalerX/scalerY + results _class-suffix pickled attrs; retrain_GP/w_noise/get_y_sse/DateTime config+statepoint; lenscl/outputscl/tau) are to be done HERE in Phase 9, in lockstep with the paper port + the Step-B pickle/column shim. |

## Phase 9 — CONFIRMED SHAPE (user 2026-07-04)
Repo split confirmed: **emcal** = core + new API + docs + all 11 case studies as supported
examples (DONE). **This repo (GPBO_Emulators)** = refactored IN PLACE to rerun the paper analysis
+ regenerate comparison plots, importing emcal; dry-run locally (slow), then CRC via signac
(expect signac/cluster debugging — user rusty on CRC signac).

Data source = **BOTH**: keep archived `.gz` to TEST figures fast (a one-time EXTRACTION of old
archives into a new emcal-native format is acceptable — preferred over a permanent unpickle
shim), AND regenerate fresh (small local -> full CRC). emcal is already proven bit-identical to
the old package (golden 9/9), so archived data is a cross-check, not a correctness dependency.

Coupled renames = **do EARLY in Phase 9, in emcal** (golden+net gated), before building the
reproduction code, so everything is one consistent scheme. (Regeneration makes this clean; the
one-time archive extraction handles reading the OLD names.)

### Execution order (refined)
- **9.0 (emcal):** coupled renames — MAP SIGNED OFF 2026-07-04:
  retrain_GP->retrain_gp; w_noise->with_noise; get_y_sse->compute_y_sse; DateTime->created_at
  (BOConfig fields + signac statepoint keys); scalerX/scalerY->scaler_x/scaler_y (pickled emulator
  attrs); Plotters->Plotter; General_Analysis->RunAnalysis (classes); lenscl/lenscls->lengthscale/
  lengthscales, outputscl/tau->outputscale (backend-API family); CSMuller DEFERRED (needs
  CS-hierarchy rework). Apply in emcal in sub-groups, each golden 9/9 byte-identical + net 13
  gated (these are config/statepoint/attr/class/param renames — no df-column or Data-value change,
  so net fingerprints stay MATCH; only update the net fixture's statepoint keys + class imports).
  **9.0 STATUS: Groups A-D DONE (emcal df91259/f735cbf/f04d6b5/52c2e07), golden 9/9 byte-identical
  each.** GAP found: Group D renamed only the backend-API layer; `lenscl`/`outputscl` remain as the
  BOConfig FIELD + `self.lenscl` emulator attr + statepoint key (~126 refs across config/emulators/
  driver/analysis/diagnostics/devtools/tests). This leaves the SAME concept double-named across the
  config->backend boundary. **Group E (pending user decision):** complete the unification
  (BOConfig `lenscl`/`outputscl` -> `lengthscale`/`outputscale` everywhere, incl. the public
  BOConfig kwarg + statepoint key), or accept the boundary split.
  **Group E DECIDED 2026-07-04: FINISH the unification** — BOConfig lenscl/outputscl(_final) ->
  lengthscale/outputscale everywhere (public kwarg + statepoint key + self.lenscl emulator attr +
  ~126 refs), golden+net gated. Last emcal-side rename; then pivot to 9.1 (this repo).
  **Group E DONE (emcal 408f0a5): 9.0 COMPLETE.** Verified: no bare lenscl/outputscl in src,
  BOConfig field is lengthscale/outputscale, golden 9/9 byte-identical, net 13/13 (14 key-string
  lines regenerated, no value drift), 184 fast tests.

## emcal v0.1.0 release — GATED ON PHASE 9 (decided 2026-08-07)
emcal is feature-complete; a release-readiness audit (emcal Sonnet worker) found only small
blockers. DECISION: fix the broken README quickstart NOW, but **hold the v0.1.0 tag until the
paper reproduction validates the package end-to-end** (the original reproduce-then-release plan;
v0.1.0 then ships as "reproduces the published results"). Paper reproduction stays the active
workstream.

Release checklist (verified by Opus 2026-08-07 unless noted):
1. ~~**README quickstart is BROKEN — fix now.**~~ **DONE (emcal `ce97032`), Opus-verified:**
   2-line docs-only fix (`compute_y_sse=True` added, `"Min Obj Act Cum"` -> `"best_sse_actual"`),
   snippet extracted verbatim + run (best SSE 0.0010876), 184/184 fast tests, no tag, classifier
   untouched. Other .md files grepped clean (PHASE8_AUDIT.md left as the frozen audit snapshot).
   Original finding: `emcal/README.md:46` read the pre-§7 column
   `"Min Obj Act Cum"` (now `best_sse_actual`), and the snippet omits `compute_y_sse=True` (needed
   for method 7 / E[SSE]) so it raises TypeError. Known drift from OUR §7 column rename: that sweep
   covered src/devtools/tests/examples but NOT the README's hand-duplicated snippet. Fix by copying
   from the working `examples/run_simple_linear.py`, not by hand-patching.
2. **No git tag** — `emcal.__version__` is `0.0.0+unknown` (versioningit, no `v*` tag). NOTE: PyPI
   already holds the **placeholder `emcal` 0.0.1** that reserved the name, so v0.1.0 publishes OVER
   the placeholder. Tag only after Phase 9 validates.
3. **Classifier** `Development Status :: 2 - Pre-Alpha` -> Alpha/Beta at release.
4. **Never built/uploaded for real** — do a TestPyPI dry run before the real publish (verifies
   extras, include-package-data, wheel contents).
Non-blocking / post-v1: CHANGELOG, CONTRIBUTING, py.typed; retire the `GPBO_Classes_New` re-export
shim; the PHASE8_AUDIT §2 cosmetic naming leftovers (CSMuller, results.py `_class` fields, seed/
best-error naming); analysis+plotting docstrings still say signac-decoupling is "a later phase".

## Working model (updated 2026-07-06)
Reproduction build reverts to the prompt-to-Sonnet + Opus-review pattern (more accurate via
implementer/reviewer separation; more token-efficient — heavy iteration in Sonnet's cheaper
context, keeps Opus context lean for a long project). Opus writes prompts + reviews by reading
this repo + gates; Opus stops making direct code edits here. Foundation already committed
(23e88df) after a hands-on spike, so prompts are informed by known pitfalls.

## Phase 9.1 progress (this repo)
- **9.1a DONE (bce9fe9):** paper/repro_analysis.py — ReproAnalysis(emcal RunAnalysis) re-adds the 9
  multi-job aggregation methods (seed 31184f4, §7 columns applied, study_results_dir re-established).
  Imports + constructs. Excluded the interspersed KEPT methods (inherit emcal's current versions).
- **9.1b DONE (2 commits, Sonnet + Opus-reviewed):** dry-run harness + smoke test + convergence plot.
  - paper/dryrun.py: generate_workspace(...) — signac-free job-folder generator on emcal PUBLIC API
    (post-9.0 statepoint schema). paper (tests/test_repro_analysis.py, slow): full dryrun ->
    ProjectContext -> ReproAnalysis chain, get_df_all_jobs (12,28) + get_best_data per-method L2; passes.
  - paper/repro_plotting.py: plot_objective_convergence(...) — from-scratch matplotlib rewrite of
    31184f4 plot_one_obj_all_methods on public API (get_jobs_from_criteria/get_best_data/
    objective_trajectories); NO Plotter subclass/private use. Multi-panel (one per method + All
    Methods), best run solid, others faded-dashed, step-down best-SSE vs loss-evaluations. LS "true"
    reference line left as a marked hook (data_true None post-trim).
  - Opus review: code clean (public-API-only, no signac/private-Plotter), smoke test green, figure
    VISUALLY well-formed + matches the spec structure. PENDING: user eyeball vs the PUBLISHED figure.
- **9.1c DONE (emcal-side N/A; this repo f1d8e8c + 96557b7), Opus-verified:** LS/NLS benchmark +
  reference line.
  - paper/repro_ls.py: `ReproLS(RunAnalysis)` — extracted `least_squares_analysis` + its true
    dependency closure (`__ls_scipy_func`, `__get_simulator_exp_data`); `compare_min`/`categ_min`
    correctly NOT pulled (only docstring mentions). `w_noise`->`with_noise` applied (0 old refs);
    no signac; no cross-class mangled refs. Drives NLS against the simulator, so it reads no §7
    results_df columns and LS's own columns ("Min Obj Cum."/"Iter"/"Run") stay untouched — correct.
  - paper/repro_plotting.py: optional `ls_reference=None` -> black dashed "NLS optimum" axhline on
    every panel; `None` reproduces prior behavior exactly (line counts 2/2/4 vs 3/3/5).
  - Tests: 2 passed (both slow).
  - **STRONG CROSS-VALIDATION:** the NLS optimum for CS1 (0.0010876) independently agrees with
    (a) the README quickstart's converged method-7 run (0.0010876) and (b) the golden baseline
    cs1_m6 (0.0010876321) — three independent routes to the same CS1 optimum, i.e. the
    reconstituted LS benchmark is finding the true minimum.
  - **Figure verified visually (log scale, 6 iters):** GPBO best-SSE trajectories step DOWN and
    land exactly ON the NLS optimum line in both method panels — the paper's core claim rendered
    correctly. (At 3-4 iters the runs stop short of the line, as expected.)
  - Minor polish (non-blocking): with `log_data=True` the y-label still reads "Best SSE (actual)"
    rather than ln(...); and repro_ls.py:103 has the NumPy `ndim>0 -> scalar` DeprecationWarning
    (same class we fixed in emcal Phase 8.3-a) carried over from the ported code.
- **9.1b (superseded note):** convergence-trajectory plotting. DECISION 2026-07-04: **REWRITE on emcal's
  PUBLIC API** (not port plot_one_obj_all_methods), because emcal's Plotter helpers are private
  (name-mangled) and a subclass can't reuse them. paper/repro_plotting.py will use ReproAnalysis
  for data + matplotlib directly; NO emcal-Plotter-private dependency, NO Plotter subclassing. Use
  the original plot_one_obj_all_methods@31184f4 only as a SPEC for figure fidelity. Trade-off
  accepted: I own matching the published figure (validate visually once data exists).

## ===== emcal FEATURE-COMPLETE (2026-07-04) =====
Phases 0-8 + 9.0 done: core algorithm + new API + docs + 88% fast tests + 11 case-study examples
+ one consistent naming scheme. All remaining Phase-9 work (9.1-9.5) is in THIS repo
(GPBO_Emulators): reconstitute the comparison layer, refactor make_*/project_*/init_* to import
emcal, extract archived data, dry-run locally, then CRC signac. The emcal (Sonnet) session's job
is essentially done unless reproduction surfaces an emcal bug.
- **9.1 (this repo):** reconstitute the comparison-analysis/figure layer (LS_Analysis,
  All_CS_Analysis, Deriv_Free_Anlys, All_CS_Plotter, plot_*_all_methods, multi-job General_*
  methods) from emcal `31184f4` + deltas (§7 columns + 7C GPPrediction + the 9.0 renames),
  importing emcal.
- **9.2 (this repo):** refactor make_*/init_*/project_* to import emcal + the reconstituted layer
  + apply the symbol renames (ledger map) + the new statepoint schema.
- **9.3 (data):** one-time extraction of archived `.gz` -> new format (for figure-testing); plus
  the fresh-regeneration path.
- **9.4:** dry-run locally (figures from extracted archived data first, then small fresh
  end-to-end) -> **9.5:** CRC full regeneration via signac -> compare figures to published.

## Phase 9 — Paper reproduction execution plan (ORIGINAL — superseded by CONFIRMED SHAPE above)
(NOTE: not in the original Phases 0-7 plan, which ended at Phase 7 = clean-slate repo +
package verification. Phase 8 is emcal quality hardening (see PHASE8_HARDENING.md); this
(Phase 9) is the final validation goal.)

Prereqs: `paper/` layer built (scaffolding repointed to emcal + reconstituted analysis/plotting
layer, with the §7 column map + 7C GPPrediction deltas applied); paper scripts ported (Tier 1/2).

**DECISION 2026-07-02: do B before A** — validate the figure/plotting port on known-good
archived data first, THEN regenerate results. Rationale: separates "figures render correctly
from data" from "emcal regenerates the data," and confirms the plotting scripts before spending
HPC compute.

### Step B (first) — reproduce figures from the ARCHIVED workspace (no HPC)
The archived `workspace/*/BO_Results.gz` are pickles of the OLD classes and hold `results_df`
with OLD column names. So B needs a **load-time compatibility shim**:
- pickle-path remap: old fully-qualified paths (e.g. `bo_methods_lib.bo_methods_lib.
  GPBO_Classes_New.BO_Results`, `...Type_1_GP_Emulator`, `...Data`, `...Simulator`) -> the emcal
  classes (`emcal.results.BOResults`, `emcal.emulators.ObjectiveGP`, `emcal.data.Data`, ...),
  via a custom `Unpickler.find_class` or `sys.modules` aliases.
- on-load column rename: apply the §7 28-col map to each loaded `results_df`.
- FEASIBILITY BY FIGURE TYPE: trajectory/summary figures (objective/parameter trajectories,
  bar charts, line plots) read only `results_df` -> pure pandas, easiest; parity / heat-map
  figures need the pickled GP-emulator + Simulator + Data objects fully remapped (harder — also
  requires instance-attribute compatibility, so verify no pickled attribute names changed).
Then run the ported `paper/` analysis+plotting on the migrated archived data and compare to the
published figures. Milestone: figure code validated.

### Step A (second) — regenerate KEY results with emcal, re-validate (HPC)
1. CRC env: `pip install emcal[gpflow,sparsegrid,muller]` into a fresh env (replaces the old
   CRC-prefixed `gpbo-emul`); add signac + `paper/`.
2. Repoint signac projects/templates (`submit_job*`) to the new env + `import emcal`.
3. SMALL slice first (1 CS x 1 method x few runs); compare best-SSE to the archived value.
   (Low risk — algorithm equivalence already proven byte-identical by golden 9/9; this checks
   the pipeline on the new env/scale.)
4. Re-run the CS/method SUBSET needed for the KEY figures (not necessarily the whole study);
   emcal writes native new-format pickles + new column names (no shim needed here).
5. Regenerate the key figures from the fresh emcal data -> compare to published AND to Step B.
   Full validation. (Archived data serves as a numeric cross-check.)

## Maintenance
This session (Opus, archive) appends to the ledger each time the emcal session reports a landed
increment. When we reach the reproduction step, the ledger IS the port spec.
