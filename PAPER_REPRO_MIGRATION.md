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
| 7C GPPrediction (end mutation) | pending | reconstituted `gp_parity`/`gp_heat_map`-style methods that call predict/predict_sse must read the returned GPPrediction (mean/variance) instead of Data mutation |
| shim removal (simulator_helper_test_fxns/get_cs_class_from_val) | future | switch paper to make_case_study_simulator/get_case_study |

## CRC reproduction execution plan (later)
1. Build `paper/` (scaffolding repointed to emcal + reconstituted analysis/plotting layer).
2. On the CRC: `pip install emcal[gpflow,sparsegrid,muller]` into a fresh env (replaces the
   old `gpbo-emul` CRC-prefixed env).
3. Repoint signac projects/templates to the new env + `import emcal`.
4. Re-run a SMALL slice first (1 CS × 1 method × few runs) and compare best-SSE to the archived
   result before launching the full sweep.
5. Full sweep -> regenerate figures via reconstituted `paper/` plotting -> compare to published.

## Maintenance
This session (Opus, archive) appends to the ledger each time the emcal session reports a landed
increment. When we reach the reproduction step, the ledger IS the port spec.
