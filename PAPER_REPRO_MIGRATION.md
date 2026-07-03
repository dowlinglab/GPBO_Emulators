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
3. **KEY: reconstitute from `emcal`'s PRE-TRIM commit, not the ancient archive version.** The
   commit just before the trim (parent of emcal `c907620`) already has these classes ported to
   the NEW emcal API (renamed classes/methods). So `paper/` only needs the DELTAS that land
   AFTER that point (the §7 column rename, GPPrediction) applied on top — far less work than
   porting the original pre-refactor code.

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
| **7B-2 §7 column renames** | in progress | reconstituted `paper/` analysis + figure code reads the 28 columns → apply the SAME 28-col map (see PHASE7_SPLIT.md). This is the biggest figure-code touch. |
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
