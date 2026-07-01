# Naming Review

Purpose: agree on public-API names before applying them as gated rename increments.
**How to give feedback:** edit the **Proposed** column (or add to **Notes**) in this file, or
reply in chat. Blank Proposed = I think Current is fine (tell me if not). `__private` internals are
omitted — they get reworked in the `GPBODriver` decomposition.

Status legend: ✅ already renamed (inc 1–2, gate-verified) · ⬜ proposed, not yet applied.
Scope: **[pkg]** stays in the installed package · **[paper]** moves to the non-installed `paper/`.

---

## 1. Modules (files)

| Current | Proposed | Notes |
|---|---|---|
| `GPBO_Classes_New.py` | *(split)* `enums.py`, `methods.py`, `config.py`, `data.py`, `simulator.py`, `emulators.py`, `acquisition.py`, `exploration.py`, `driver.py`, `results.py` | The monolith is split during the module-split step; names are the split targets |
| `GPBO_Class_fxns.py` | `case_studies.py` | defines the case-study models |
| `analyze_data.py` | `analysis.py` | per-run analysis [pkg]; sweep/benchmark parts → `paper/` |
| `GPBO_Classes_plotters.py` | `plotting.py` | per-run/diagnostic plots [pkg]; paper figures → `paper/` |
| `gp_backend/` | `gp_backend/` | keep (already clean) |

## 2. Enums (classes ✅ renamed inc 1; members below for discussion)

| Current class | Members (current) | Proposed member change | Notes |
|---|---|---|---|
| `MethodName` | `A1,B1,A2,B2,C2,D2,A3` | ??? | These are the paper's Table-1 labels. Keep (traceable to paper) or make descriptive (e.g. `STANDARD`, `LOG_STANDARD`, `INDEPENDENCE`, `LOG_INDEPENDENCE`, `SPARSE_GRID`, `MONTE_CARLO`, `E_SSE`)? Members are used in logic + map to `report_name`. **Opinion wanted.** |
| `Kernel` | `MAT_52,MAT_32,RBF` | keep | clear |
| `GenMethod` | `LHS,MESHGRID` | keep | clear |
| `Objective` | `OBJ,LN_OBJ` | `SSE,LOG_SSE`? | current is vague |
| `EpSchedule` | `CONSTANT,DECAY,BOYLE,JASRASARIA` | keep | BOYLE/JASRASARIA = named heuristics (authors) |

## 3. Core classes (✅ = renamed inc 2)

| Current | Proposed | Notes |
|---|---|---|
| `GPBOMethod` ✅ | keep | descriptor of a method's properties |
| `CaseStudyParameters` | `BOConfig` ? | also → `@dataclass` (kills 19-arg ctor). It's the BO run config, not case-study-specific. **Opinion wanted.** |
| `Simulator` | keep | |
| `Data` | `DataSet` ? | very overloaded (8 roles); may split into typed containers. **Opinion wanted.** |
| `GPEmulator` ✅ | keep | base |
| `Type1GPEmulator` ✅ | `StandardGP` ? | Type-1 = standard GPBO (GP models the SSE objective). cryptic "Type1"? **Opinion wanted.** |
| `Type2GPEmulator` ✅ | `EmulatorGP` ? | Type-2 = emulator GPBO (GP models the model output). **Opinion wanted.** |
| `ExpectedImprovement` ✅ | keep | |
| `ExplorationBias` ✅ | keep | |
| `BOResults` ✅ | keep | |
| `GPBODriver` ✅ | `BODriver` ? | decomposed later into orchestrator + `AcquisitionOptimizer` + `ResultStore` |

## 4. Analysis / plotting classes

| Current | Scope | Proposed | Notes |
|---|---|---|---|
| `JobContext` | [pkg] | keep | signac-free results handle |
| `General_Analysis` | [pkg]+[paper] | `RunAnalysis` ? | per-run methods stay [pkg]; multi-job methods → paper base/extension |
| `All_CS_Analysis` | [paper] | — | moves to `paper/` |
| `LS_Analysis` | [paper] | — | NLS benchmark → `paper/` |
| `Deriv_Free_Anlys` | [paper] | — | GA/NM/SHGO benchmark → `paper/` (note: also fix the typo'd `Anlys`) |
| `Plotters` | [pkg]+[paper] | `Plots` / `Plotter` ? | per-run/diagnostic stay [pkg]; paper figures → paper/ |
| `All_CS_Plotter` | [paper] | — | → `paper/` |

## 5. Key methods (public; [pkg] unless noted)

| Class.method (current) | Proposed | Notes |
|---|---|---|
| `Simulator.gen_exp_data` | `generate_experimental_data` | |
| `Simulator.gen_sim_data` | `generate_simulation_data` | |
| `Simulator.gen_theta_vals` | `generate_parameter_samples` | |
| `Simulator.gen_y_data` | `evaluate_model` ? | computes model outputs |
| `Simulator.sim_data_to_sse_sim_data` | `to_sse_data` | verbose |
| `GPBOMethod.get_name_long` | `report_name` (property) | there's already a `report_name` attr |
| `GPBOMethod.get_emulator` | `is_emulator` (property) | boolean |
| `GPBOMethod.get_obj` / `get_sparse_mc` | `objective` / `uses_sparse_grid`,`uses_monte_carlo` | |
| `Data.get_num_theta` / `get_num_x_vals` | `n_theta` / `n_x` (properties) | |
| `Data.get_dim_theta` / `get_dim_x_vals` | `theta_dim` / `x_dim` (properties) | |
| `GPEmulator.set_gp_model_data`+`set_gp_model`+`train_gp` | `fit()` | collapse the 3-step init into one entry point |
| `GPEmulator.eval_gp_mean_var_{test,val,misc,cand}` | `predict(...)` | one method + a data target, not 4 |
| `Type*GPEmulator.eval_gp_sse_var_{...}` | `predict_sse(...)` | collapse the 4x variants |
| `Type*GPEmulator.eval_ei_{...}` | `expected_improvement(...)` | collapse the 4x variants |
| `Type*GPEmulator.set_train_test_data` | `split_train_test` | |
| `Type*GPEmulator.add_next_theta_to_train_data` | `append_training_point` | |
| `ExpectedImprovement.type_1` / `type_2` | `compute_standard` / `compute_emulator` | or select strategy at construction |
| `ExplorationBias.set_ep` | `update` | updates alpha |
| `GPBODriver.run_bo_restarts` | `run` | main entry point |
| `GPBODriver.create_data_instance_from_theta` | *(internal)* | used in optimize loop |
| `General_Analysis.get_study_data_signac` | `get_run_dataframe` | drop `_signac`; [pkg] |
| `General_Analysis.analyze_obj_vals` | `objective_trajectories` | [pkg] |
| `General_Analysis.analyze_thetas` | `parameter_trajectories` | [pkg] |
| `General_Analysis.analyze_hypers` | `hyperparameter_trajectories` | [pkg] |
| `General_Analysis.analyze_parity_plot_data` | `gp_parity_data` | [pkg] diagnostic |
| `General_Analysis.analyze_heat_maps` | `gp_heat_map_data` | [pkg] diagnostic |
| `General_Analysis.get_best_error` | `best_error` | [pkg] |
| `Plotters.plot_hms_gp_compare` | `plot_gp_fit` | [pkg] GP diagnostic |
| `Plotters.make_parity_plots` | `plot_parity` | [pkg] GP diagnostic |
| `Plotters.plot_hypers` / `plot_thetas` | `plot_hyperparameters` / `plot_parameters` | [pkg] |

## 6. Module-level functions

| Current | Proposed | Notes |
|---|---|---|
| `simulator_helper_test_fxns` | `make_case_study_simulator` | primary factory |
| `get_cs_class_from_val` | `get_case_study` | |
| `calc_cs1_polynomial`, `calc_cs11_BOD`, `calc_cs12_yield`, `calc_cs13_logit`, `calc_cs14_logit2D`, `calc_cs15_polynomial`, `calc_muller`, `calc_cs8_10_polynomial` | descriptive per-model names (e.g. `simple_linear_model`, `bod_model`, …) | case-study model fns; **Opinion wanted** |
| `uniquac_model` | keep | VLE model |
| `open_file_helper` | `load_gz` / `load_results` | |
| `is_job_like` | keep | |

## 7. DataFrame columns (results_df) — **semantics: please confirm**

Suffix key (my inference): `Act`=actual/true SSE · `GP`=GP-predicted · `Acq`=at the acquisition
optimum · `Cum`=cumulative-best-so-far · `Obj`=objective(SSE).

| Current | Proposed | Notes |
|---|---|---|
| `BO Iter` | `bo_iter` | |
| `Best Error` | `best_error` | |
| `Exploration Bias` | `alpha` | the exploration parameter |
| `Min Obj Act` | `sse_actual` | actual SSE at the iteration's chosen point |
| `Min Obj Act Cum` | `best_sse_actual` | cumulative best actual SSE (**the primary metric**) |
| `Min Obj GP` / `Min Obj GP Cum` | `sse_gp` / `best_sse_gp` | GP-predicted |
| `Acq Obj Act` / `Acq Obj Act Cum` | `sse_at_acq` / `best_sse_at_acq` | at acquisition optimum |
| `Opt Acq` | `acq_value` | acquisition value |
| `MSE Obj Act` / `MSE Obj GP` / `MSE Acq Act` | `mse_actual` / `mse_gp` / `mse_at_acq` | |
| `Theta Min Obj` | `theta_at_min` | |
| `Theta Obj Act Cum` / `Theta Obj GP Cum` | `theta_best_actual` / `theta_best_gp` | |
| `Theta Opt Acq` / `Theta Acq Act Cum` | `theta_at_acq` / `theta_best_at_acq` | |
| `Time/Iter` / `Total Run Time` | `time_per_iter` / `total_time` | |
| `BO Method` | `method` | |
| `Max Evals` | `max_evals` | |
| `Termination` | `termination_reason` | |
| `Theta Generation Enum Value` | `theta_gen_method` | |

---

**Biggest opinion-wanted items:** (a) `MethodName` members A1/B1/… descriptive or keep; (b)
`CaseStudyParameters`→`BOConfig`; (c) `Data`→split/`DataSet`; (d) `Type1/Type2GPEmulator` names;
(e) the DataFrame column scheme in §7 (confirm my semantics).
