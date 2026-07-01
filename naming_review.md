# Naming Review

Purpose: agree on public-API names before applying them as gated rename increments.
**How to give feedback:** edit the **Proposed** column (or add to **Notes**) in this file, or
reply in chat. Blank Proposed = I think Current is fine (tell me if not). `__private` internals are
omitted — they get reworked in the `GPBODriver` decomposition.

Status legend: ✅ already renamed (inc 1–2, gate-verified) · ⬜ proposed, not yet applied.
Scope: **[pkg]** stays in the installed package · **[paper]** moves to the non-installed `paper/`.

---

## 1. Modules (files)

| Current | Proposed | Notes | Feedback |
|---|---|---|---|
| `GPBO_Classes_New.py` | *(split)* `enums.py`, `methods.py`, `config.py`, `data.py`, `simulator.py`, `emulators.py`, `acquisition.py`, `exploration.py`, `driver.py`, `results.py` | The monolith is split during the module-split step; names are the split targets | agree |
| `GPBO_Class_fxns.py` | `case_studies.py` | defines the case-study models | agree |
| `analyze_data.py` | `analysis.py` | per-run analysis [pkg]; sweep/benchmark parts → `paper/` | agree |
| `GPBO_Classes_plotters.py` | `plotting.py` | per-run/diagnostic plots [pkg]; paper figures → `paper/` | agree |
 | `gp_backend/` | `gp_backend/` | keep (already clean) | agree |

## 2. Enums (classes ✅ renamed inc 1; members below for discussion)

| Current class | Members (current) | Proposed member change | Notes | Feedback |
|---|---|---|---|
| `MethodName` | `A1,B1,A2,B2,C2,D2,A3` | ??? | These are the paper's Table-1 labels. Keep (traceable to paper) or make descriptive (e.g. `STANDARD`, `LOG_STANDARD`, `INDEPENDENCE`, `LOG_INDEPENDENCE`, `SPARSE_GRID`, `MONTE_CARLO`, `E_SSE`)? Members are used in logic + map to `report_name`. **Opinion wanted.** | Let's make these descriptive. In the comments for the enum, we can give the map to the paper name |
| `Kernel` | `MAT_52,MAT_32,RBF` | keep | clear | agree |
| `GenMethod` | `LHS,MESHGRID` | keep | clear | agree |
| `Objective` | `OBJ,LN_OBJ` | `SSE,LOG_SSE`? | current is vague | This is related to the method name. Perhaps we mix these together?. Let's talk about how this would look. Please propose some alternatives. Or this could be "log-scaling" yes/no. |
| `EpSchedule` | `CONSTANT,DECAY,BOYLE,JASRASARIA` | keep | BOYLE/JASRASARIA = named heuristics (authors) | agreed |

## 3. Core classes (✅ = renamed inc 2)

| Current | Proposed | Notes | Feedback |
|---|---|---|---|
| `GPBOMethod` ✅ | keep | descriptor of a method's properties |
| `CaseStudyParameters` | `BOConfig` ? | also → `@dataclass` (kills 19-arg ctor). It's the BO run config, not case-study-specific. **Opinion wanted.** | I like BOConfig |
| `Simulator` | keep | | agreed |
| `Data` | `DataSet` ? | very overloaded (8 roles); may split into typed containers. **Opinion wanted.** | Let's talk about how to split this up. Can you propose some ideas |
| `GPEmulator` ✅ | keep | base | agreed |
| `Type1GPEmulator` ✅ | `StandardGP` ? | Type-1 = standard GPBO (GP models the SSE objective). cryptic "Type1"? **Opinion wanted.** | ObjectiveGP? Does that make more sense than standard? I agree with moving away from Type 1 and Type 2 |
| `Type2GPEmulator` ✅ | `EmulatorGP` ? | Type-2 = emulator GPBO (GP models the model output). **Opinion wanted.** | I like it |
| `ExpectedImprovement` ✅ | keep | | agreed |
| `ExplorationBias` ✅ | keep | | agreed |
| `BOResults` ✅ | keep | | agreed |
| `GPBODriver` ✅ | `BODriver` ? | decomposed later into orchestrator + `AcquisitionOptimizer` + `ResultStore` | agreed. We can use BODriver for now |

## 4. Analysis / plotting classes

| Current | Scope | Proposed | Notes | Feedback |
|---|---|---|---|---|
| `JobContext` | [pkg] | keep | signac-free results handle | agreed |
| `General_Analysis` | [pkg]+[paper] | `RunAnalysis` ? | per-run methods stay [pkg]; multi-job methods → paper base/extension | I like RunAnalysis. Or is Analysis to generic? What do we mean by "Run"? Is "Run" too generic? |
| `All_CS_Analysis` | [paper] | — | moves to `paper/` | agreed |
| `LS_Analysis` | [paper] | — | NLS benchmark → `paper/` | agreed |
| `Deriv_Free_Anlys` | [paper] | — | GA/NM/SHGO benchmark → `paper/` (note: also fix the typo'd `Anlys`) | agreed |
| `Plotters` | [pkg]+[paper] | `Plots` / `Plotter` ? | per-run/diagnostic stay [pkg]; paper figures → paper/ | agreed |
| `All_CS_Plotter` | [paper] | — | → `paper/` | agreed |

## 5. Key methods (public; [pkg] unless noted)

| Class.method (current) | Proposed | Notes | Feedback |
|---|---|---|
| `Simulator.gen_exp_data` | `generate_experimental_data` | | agreed. Will these stay as methods in the Simulator class? I think that makes the more sense. |
| `Simulator.gen_sim_data` | `generate_simulation_data` | | agreed |
| `Simulator.gen_theta_vals` | `generate_parameter_samples` | | agreed |
| `Simulator.gen_y_data` | `evaluate_model` ? | computes model outputs | agreed |
| `Simulator.sim_data_to_sse_sim_data` | `to_sse_data` | verbose | agreed |
| `GPBOMethod.get_name_long` | `report_name` (property) | there's already a `report_name` attr | agreed |
| `GPBOMethod.get_emulator` | `is_emulator` (property) | boolean | agreed |
| `GPBOMethod.get_obj` / `get_sparse_mc` | `objective` / `uses_sparse_grid`,`uses_monte_carlo` | | agreed |
| `Data.get_num_theta` / `get_num_x_vals` | `n_theta` / `n_x` (properties) | | agreed |
| `Data.get_dim_theta` / `get_dim_x_vals` | `theta_dim` / `x_dim` (properties) | | agreed |
| `GPEmulator.set_gp_model_data`+`set_gp_model`+`train_gp` | `fit()` | collapse the 3-step init into one entry point | agreed |
| `GPEmulator.eval_gp_mean_var_{test,val,misc,cand}` | `predict(...)` | one method + a data target, not 4 | agreed |
| `Type*GPEmulator.eval_gp_sse_var_{...}` | `predict_sse(...)` | collapse the 4x variants | agreed |
| `Type*GPEmulator.eval_ei_{...}` | `expected_improvement(...)` | collapse the 4x variants | agreed |
| `Type*GPEmulator.set_train_test_data` | `split_train_test` | | agreed |
| `Type*GPEmulator.add_next_theta_to_train_data` | `append_training_point` | | agreed |
| `ExpectedImprovement.type_1` / `type_2` | `compute_standard` / `compute_emulator` | or select strategy at construction | I like selecting the strategy at construction |
| `ExplorationBias.set_ep` | `update` | updates alpha | agreed |
| `GPBODriver.run_bo_restarts` | `run` | main entry point | agreed |
| `GPBODriver.create_data_instance_from_theta` | *(internal)* | used in optimize loop | agreed |
| `General_Analysis.get_study_data_signac` | `get_run_dataframe` | drop `_signac`; [pkg] | agreed. Can this method be signac agnostic? |
| `General_Analysis.analyze_obj_vals` | `objective_trajectories` | [pkg] | agreed |
| `General_Analysis.analyze_thetas` | `parameter_trajectories` | [pkg] | agreed |
| `General_Analysis.analyze_hypers` | `hyperparameter_trajectories` | [pkg] | agreed |
| `General_Analysis.analyze_parity_plot_data` | `gp_parity_data` | [pkg] diagnostic | agreed |
| `General_Analysis.analyze_heat_maps` | `gp_heat_map_data` | [pkg] diagnostic | agreed |
| `General_Analysis.get_best_error` | `best_error` | [pkg] | agreed |
| `Plotters.plot_hms_gp_compare` | `plot_gp_fit` | [pkg] GP diagnostic | agreed |
| `Plotters.make_parity_plots` | `plot_parity` | [pkg] GP diagnostic | agreed |
| `Plotters.plot_hypers` / `plot_thetas` | `plot_hyperparameters` / `plot_parameters` | [pkg] | agreed |

## 6. Module-level functions

| Current | Proposed | Notes | Feedback |
|---|---|---|---|
| `simulator_helper_test_fxns` | `make_case_study_simulator` | primary factory | agreed |
| `get_cs_class_from_val` | `get_case_study` | | agreed |
| `calc_cs1_polynomial`, `calc_cs11_BOD`, `calc_cs12_yield`, `calc_cs13_logit`, `calc_cs14_logit2D`, `calc_cs15_polynomial`, `calc_muller`, `calc_cs8_10_polynomial` | descriptive per-model names (e.g. `simple_linear_model`, `bod_model`, …) | case-study model fns; **Opinion wanted** | How does a user specify a case study? Do they provide a function? Is that sufficient? Or should we have the users provide a class that inherits from a base class? I want the interface to be as simple as possible |
| `uniquac_model` | keep | VLE model | agreed |
| `open_file_helper` | `load_gz` / `load_results` | | agreed |
| `is_job_like` | keep | |

## 7. DataFrame columns (results_df) — **semantics: please confirm**

Suffix key (my inference): `Act`=actual/true SSE · `GP`=GP-predicted · `Acq`=at the acquisition
optimum · `Cum`=cumulative-best-so-far · `Obj`=objective(SSE).

| Current | Proposed | Notes | Feedback |
|---|---|---| ---|
| `BO Iter` | `bo_iter` | | agreed |
| `Best Error` | `best_error` | | agreed |
| `Exploration Bias` | `alpha` | the exploration parameter | agreed |
| `Min Obj Act` | `sse_actual` | actual SSE at the iteration's chosen point | agreed |
| `Min Obj Act Cum` | `best_sse_actual` | cumulative best actual SSE (**the primary metric**) | agreed |
| `Min Obj GP` / `Min Obj GP Cum` | `sse_gp` / `best_sse_gp` | GP-predicted | agreed |
| `Acq Obj Act` / `Acq Obj Act Cum` | `sse_at_acq` / `best_sse_at_acq` | at acquisition optimum | agreed |
| `Opt Acq` | `acq_value` | acquisition value | agreed |
| `MSE Obj Act` / `MSE Obj GP` / `MSE Acq Act` | `mse_actual` / `mse_gp` / `mse_at_acq` | | agreed |
| `Theta Min Obj` | `theta_at_min` | | agreed |
| `Theta Obj Act Cum` / `Theta Obj GP Cum` | `theta_best_actual` / `theta_best_gp` | | agreed |
| `Theta Opt Acq` / `Theta Acq Act Cum` | `theta_at_acq` / `theta_best_at_acq` | | agreed |
| `Time/Iter` / `Total Run Time` | `time_per_iter` / `total_time` | | agreed |
| `BO Method` | `method` | | agreed |
| `Max Evals` | `max_evals` | | agreed |
| `Termination` | `termination_reason` | | agreed |
| `Theta Generation Enum Value` | `theta_gen_method` | | agreed |

---

**Biggest opinion-wanted items:**
(a) `MethodName` members A1/B1/… descriptive or keep; 

We should come up with short but descriptive names

(b)`CaseStudyParameters`→`BOConfig`;

This is reasonable.

(c) `Data`→split/`DataSet`; 

I like it.

(d) `Type1/Type2GPEmulator` names;

We should drop Type1 and Type2 in favor of more descriptive but shorter names.

(e) the DataFrame column scheme in §7 (confirm my semantics).

This looks reasonable.
