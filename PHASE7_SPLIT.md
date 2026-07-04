# Phase 7 — Clean-slate package repo: split manifest & execution plan

**Status:** PREP ONLY (written 2026-07-02). Nothing has been moved or copied. The actual
repo creation, moving the paper code, and the decisions below need user input (tomorrow).

Goal (from the plan): when the branch installs, imports, examples run, and tests pass,
copy the **package** tree into a fresh directory, `git init`, single initial commit — no
history, no `workspace/`, no result blobs. **This repo (`GPBO_Emulators`) stays untouched
as the full-history archive.**

---

## Bucket A — PACKAGE (copy into the new clean-slate repo)

Everything under `bo_methods_lib/` becomes the **root** of the new repo:

| Path (now) | New repo path | Notes |
|---|---|---|
| `bo_methods_lib/src/bo_methods_lib/` | `src/bo_methods_lib/` | the library |
| `bo_methods_lib/examples/` | `examples/` | 11 case studies + user-model + real-calib + diagnostics + analyze |
| `bo_methods_lib/tests/` | `tests/` | 73 fast + slow unit tests |
| `bo_methods_lib/devtools/` | `devtools/` | golden/analysis verifiers + baselines + conda-envs (maintainer tooling) |
| `bo_methods_lib/pyproject.toml` | `pyproject.toml` | single source of truth |
| `bo_methods_lib/README.md` | `README.md` | package README |
| `bo_methods_lib/LICENSE` | `LICENSE` | MIT |
| `.github/workflows/CI.yml` | `.github/workflows/CI.yml` | **EDIT REQUIRED** (see gotchas) |

New files the clean repo needs (do not exist yet): `.gitignore`, `.gitattributes`
(package-appropriate; see gotchas re: LFS), optionally `CHANGELOG.md`.

## Bucket B — PAPER reproduction (signac + CRC; NOT installed)

These depend on the installed `bo_methods_lib` **and** signac + a populated `workspace/`
(multi-GB, on Google Drive). They are the paper's sweep/figure pipeline. **Decision needed:
do these go into the new repo under `paper/` (non-installed), or stay only in this archive?**

| Path | Kind | Imports |
|---|---|---|
| `make_full_results.py`, `make_bar_charts.py`, `make_line_plots.py`, `make_1obj_hms.py`, `make_1meth_hms.py`, `make_movies_from_hms.py`, `make_muly0_hist.py`, `make_cond_num_data.py` | figure/analysis scripts | `bo_methods_lib` (+ `signac`, except `make_muly0_hist.py`) |
| `make_least_squares_data.py` | **LS/DFO benchmark builder** | `bo_methods_lib` + `signac` — **couples to the deferred §7 column renames** |
| `init_gpborand.py`, `init_gpbo_nonoise.py` | signac project init | `bo_methods_lib` + `signac` |
| `GPBO_rand/`, `GPBO_nonoise/` | signac project dirs (`.signac`, `project_*.py`, CRC `templates/`, `signac_project_document.json`) | signac |
| `submit_job`, `submit_job_long` | CRC cluster submission | — |
| `signac_project_document.json` | signac project doc | — |
| `gpbo-emul.yml` | CRC-prefixed conda env | — |

If moved to the new repo `paper/`: they still `import bo_methods_lib` (works once the
package is installed with `[gpflow,sparsegrid,muller,analysis]`); their signac/workspace
needs are documented as external. They are **not** part of the wheel and **not** covered by
CI. If kept archive-only: the new repo has no `paper/` and the archive remains the sole home
of the reproduction pipeline (matches the original plan wording).

## Bucket C — ARCHIVE-ONLY (stays here, copied nowhere)

- `workspace/` result blobs (not in this checkout; Google Drive) — never copied.
- Refactor working docs: `refactor_notes.md`, `naming_review.md`, `design_proposals.md`,
  and this `PHASE7_SPLIT.md`. (History/rationale; not needed in the distributed package.
  Consider distilling `refactor_notes.md`'s "remaining work" into the new repo's issue
  tracker instead of copying.)
- Top-level `README.md` (the research/archive README).
- `.claude/`.

---

## Execution steps (when greenlit)

1. **Finish the coupled refactors first, on this branch, gated** (recommended order):
   - §7 DataFrame column renames (currently DEFERRED — see `refactor_notes.md`). Do them
     here so the package + `paper/` benchmark builders are renamed in lockstep and can be
     validated against a live signac run before the split.
   - GPPrediction C-part-2 (end internal mutation) — its own gated increment.
   - Regenerate `devtools/baselines/*` after any numeric-neutral rename (column SETS change).
2. Green gate: `pip install -e .[gpflow,dev]`, `pytest` (fast+slow), golden 77/77, net.
3. Create the new repo: copy Bucket A (and Bucket B → `paper/` if chosen) into a fresh dir;
   `git init`; add `.gitignore`/`.gitattributes`; single initial commit.
4. Verify in a clean venv: `pip install .[gpflow,sparsegrid]`, `import bo_methods_lib`, run
   one example, `pytest -m "not slow"`.
5. Build a wheel (`python -m build`), install into a fresh venv, import + run one example.

## Gotchas (must-handle during the split)

- **CI `working-directory`.** `.github/workflows/CI.yml` currently uses
  `working-directory: bo_methods_lib` because the package is nested here. In the new repo
  `bo_methods_lib/` IS the root, so change `working-directory` to `.` (or drop the
  `defaults.run.working-directory` block) and adjust any `-e .` paths accordingly.
- **versioningit.** The build backend derives the version from git tags/history. A
  single-commit repo yields `0.0.0+…`; tag an initial release (e.g. `v0.1.0`) right after
  the first commit, or the wheel version will be a dev placeholder.
- **LFS.** This archive is a Git-LFS repo (post-commit hook warns about it). The clean
  package repo should NOT inherit LFS unless it genuinely ships large binaries — start with
  a plain `.gitattributes` (no LFS filters) and a `.gitignore` covering
  `__pycache__/`, `*.pyc`, `.pytest_cache/`, build artifacts, `*.egg-info/`.
- **Paper `import` paths.** Bucket-B scripts use `import bo_methods_lib` (top-level), so no
  path edits are needed if the package is pip-installed; but any `from ..bo_methods_lib`
  relative imports (none found) or hardcoded workspace paths must be reviewed.
- **`devtools/conda-envs/test_env.yml`** lists pytorch/gpytorch (unused) and predates the
  validated gpflow stack — clean it (or drop it in favor of `gpbo-dev-SETUP.md`) before the
  split so the packaged env file isn't misleading.
- **stale facade.** `src/bo_methods_lib/GPBO_Classes_New.py` is now a thin re-export shim.
  It can stay (zero-churn back-compat) or be deleted with `__init__` pointed at the real
  modules — decide as part of the split (currently kept, per refactor_notes).

## Decisions — RESOLVED 2026-07-02

1. **Repo name/location:** `emcal`, at `~/DowlingLab/emcal` (GitHub `DowlingLab/emcal`).
   PyPI name `emcal` is **reserved** (placeholder release uploaded).
2. **Paper code:** **archive-only** — it does NOT go into `emcal`. The signac/HPC sweep,
   the LS/DFO benchmark builders, the cross-method aggregation, and the figure scripts
   stay in this `GPBO_Emulators` archive. Consequence: `emcal`'s `analysis.py` is trimmed
   to **per-run analysis only** (the net-covered methods), which severs the §7 column
   coupling and makes the renames safe/verifiable.
3. **Import name:** rename the import package `bo_methods_lib` -> `emcal` during migration
   (distribution and import name match: `pip install emcal` => `import emcal`).
4. **Ordering:** finish the refactors **before** cutting `v0.1.0`, and do them **in the
   `emcal` repo** (post-migration), gated by the ported golden + net. Initial tag `v0.1.0`.

### Two-repo working model (agreed 2026-07-02)
- **`emcal` (~/DowlingLab/emcal, GitHub DowlingLab/emcal)** is now the **living package and
  source of truth for the library code.** Refactors, tests, gates, releases happen here.
  Driven by a separate Claude Code session (Sonnet 5) that does the coding.
- **`GPBO_Emulators` (this repo)** is the **archive + paper-reproduction pipeline + plan of
  record.** This session (Opus 4.8) is the **architect/driver**: holds the plan
  (`PHASE7_SPLIT.md`, `refactor_notes.md`, `naming_review.md`), writes the prompts for the
  emcal session, and **reviews its output** (can read ~/DowlingLab/emcal directly, not just
  pasted logs). The frozen `bo_methods_lib` here is the reference the golden/net baselines
  were captured against; once emcal diverges (trim, renames), emcal's ported gates are the
  live ones and this tree is history.
- **CRC reproduction (later):** the archive's paper scripts (`make_*.py`, `init_*.py`,
  signac projects) currently `import bo_methods_lib`. To verify the paper reproduces with
  the new package, they must be repointed to `import emcal` (pip-installed) and re-run on
  the cluster. That is a future archive-side task this session will drive.

### Resulting execution order
- **7A (migration) — DONE (emcal commit `5cece1e`).** Bucket A copied; import renamed
  `bo_methods_lib`->`emcal`; devtools + baselines ported; versioningit + CI wired. Parity
  verified: 79 tests, golden 9/9, net 8/8, wheel builds + `twine check` pass. No trim/
  renames/mutation-removal/release. (License RESOLVED 2026-07-02: emcal uses
  **BSD-3-Clause**, authors **Alexander Dowling and Montana Carlozo** — the emcal session
  was told to update authors accordingly. This intentionally diverges from the source's
  MIT / Carlozo-Wang-Dowling.)
  **GUARD GAP found for 7B:** `plotting.py` does `from .analysis import *` and
  `isinstance`-checks `All_CS_Analysis`/`LS_Analysis`, and has NO net/test coverage — so the
  trim must add a plotting smoke check to the net BEFORE removing those classes.
- **7B (in emcal, gated):** trim `analysis.py` to per-run only (drop `All_CS_Analysis`,
  `LS_Analysis`, `Deriv_Free_Anlys` and the multi-job `General_Analysis` methods — they are
  archive-only); then the §7 column renames via the boundary map.
- **7C (in emcal, gated):** GPPrediction C-part-2 (end internal mutation). PLAN REVIEWED +
  APPROVED 2026-07-02. Verified vs source: `__eval_gp_mean_var` uses `full_cov=True`
  (emulators.py:635) so covariance is ALWAYS computed (threading `.covariance` needs no
  recompute); `calc_best_error` reads only `train_data.*` (independent of the writes).
  Staged additive-first: (1) GUARD — add gp_heat_map_data net fixtures for method 1
  (ObjectiveGP-EI branch) + method 6 MC (SG/MC per-point loop) — currently ZERO coverage
  (fixture is always method 7); use m1+m6 NOT m5 (avoid Tasmanian). (2) thread `prediction=`
  into predict_sse (fallback to Data read while transitional). (3) thread `gp_prediction=` into
  expected_improvement. STOP for review. Then destructive: (4) remove the W1-W6/W8/W10 writes,
  make predict_sse COMPUTE internally when prediction=None (not read Data, not raise),
  `__min_obj_class.acq` -> companion scalar `__min_obj_val`, rewrite gp_heat_map_data to thread
  locals. (5) leave Data's gp_mean/.../acq ATTRIBUTES (do NOT remove from ctor — gp_parity_data
  still attaches predictions to its OUTPUT Data, which is legitimate output, not the removed
  compute-handoff antipattern; the net's parity fingerprint stays stable).
  **7C-a DONE (emcal, 3 commits): guard (net 13, method 1+6 fixtures) + predict_sse threaded +
  expected_improvement threaded — all additive, golden 9/9 byte-identical, zero writes removed.**
  **7C-b design (destructive, verified):** `__opt_with_scipy` returns `best_class =
  self.__min_obj_class` (driver.py:409/417) which is aliased `gp_emulator.cand_data`; it smuggles
  BOTH `.acq` AND the `.gp_mean`/`.gp_covar` that `predict()` mutated in `__scipy_fxn`, consumed
  by the EI at driver ~916 (the one still-unthreaded site). So companion-tracking needs TWO
  companions set together at each `self.__min_obj_class = self.gp_emulator.cand_data`:
  `self.__min_obj_val` (the obj scalar; replaces `.acq` reads at 408/526/529/533/543 + write 572)
  and `self.__min_obj_prediction` (snapshot of that callback's `cand_pred` GPPrediction — fresh
  per predict(), so a stable snapshot). `__opt_with_scipy` returns `(best_val, best_class,
  best_prediction)`; `__run_bo_iter` passes `gp_prediction=best_prediction` to the ~916 EI.
  Sub-steps: b.1 companion tracking + thread the ~916 site; b.2 gp_heat_map_data body rewrite
  (thread locals, drop end-of-fn Data re-reads W9-W11); b.3 make predict_sse/EI compute internally
  when prediction=None + remove writes W1-W6/W8 + acq->__min_obj_val. Each golden+net gated.
  **7C-b DONE (emcal 771717c/2aa6022/82d17e8): compute path is now pure (no Data mutation in
  predict/predict_sse/EI); companions __min_obj_val + __min_obj_prediction in place; gp_parity
  attaches from GPPrediction to its output; golden 9/9 byte-identical, net 13/13, full pytest
  79/79. data.py constructor untouched. Dead write __min_obj_class.acq=obj left for 8.1 audit.**
- **Release:** tag `v0.1.0`, publish over the placeholder (Trusted Publishing).

### 7B approved boundary (map+guard done: emcal commits `31184f4` net guard, `ca23f72` license)
Inventory from the emcal session reviewed against the frozen source and APPROVED with two
corrections:
- **REMOVE (paper/benchmark/multi-job, archive-only):** classes `All_CS_Analysis`,
  `LS_Analysis`, `Deriv_Free_Anlys`; `General_Analysis` methods `get_jobs_from_criteria`,
  `get_df_all_jobs`, `get_best_all_runs`, `get_best_data`, `get_median_data`,
  `get_mean_data`, `__get_job_list`, `sort_by_meth`, `__calc_l2_norm`; plotting
  `plot_one_obj_all_methods`, `plot_objs_all_methods`, `plot_local_min_hms`,
  `plot_hms_all_methods`, `plot_parity`, `hist_categ_min`, `plot_nlr_heat_maps`, and the
  whole `All_CS_Plotter` class.
- **KEEP:** the per-run/diagnostic methods (`get_run_dataframe`, `best_error`,
  `objective_trajectories`, `parameter_trajectories`, `hyperparameter_trajectories`,
  `gp_parity_data`, `gp_heat_map_data`) + helpers (`load_data`, `save_data`,
  `str_to_array_df_col`, `__z_choice_helper`, `__rebuild_cs`, `JobContext`, `is_job_like`,
  `load_gz`) + per-run plots (`plot_hyperparameters`, `plot_parameters`, `plot_gp_fit`).
- **CORRECTION 1:** `make_dir_name_from_criteria` is **KEEP** (load-bearing for `__init__`
  which is load-bearing for all KEEP methods), not REMOVE.
- **CORRECTION 2:** `objective_trajectories` — **refactor** `__preprocess_analyze`'s "objs"
  branch to set `data_true=data_median=None` (drop the `LS_Analysis` build) rather than stub
  it; the per-run trajectory survives and the method becomes signac-free. Regenerate its net
  entry (ok=False -> real fingerprint) deliberately.
- **Required severs:** (a) the objective_trajectories refactor above; (b) narrow
  `Plotters.__init__` isinstance to `(General_Analysis,)`; (c) delete `All_CS_Plotter`.
- **pyproject cleanup:** after removal, `pygad` (only `Deriv_Free_Anlys` used it) can be
  dropped from the `analysis` extra; reassess whether `signac` is still needed there.

### 7B trim EXECUTED + verified (emcal `c907620`)
analysis.py 4117->1456 lines, plotting.py 3904->1103. Reviewed against frozen source:
emcal analysis.py has exactly the KEEP set (7 per-run methods + helpers +
make_dir_name_from_criteria), zero REMOVE-set references. Gates: golden 9/9, net 11/11
(objective_trajectories flipped ok=False->real fingerprint as intended, all else identical),
73 fast tests. pygad dropped from the `analysis` extra.

### 7B-2 column renames — DONE (emcal `dee39e0`), verified
All 28 columns renamed 1:1; independently confirmed the net golden columns == the snake_case
RHS below and zero old column literals survive in core src. Gates: golden 9/9 (primary metric
read via capture `best_sse_actual` works), net 11/11 (single column-name-only diff, nansum
107844.283452 byte-identical), full pytest 79/79. Sonnet also fixed 3 stragglers the grep
surfaced beyond the 106: `probe_flakiness.py`, `test_end_to_end.py` (2 — would have failed the
pytest gate), and 8 across `examples/*.py`. Config-dict keys / method display names / assert
strings correctly left alone.

### 7B-2 column renames — map (for reference)
Authoritative results_df column set = the 28 columns `get_run_dataframe` produces (recorded
in the net golden). Post-trim there is exactly ONE dataframe owning these names (results_df);
the LS/DFO/All_CS dataframes that shared them are gone, so the rename is now safe + gated.
**106 quoted occurrences total** (driver 72, analysis 33, plotting 1, capture scripts 2).

Complete, collision-safe map (apply LONGEST-first; validated no earlier key is a substring
of a later one, so sequential quoted-literal replace `"Old"`->`"new"` is safe):
  Min Obj Act Cum->best_sse_actual   Min Obj GP Cum->best_sse_gp   Acq Obj Act Cum->best_sse_at_acq
  Theta Acq Act Cum->theta_best_at_acq  Theta Obj Act Cum->theta_best_actual  Theta Obj GP Cum->theta_best_gp
  Min Obj Act->sse_actual   Min Obj GP->sse_gp   Acq Obj Act->sse_at_acq
  MSE Acq Act->mse_at_acq   MSE Obj Act->mse_actual   MSE Obj GP->mse_gp
  Theta Min Obj->theta_at_min   Theta Opt Acq->theta_at_acq   Exploration Bias->alpha
  Total Run Time->total_time   Time/Iter->time_per_iter   Best Error->best_error
  Opt Acq->acq_value   BO Method->method   BO Iter->bo_iter   Max Evals->max_evals
  Termination->termination_reason
  [NEW, USER-APPROVED 2026-07-02:] Run Number->run_number  CS Name->cs_name
  CS Name Val->cs_name_val   EP Method Val->ep_method_val   Job ID->job_id
Mechanic: full literal replacement (small universe, strongly gated) over driver/analysis/
plotting + capture_baseline*.py (the primary-metric read "Min Obj Act Cum"->"best_sse_actual"
so golden re-reads correctly). Then regenerate the net golden (column-SET entries change to
snake_case; all nansum VALUES must stay identical) and confirm golden 9/9 unchanged.
OUT OF SCOPE (USER-CONFIRMED 2026-07-02, do NOT rename): the BOResults
`configuration`/summary dict keys (e.g. "Retrain GP", "Number of Parameters",
"Initial Kernel") — deferred to a later small pass / 0.2.0; MethodName display names
("Log Conventional", "Monte Carlo"...); and assertion strings — none are results_df columns.

### Coordination note — CRC reproduction needs the REMOVEd analysis/plotting layer
The code deleted from emcal in 7B (the `*_all_methods` plots, `LS_Analysis` benchmark,
`All_CS_Analysis` aggregation, `Deriv_Free_Anlys`) IS the paper's figure/benchmark layer.
It stays in this archive (frozen `bo_methods_lib` retains it). When we later repoint the
archive's paper scripts to `import emcal` for CRC reproduction, that multi-job/figure layer
becomes archive-side `paper/` modules that import `emcal` for the per-run pieces. Not needed
for the trim; tracked here so the reproduction path isn't lost.
