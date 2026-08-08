# Weekend autonomous run — plan of record (2026-08-07 → Monday)

**Read this first if context was compacted.** This is the authoritative description of what is
running, why, and what to do next. Companion docs: `PAPER_REPRO_MIGRATION.md` (Phase 9 ledger),
`PHASE8_HARDENING.md`, `PHASE7_SPLIT.md`.

## Setup / roles
- Two repos. **`~/DowlingLab/emcal`** = the finished pip-installable package (Phases 0–8 + 9.0;
  feature-complete, 88% fast-test coverage, golden gate 9/9 byte-identical). **This repo
  (`~/DowlingLab/GPBO_Emulators`)** = the archive + paper-reproduction layer, which imports the
  installed `emcal`.
- **I (Opus) am the coordinator**: I dispatch Sonnet workers via the Agent tool, review their
  output, and run/monitor the long compute jobs myself. The user is away until Monday.
- Python for everything: `/Users/adowling/opt/anaconda3/envs/gpbo-dev/bin/python`

## User decisions governing this run (2026-08-07)
1. **Archived-data extraction: SKIPPED.** The paper's `workspace/*.gz` is not on this machine
   (multi-GB Google Drive archive). Fresh regeneration only this weekend.
2. **Sweep scale: full breadth, reduced depth.** All 77 configs (11 case studies × 7 methods) at
   ~3 runs × 12 iters, retrain/reopt 5. Paper fidelity (5 runs × 50 iters, retrain 25) is ≈23 h
   *per config* locally — infeasible; that is exactly why the study needed the CRC.
3. **Resources: moderate — 4 parallel workers** (10-core machine, keep it usable).
4. **Autonomy: fix + commit, gated.** If the sweep uncovers a bug (emcal or paper layer), dispatch
   a worker to fix it, require the **emcal golden gate 9/9 byte-identical + tests** before
   committing, document it, and continue. **NEVER push to remote, tag a version, or release.**

## Work plan (status updated as it goes)
- [x] **A. Sweep runner** — `paper/sweep.py` (+ `tests/test_sweep.py`), commits `c254cad`,
      `5a3c114`. Resumable, 4-way parallel via per-config subprocesses with thread-limiting env
      vars, per-config timeout + 1 retry, `run_meta.json` per config, incremental
      `sweep_manifest.json`. Smoke-tested; output confirmed consumable by `ReproAnalysis`.
- [~] **B. Run the 77-config sweep** — LAUNCHED (background) into `_sweep_ws`, 4 workers,
      `--timeout 7200`. Est. 3–6 h. Resumable; see "How to check on it" below.
- [x] **C. Cleanups** — DONE, commit `58beb16`, Opus-verified (2-file diff). `_ylabel` now takes
      `log_data` and wraps the label as `ln(...)` on log plots (`log_data=False` provably
      unchanged); `paper/repro_ls.py:103` `float(arr)` → `arr.item()`. The worker narrowed the
      `-W error` filter to the specific deprecation (a blanket filter tripped on an unrelated
      third-party `random.randrange` warning) AND proved the filter still bites, so the pass is a
      real negative. `paper/sweep.py:235`'s `float(...)` is a pandas 0-d scalar — correctly NOT an
      instance, left alone.
- [~] **D. Figures** — `paper/make_figures.py` built + committed (`c95cd07`): scans the workspace,
      renders one convergence figure per case study that has completed configs, degrades
      gracefully (no configs → skip; NLS failure → figure without the reference line; per-CS
      exception → recorded, loop continues), writes `figures_summary.json`. 10 fast unit tests.
      Worker also caught a real hazard: the inherited `make_dir_name_from_criteria` returns a
      workspace-relative csv-cache path that would have written back INTO the live `_sweep_ws`;
      it chdirs to the out-dir to stay read-only.
      **NLS-reference default CORRECTED (see below).** Final figures still to be rendered once
      the sweep finishes.

### NLS reference: use `with_noise=False` (settled 2026-08-07)
The figure worker found the reference differs by ~4.5 orders of magnitude by noise setting
(CS1: `with_noise=True` → 29.2747 vs `False` → 0.00108761) and flagged it. Resolved from the
paper's own code: `make_least_squares_data.py` calls `ls_analyzer.least_squares_analysis()` with
**no arguments**, i.e. the default `with_noise=False`. Mechanism confirms it — with noise on, the
residual function redraws simulator noise on EVERY evaluation, so the objective is stochastic and
scipy cannot converge (the 29.27 is a non-converged artifact, and it sits absurdly above every BO
trajectory). The statepoint's `with_noise` describes how the STUDY data was generated, which is a
different question from whether the NLS residual redraws noise. Corroboration: the noise-free
value 0.0010876 matches both a converged emcal method-7 run and the pre-refactor golden `cs1_m6`.
=> `make_figures.py` default changed from `auto` to `false`; `--ls-with-noise` override retained.
- [ ] **E. Monday report** — what ran, what passed/failed, the figures, any bugs found+fixed.

## How to check on the sweep
- Workspace: **`/Users/adowling/DowlingLab/GPBO_Emulators/_sweep_ws`** (gitignored — results are
  NOT committed; this repo is already an 849 MB archive).
- Progress: `python -c "import json;m=json.load(open('_sweep_ws/sweep_manifest.json'));print(m.get('progress'),m.get('summary'))"`
- Per-config detail: `_sweep_ws/cs<CS>_m<METHOD>/run_meta.json` (status, wall seconds, attempts,
  best_objective, error/stderr tail).
- **Resumable**: re-running the same command skips any config that already has `BO_Results.gz`.
  Safe after an interruption or a compaction.
- Launch command (for reference / restart):
  `python -m paper.sweep --workspace _sweep_ws --max-workers 4 --timeout 7200`

## Reference values (sanity checks)
- CS1 true optimum SSE ≈ **0.0010876** — independently confirmed three ways: the reconstituted
  NLS benchmark (`ReproLS`), a converged emcal method-7 run, and the pre-refactor golden baseline
  `cs1_m6` (0.0010876321). A CS1 config landing near this is behaving correctly.
- The emcal golden gate (`cd ~/DowlingLab/emcal && python devtools/verify_against_golden.py`)
  must report **9 match, 0 mismatch** after any emcal change.

## Known hazards
- GP training is occasionally flaky (TF float/double dtype `InvalidArgumentError`) — the runner
  retries once automatically; a single failure is not necessarily a real bug.
- Method 5 needs Tasmanian; CS2/CS3 (Müller) need pyomo + ipopt. All are installed and were
  spot-checked working.
- CS13 is historically the slowest case study; methods 5/6 on the big case studies are the most
  likely to approach the timeout.
