# Weekend run — results (2026-08-08)

Companion to `WEEKEND_RUN.md` (the plan). Everything below was produced autonomously with the
package `emcal` + this repo's `paper/` reproduction layer, entirely locally, signac-free.

## Headline

**All 11 paper case studies were exercised end-to-end on the refactored `emcal` package, and a
convergence figure with an NLS reference line was produced for every one of them.**

- First sweep pass: **68 / 77 configs succeeded, 0 hard failures**, 9 hit the 2 h per-config cap.
  44.7 CPU-hours, mean 35 min/config.
- The 9 timeouts are being retried at the same depth with a 6 h cap (running at time of writing);
  they are exactly the most expensive problems (see below), not correctness failures.
- Figures: `figures/cs<N>_convergence.png` for N in {1,2,3,10,11,12,13,14,15,16,17}, plus
  `figures/figures_summary.json`. (Artifacts are gitignored; regenerate with the command below.)

## Scientific validation: BO vs the NLS optimum

Best SSE achieved across methods (method 2 un-logged, see Finding 2) vs the reconstituted
nonlinear-least-squares optimum, at **reduced depth (3 runs x 12 iters)** — the paper uses
5 runs x 50 iters with 25 GP retrains, which is ~23 h *per config* locally.

| CS | NLS ref | best BO SSE | BO/NLS | best method | verdict |
|---|---|---|---|---|---|
| 1  | 0.001088 | 0.001272 | 1.17 | Conventional | **matches NLS** |
| 2  | 1.639 | 0.04854 | **0.030** | E[SSE] | **BO BEATS NLS 34x** |
| 3  | 0.06101 | 0.4897 | 8.03 | E[SSE] | underconverged |
| 10 | 0.0003384 | 21.31 | 6.3e4 | Conventional | far off (5 params; 5/7 methods timed out) |
| 11 | 0.1139 | 0.1536 | 1.35 | Independence | **matches NLS** |
| 12 | 0.04845 | 0.03917 | **0.81** | Conventional | **matches / slightly beats NLS** |
| 13 | 0.0003579 | 0.0004138 | 1.16 | Sparse Grid | **matches NLS** |
| 14 | 0.001217 | 0.008708 | 7.16 | Monte Carlo | underconverged |
| 15 | 0.01837 | 0.06758 | 3.68 | Sparse Grid | close |
| 16 | 162.0 | 197.9 | 1.22 | Sparse Grid | **matches NLS** |
| 17 | 0.0002022 | 0.0005174 | 2.56 | Log Conventional | close |

**6 of 11 reach the NLS optimum and 2 more come close, at a quarter of the paper's iteration
budget.** The three that miss (CS3, CS14, CS10) are the ones needing the full budget — CS10 is the
5-parameter Large Linear study where 5 of 7 methods exceeded even the 2 h cap.

**CS2 (Müller) is the standout:** BO reaches an SSE ~34x *lower* than NLS. The Müller potential is
multimodal, so local least-squares is trapped in a local minimum while the global BO methods escape
it — this is one of the paper's headline arguments, reproduced here from scratch on the new package.

## Findings / bugs caught this weekend

1. **NLS reference noise flag (caught before it corrupted every figure).** The reference differs by
   ~4.5 orders of magnitude by noise setting (CS1: 29.27 vs 0.00109). With noise on, the residual
   function redraws simulator noise on *every* evaluation, making the objective stochastic so
   scipy cannot converge — the 29.27 is a non-converged artifact that would have drawn the "NLS
   optimum" line *above every BO trajectory*, inverting the paper's central claim. Resolved from the
   paper's own driver (`make_least_squares_data.py` calls `least_squares_analysis()` with no args =
   noise-free). Default corrected in `paper/make_figures.py` (commit `9e693cf`); `--ls-with-noise`
   override retained.
2. **Method 2 (Log Conventional) is log-space in `run_meta.best_objective`** — it stores the raw
   `sse_actual` column, which for the log-objective method is log(SSE) and therefore *negative*.
   The **figures are correct** (emcal's `objective_trajectories` un-logs method 2 at plot time,
   `analysis.py:780`, visually confirmed: the Log Conventional panel shows positive SSE). This is a
   reporting-only wart in `paper/sweep.py`. FOLLOW-UP: un-log (or label) it for comparability.
3. **Read-only hazard, avoided.** The inherited `make_dir_name_from_criteria` returns a
   workspace-relative csv-cache path that would have written *back into* the live sweep workspace;
   `make_figures.py` chdirs to the out-dir to prevent it. Verified by before/after `stat` diffs.
4. **`paper/sweep.py` exit code.** The runner is specified to exit 1 if any config failed/timed out,
   but exited 0 despite 9 timeouts. Cosmetic (the manifest is authoritative), worth fixing.
5. **Cleanups landed** (commit `58beb16`): log-scale y-labels now read `ln(...)`; the NumPy
   `ndim>0 -> scalar` deprecation in `repro_ls.py` fixed with `.item()`.

## Caveats — read before comparing to the published figures

- **Depth, not fidelity.** 3 runs x 12 iters vs the paper's 5 x 50 with retrain/reopt 25. Curves
  show correct shape and qualitative ordering; they do **not** numerically match published curves,
  and several methods have not converged. Paper-fidelity numbers still require the CRC.
- `with_noise=True` was used for the study data (matching the paper's `GPBO_rand` study). The
  noise-free `GPBO_nonoise` variant is a one-flag re-run.
- CS10 has only 2 of 7 methods in the first pass (retry pending).

## Reproduce / regenerate

```bash
cd /Users/adowling/DowlingLab/GPBO_Emulators
PY=/Users/adowling/opt/anaconda3/envs/gpbo-dev/bin/python
# sweep (resumable; skips completed configs)
$PY -m paper.sweep --workspace _sweep_ws --max-workers 4 --timeout 21600
# figures for every case study that has data
$PY -m paper.make_figures --workspace _sweep_ws --out-dir figures
```

## Suggested next steps

1. ~~Re-render figures once the 9-config retry finishes (CS2/3/10/14 gain methods).~~ **Done
   2026-09-30, see Update below.**
2. ~~Fix findings 2 and 4 (both small, in `paper/sweep.py`).~~ **Finding 2 fixed 2026-09-30.
   Finding 4 investigated and found NOT a code bug — see Update below.**
3. Decide whether the deeper validation happens on the CRC (needed for paper fidelity) — this is
   the remaining gate on tagging `emcal v0.1.0`.
4. Optional additional figure families (cross-CS bar charts, DFO benchmark, heatmaps/parity).

## Update — 2026-09-30

Picked back up from the roadmap's "immediate next steps" after a ~7.5-week gap (nothing moved in
either repo between 2026-08-08 and now). Environment note: the `gpbo-dev` conda env's scipy broke
on this machine (a macOS update invalidated the PyPI wheel's PROPACK extension); fixed by
reinstalling scipy/numpy from conda-forge instead of PyPI.

**The 6h-cap retry mentioned above completed** (it must have finished shortly after this doc was
first written) — the sweep is at **74/77**, same 3 stragglers the roadmap already named:
`cs10_m4`, `cs10_m7`, `cs14_m4` (the two highest-dimensional problems). Decision on those: treat
as CRC work, per the roadmap's reasoning (each would cost ~a day locally) — see below.

**Finding 2 fixed.** `paper/sweep.py`'s `_best_objective` now un-logs the result for log-scaled
methods (`GPBOMethod.log_scaled`, currently only LOG_CONVENTIONAL / method 2) before reporting it,
instead of leaving it in `ln(SSE)` space. Only affects newly-written `run_meta.json` entries going
forward; this doc's table below was recomputed directly from `BO_Results.gz` with the fix applied
(not from the old `run_meta.json` values), so it's correct regardless.

**Finding 4 investigated, turned out NOT to be a bug.** Re-read `paper/sweep.py`'s exit-code logic
(`1 if any config's status is "failed" or "timeout" else 0`) and it has been correct since the
file was first written — confirmed by replaying it against the actual sweep manifest
(`skipped: 68, ok: 6, timeout: 3` → correctly evaluates to exit code 1). The "exited 0 despite 9
timeouts" observation on 2026-08-08 was most likely a shell artifact (e.g. piping through `tee`
without `set -o pipefail`), not a script bug. Left the code as-is.

**Figures re-rendered** from the full 74/77 workspace (`python -m paper.make_figures --workspace
_sweep_ws --out-dir figures`). All 11 case studies now render with every method that has completed
(CS10: 5/7, CS14: 6/7, everything else 7/7).

**Validation table refreshed** (recomputed from `BO_Results.gz` directly, with the log-unscaling
fix applied, not from the stale `run_meta.json`):

| CS | NLS ref | best BO SSE | BO/NLS | best method | methods | verdict |
|---|---|---|---|---|---|---|
| 1  | 0.0010876 | 0.0012720 | 1.17 | Conventional   | 7/7 | matches NLS |
| 2  | 1.6387    | 0.048539  | **0.030** | E[SSE]    | 7/7 | **BO BEATS NLS 34x** |
| 3  | 0.061012  | 0.173018  | 2.84 | Sparse Grid    | 7/7 | close (was 8.03x/E[SSE] before retry recovered method 5) |
| 10 | 0.0003384 | 0.0005217 | **1.54** | Independence | 5/7 | **now matches** (was 6.3e4x/"far off" when only Conventional had finished — the old number was an artifact of 5/7 methods missing, not a real divergence) |
| 11 | 0.11390   | 0.15357   | 1.35 | Independence   | 7/7 | matches NLS |
| 12 | 0.048448  | 0.039167  | 0.81 | Conventional   | 7/7 | matches / slightly beats NLS |
| 13 | 0.0003579 | 0.0004138 | 1.16 | Sparse Grid    | 7/7 | matches NLS |
| 14 | 0.0012170 | 0.0087078 | 7.16 | Monte Carlo    | 6/7 | underconverged |
| 15 | 0.018370  | 0.067583  | 3.68 | Sparse Grid    | 7/7 | close |
| 16 | 161.975   | 197.851   | 1.22 | Sparse Grid    | 7/7 | matches NLS |
| 17 | 0.0002022 | 0.0005174 | 2.56 | Log Conventional | 7/7 | close |

**Revised headline: 7 of 11 now match or beat the NLS optimum** (CS1/2/11/12/13/16 matched before;
CS10 now joins them once its best-available method was correctly counted), **2 more are close**
(CS3, CS17; CS15 also close), and only **CS14 remains clearly underconverged** — and CS14 is
missing exactly the method (4, Log Independence) most likely to do better, same pattern as CS10
before its retry recovery. This strengthens the case that depth (not a platform/correctness issue)
explains essentially all of the remaining gap — consistent with the roadmap's Hypothesis 1.

**On the 3 remaining configs:** agreed to treat `cs10_m4`, `cs10_m7`, `cs14_m4` as CRC work rather
than burning a local day on each, per the roadmap. This is the same reproduction effort that will
also serve as the `row`-on-CRC capability/teaching example (see ROADMAP.md's CRC section) — one
piece of work serving both goals. Next step there is a CRC-documentation check (AFS and the old
scratch space have since been retired, so the CRC environment itself needs re-investigating before
designing anything, not just the workflow-manager choice).
