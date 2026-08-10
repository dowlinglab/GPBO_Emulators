# ROADMAP — start here

Written 2026-08-08 as a multi-day handoff. This is the **forward-looking** plan; the other docs are
the record of how we got here.

| doc | holds |
|---|---|
| **ROADMAP.md** (this) | where we are + everything outstanding, through v0.1.0 and beyond |
| `WEEKEND_RESULTS.md` | the local 77-config sweep results + BO-vs-NLS validation table + findings |
| `WEEKEND_RUN.md` | the weekend run's plan/decisions; how to resume the sweep |
| `PAPER_REPRO_MIGRATION.md` | Phase 9 ledger: repo split, symbol/column migration, release checklist |
| `PHASE8_HARDENING.md`, `PHASE7_SPLIT.md`, `refactor_notes.md` | history of the emcal refactor |
| `emcal/PHASE8_AUDIT.md` (other repo) | frozen audit snapshot; deliberately not updated |

## Where we are

- **`emcal` (~/DowlingLab/emcal) is feature-complete.** Phases 0–8 + 9.0 done: clean package, new
  API, docs, 88% fast-test coverage, 190 tests, golden gate 9/9 byte-identical, one consistent
  naming scheme, 11 case studies shipped as examples. PyPI name reserved (placeholder 0.0.1).
  **Not tagged, not released** — deliberately gated on reproduction.
- **This repo is the archive + paper-reproduction layer** (`paper/`), importing installed `emcal`,
  entirely signac-free: `ReproAnalysis` (multi-job aggregation), `ReproLS` (NLS benchmark),
  `ProjectContext` (directory-of-job-folders), `sweep.py` (parallel runner), `make_figures.py`,
  `repro_plotting.py`.
- **Local validation done:** 74/77 configs complete; convergence figures for all 11 case studies;
  6/11 reach the NLS optimum at a quarter of the paper's budget; CS2 (Müller) shows BO beating NLS
  ~34x, reproducing a headline claim. See `WEEKEND_RESULTS.md`.

## Immediate next steps (short, do these first)

1. **Re-render the figures.** They are STALE — rendered from the 68-config state before the retry
   recovered 6 more. CS2/CS3/CS10/CS14 will each gain methods.
   ```bash
   cd /Users/adowling/DowlingLab/GPBO_Emulators
   PY=/Users/adowling/opt/anaconda3/envs/gpbo-dev/bin/python
   $PY -m paper.make_figures --workspace _sweep_ws --out-dir figures
   ```
   Then refresh the validation table in `WEEKEND_RESULTS.md` (remember: method 2 is log-space in
   `run_meta.best_objective`; exponentiate before comparing — see Finding 2 there).
2. **The 3 remaining configs** — `cs10_m4`, `cs10_m7`, `cs14_m4` — timed out even at a 6 h cap.
   These are the highest-dimensional problems (CS10 = 5 params, CS14 = 4). Recommend treating them
   as CRC work rather than burning ~a day locally each. Sweep is resumable: re-running the sweep
   command retries exactly these.
3. **Two small fixes** in `paper/sweep.py` (both from `WEEKEND_RESULTS.md`): un-log (or label)
   method 2 in `run_meta.best_objective`; and make the exit code 1 when any config times out (the
   contract says it should, it returned 0).

## Investigation: what explains deviation from the published results?

Right now the ONLY established explanation is **reduced depth**, but we have not isolated
platform/version effects, and we should before claiming reproduction.

**Key insight — what the golden gate does and does not prove.** The golden baseline was captured
*on this Mac* from the *pre-refactor package*. So golden 9/9 byte-identical proves **the refactor
changed no numerics on this machine**. It says nothing about **this machine vs. the CRC (Linux)**.
Cross-platform equivalence is entirely unvalidated so far.

Hypotheses, roughly by expected size of effect:

1. **Depth (known, dominant).** 3 runs x 12 iters, retrain/reopt 5 vs the paper's 5 x 50 (Müller
   10 x 75) with retrain/reopt 25. Fully explains CS3/CS14/CS10 falling short; can't explain a
   discrepancy in a *converged* case study.
2. **Linear-algebra backend / platform.** macOS arm64 with `tensorflow-macos` 2.15 (Accelerate)
   vs CRC Linux x86_64 (MKL/OpenBLAS). GP training is Cholesky-heavy and we routinely see
   `Cholesky decomposition was not successful ... Filling lower-triangular output with NaNs`.
   Different backends fail in different places, which changes the optimizer's path — a plausible
   source of genuine divergence, not just noise.
3. **`compile=False`.** We run gpflow uncompiled for bit-for-bit determinism (Phase 2a). If the
   paper's runs used compiled graphs, numerics can differ.
4. **Package versions.** gpflow is pinned at 2.9.1 (matches the paper README), but the TF/numpy/
   scipy versions likely differ from the original environment. scipy matters twice: `least_squares`
   for the NLS reference and `qmc` for LHS sampling.
5. **RNG / noise realization.** `with_noise=True` draws the experimental noise, so a different
   stream gives *different data* and therefore a different true optimum. Our sweep used seed=1
   uniformly; the paper varied seeds per run. Compare like-for-like before drawing conclusions.
6. **Statepoint settings drift.** We took the paper's `num_x_data` / `num_theta_multiplier=10`, but
   the full paper statepoint has more knobs — diff ours against `init_gpborand.py` in detail.

**Two decisive experiments** (each isolates one variable):

- **A. Depth, one config, locally.** Run a single well-behaved config (e.g. CS1 x method 7) at full
  paper depth (5 runs x 50 iters, retrain/reopt 25, ~1 day) and compare to the published value. If
  it matches, depth was the whole story and the platform is fine. Cheapest decisive test.
- **B. Platform, same settings, two machines.** Run the *identical* config+seed locally and on the
  CRC and diff the trajectories. This is the only way to isolate hypothesis 2/3/4. Also: once the
  archived Google-Drive results are available, compare our local run to the archived (CRC-produced)
  run at matched settings — same isolation without needing new cluster time.

## CRC infrastructure — and the signac-flow problem

**Status of the old integration (inspected 2026-08-08):** it is bespoke and stale.
- Scheduler is **SGE/UGE** (`#$ -pe smp`, `#$ -q long`, `qsub`) via **custom** signac-flow classes:
  `GPBO_{rand,nonoise}/templates/{ndcrc_scheduler.py, ndcrc.py, crc.nd.sh}` — not a built-in
  signac-flow environment, i.e. our own code to maintain.
- `submit_job` hardcodes a **stale AFS path to a different user's conda env**
  (`/afs/crc.nd.edu/user/m/mcarlozo/.conda/envs/Toy_Problem_env`) and `module load rclone`.
- **VERIFY FIRST:** whether the ND CRC still runs SGE/UGE or has migrated to SLURM. If it moved,
  these templates are obsolete regardless of which workflow tool we choose.

**signac-flow is no longer developed.** Building new infrastructure on it means depending on an
unmaintained package for the paper's reproducibility story — bad for a package we're about to
publish.

**`row` is the successor to evaluate** (https://row.readthedocs.io/en/1.0.1/), verified 2026-08-08:
- From the **Glotzer Group** (U. Michigan), explicitly *"a spiritual successor to signac-flow."*
  Implemented in **Rust**; fast.
- Concepts: **workspace**, **directories**, **actions** (user-defined shell commands), **values**
  (directory metadata for filtering/grouping), **groups**, and a **workflow definition file**.
- Submits to cluster schedulers, **tracks submission status to prevent duplicate work**, handles
  CPU/GPU resources, and can auto-select the partition from job size/resources.
- **Critically: it supports both arbitrary directories AND signac workspaces.**
- **No documented signac-flow → row migration guide** — we'd write our own mapping.

**Why row fits us unusually well.** Our reproduction layer is already signac-free: `sweep.py`
writes a plain directory of job-folders (each with `signac_statepoint.json` + results), and
`ProjectContext` reads exactly that. That maps directly onto row's "arbitrary directories +
values" model. So we can likely **drop signac entirely** rather than port it:

| layer | now (local) | proposed (CRC) |
|---|---|---|
| define the parameter grid | `paper/sweep.py` config grid | row workflow definition file + directory values |
| run one config | `python -m paper.sweep --single CS METHOD` | a row **action** invoking the same entry point |
| parallelism / scheduling | local process pool | row → cluster scheduler |
| resume / dedup | `BO_Results.gz` sentinel | row's submission tracking + the same sentinel |
| analysis / figures | `ProjectContext` + `ReproAnalysis` | unchanged (already signac-free) |

That's a genuinely small port: `sweep.py --single` is *already* the per-config entry point a row
action needs, and the analysis layer needs no changes at all.

**Open questions to resolve before committing to row:** its workflow-file format (the docs index
didn't state TOML vs YAML); whether it supports the CRC's actual scheduler (SGE/UGE *or* SLURM);
and whether it's installable on the CRC (Rust binary — check for a prebuilt binary or cargo/conda
availability under CRC's module system). If row can't target the CRC's scheduler, the fallback is
plain `qsub`/`sbatch` array jobs driven by our own script — still preferable to reviving
signac-flow, since `sweep.py --single` is already the unit of work.

Reading the archived data does not require signac either (our own reader can parse the statepoint
JSON), but note the archive itself is a signac workspace, so keep that in mind for the extraction
step below.

## Road to `emcal` v0.1.0

Blockers (from `PAPER_REPRO_MIGRATION.md`, kept authoritative there):

1. ~~README quickstart broken~~ — **DONE** (`ce97032`).
2. **Reproduction validation** — the gate we chose. Local breadth is done (74/77, 6/11 matching
   NLS); the remaining question is the platform/depth investigation above. *Decide how much
   validation is "enough" to tag*: a defensible bar is Experiment A (one config at paper depth
   matching the published value) plus the current breadth result, without waiting for a full CRC
   sweep.
3. **Tag `v0.1.0`** (versioningit derives the version from the git tag; currently `0.0.0+unknown`).
   Publishes **over** the reserved PyPI placeholder 0.0.1.
4. **Bump the classifier** `Development Status :: 2 - Pre-Alpha` → Alpha or Beta.
5. **TestPyPI dry run**, then real publish (verifies extras, `include-package-data`, wheel
   contents — never actually built/uploaded yet).

## Beyond v0.1.0

**Package polish (deferred, non-blocking):** `CHANGELOG.md`, `CONTRIBUTING.md`, `py.typed`; retire
the `GPBO_Classes_New` re-export shim (importable as `emcal.GPBO_Classes_New`, a migration-era
name); the `PHASE8_AUDIT.md` §2 cosmetic naming leftovers (`CSMuller`, `results.py`'s `_class`-
suffixed fields, the "best error" family, seed-name inconsistency); `analysis`/`plotting`
docstrings still claim full signac-decoupling is "a later phase" (it's effectively done via
`JobContext`); Trusted Publishing (OIDC) for releases instead of a long-lived token.

**Reproduction (this repo):**
- **Archived-data extraction** — a one-time migration of the Google-Drive `workspace/*.gz` into the
  current format (old pickle class paths → emcal classes; pre-§7 column names → snake_case), so
  figures can be tested against the *published* study's data. Deliberately skipped this weekend
  because the archive isn't on this machine. This also enables Experiment B cheaply.
- **Remaining figure families** — cross-CS aggregate bar charts (`All_CS_Analysis` +
  `All_CS_Plotter`), the DFO/genetic-algorithm benchmark (`Deriv_Free_Anlys`, needs `pygad`), and
  heatmaps/parity (`plot_hms_all_methods`, `plot_parity`). All still live in emcal's pre-trim
  commit **`31184f4`**, which is the reconstitution seed — same recipe as `ReproAnalysis`/`ReproLS`
  (extract, apply §7 columns + 9.0 renames, re-base on emcal's public API).
- **Full-depth CRC sweep** → regenerate the paper's figures at fidelity and compare to published.

## Working model / conventions

- Two repos; **emcal is the source of truth for library code**, this repo for reproduction.
- Implementation is delegated to Sonnet workers with an Opus architect reviewing; heavy compute is
  run as background jobs and monitored.
- **Gates:** any emcal change must keep the golden gate **9/9 byte-identical**
  (`cd ~/DowlingLab/emcal && python devtools/verify_against_golden.py`) plus the analysis net
  (13 checks) and the test suite.
- Sweep artifacts (`_sweep_ws/`, `figures*/`) are gitignored — this repo is already an 849 MB
  archive; do not commit results.
- Python for everything: `/Users/adowling/opt/anaconda3/envs/gpbo-dev/bin/python`
- Reference value: CS1 true optimum SSE ≈ **0.0010876**, confirmed three independent ways (NLS
  benchmark, converged emcal run, pre-refactor golden `cs1_m6`).
