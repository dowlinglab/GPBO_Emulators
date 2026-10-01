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
- **Local validation done:** 74/77 configs complete; convergence figures re-rendered 2026-09-30 for
  all 11 case studies; **7/11 now reach the NLS optimum at a quarter of the paper's budget** (up
  from 6/11 — CS10's recovery during the 6h retry turned out to fix its number too, see
  `WEEKEND_RESULTS.md`'s Update); CS2 (Müller) shows BO beating NLS ~34x, reproducing a headline
  claim. Only CS14 remains clearly underconverged, missing exactly one method.
- **CRC array-job submission built** (2026-09-30): `paper/array_task.py` + `crc/submit_sweep.sh`,
  implementing the "plain UGE array jobs, not row" decision below. Verified locally end-to-end
  (grid mapping, resume-skip, a real cs1_m1 run). **Not yet run on the actual CRC** — the script's
  account-specific placeholders (group-storage path, repo location, conda env) still need to be
  filled in once a CRC conda env exists; see `crc/README.md`.
- **Environment notes for future sessions on this Mac:** scipy's PyPI wheel broke after a macOS
  update (PROPACK extension `dlopen` failure) — fixed by reinstalling scipy/numpy from
  conda-forge instead of PyPI. `git-lfs` was missing (this repo's pre-push hook requires it for
  the LFS-tracked `.png` figures in history) — fixed via `brew install git-lfs && git lfs install`.
  Neither is a code issue; both are one-time local machine setup.

## Immediate next steps (short, do these first)

1. ~~Re-render the figures / refresh the validation table / the two sweep.py fixes.~~ **Done
   2026-09-30** — see `WEEKEND_RESULTS.md`'s Update section (one of the two "fixes" turned out not
   to be a real bug; see there for why).
2. **Fill in `crc/submit_sweep.sh`'s account-specific placeholders** (group-storage path, repo
   location, conda-env activation) once a CRC conda env with `emcal` + this repo installed exists,
   then `qsub -t 25,28,53 crc/submit_sweep.sh` to pick up the 3 still-missing configs (`cs10_m4`,
   `cs10_m7`, `cs14_m4`).
3. **Decide on Experiment A** (one config — e.g. CS1 × method 7 — at full paper depth, 5 runs x 50
   iters, retrain/reopt 25, ~1 day locally or on the CRC) — the roadmap's proposed "defensible bar"
   for tagging `v0.1.0` without waiting for a full CRC sweep. See "Road to `emcal` v0.1.0" below.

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

## CRC infrastructure — decision: plain UGE array jobs, not `row` (resolved 2026-09-30)

**Status of the old integration (inspected 2026-08-08):** bespoke and stale.
- Scheduler was **SGE/UGE** (`#$ -pe smp`, `#$ -q long`, `qsub`) via **custom** signac-flow
  classes: `GPBO_{rand,nonoise}/templates/{ndcrc_scheduler.py, ndcrc.py, crc.nd.sh}` — not a
  built-in signac-flow environment, i.e. our own code to maintain.
- `submit_job` hardcodes a **stale AFS path to a different user's conda env**
  (`/afs/crc.nd.edu/user/m/mcarlozo/.conda/envs/Toy_Problem_env`) and `module load rclone`.

**signac-flow is no longer developed.** Building new infrastructure on it means depending on an
unmaintained package for the paper's reproducibility story — bad for a package we're about to
publish. This part of the original reasoning still holds.

**`row` was the successor we set out to evaluate** (https://row.readthedocs.io/en/1.0.1/,
explicitly *"a spiritual successor to signac-flow,"* from the same group as signac, written in
Rust) — and it fit our reproduction layer unusually well on paper: `sweep.py` already writes a
plain directory of job-folders (no signac), which maps directly onto row's "arbitrary directories
+ values" model, and `sweep.py --single CS METHOD` is already the per-config entry point a row
action would invoke. The analysis layer (`ProjectContext` / `ReproAnalysis`) needs no changes
either way.

**Resolved 2026-09-30 — two facts that decide this, both checked directly rather than assumed:**

1. **CRC still runs UGE, not SLURM** (confirmed against current docs, https://docs.crc.nd.edu/).
   `qsub` / `#$ -q long` (15-day walltime, no core cap, 50 concurrent jobs/user, up to 2000 tasks
   per array job) / `#$ -pe smp N` are all unchanged from the old templates above — the scheduler
   itself was never the stale part, only the hardcoded AFS path and someone else's conda env were.
2. **`row` does not support UGE.** Checked `row`'s own `DESIGN.md`
   (https://github.com/glotzerlab/row/blob/trunk/DESIGN.md) directly: despite the pluggable
   "generic scheduler interface," the only implementations that exist are **SLURM** and a
   `none`/shell mode for direct local execution — no SGE/UGE backend. ND's CRC has no Slurm
   partition of its own (CRC doc mentions of Slurm are about *external* XSEDE clusters like
   Stampede-2, not this cluster).

**Decision: use plain UGE array jobs** (`qsub -t 1-N`) calling `python -m paper.sweep --single CS
METHOD` directly — the roadmap's own documented fallback, now adopted as the plan rather than a
fallback. Considered and declined for now:
- *Use row's shell/`none` mode anyway* — doesn't actually submit to the CRC's scheduler, so it
  isn't really "row on the CRC"; a poor example of cluster workflow management for anyone reading
  this as a reference.
- *Contribute a UGE backend to row* — row's architecture would support it (pluggable scheduler
  interface, open-source), and might be worth doing someday as its own project, but that's a
  genuine engineering undertaking, not something to bundle into getting the reproduction running.

Plain array jobs also need no new dependency, exactly match the cluster as it actually exists
today, and are still a solid, standard pattern to show students — just not one that name-drops
`row`.

**Storage has also changed** (confirmed against https://docs.crc.nd.edu/, migrated off AFS to
NetApp in **May 2025** — well before, not after, this investigation):

| role | path | notes |
|---|---|---|
| home | `/users/netid` | 100GB quota, nightly snapshots (30-day retention) |
| **group/project (use this for the sweep workspace)** | `/groups/PI_netid` | 5TB default, **compute-node accessible** |
| long-term archive | `/bluefs/PI_netid`, `/goldfs/PI_netid` | **login-node only** — not reachable from running jobs, so not usable as a live workspace |
| local scratch | `/tmp` | per-node, purged after 10 days — not shared across nodes |

The old Panasas `/scratch365` shared-scratch filesystem is gone in this model; there is no
network-shared scratch anymore, only `/groups/...` (backed up, quota'd) or local `/tmp` (not
shared). `/groups/PI_netid` is therefore the right home for a multi-node sweep workspace — need to
confirm the exact PI_netid group-storage path and quota status for this project before writing the
submission script.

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
