# Running the paper-reproduction sweep on Notre Dame's CRC

This directory holds the array-job submission script used to run `paper.sweep` configs on
the CRC, for configs too expensive to finish on a laptop (see `WEEKEND_RESULTS.md`'s
2026-09-30 update: `cs10_m4`, `cs10_m7`, `cs14_m4`), and eventually for a full-paper-depth
reproduction sweep.

## Why a plain array job, not a workflow manager

The obvious choice would have been `row` (https://github.com/glotzerlab/row), signac-flow's
Rust-based successor — our reproduction layer is already signac-free (`paper/sweep.py` writes
a plain directory of job-folders), which maps cleanly onto row's model. We evaluated it and
decided against it: **row only implements a SLURM scheduler backend** (checked its own
`DESIGN.md` directly), and **this cluster runs UGE, not SLURM** (confirmed against
https://docs.crc.nd.edu/). Full writeup and the decision rationale: `ROADMAP.md`'s "CRC
infrastructure" section.

This is a case of fighting the tool you have rather than the one you wish you had — a plain
`qsub` array job needs no new dependency, matches the cluster as it actually exists, and is a
perfectly standard, well-understood pattern in its own right.

## One-time setup

1. **Build a conda env on the CRC.** This is a *separate* environment from the Mac dev
   env — the CRC's compute nodes are linux-64, not macOS arm64, so none of the Mac's built
   packages (gpflow, tensorflow-macos, etc.) can be reused directly. See the CRC's conda
   guide (https://docs.crc.nd.edu/popular_modules/conda.html) for how conda/modules work on
   this cluster, then install this project the same way as locally:
   ```bash
   pip install -e "/path/to/emcal[gpflow,sparsegrid,muller,dev]"
   pip install -e /path/to/GPBO_Emulators   # this repo, for the `paper` package
   ```
   Confirm `python -c "import emcal, paper.sweep"` works before going further.

2. **Pick a group-storage location** for the shared sweep workspace and a clone of this
   repo. Per `ROADMAP.md`'s storage findings: use `/groups/PI_netid/...`
   (compute-node-accessible, 5TB default) — **not** `/bluefs` or `/goldfs` (login-node only,
   unreachable from a running job) and not `/tmp` (local per-node, not shared across the
   array's tasks).

3. **Edit `submit_sweep.sh`'s "EDIT FOR YOUR ACCOUNT" block**: set `WORKSPACE`, `REPO_ROOT`,
   and the conda-activation lines to match steps 1–2.

4. **Create the UGE log directory** (UGE needs `-o`/`-e`'s target directory to exist before
   it can write into it):
   ```bash
   mkdir -p crc/logs
   ```

## Usage

```bash
# All 77 configs (resumable -- already-complete ones are skipped):
qsub crc/submit_sweep.sh

# Just specific task IDs -- e.g. the 3 configs that didn't finish locally even at a 6h cap:
qsub -t 25,28,53 crc/submit_sweep.sh

# Full paper depth instead of the reduced-depth default (see paper/sweep.py's module
# docstring: paper depth is ~23h/config, so this is for a deliberate full-fidelity run,
# not routine use):
qsub -v RUNS=5,ITERS=50,RETRAIN=25,REOPT=25 crc/submit_sweep.sh
```

**Finding a config's task ID** (the array maps 1:1 onto `paper.sweep.CASE_STUDIES x
paper.sweep.METHODS`, in that nested order — see `paper/array_task.py`, the single source of
truth for this mapping):
```bash
python -m paper.array_task --count   # grid size (77), for `qsub -t 1-N`
python -c "from paper.array_task import config_to_task; print(config_to_task(10, 4))"  # -> 25
```

**Monitoring:**
```bash
qstat -u "$USER"                       # job/task status
tail -f crc/logs/submit_sweep.sh.o<job_id>.<task_id>   # one task's live output
```

**After the sweep finishes**, copy or point `paper.make_figures`/`paper.repro_analysis` at the
CRC workspace the same way they already read `_sweep_ws` locally — `ProjectContext` only needs
a directory of job-folders, it doesn't care where they came from.

## What this script does NOT do

- It does not manage the conda environment for you (step 1 above is manual, once).
- It does not transfer results off the CRC automatically — pull the workspace back (e.g.
  `rsync`) when you want to run figures/analysis locally, or run those directly on a CRC login
  node against the same `/groups/...` workspace.
- It is not `row`, deliberately (see above) — if the CRC ever adds Slurm, or `row` grows a UGE
  backend, this would be worth revisiting.
