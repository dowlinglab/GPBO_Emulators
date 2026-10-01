#!/bin/bash
# UGE array-job submission script for the paper reproduction sweep, for Notre Dame's CRC.
#
# Runs one (case_study, method) config per array task via `python -m paper.sweep --single`,
# writing into a shared job-folder workspace that `paper.project_context.ProjectContext` /
# `paper.repro_analysis.ReproAnalysis` read back exactly like the local sweep's workspace
# (`_sweep_ws`) -- this script changes WHERE the sweep runs, not the data format it produces.
#
# Why a plain array job instead of a workflow manager (row/signac-flow): see
# ROADMAP.md's "CRC infrastructure" section. Short version: row (the signac-flow successor)
# only implements a SLURM scheduler backend, and this cluster runs UGE.
#
# --- One-time setup before using this script (see crc/README.md for the full version) -----
# 1. Build a conda env on the CRC with emcal + this repo's `paper` package installed --
#    this is a SEPARATE environment from the Mac dev env (linux-64 builds, not macOS arm64).
# 2. Create the group-storage workspace directory (see WORKSPACE below) and clone/copy this
#    repo somewhere the compute nodes can read (REPO_ROOT below).
# 3. `mkdir -p crc/logs` in the repo (UGE needs the output directory to exist before -o/-e
#    can write into it).
# --------------------------------------------------------------------------------------------
#
# Usage:
#   qsub crc/submit_sweep.sh                     # all 77 configs (skips any already done)
#   qsub -t 25,28,53 crc/submit_sweep.sh         # just specific task IDs (see note below)
#   qsub -v RUNS=5,ITERS=50,RETRAIN=25,REOPT=25 crc/submit_sweep.sh   # full paper depth
#
# To find a config's task ID (e.g. "which task is cs10_m4?"):
#   python -m paper.array_task --count            # grid size, for -t 1-N
#   python -c "from paper.array_task import config_to_task; print(config_to_task(10, 4))"

#$ -N gpbo_sweep
#$ -q long
#$ -pe smp 2
#$ -t 1-77
#$ -o crc/logs/
#$ -e crc/logs/
#$ -j n

set -euo pipefail  # a failed command inside this script now actually fails the job --
                    # see WEEKEND_RESULTS.md's Finding 4 for why that's worth being careful about

# ============================== EDIT FOR YOUR ACCOUNT ========================================
# Shared, compute-node-accessible group storage (NOT /bluefs or /goldfs -- those are
# login-node only and unreachable from a running job). Replace PI_netid with the actual
# group storage path (see https://docs.crc.nd.edu/infrastructure/storage.html).
WORKSPACE="${WORKSPACE:-/groups/PI_netid/gpbo_sweep_ws}"

# Where this repo lives on the CRC filesystem (clone of dowlinglab/GPBO_Emulators).
REPO_ROOT="${REPO_ROOT:-/groups/PI_netid/GPBO_Emulators}"

# How you activate the CRC conda env built in setup step 1 above. Fill this in once that
# env exists -- see the CRC conda guide: https://docs.crc.nd.edu/popular_modules/conda.html
# module load conda   # if the CRC provides conda via modules -- confirm the exact name
# conda activate gpbo-crc
# ===============================================================================================

# Reduced-depth defaults, matching the local sweep (_sweep_ws) so results are directly
# comparable. Override via `qsub -v RUNS=...,ITERS=...,RETRAIN=...,REOPT=...` for a
# full-paper-depth run (5, 50, 25, 25).
RUNS="${RUNS:-3}"
ITERS="${ITERS:-12}"
RETRAIN="${RETRAIN:-5}"
REOPT="${REOPT:-5}"

cd "${REPO_ROOT}"
mkdir -p "${WORKSPACE}"

# Thread-limiting env vars, matching paper.sweep.THREAD_ENV exactly (read from there, not
# hand-copied, so the two can't drift apart) -- MUST be set before numpy/TensorFlow import,
# which is why this happens in the shell, before python ever starts. Sized to match the
# `-pe smp 2` resource request above.
eval "$(python -c '
from paper.sweep import THREAD_ENV
for k, v in THREAD_ENV.items():
    print("export {}={}".format(k, v))
')"

# Map this array task to its (case_study, method) config.
read -r CS METHOD < <(python -m paper.array_task "${SGE_TASK_ID}")
JOB_DIR="${WORKSPACE}/cs${CS}_m${METHOD}"

# Resume: skip configs that already completed (same sentinel paper.sweep itself uses).
if [[ -f "${JOB_DIR}/BO_Results.gz" ]]; then
    echo "[skip] cs${CS}_m${METHOD}: BO_Results.gz already present"
    exit 0
fi

echo "[task ${SGE_TASK_ID}] cs${CS}_m${METHOD}  runs=${RUNS} iters=${ITERS} retrain=${RETRAIN} reopt=${REOPT}"
python -m paper.sweep --single "${CS}" "${METHOD}" \
    --workspace "${WORKSPACE}" \
    --runs "${RUNS}" --iters "${ITERS}" --retrain "${RETRAIN}" --reopt "${REOPT}"
