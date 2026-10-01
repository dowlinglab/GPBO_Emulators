"""Resumable, parallel, reduced-depth sweep runner for the full paper config grid.

Runs all 77 paper configurations (11 case studies x 7 GPBO methods) locally at reduced
depth, writing one signac-free job-folder per config so that :class:`paper.project_context.
ProjectContext` + :class:`paper.repro_analysis.ReproAnalysis` can read the workspace exactly
as they read a :mod:`paper.dryrun` workspace.

Design
------
* **Grid** -- ``CASE_STUDIES x METHODS``. The per-case-study ``num_x_data`` and
  ``num_theta_multiplier = 10`` are the PAPER settings (see ``init_gpborand.py``); only the
  BO depth (runs / iterations / GP retrains / acquisition restarts) is reduced, since the
  paper depth is ~23 h per config on a laptop.
* **Parallelism** -- a thread pool in the parent launches one *subprocess* per config
  (``python -m paper.sweep --single ...``) with thread-limiting env vars set BEFORE
  numpy/TensorFlow are imported in the child. A separate process per config means (a) the
  env vars actually take effect, (b) a segfault/abort in one config cannot kill the sweep.
* **Resume** -- a config whose job-folder already holds ``BO_Results.gz`` is skipped.
* **Robustness** -- per-config timeout + full exception isolation + one automatic retry
  (the GP stack in this environment is occasionally flaky with a TF float/double dtype
  error). Failures are recorded in ``run_meta.json`` / ``sweep_manifest.json`` and the
  sweep continues.

CLI
---
::

    python -m paper.sweep --workspace DIR [--max-workers 4] [--case-studies 1,13]
        [--methods 1,7] [--runs 3] [--iters 12] [--retrain 5] [--reopt 5]
        [--timeout 3600] [--retries 1]

``--single CS METHOD`` is the internal per-config worker mode used by the launcher.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Paper config grid (see init_gpborand.py -- these are the PAPER values)
# ---------------------------------------------------------------------------
CASE_STUDIES = [1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17]
METHODS = [1, 2, 3, 4, 5, 6, 7]

#: Number of x (state-point) data per case study -- paper values.
NUM_X_DATA = {1: 5, 2: 5, 3: 5, 10: 5, 11: 10, 12: 10, 13: 10,
              14: 5, 15: 10, 16: 10, 17: 10}

#: num_theta_data = NUM_THETA_MULTIPLIER * n_parameters -- paper value.
NUM_THETA_MULTIPLIER = 10

#: Case studies 16/17 use fixed (measured) x locations rather than a generated grid.
FIXED_X_VALS = {
    16: [0.0, 0.1115, 0.2475, 0.4076, 0.5939, 0.8230, 0.9214, 0.9296, 0.985, 1.000],
    17: [0.0087, 0.0269, 0.0568, 0.1556, 0.2749, 0.4449, 0.661, 0.8096, 0.9309, 0.9578],
}

# Fixed (non-swept) paper settings, shared by every config.
EP0 = 1
EP_ENUM_VAL = 1
SEP_FACT = 1.0
NORMALIZE = True
KERNEL_ENUM_VAL = 1
LENGTHSCALE = None
OUTPUTSCALE = None
GEN_HEAT_MAP_DATA = False
GEN_METH_THETA = 1        # LHS
GEN_METH_X = 2            # grid
NOISE_MEAN = 0
NOISE_STD = None
NOISE_STD_PCT = 0.01
SIM_SEED = 1
SEED = 1
OBJ_TOL = 1e-7
EI_TOL = 1e-7
COMPUTE_Y_SSE = True
WITH_NOISE = True         # paper GPBO_rand study is the with-noise study

# Reduced-depth defaults (the ONLY departure from the paper settings).
DEFAULT_BO_RUN_TOT = 3
DEFAULT_BO_ITER_TOT = 12
DEFAULT_RETRAIN_GP = 5
DEFAULT_REOPTIMIZE_OBJ = 5
DEFAULT_MAX_WORKERS = 4
DEFAULT_TIMEOUT = 3600
DEFAULT_RETRIES = 1

#: Thread-limiting env vars for the child processes. These MUST be set before
#: numpy / TensorFlow are imported, which is why each config runs in a subprocess.
THREAD_ENV = {
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "NUMEXPR_NUM_THREADS": "2",
    "TF_NUM_INTRAOP_THREADS": "2",
    "TF_NUM_INTEROP_THREADS": "1",
}

MANIFEST_NAME = "sweep_manifest.json"
_RESULT_MARKER = "SWEEP_RESULT_JSON "


def job_dir_name(cs_val, method_val):
    """Folder name for one config."""
    return "cs{}_m{}".format(cs_val, method_val)


def make_statepoint(cs_val, method_val, bo_run_tot, bo_iter_tot, retrain_gp, reoptimize_obj):
    """Statepoint dict for one config.

    Uses the post-rename key schema of :mod:`paper.dryrun` (``with_noise`` / ``retrain_gp`` /
    ``lengthscale`` / ``outputscale`` / ...), plus the extra data-generation keys the paper
    plotting layer reads (``num_x_data``, ``num_theta_multiplier``, ...).
    """
    return {
        "cs_name_val": cs_val,
        "meth_name_val": method_val,
        "ep_enum_val": EP_ENUM_VAL,
        "bo_run_num": 1,
        "bo_run_tot": bo_run_tot,
        "kernel_enum_val": KERNEL_ENUM_VAL,
        "gen_meth_theta": GEN_METH_THETA,
        "bo_runs_in_job": bo_run_tot,
        "bo_iter_tot": bo_iter_tot,
        "with_noise": WITH_NOISE,
        "ep0": EP0,
        "sep_fact": SEP_FACT,
        "normalize": NORMALIZE,
        "lengthscale": LENGTHSCALE,
        "outputscale": OUTPUTSCALE,
        "retrain_gp": retrain_gp,
        "reoptimize_obj": reoptimize_obj,
        "gen_heat_map_data": GEN_HEAT_MAP_DATA,
        "seed": SEED,
        "obj_tol": OBJ_TOL,
        "ei_tol": EI_TOL,
        "compute_y_sse": COMPUTE_Y_SSE,
        "created_at": None,
        # data-generation settings (read by the plotting layer)
        "num_x_data": NUM_X_DATA[cs_val],
        "num_theta_multiplier": NUM_THETA_MULTIPLIER,
        "gen_meth_x": GEN_METH_X,
        "gen_meth_theta_val": None,
        "num_val_pts": 0,
        "noise_mean": NOISE_MEAN,
        "noise_std": NOISE_STD,
        "noise_std_pct": NOISE_STD_PCT,
        "sim_seed": SIM_SEED,
        "save_data": False,
    }


# ---------------------------------------------------------------------------
# Child (single-config) mode -- emcal public API only
# ---------------------------------------------------------------------------
def run_single_config(workspace, cs_val, method_val, bo_run_tot, bo_iter_tot,
                      retrain_gp, reoptimize_obj):
    """Run ONE config and write its job-folder. Returns a small result dict.

    Imports emcal lazily so the thread-limiting env vars are already in effect.
    """
    import gzip
    import pickle

    import numpy as np
    from emcal.GPBO_Classes_New import (
        MethodName, EpSchedule, Kernel, GenMethod,
        GPBOMethod, ExplorationBias, BOConfig, GPBODriver,
    )
    from emcal.case_studies import get_case_study, make_case_study_simulator

    method = GPBOMethod(MethodName(method_val))
    problem = get_case_study(cs_val)
    sim = make_case_study_simulator(problem, NOISE_MEAN, NOISE_STD, SIM_SEED)

    num_x_data = NUM_X_DATA[cs_val]
    x_vals = FIXED_X_VALS.get(cs_val)
    if x_vals is not None:
        x_vals = np.array(x_vals)

    exp = sim.generate_experimental_data(
        num_x_data, GenMethod(GEN_METH_X), x_vals, NOISE_STD_PCT
    )
    ep = ExplorationBias(EP0, None, EpSchedule(EP_ENUM_VAL),
                         None, None, None, None, None, None, None)

    num_theta_data = len(sim.indices_to_consider) * NUM_THETA_MULTIPLIER
    simd = sim.generate_simulation_data(
        num_theta_data, num_x_data, GenMethod(GEN_METH_THETA), GenMethod(GEN_METH_X),
        SEP_FACT, SIM_SEED, False, x_vals, with_noise=WITH_NOISE,
    )
    ssed = sim.to_sse_data(method, simd, exp, SEP_FACT, False)

    csp = BOConfig(
        cs_name=problem.name, ep0=EP0, sep_fact=SEP_FACT, normalize=NORMALIZE,
        kernel=Kernel(KERNEL_ENUM_VAL), lengthscale=LENGTHSCALE, outputscale=OUTPUTSCALE,
        retrain_gp=retrain_gp, reoptimize_obj=reoptimize_obj,
        gen_heat_map_data=GEN_HEAT_MAP_DATA, bo_iter_tot=bo_iter_tot,
        bo_run_tot=bo_run_tot, save_data=False, created_at=None, seed=SEED,
        obj_tol=OBJ_TOL, acq_tol=EI_TOL, compute_y_sse=COMPUTE_Y_SSE,
        with_noise=WITH_NOISE,
    )
    drv = GPBODriver(csp, method, sim, exp, simd, ssed, None, None, None,
                     ep, GenMethod(GEN_METH_THETA))
    res_simple, res_gp = drv.run(job=None)

    job_dir = os.path.join(workspace, job_dir_name(cs_val, method_val))
    os.makedirs(job_dir, exist_ok=True)
    # Write the results LAST-ish but BO_Results.gz is the resume sentinel, so write the
    # statepoint first: a job-folder with BO_Results.gz is always complete.
    with open(os.path.join(job_dir, "signac_statepoint.json"), "w") as f:
        json.dump(make_statepoint(cs_val, method_val, bo_run_tot, bo_iter_tot,
                                  retrain_gp, reoptimize_obj), f)
    with gzip.open(os.path.join(job_dir, "BO_Results_GPs.gz"), "wb") as f:
        pickle.dump(res_gp, f)
    with gzip.open(os.path.join(job_dir, "BO_Results.gz"), "wb") as f:
        pickle.dump(res_simple, f)

    return {"best_objective": _best_objective(res_simple, method), "job_dir": job_dir}


def _best_objective(res_simple, method):
    """Smallest ``sse_actual`` over all runs, in real (un-logged) SSE space.

    ``sse_actual`` is ``ln(SSE)`` for log-scaled methods (currently only LOG_CONVENTIONAL /
    method 2, see ``GPBOMethod.log_scaled``) and raw SSE otherwise. ``min()`` over the raw
    column still finds the correct row either way (log is monotonic), but the VALUE reported
    here must be un-logged so it's comparable across methods and to the NLS reference -- see
    WEEKEND_RESULTS.md Finding 2.
    """
    best = None
    try:
        for res in res_simple:
            df = getattr(res, "results_df", None)
            if df is None or "sse_actual" not in df:
                continue
            val = float(df["sse_actual"].min())
            best = val if best is None else min(best, val)
    except Exception:
        return None
    if best is not None and method.log_scaled:
        best = math.exp(best)
    return best


# ---------------------------------------------------------------------------
# Parent (sweep) mode
# ---------------------------------------------------------------------------
def _child_env():
    env = dict(os.environ)
    env.update(THREAD_ENV)
    return env


def _write_run_meta(workspace, cs_val, method_val, meta):
    job_dir = os.path.join(workspace, job_dir_name(cs_val, method_val))
    os.makedirs(job_dir, exist_ok=True)
    with open(os.path.join(job_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def _launch(workspace, cs_val, method_val, bo_run_tot, bo_iter_tot, retrain_gp,
            reoptimize_obj, timeout):
    """Run one config in a subprocess. Returns (status, wall_s, best, error_text)."""
    cmd = [
        sys.executable, "-m", "paper.sweep", "--single", str(cs_val), str(method_val),
        "--workspace", workspace, "--runs", str(bo_run_tot), "--iters", str(bo_iter_tot),
        "--retrain", str(retrain_gp), "--reopt", str(reoptimize_obj),
    ]
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    start = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=repo_root, env=_child_env(), timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - start, None, (
            "config exceeded the {} s per-config timeout".format(timeout)
        )
    except Exception:
        return "failed", time.time() - start, None, traceback.format_exc()

    wall = time.time() - start
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-25:])
        return "failed", wall, None, "exit code {}\n{}".format(proc.returncode, tail)

    best = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith(_RESULT_MARKER):
            try:
                best = json.loads(line[len(_RESULT_MARKER):]).get("best_objective")
            except Exception:
                best = None
    return "ok", wall, best, None


def _run_config(workspace, cs_val, method_val, bo_run_tot, bo_iter_tot, retrain_gp,
                reoptimize_obj, timeout, retries):
    """Run one config with retry + full exception isolation. Never raises."""
    status, wall, best, err = "failed", 0.0, None, "not started"
    attempts = 0
    total_wall = 0.0
    for attempt in range(retries + 1):
        attempts = attempt + 1
        try:
            status, wall, best, err = _launch(
                workspace, cs_val, method_val, bo_run_tot, bo_iter_tot,
                retrain_gp, reoptimize_obj, timeout,
            )
        except Exception:                                   # pragma: no cover - belt & braces
            status, wall, best, err = "failed", 0.0, None, traceback.format_exc()
        total_wall += wall
        if status == "ok" or status == "timeout":
            # Only genuine failures (e.g. the flaky TF dtype error) are worth retrying;
            # a timeout would just time out again.
            break

    meta = {
        "cs_name_val": cs_val,
        "meth_name_val": method_val,
        "status": status,
        "wall_seconds": round(total_wall, 2),
        "attempts": attempts,
        "bo_run_tot": bo_run_tot,
        "bo_iter_tot": bo_iter_tot,
        "retrain_gp": retrain_gp,
        "reoptimize_obj": reoptimize_obj,
        "best_objective": best,
        "error": err,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_run_meta(workspace, cs_val, method_val, meta)
    return meta


def run_sweep(workspace, case_studies=None, methods=None,
              bo_run_tot=DEFAULT_BO_RUN_TOT, bo_iter_tot=DEFAULT_BO_ITER_TOT,
              retrain_gp=DEFAULT_RETRAIN_GP, reoptimize_obj=DEFAULT_REOPTIMIZE_OBJ,
              max_workers=DEFAULT_MAX_WORKERS, timeout=DEFAULT_TIMEOUT,
              retries=DEFAULT_RETRIES):
    """Run the (reduced-depth) sweep over ``case_studies x methods`` into ``workspace``.

    Resumable: configs whose job-folder already holds ``BO_Results.gz`` are skipped.
    Returns the manifest dict.
    """
    case_studies = list(CASE_STUDIES if case_studies is None else case_studies)
    methods = list(METHODS if methods is None else methods)
    workspace = os.path.abspath(workspace)
    os.makedirs(workspace, exist_ok=True)

    configs = [(cs, m) for cs in case_studies for m in methods]
    manifest = {
        "workspace": workspace,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "settings": {
            "bo_run_tot": bo_run_tot, "bo_iter_tot": bo_iter_tot,
            "retrain_gp": retrain_gp, "reoptimize_obj": reoptimize_obj,
            "max_workers": max_workers, "timeout": timeout, "retries": retries,
            "num_theta_multiplier": NUM_THETA_MULTIPLIER, "with_noise": WITH_NOISE,
        },
        "n_configs": len(configs),
        "results": {},
    }
    lock = threading.Lock()
    manifest_path = os.path.join(workspace, MANIFEST_NAME)

    def flush():
        tmp = manifest_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, manifest_path)

    pending = []
    for cs_val, method_val in configs:
        key = job_dir_name(cs_val, method_val)
        done_file = os.path.join(workspace, key, "BO_Results.gz")
        if os.path.exists(done_file):
            manifest["results"][key] = {"cs_name_val": cs_val, "meth_name_val": method_val,
                                        "status": "skipped", "reason": "already complete"}
            print("[skip] {} (BO_Results.gz present)".format(key), flush=True)
        else:
            pending.append((cs_val, method_val))
    flush()

    total = len(pending)
    print("[sweep] {} config(s) to run ({} already complete), {} worker(s)".format(
        total, len(configs) - total, max_workers), flush=True)

    done_count = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_run_config, workspace, cs_val, method_val, bo_run_tot,
                        bo_iter_tot, retrain_gp, reoptimize_obj, timeout, retries):
            (cs_val, method_val)
            for cs_val, method_val in pending
        }
        for fut in as_completed(futures):
            cs_val, method_val = futures[fut]
            key = job_dir_name(cs_val, method_val)
            try:
                meta = fut.result()
            except Exception:                               # pragma: no cover
                meta = {"cs_name_val": cs_val, "meth_name_val": method_val,
                        "status": "failed", "wall_seconds": None,
                        "error": traceback.format_exc()}
                _write_run_meta(workspace, cs_val, method_val, meta)
            with lock:
                manifest["results"][key] = meta
                done_count += 1
                manifest["progress"] = "{}/{}".format(done_count, total)
                flush()
                print("[{:>3}/{}] {:<10} {:<8} {:>8.1f}s  best={}  elapsed={:.1f}min{}".format(
                    done_count, total, key, meta.get("status"),
                    meta.get("wall_seconds") or 0.0,
                    ("{:.4g}".format(meta["best_objective"])
                     if meta.get("best_objective") is not None else "n/a"),
                    (time.time() - t0) / 60.0,
                    "" if meta.get("status") == "ok" else "  ERR: " + (
                        ((meta.get("error") or "").strip().splitlines() or [""])[-1]),
                ), flush=True)

    counts = {}
    for meta in manifest["results"].values():
        counts[meta.get("status")] = counts.get(meta.get("status"), 0) + 1
    manifest["summary"] = counts
    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["total_wall_seconds"] = round(time.time() - t0, 2)
    flush()
    print("[sweep] done in {:.1f} min -- {}".format((time.time() - t0) / 60.0, counts),
          flush=True)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _int_list(text):
    return [int(part) for part in str(text).replace(" ", "").split(",") if part]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", required=True, help="output workspace directory")
    parser.add_argument("--single", nargs=2, metavar=("CS", "METHOD"), default=None,
                        help="internal: run one config in this process")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--case-studies", type=_int_list, default=None)
    parser.add_argument("--methods", type=_int_list, default=None)
    parser.add_argument("--runs", type=int, default=DEFAULT_BO_RUN_TOT)
    parser.add_argument("--iters", type=int, default=DEFAULT_BO_ITER_TOT)
    parser.add_argument("--retrain", type=int, default=DEFAULT_RETRAIN_GP)
    parser.add_argument("--reopt", type=int, default=DEFAULT_REOPTIMIZE_OBJ)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    args = parser.parse_args(argv)

    if args.single is not None:
        import warnings
        warnings.simplefilter("ignore")
        out = run_single_config(
            os.path.abspath(args.workspace), int(args.single[0]), int(args.single[1]),
            args.runs, args.iters, args.retrain, args.reopt,
        )
        print(_RESULT_MARKER + json.dumps({"best_objective": out["best_objective"]}))
        return 0

    manifest = run_sweep(
        args.workspace, case_studies=args.case_studies, methods=args.methods,
        bo_run_tot=args.runs, bo_iter_tot=args.iters, retrain_gp=args.retrain,
        reoptimize_obj=args.reopt, max_workers=args.max_workers, timeout=args.timeout,
        retries=args.retries,
    )
    failed = sum(1 for m in manifest["results"].values()
                 if m.get("status") in ("failed", "timeout"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
