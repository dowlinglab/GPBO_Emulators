"""Durable dry-run data harness for paper-reproduction development.

Generates a small, signac-free workspace of job-folders (each holding a
``BO_Results.gz`` / ``BO_Results_GPs.gz`` pair + ``signac_statepoint.json``) using ONLY
emcal's public API. This is the local stand-in for a real signac-orchestrated study
(introduced later, for the CRC cluster stage) and is what :class:`paper.project_context.
ProjectContext` iterates over during development of the multi-job analysis/plotting layer.

Modeled on emcal's devtools/verify_analysis.py ``build_fixture`` (read there as the
reference for the run construction + statepoint schema), but driven through the public
API only -- this module does not import emcal.devtools.
"""
import os
import json
import gzip
import pickle

from emcal.GPBO_Classes_New import (
    MethodName, EpSchedule, Kernel, GenMethod,
    GPBOMethod, ExplorationBias, BOConfig, GPBODriver,
)
from emcal.case_studies import get_case_study, make_case_study_simulator


def _run_one(cs_val, method_val, n_runs, n_iters):
    """Run a small GPBO study for one (case-study, method) pair and return its results."""
    method = GPBOMethod(MethodName(method_val))
    problem = get_case_study(cs_val)
    sim = make_case_study_simulator(problem, 0, None, 1)
    exp = sim.generate_experimental_data(5, GenMethod(2), None, 0.01)
    ep = ExplorationBias(1, None, EpSchedule(1), None, None, None, None, None, None, None)
    simd = sim.generate_simulation_data(20, 5, GenMethod(1), GenMethod(2), 1.0, 1, False, None, with_noise=False)
    ssed = sim.to_sse_data(method, simd, exp, 1.0, False)
    csp = BOConfig(
        cs_name=problem.name, ep0=1, sep_fact=1.0, normalize=True, kernel=Kernel(1),
        lengthscale=None, outputscale=None, retrain_gp=3, reoptimize_obj=3,
        gen_heat_map_data=False, bo_iter_tot=n_iters, bo_run_tot=n_runs, save_data=False,
        created_at=None, seed=1, obj_tol=1e-7, acq_tol=1e-7, compute_y_sse=True,
        with_noise=False,
    )
    drv = GPBODriver(csp, method, sim, exp, simd, ssed, None, None, None, ep, GenMethod(1))
    return drv.run(job=None)


def generate_workspace(out_dir, cs_val=1, method_vals=(1, 7), n_runs=2, n_iters=3):
    """Build a signac-free workspace of job-folders under ``out_dir``, one per method in
    ``method_vals`` (all for the single case study ``cs_val``).

    Each job-folder contains ``BO_Results.gz``, ``BO_Results_GPs.gz`` (gzip-pickled
    ``drv.run(job=None)`` output) and a ``signac_statepoint.json`` using the current
    post-9.0 statepoint key schema.

    Returns
    -------
    list(str)
        The created job-folder paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    job_dirs = []
    for method_val in method_vals:
        res_simple, res_gp = _run_one(cs_val, method_val, n_runs, n_iters)

        job_dir = os.path.join(out_dir, f"cs{cs_val}_meth{method_val}")
        os.makedirs(job_dir, exist_ok=True)
        with gzip.open(os.path.join(job_dir, "BO_Results.gz"), "wb") as f:
            pickle.dump(res_simple, f)
        with gzip.open(os.path.join(job_dir, "BO_Results_GPs.gz"), "wb") as f:
            pickle.dump(res_gp, f)

        sp = {
            "cs_name_val": cs_val, "meth_name_val": method_val, "ep_enum_val": 1,
            "bo_run_num": 1, "bo_run_tot": n_runs, "kernel_enum_val": 1, "gen_meth_theta": 1,
            "bo_runs_in_job": n_runs, "bo_iter_tot": n_iters, "with_noise": False,
            "ep0": 1, "sep_fact": 1.0, "normalize": True, "lengthscale": None,
            "outputscale": None, "retrain_gp": 3, "reoptimize_obj": 3,
            "gen_heat_map_data": False, "seed": 1, "obj_tol": 1e-7, "ei_tol": 1e-7,
        }
        with open(os.path.join(job_dir, "signac_statepoint.json"), "w") as f:
            json.dump(sp, f)

        job_dirs.append(job_dir)
    return job_dirs
