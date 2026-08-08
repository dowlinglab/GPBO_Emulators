"""Smoke test locking in the validated ReproAnalysis chain: dry-run workspace generation
(paper.dryrun) -> ProjectContext (signac-free) -> ReproAnalysis (multi-job aggregation).

Marked slow: it trains real GPs (2 methods x 2 runs x 3 iters).
"""
import numpy as np
import pytest

from paper.dryrun import generate_workspace
from paper.project_context import ProjectContext
from paper.repro_analysis import ReproAnalysis
from paper.repro_ls import ReproLS


@pytest.mark.slow
def test_repro_analysis_smoke(tmp_path):
    generate_workspace(str(tmp_path), cs_val=1, method_vals=(1, 7), n_runs=2, n_iters=3)

    project = ProjectContext(str(tmp_path))
    analysis = ReproAnalysis({"cs_name_val": 1}, project, "act", False)

    df_all, job_list, theta_true_data_w_bnds = analysis.get_df_all_jobs()
    assert df_all.shape == (2 * 2 * 3, 28)
    expected_columns = {
        "sse_actual", "sse_gp", "sse_at_acq", "acq_value", "theta_at_acq", "theta_at_min",
        "alpha", "time_per_iter", "bo_iter", "method", "max_evals", "theta_best_at_acq",
        "theta_best_gp", "theta_best_actual", "termination_reason", "total_time",
        "best_sse_gp", "best_sse_actual", "best_sse_at_acq", "run_number", "ep_method_val",
        "job_id", "cs_name_val", "cs_name",
    }
    assert expected_columns.issubset(set(df_all.columns))
    assert "best_sse_actual" in df_all.columns
    assert "run_number" in df_all.columns
    assert "bo_iter" in df_all.columns

    df_best, job_list_best = analysis.get_best_data()
    assert len(df_best) == 2
    assert "L2 Norm Theta" in df_best.columns


@pytest.mark.slow
def test_repro_ls_smoke(tmp_path):
    generate_workspace(str(tmp_path), cs_val=1, method_vals=(1, 7), n_runs=2, n_iters=3)

    project = ProjectContext(str(tmp_path))
    ls = ReproLS({"cs_name_val": 1}, project, "act", False)
    df_ls = ls.least_squares_analysis(with_noise=False)

    assert len(df_ls) > 0
    assert "Min Obj Cum." in df_ls.columns
    ls_reference = df_ls["Min Obj Cum."].min()
    assert np.isfinite(ls_reference)
