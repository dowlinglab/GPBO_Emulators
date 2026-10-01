"""Tests for the reduced-depth parallel sweep runner (paper.sweep).

The fast tests cover the grid/statepoint/resume/failure-isolation logic without training
GPs. The slow test runs two real (tiny) configs end-to-end and checks the workspace is
consumable by ProjectContext + ReproAnalysis.
"""
import json
import os

import pytest

from paper import sweep


def test_grid_is_the_77_paper_configs():
    assert len(sweep.CASE_STUDIES) == 11
    assert len(sweep.METHODS) == 7
    assert len(sweep.CASE_STUDIES) * len(sweep.METHODS) == 77
    assert set(sweep.NUM_X_DATA) == set(sweep.CASE_STUDIES)
    assert sweep.NUM_THETA_MULTIPLIER == 10


def test_statepoint_uses_post_rename_schema():
    from paper.dryrun import generate_workspace  # noqa: F401  (module import sanity)

    sp = sweep.make_statepoint(11, 3, 3, 12, 5, 5)
    for key in ("with_noise", "retrain_gp", "reoptimize_obj", "lengthscale",
                "outputscale", "compute_y_sse", "created_at"):
        assert key in sp
    for old_key in ("w_noise", "retrain_GP", "lenscl", "outputscl", "get_y_sse"):
        assert old_key not in sp
    assert sp["cs_name_val"] == 11 and sp["meth_name_val"] == 3
    assert sp["bo_run_tot"] == 3 and sp["bo_runs_in_job"] == 3
    assert sp["num_x_data"] == sweep.NUM_X_DATA[11]
    json.dumps(sp)  # must be JSON-serializable


def test_best_objective_unlogs_log_scaled_methods():
    """Pins the 2026-09-30 fix (WEEKEND_RESULTS.md Finding 2): sse_actual is ln(SSE) for
    log-scaled methods (currently only LOG_CONVENTIONAL / method 2), so the reported
    best_objective must be exponentiated back to real SSE space -- otherwise it's a
    negative log value, incomparable to the NLS reference or to other methods' SSEs.
    """
    import math
    from types import SimpleNamespace

    import pandas as pd

    from emcal.GPBO_Classes_New import GPBOMethod, MethodName

    def _fake_res(sse_actual_values):
        return [SimpleNamespace(results_df=pd.DataFrame({"sse_actual": sse_actual_values}))]

    # Method 1 (Conventional): not log-scaled, sse_actual is already real SSE.
    method1 = GPBOMethod(MethodName(1))
    assert method1.log_scaled is False
    best1 = sweep._best_objective(_fake_res([0.5, 0.2, 0.8]), method1)
    assert best1 == pytest.approx(0.2)

    # Method 2 (Log Conventional): log-scaled, sse_actual is ln(SSE) and typically negative.
    method2 = GPBOMethod(MethodName(2))
    assert method2.log_scaled is True
    log_sse_values = [math.log(0.5), math.log(0.2), math.log(0.8)]
    best2 = sweep._best_objective(_fake_res(log_sse_values), method2)
    # min(ln(x)) picks the same row as min(x) (log is monotonic) -- the fix only changes
    # the REPORTED value, not which row is selected.
    assert best2 == pytest.approx(0.2)
    assert best2 > 0  # would be negative (ln(0.2) ~= -1.6) without the un-log fix


def test_resume_skips_completed_jobs(tmp_path, monkeypatch):
    job_dir = tmp_path / sweep.job_dir_name(1, 1)
    job_dir.mkdir()
    (job_dir / "BO_Results.gz").write_bytes(b"")

    calls = []

    def fake_launch(*args, **kwargs):
        calls.append(args[1:3])
        return "ok", 1.0, 0.5, None

    monkeypatch.setattr(sweep, "_launch", fake_launch)
    manifest = sweep.run_sweep(str(tmp_path), case_studies=[1], methods=[1, 7],
                               max_workers=2)

    assert manifest["results"]["cs1_m1"]["status"] == "skipped"
    assert manifest["results"]["cs1_m7"]["status"] == "ok"
    assert calls == [(1, 7)]
    assert os.path.exists(tmp_path / sweep.MANIFEST_NAME)


def test_failure_is_isolated_and_retried(tmp_path, monkeypatch):
    attempts = []

    def fake_launch(workspace, cs_val, method_val, *args, **kwargs):
        attempts.append((cs_val, method_val))
        if method_val == 1:
            return "failed", 2.0, None, "boom\ntraceback tail"
        return "ok", 3.0, 0.25, None

    monkeypatch.setattr(sweep, "_launch", fake_launch)
    manifest = sweep.run_sweep(str(tmp_path), case_studies=[1], methods=[1, 7],
                               max_workers=1, retries=1)

    assert manifest["results"]["cs1_m1"]["status"] == "failed"
    assert manifest["results"]["cs1_m1"]["attempts"] == 2   # one automatic retry
    assert manifest["results"]["cs1_m7"]["status"] == "ok"  # the sweep continued
    meta = json.loads((tmp_path / "cs1_m1" / "run_meta.json").read_text())
    assert "boom" in meta["error"]
    assert attempts.count((1, 1)) == 2


def test_timeout_is_recorded_and_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "_launch",
                        lambda *a, **k: ("timeout", 10.0, None, "too slow"))
    manifest = sweep.run_sweep(str(tmp_path), case_studies=[1], methods=[1],
                               max_workers=1, retries=2)
    assert manifest["results"]["cs1_m1"]["status"] == "timeout"
    assert manifest["results"]["cs1_m1"]["attempts"] == 1


def test_thread_env_is_passed_to_children(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    env = sweep._child_env()
    for key, value in sweep.THREAD_ENV.items():
        assert env[key] == value


@pytest.mark.slow
def test_sweep_end_to_end_is_analysis_consumable(tmp_path):
    from paper.project_context import ProjectContext
    from paper.repro_analysis import ReproAnalysis

    manifest = sweep.run_sweep(str(tmp_path), case_studies=[1], methods=[1, 7],
                               bo_run_tot=2, bo_iter_tot=3, retrain_gp=3,
                               reoptimize_obj=3, max_workers=2, timeout=1800)
    assert manifest["summary"] == {"ok": 2}
    for key in ("cs1_m1", "cs1_m7"):
        for fname in ("BO_Results.gz", "BO_Results_GPs.gz", "signac_statepoint.json",
                      "run_meta.json"):
            assert (tmp_path / key / fname).exists()

    project = ProjectContext(str(tmp_path))
    analysis = ReproAnalysis({"cs_name_val": 1}, project, "act", False)
    df_all, _jobs, _theta = analysis.get_df_all_jobs()
    assert df_all.shape == (2 * 2 * 3, 28)
    for col in ("method", "run_number", "bo_iter", "best_sse_actual"):
        assert col in df_all.columns
