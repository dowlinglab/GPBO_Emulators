"""Tests for the figure driver (paper.make_figures).

All fast: they build synthetic workspaces (no GP training) and monkeypatch the NLS
benchmark / plotting call, so what is exercised is the *discovery + robustness* logic --
which is the whole point of the module.
"""
import json
import os

import pytest

from paper import make_figures


def _write_job(ws, cs_val, meth_val, complete=True, status="ok", error=None,
               with_noise=True):
    job_dir = os.path.join(str(ws), "cs{}_m{}".format(cs_val, meth_val))
    os.makedirs(job_dir, exist_ok=True)
    with open(os.path.join(job_dir, make_figures.STATEPOINT_FILE), "w") as f:
        json.dump({"cs_name_val": cs_val, "meth_name_val": meth_val,
                   "with_noise": with_noise}, f)
    with open(os.path.join(job_dir, make_figures.RUN_META_FILE), "w") as f:
        json.dump({"cs_name_val": cs_val, "meth_name_val": meth_val,
                   "status": status, "error": error}, f)
    if complete:
        with open(os.path.join(job_dir, make_figures.RESULTS_FILE), "wb") as f:
            f.write(b"")
    return job_dir


@pytest.fixture
def stub_render(monkeypatch, tmp_path):
    """Replace the two expensive steps (NLS + plotting) with recording stubs."""
    calls = {"ls": [], "plot": []}

    def fake_ls(workspace, cs_val, mode, with_noise):
        calls["ls"].append((cs_val, mode, with_noise))
        return 1.25, None

    def fake_plot(analysis, z_choice=None, log_data=False, title=None, save_path=None,
                  ls_reference=None):
        calls["plot"].append({"z_choice": z_choice, "log_data": log_data,
                              "save_path": save_path, "ls_reference": ls_reference})
        with open(save_path, "wb") as f:
            f.write(b"PNG")
        return None

    monkeypatch.setattr(make_figures, "compute_ls_reference", fake_ls)
    monkeypatch.setattr(make_figures, "plot_objective_convergence", fake_plot)
    monkeypatch.setattr(make_figures, "ProjectContext", lambda ws: object())
    monkeypatch.setattr(make_figures, "ReproAnalysis",
                        lambda criteria, project, mode, save_csv: object())
    return calls


def test_scan_only_counts_jobs_with_results(tmp_path):
    _write_job(tmp_path, 1, 2)
    _write_job(tmp_path, 1, 3, complete=False, status="failed", error="boom\ndtype error")
    _write_job(tmp_path, 13, 1)

    inventory = make_figures.scan_workspace(str(tmp_path))

    assert sorted(inventory) == [1, 13]
    assert [i["meth_name_val"] for i in inventory[1]["complete"]] == [2]
    assert [i["meth_name_val"] for i in inventory[1]["incomplete"]] == [3]
    assert inventory[1]["incomplete"][0]["error"] == "dtype error"


def test_scan_missing_workspace_is_empty(tmp_path):
    assert make_figures.scan_workspace(str(tmp_path / "nope")) == {}


def test_case_study_with_no_complete_configs_is_skipped(tmp_path, stub_render):
    _write_job(tmp_path, 1, 2)
    out = tmp_path / "figures"

    summary = make_figures.make_figures(str(tmp_path), str(out), case_studies=[1, 5])

    assert summary["case_studies"]["1"]["status"] == "ok"
    assert summary["case_studies"]["5"]["status"] == "skipped"
    assert summary["case_studies"]["5"]["figure"] is None
    assert summary["summary"] == {"ok": 1, "skipped": 1}
    assert os.path.exists(out / "figures_summary.json")


def test_failed_nls_still_renders_the_figure(tmp_path, monkeypatch, stub_render):
    _write_job(tmp_path, 1, 2)
    monkeypatch.setattr(make_figures, "compute_ls_reference",
                        lambda *a, **k: (None, "LinAlgError"))
    out = tmp_path / "figures"

    summary = make_figures.make_figures(str(tmp_path), str(out), case_studies=[1])
    record = summary["case_studies"]["1"]

    assert record["status"] == "ok"
    assert os.path.exists(record["figure"])
    assert record["ls_reference"] is None
    assert "LinAlgError" in record["ls_reference_note"]
    assert stub_render["plot"][0]["ls_reference"] is None


def test_no_ls_flag_skips_the_reference(tmp_path, stub_render):
    _write_job(tmp_path, 1, 2)

    summary = make_figures.make_figures(str(tmp_path), str(tmp_path / "f"),
                                        case_studies=[1], use_ls=False, log_data=True)

    assert stub_render["ls"] == []
    assert stub_render["plot"][0]["ls_reference"] is None
    assert stub_render["plot"][0]["log_data"] is True
    assert summary["case_studies"]["1"]["ls_reference_note"] == "disabled by --no-ls"


def test_one_bad_case_study_does_not_abort_the_others(tmp_path, monkeypatch, stub_render):
    _write_job(tmp_path, 1, 2)
    _write_job(tmp_path, 13, 2)

    def exploding_plot(analysis, z_choice=None, log_data=False, title=None,
                       save_path=None, ls_reference=None):
        if "cs1_" in os.path.basename(save_path):
            raise RuntimeError("kaboom")
        with open(save_path, "wb") as f:
            f.write(b"PNG")
        return None

    monkeypatch.setattr(make_figures, "plot_objective_convergence", exploding_plot)

    summary = make_figures.make_figures(str(tmp_path), str(tmp_path / "f"))

    assert summary["case_studies"]["1"]["status"] == "failed"
    assert "kaboom" in summary["case_studies"]["1"]["error"]
    assert summary["case_studies"]["13"]["status"] == "ok"


def test_with_noise_is_read_from_the_statepoint_in_auto_mode(tmp_path, stub_render):
    # ls_with_noise=None is the explicit "auto" mode (CLI: --ls-with-noise auto)
    _write_job(tmp_path, 1, 2, with_noise=False)

    summary = make_figures.make_figures(str(tmp_path), str(tmp_path / "f"),
                                        case_studies=[1], ls_with_noise=None)

    assert stub_render["ls"] == [(1, "act", False)]
    assert summary["case_studies"]["1"]["with_noise_source"] == "statepoint"


def test_cli_defaults_ls_with_noise_to_false(tmp_path, stub_render, monkeypatch):
    """The paper calls least_squares_analysis() noise-free; with noise the residual
    redraws noise per evaluation and scipy cannot converge (CS1 artifact ~29.27)."""
    # a with_noise=True statepoint would flip the old 'auto' default to True
    _write_job(tmp_path, 1, 2, with_noise=True)

    captured = {}
    real = make_figures.make_figures

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(make_figures, "make_figures", spy)
    make_figures.main(["--workspace", str(tmp_path), "--out-dir", str(tmp_path / "f"),
                       "--case-studies", "1"])

    assert captured["ls_with_noise"] is False
    assert stub_render["ls"] == [(1, "act", False)]

    with open(str(tmp_path / "f" / "figures_summary.json")) as f:
        summary = json.load(f)
    assert summary["ls_with_noise_override"] is False
    assert summary["case_studies"]["1"]["with_noise"] is False
    assert summary["case_studies"]["1"]["with_noise_source"] == "--ls-with-noise=false"


def test_cli_auto_and_true_remain_available(tmp_path, stub_render):
    _write_job(tmp_path, 1, 2, with_noise=True)

    make_figures.main(["--workspace", str(tmp_path), "--out-dir", str(tmp_path / "a"),
                       "--case-studies", "1", "--ls-with-noise", "auto"])
    make_figures.main(["--workspace", str(tmp_path), "--out-dir", str(tmp_path / "t"),
                       "--case-studies", "1", "--ls-with-noise", "true"])

    assert stub_render["ls"] == [(1, "act", True), (1, "act", True)]


def test_discovery_defaults_to_case_studies_with_completed_configs(tmp_path, stub_render):
    _write_job(tmp_path, 1, 2)
    _write_job(tmp_path, 13, 2, complete=False, status="timeout")

    summary = make_figures.make_figures(str(tmp_path), str(tmp_path / "f"))

    assert summary["case_studies_discovered"] == [1, 13]
    assert summary["case_studies_requested"] == [1]
    assert list(summary["case_studies"]) == ["1"]


def test_workspace_is_never_written_to(tmp_path, stub_render):
    _write_job(tmp_path, 1, 2)
    before = sorted(os.listdir(str(tmp_path / "cs1_m2")))

    make_figures.make_figures(str(tmp_path), str(tmp_path / "out"), case_studies=[1])

    assert sorted(os.listdir(str(tmp_path / "cs1_m2"))) == before
    # nothing new at the workspace root, and no csv-cache tree anywhere inside it
    assert sorted(os.listdir(str(tmp_path))) == ["cs1_m2", "out"]
    assert not os.path.exists(tmp_path / "Results_act")
    assert not os.path.exists(tmp_path / os.path.basename(str(tmp_path)))


def test_cli_returns_nonzero_on_failure(tmp_path, monkeypatch, stub_render):
    _write_job(tmp_path, 1, 2)
    monkeypatch.setattr(make_figures, "plot_objective_convergence",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nope")))

    rc = make_figures.main(["--workspace", str(tmp_path), "--out-dir", str(tmp_path / "o"),
                            "--case-studies", "1"])
    assert rc == 1
