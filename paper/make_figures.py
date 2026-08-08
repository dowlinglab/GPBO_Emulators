"""Turn a sweep workspace into per-case-study convergence figures.

Reads a workspace written by :mod:`paper.sweep` (one job-folder per config, each holding
``BO_Results.gz`` / ``BO_Results_GPs.gz`` / ``signac_statepoint.json`` / ``run_meta.json``,
plus a top-level ``sweep_manifest.json``) and renders, for every case study that has at
least one COMPLETED config, the multi-panel objective-convergence figure produced by
:func:`paper.repro_plotting.plot_objective_convergence` -- with the NLS "true optimum"
reference line from :class:`paper.repro_ls.ReproLS` overlaid.

The sweep is long-running, so this script is written to be usable at ANY point during it:
it never assumes the full 77-config grid exists, and no single bad case study can abort the
run. Every per-case-study step (analysis construction, NLS reference, plotting) is
individually guarded; a failed NLS reference degrades to a figure *without* the reference
line rather than to no figure at all. Everything that was skipped or failed is recorded in
``<out-dir>/figures_summary.json`` and printed as a table.

The workspace is treated as READ-ONLY: nothing is ever written inside it. (The inherited
``RunAnalysis`` csv-cache paths are workspace-relative *names*, so the process chdirs into
``out-dir`` before building any analysis object; combined with ``save_csv=False`` this
guarantees the workspace is never touched.)

CLI
---
::

    python -m paper.make_figures --workspace _sweep_ws --out-dir figures
        [--case-studies 1,13] [--log] [--no-ls] [--mode act] [--z-choice min_sse]
        [--ls-with-noise auto|true|false]

Why ``--ls-with-noise`` defaults to ``false``
---------------------------------------------
The paper's own driver (``make_least_squares_data.py``) calls
``ls_analyzer.least_squares_analysis()`` with no arguments, i.e. the *noise-free* residual,
so that is what this script uses by default. Turning noise on makes
:meth:`paper.repro_ls.ReproLS.__ls_scipy_func` redraw simulator noise on every residual
evaluation; the objective is then stochastic and ``scipy.least_squares`` cannot converge,
so the reported "optimum" is a non-converged artifact (CS1: ~29.27, absurdly *above* every
BO trajectory). Note also that a statepoint's ``with_noise`` describes how the study /
experimental data was generated -- a different question from whether the NLS residual
should redraw noise -- so ``auto`` (read it from the statepoint) is not the right default.
Expected noise-free CS1 reference: **0.0010876** (corroborated by a converged emcal
method-7 run and by the pre-refactor golden baseline ``cs1_m6`` = 0.0010876321).
``auto`` and ``true`` remain available as explicit overrides.
"""
import argparse
import json
import os
import sys
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper.project_context import ProjectContext
from paper.repro_analysis import ReproAnalysis
from paper.repro_ls import ReproLS
from paper.repro_plotting import plot_objective_convergence

RESULTS_FILE = "BO_Results.gz"
STATEPOINT_FILE = "signac_statepoint.json"
RUN_META_FILE = "run_meta.json"
MANIFEST_NAME = "sweep_manifest.json"

DEFAULT_MODE = "act"
DEFAULT_Z_CHOICE = "min_sse"
# Default NLS noise setting: noise-free, matching the paper's own
# ``make_least_squares_data.py`` (see the module docstring for the full rationale).
DEFAULT_LS_WITH_NOISE = "false"


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def _read_json(path):
    """Load a json file, or return None if it is missing/unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def scan_workspace(workspace):
    """Inventory the workspace's job-folders, grouped by case study.

    A config counts as *present* only if its ``BO_Results.gz`` exists -- the sweep writes
    the statepoint first, so a folder can exist (and even hold a ``run_meta.json`` recording
    a failure) while the run itself never completed.

    Returns
    -------
    dict
        ``{cs_name_val: {"complete": [info, ...], "incomplete": [info, ...]}}`` where each
        ``info`` is ``{"job": folder name, "meth_name_val": int or None,
        "with_noise": bool or None, "status": str or None, "error": str or None}``.
    """
    inventory = {}
    if not os.path.isdir(workspace):
        return inventory

    for name in sorted(os.listdir(workspace)):
        job_dir = os.path.join(workspace, name)
        sp_path = os.path.join(job_dir, STATEPOINT_FILE)
        if not os.path.isdir(job_dir):
            continue

        statepoint = _read_json(sp_path) or {}
        meta = _read_json(os.path.join(job_dir, RUN_META_FILE)) or {}
        cs_val = statepoint.get("cs_name_val", meta.get("cs_name_val"))
        if cs_val is None:
            # Not a job-folder (no statepoint and no run_meta): ignore silently.
            continue

        info = {
            "job": name,
            "meth_name_val": statepoint.get("meth_name_val", meta.get("meth_name_val")),
            "with_noise": statepoint.get("with_noise"),
            "status": meta.get("status"),
            "error": (meta.get("error") or "").strip().splitlines()[-1]
            if meta.get("error") else None,
        }
        bucket = inventory.setdefault(cs_val, {"complete": [], "incomplete": []})
        key = "complete" if os.path.exists(os.path.join(job_dir, RESULTS_FILE)) else "incomplete"
        bucket[key].append(info)

    return inventory


def _with_noise_for(complete_infos, manifest, override=None):
    """Resolve the ``with_noise`` passed to the NLS residual.

    ``override`` (a bool) short-circuits everything and is what the CLI normally supplies:
    ``--ls-with-noise`` defaults to ``false``, matching the paper's noise-free
    ``least_squares_analysis()`` call (see the module docstring). Only in explicit ``auto``
    mode (``override is None``) do we fall back to the sweep's own setting -- a completed
    config's statepoint, then the manifest's settings block, then ``True`` -- which reflects
    how the *study data* was generated rather than how the NLS residual should behave.
    """
    if isinstance(override, bool):
        return override, "--ls-with-noise={}".format(str(override).lower())
    for info in complete_infos:
        if isinstance(info.get("with_noise"), bool):
            return info["with_noise"], "statepoint"
    if isinstance(manifest, dict):
        value = (manifest.get("settings") or {}).get("with_noise")
        if isinstance(value, bool):
            return value, "sweep_manifest.json"
    return True, "default"


# ---------------------------------------------------------------------------
# Per-case-study figure
# ---------------------------------------------------------------------------
def compute_ls_reference(workspace, cs_val, mode, with_noise):
    """The NLS "true optimum" SSE for one case study (cumulative-best over all restarts).

    Returns ``(value, error_text)`` -- exactly one of the two is None. Never raises.
    """
    try:
        project = ProjectContext(workspace)
        ls = ReproLS({"cs_name_val": cs_val}, project, mode, False)
        df = ls.least_squares_analysis(with_noise=with_noise)
        value = float(df["Min Obj Cum."].min())
        return value, None
    except Exception:
        return None, traceback.format_exc(limit=3).strip()


def make_case_study_figure(workspace, cs_val, out_dir, inventory_entry, manifest,
                           mode=DEFAULT_MODE, z_choice=DEFAULT_Z_CHOICE,
                           log_data=False, use_ls=True, ls_with_noise=None):
    """Render one case study's convergence figure. Never raises.

    Returns the per-case-study summary record.
    """
    complete = inventory_entry.get("complete", []) if inventory_entry else []
    incomplete = inventory_entry.get("incomplete", []) if inventory_entry else []
    record = {
        "cs_name_val": cs_val,
        "methods_present": sorted(i["meth_name_val"] for i in complete
                                  if i["meth_name_val"] is not None),
        "methods_missing_or_failed": [
            {"meth_name_val": i["meth_name_val"], "status": i["status"], "error": i["error"]}
            for i in sorted(incomplete, key=lambda i: (i["meth_name_val"] is None,
                                                       i["meth_name_val"]))
        ],
        "n_complete": len(complete),
        "ls_reference": None,
        "ls_reference_note": None,
        "figure": None,
        "status": "skipped",
        "error": None,
    }

    if not complete:
        record["error"] = "no completed configs (no {} found)".format(RESULTS_FILE)
        return record

    with_noise, noise_src = _with_noise_for(complete, manifest, ls_with_noise)
    record["with_noise"] = with_noise
    record["with_noise_source"] = noise_src

    ls_reference = None
    if not use_ls:
        record["ls_reference_note"] = "disabled by --no-ls"
    else:
        ls_reference, ls_err = compute_ls_reference(workspace, cs_val, mode, with_noise)
        if ls_reference is None:
            record["ls_reference_note"] = "NLS benchmark failed: {}".format(ls_err)
        else:
            record["ls_reference"] = ls_reference

    fig = None
    try:
        project = ProjectContext(workspace)
        analysis = ReproAnalysis({"cs_name_val": cs_val}, project, mode, False)
        save_path = os.path.join(out_dir, "cs{}_convergence.png".format(cs_val))
        title = "Case Study {} -- objective convergence".format(cs_val)
        fig = plot_objective_convergence(
            analysis, z_choice=z_choice, log_data=log_data, title=title,
            save_path=save_path, ls_reference=ls_reference,
        )
        record["figure"] = save_path
        record["status"] = "ok"
    except Exception:
        record["status"] = "failed"
        record["error"] = traceback.format_exc(limit=5).strip()
    finally:
        if fig is not None:
            plt.close(fig)

    return record


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def make_figures(workspace, out_dir, case_studies=None, mode=DEFAULT_MODE,
                 z_choice=DEFAULT_Z_CHOICE, log_data=False, use_ls=True,
                 ls_with_noise=None):
    """Render a convergence figure for every requested case study. Never raises.

    Returns the summary dict that is also written to ``<out_dir>/figures_summary.json``.
    """
    workspace = os.path.abspath(workspace)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    inventory = scan_workspace(workspace)
    manifest = _read_json(os.path.join(workspace, MANIFEST_NAME))

    discovered = sorted(inventory)
    if case_studies is None:
        requested = sorted(cs for cs in discovered if inventory[cs]["complete"])
    else:
        requested = list(case_studies)

    summary = {
        "workspace": workspace,
        "out_dir": out_dir,
        "mode": mode,
        "z_choice": z_choice,
        "log_data": log_data,
        "ls_enabled": use_ls,
        "ls_with_noise_override": ls_with_noise,
        "case_studies_discovered": discovered,
        "case_studies_requested": requested,
        "sweep_progress": (manifest or {}).get("progress"),
        "case_studies": {},
    }

    # RunAnalysis's inherited csv-cache paths are *relative* names derived from the
    # workspace basename; chdir into out_dir so nothing can ever resolve back into the
    # (read-only, still-running) workspace.
    cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        for cs_val in requested:
            entry = inventory.get(cs_val)
            if not entry or not entry["complete"]:
                print("[skip] case study {}: no completed configs".format(cs_val))
                summary["case_studies"][str(cs_val)] = {
                    "cs_name_val": cs_val, "status": "skipped", "n_complete": 0,
                    "methods_present": [],
                    "methods_missing_or_failed": [
                        {"meth_name_val": i["meth_name_val"], "status": i["status"],
                         "error": i["error"]}
                        for i in (entry or {}).get("incomplete", [])
                    ],
                    "ls_reference": None,
                    "ls_reference_note": None,
                    "figure": None,
                    "error": "no completed configs (no {} found)".format(RESULTS_FILE),
                }
                continue

            print("[cs{}] rendering from {} completed config(s)...".format(
                cs_val, len(entry["complete"])))
            try:
                record = make_case_study_figure(
                    workspace, cs_val, out_dir, entry, manifest, mode=mode,
                    z_choice=z_choice, log_data=log_data, use_ls=use_ls,
                    ls_with_noise=ls_with_noise,
                )
            except Exception:                      # pragma: no cover - belt & braces
                record = {"cs_name_val": cs_val, "status": "failed", "figure": None,
                          "ls_reference": None, "ls_reference_note": None,
                          "methods_present": [], "methods_missing_or_failed": [],
                          "n_complete": len(entry["complete"]),
                          "error": traceback.format_exc(limit=5).strip()}
            summary["case_studies"][str(cs_val)] = record
    finally:
        os.chdir(cwd)

    counts = {}
    for record in summary["case_studies"].values():
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    summary["summary"] = counts

    summary_path = os.path.join(out_dir, "figures_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    summary["summary_path"] = summary_path

    print_summary(summary)
    return summary


def print_summary(summary):
    """Print a concise human-readable table of what was rendered / skipped / failed."""
    rows = summary["case_studies"]
    print("")
    print("workspace: {}".format(summary["workspace"]))
    print("out dir:   {}".format(summary["out_dir"]))
    header = "{:<5} {:<8} {:<6} {:<22} {:<14} {}".format(
        "CS", "status", "#done", "methods present", "NLS ref", "figure / note")
    print(header)
    print("-" * len(header))
    for key in sorted(rows, key=lambda k: int(k)):
        record = rows[key]
        ref = record.get("ls_reference")
        ref_txt = "{:.6g}".format(ref) if ref is not None else "-"
        note = record.get("figure") or record.get("error") or ""
        if record.get("ls_reference") is None and record.get("ls_reference_note"):
            note = "{}  [{}]".format(note, record["ls_reference_note"].splitlines()[-1])
        print("{:<5} {:<8} {:<6} {:<22} {:<14} {}".format(
            key, record.get("status", "?"), record.get("n_complete", 0),
            ",".join(str(m) for m in record.get("methods_present", [])) or "-",
            ref_txt, note))
    print("-" * len(header))
    print("totals: {}".format(summary.get("summary", {})))
    print("summary json: {}".format(
        os.path.join(summary["out_dir"], "figures_summary.json")))


def _int_list(text):
    return [int(part) for part in str(text).replace(" ", "").split(",") if part]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", default="_sweep_ws",
                        help="sweep workspace directory (read-only)")
    parser.add_argument("--out-dir", default="figures", help="directory for the PNGs + summary")
    parser.add_argument("--case-studies", type=_int_list, default=None,
                        help="comma-separated case studies (default: all discovered)")
    parser.add_argument("--log", action="store_true", help="plot ln(objective)")
    parser.add_argument("--no-ls", action="store_true",
                        help="skip the NLS reference line entirely")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=["act", "acq", "gp"])
    parser.add_argument("--z-choice", default=DEFAULT_Z_CHOICE,
                        choices=["min_sse", "sse", "acq"])
    parser.add_argument("--ls-with-noise", default=DEFAULT_LS_WITH_NOISE,
                        choices=["auto", "true", "false"],
                        help="NLS residual noise setting. Default 'false' matches the paper, "
                             "whose make_least_squares_data.py calls least_squares_analysis() "
                             "with the noise-free default (expected CS1 reference 0.0010876). "
                             "With noise on, the residual redraws simulator noise every "
                             "evaluation, so the objective is stochastic and the least-squares "
                             "result is a non-converged artifact (CS1: ~29.27). 'auto' reads "
                             "with_noise from a statepoint, but that flag describes how the "
                             "study data was generated, not the NLS residual.")
    args = parser.parse_args(argv)

    ls_with_noise = {"auto": None, "true": True, "false": False}[args.ls_with_noise]
    summary = make_figures(
        args.workspace, args.out_dir, case_studies=args.case_studies, mode=args.mode,
        z_choice=args.z_choice, log_data=args.log, use_ls=not args.no_ls,
        ls_with_noise=ls_with_noise,
    )
    failed = summary.get("summary", {}).get("failed", 0)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
