"""Comparison figures for paper reproduction, built on ReproAnalysis's PUBLIC methods only
(:mod:`paper.repro_analysis`) + matplotlib directly.

This is a REWRITE, not a port, of emcal pre-trim commit 31184f4's
``Plotters.plot_one_obj_all_methods`` (read there as the figure spec: a multi-panel
convergence plot, one panel per BO method, with the best run per method emphasized, plus a
combined "All Methods" panel). It does not subclass emcal's ``Plotter`` or touch its
private (name-mangled) helpers -- everything here is new code driven through
``ReproAnalysis.get_jobs_from_criteria`` / ``get_best_data`` / ``objective_trajectories``.

The original figure overlaid a least-squares/derivative-free-optimizer "true optimum"
reference line (``data_true`` from ``objective_trajectories``). Post-trim,
``objective_trajectories`` always returns ``data_true=None`` (that baseline no longer lives
in emcal) -- ``plot_objective_convergence``'s optional ``ls_reference`` parameter redraws it,
sourced from :class:`paper.repro_ls.ReproLS` (its cumulative-best NLS SSE) rather than from
``objective_trajectories`` itself.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emcal.GPBO_Classes_New import GPBOMethod, MethodName

_Z_CHOICES = ("min_sse", "sse", "acq")


def _ylabel(z_choice, mode, log_data=False):
    """Simple (non-LaTeX) y-axis label for ``z_choice`` under the analysis's ``mode``.

    If ``log_data`` is True the plotted quantity is natural-log transformed, so the label
    is wrapped as ``ln(...)`` to match.
    """
    mode_txt = "predicted" if mode == "gp" else "actual"
    if z_choice == "min_sse":
        label = f"Best SSE ({mode_txt})"
    elif z_choice == "sse":
        label = f"SSE ({mode_txt})"
    else:
        label = "Acquisition Function Value"
    return f"ln({label})" if log_data else label


def _trim_to_termination(arr):
    """Drop the trailing zero-padding ``objective_trajectories`` leaves after a run
    terminates early (its data array is preallocated to ``bo_iter_tot`` rows)."""
    nonzero_idx = np.nonzero(np.abs(arr) > 1e-14)[0]
    if len(nonzero_idx) == 0:
        return arr[: min(len(arr), 2)]
    trimmed = arr[: nonzero_idx[-1] + 1]
    if len(trimmed) < 2:
        trimmed = arr[: min(len(arr), 2)]
    return trimmed


def _make_subplot_grid(n_panels):
    """Near-square (rows, cols) grid sized for ``n_panels``, extras turned off."""
    row_num = int(np.floor(np.sqrt(n_panels)))
    col_num = int(np.ceil(n_panels / row_num))
    fig, axes = plt.subplots(row_num, col_num, figsize=(col_num * 6, row_num * 5), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= n_panels:
            ax.axis("off")
    return fig, axes


def _plot_method_panel(ax, all_ax, analysis, jobs_for_method, emph_run_number, z_choice,
                        log_data, color):
    """Draw every run of every job for one method onto ``ax`` (and the combined ``all_ax``),
    with the best (``emph_run_number``) run emphasized."""
    max_len = 0
    for job in jobs_for_method:
        data, _data_names, _data_true, sp_data, _data_true_med = analysis.objective_trajectories(
            job, z_choice
        )
        runs_in_job = sp_data["bo_runs_in_job"]
        for j in range(runs_in_job):
            run_number = sp_data["bo_run_num"] + j
            y = _trim_to_termination(data[j, :, 0])
            if log_data:
                y = np.log(y)
            x = np.arange(1, len(y) + 1)
            max_len = max(max_len, len(y))
            is_best = run_number == emph_run_number
            style = dict(color=color, drawstyle="steps",
                         alpha=1.0, linestyle="-") if is_best else dict(
                color=color, drawstyle="steps", alpha=0.2, linestyle="--")
            ax.plot(x, y, **style)
            all_ax.plot(x, y, **style)
    return max_len


def plot_objective_convergence(analysis, z_choice="min_sse", log_data=False, title=None,
                                save_path=None, ls_reference=None):
    """Multi-panel convergence plot: one panel per BO method (plus a combined "All Methods"
    panel), objective (``z_choice``) vs "Loss Evaluations" across runs, best run emphasized.

    Parameters
    ----------
    analysis: paper.repro_analysis.ReproAnalysis
        The multi-job analysis to plot from.
    z_choice: str, default "min_sse"
        One of "min_sse", "sse", or "acq".
    log_data: bool, default False
        Plot ``log(z)`` instead of ``z``.
    title: str or None, default None
        Overall figure title.
    save_path: str or None, default None
        If given, save the figure (PNG) to this path.
    ls_reference: float or None, default None
        The NLS "true optimum" SSE (e.g. ``paper.repro_ls.ReproLS.least_squares_analysis()
        ["Min Obj Cum."].min()``). If given, overlaid as a black dashed horizontal reference
        line ("NLS optimum") on every panel. Optional: omitting it reproduces the exact
        current behavior.

    Returns
    -------
    matplotlib.figure.Figure
    """
    assert z_choice in _Z_CHOICES, f"z_choice must be one of {_Z_CHOICES}"

    jobs = analysis.get_jobs_from_criteria()
    df_best, _job_list_best = analysis.get_best_data()

    jobs_by_method = {}
    for job in jobs:
        jobs_by_method.setdefault(job.sp["meth_name_val"], []).append(job)
    method_vals = sorted(jobs_by_method)

    fig, axes = _make_subplot_grid(len(method_vals) + 1)
    all_ax = axes.flat[len(method_vals)]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    x_label = "Loss Evaluations"
    y_label = _ylabel(z_choice, analysis.mode, log_data)

    ref_y = np.log(ls_reference) if (ls_reference is not None and log_data) else ls_reference

    for i, meth_val in enumerate(method_vals):
        ax = axes.flat[i]
        report_name = GPBOMethod(MethodName(meth_val)).report_name
        emph_run_number = df_best.loc[df_best["method"] == report_name, "run_number"].iloc[0]
        color = colors[i % len(colors)]

        _plot_method_panel(ax, all_ax, analysis, jobs_by_method[meth_val], emph_run_number,
                            z_choice, log_data, color)

        if ref_y is not None:
            ax.axhline(ref_y, color="black", linestyle="--", label="NLS optimum")
            ax.legend()

        ax.set_title(report_name)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

    all_ax.set_title("All Methods")
    all_ax.set_xlabel(x_label)
    all_ax.set_ylabel(y_label)
    if ref_y is not None:
        all_ax.axhline(ref_y, color="black", linestyle="--", label="NLS optimum")
        all_ax.legend()

    if title:
        fig.suptitle(title)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
