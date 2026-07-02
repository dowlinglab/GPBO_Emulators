"""Tests for the GP-diagnostics API (fit_gp / gp_fit_report / plot_gp_parity)."""
import numpy as np
import pytest

from bo_methods_lib import (
    MethodName, Kernel, GenMethod, GPBOMethod, BOConfig,
    get_case_study, make_case_study_simulator, diagnostics,
)
from bo_methods_lib.diagnostics import GPFitReport


def _fit(method_val, sep_fact=0.75):
    method = GPBOMethod(MethodName(method_val))
    problem = get_case_study(1)
    sim = make_case_study_simulator(problem, 0, None, 1)
    exp = sim.generate_experimental_data(5, GenMethod.MESHGRID, None, 0.01)
    simd = sim.generate_simulation_data(
        20, 5, GenMethod.LHS, GenMethod.MESHGRID, 1.0, 1, False, None, w_noise=False
    )
    ssed = sim.to_sse_data(method, simd, exp, 1.0, False)
    cfg = BOConfig(problem.name, kernel=Kernel.MAT_52, retrain_GP=5, reoptimize_obj=5)
    return diagnostics.fit_gp(method, sim, exp, simd, ssed, cfg, sep_fact=sep_fact)


@pytest.mark.slow
@pytest.mark.parametrize("method_val", [1, 3])  # ObjectiveGP (Type-1) and EmulatorGP (Type-2)
def test_fit_and_report(method_val):
    emu = _fit(method_val)
    report = diagnostics.gp_fit_report(emu)
    assert isinstance(report, GPFitReport)
    assert report.n_train > 0 and report.n_test > 0
    assert np.isfinite(report.rmse) and report.rmse >= 0
    assert report.hyperparameters  # trained hyperparameters recorded
    # CS1 is smooth; the GP should fit it well on held-out data.
    assert report.r2 > 0.9


@pytest.mark.slow
def test_parity_plot_returns_axes():
    import matplotlib
    matplotlib.use("Agg")
    emu = _fit(3)
    ax = diagnostics.plot_gp_parity(emu)
    # One scatter of test points + the y=x reference line.
    assert ax.get_xlabel() == "actual" and ax.get_ylabel() == "GP predicted"
    assert len(ax.lines) >= 1
