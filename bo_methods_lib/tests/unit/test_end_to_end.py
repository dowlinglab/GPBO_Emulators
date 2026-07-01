"""A tiny end-to-end BO smoke test on the redesigned API.

Marked `slow` (it builds and trains GPs via gpflow). Run the fast tier with
`pytest -m "not slow"`.
"""
import numpy as np
import pytest

from bo_methods_lib import (
    MethodName, EpSchedule, Kernel, GenMethod, GPBOMethod, ExplorationBias,
    BOConfig, GPBODriver, get_case_study, make_case_study_simulator,
)


@pytest.mark.slow
def test_simple_linear_bo_completes():
    method = GPBOMethod(MethodName(7))          # E[SSE] emulator (analytic)
    problem = get_case_study(1)
    sim = make_case_study_simulator(problem, 0, None, 1)
    exp = sim.generate_experimental_data(5, GenMethod(2), None, 0.01)
    n = len(sim.indices_to_consider)
    simd = sim.generate_simulation_data(
        10 * n, 5, GenMethod(1), GenMethod(2), 1.0, 1, False, None, w_noise=False
    )
    ssed = sim.to_sse_data(method, simd, exp, 1.0, False)
    ep = ExplorationBias(1, None, EpSchedule(1), None, None, None, None, None, None, None)
    cfg = BOConfig(problem.name, 1, 1.0, True, Kernel(1), None, None, 3, 3, False,
                   3, 1, False, None, 1, 1e-7, 1e-7, True, False)
    driver = GPBODriver(cfg, method, sim, exp, simd, ssed, None, None, None, ep, GenMethod(1))
    res_simple, res_gp = driver.run(job=None)

    assert len(res_simple) == 1
    best = float(res_simple[0].results_df.tail(1)["Min Obj Act Cum"].iloc[0])
    assert np.isfinite(best)
    # CS1/m7 is deterministic (compile=False); this is the committed golden value.
    assert best == pytest.approx(12.0973745816, abs=1e-6)
