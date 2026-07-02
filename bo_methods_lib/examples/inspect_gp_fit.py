#!/usr/bin/env python3
"""Example: inspect a GP emulator's fit BEFORE running Bayesian optimization.

Good practice is to check that the GP actually fits your sampled data (parity, held-out
error) before trusting it inside the BO loop. The `diagnostics` module fits the emulator,
holds out a test set, and reports R^2 / RMSE / MAPE + a parity plot.

Run:  python inspect_gp_fit.py
Needs: the 'gpflow' extra (GP backend). No signac, no cluster.
"""
import numpy as np

from bo_methods_lib import (
    MethodName, Kernel, GenMethod, GPBOMethod, BOConfig,
    get_case_study, make_case_study_simulator, diagnostics,
)


def main():
    problem = get_case_study(1)                      # Simple Linear (CS1)
    method = GPBOMethod(MethodName.INDEPENDENCE)     # an emulator GP (Type-2)

    # Sample experimental + simulation (training) data -- the same steps as before a BO run.
    sim = make_case_study_simulator(problem, 0, None, 1)
    exp_data = sim.generate_experimental_data(5, GenMethod.MESHGRID, None, 0.01)
    n = len(sim.indices_to_consider)
    sim_data = sim.generate_simulation_data(
        10 * n, 5, GenMethod.LHS, GenMethod.MESHGRID, 1.0, 1, False, None, w_noise=False
    )
    sim_sse_data = sim.to_sse_data(method, sim_data, exp_data, 1.0, False)
    config = BOConfig(problem.name, kernel=Kernel.MAT_52, retrain_GP=10, reoptimize_obj=10)

    # Fit the GP holding out 20% as a test set, then report + plot the fit.
    emulator = diagnostics.fit_gp(
        method, sim, exp_data, sim_data, sim_sse_data, config, sep_fact=0.8
    )
    report = diagnostics.gp_fit_report(emulator)
    print(f"Case study {problem.name}, method {method.report_name}:")
    print(report)

    # Parity plot (predicted vs actual on the held-out set). Save to a file so the example
    # is headless-friendly.
    import matplotlib
    matplotlib.use("Agg")
    ax = diagnostics.plot_gp_parity(emulator)
    ax.figure.savefig("gp_parity.png", dpi=120, bbox_inches="tight")
    print("  parity plot written to gp_parity.png")
    return emulator, report


if __name__ == "__main__":
    main()
