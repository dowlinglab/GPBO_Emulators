"""Reconstituted nonlinear-least-squares (NLS) benchmark for paper reproduction.

Extracted from emcal pre-trim commit 31184f4's ``LS_Analysis`` (its ``least_squares_analysis``
method and its dependency closure: ``__ls_scipy_func`` and ``__get_simulator_exp_data``),
re-based onto the shipped ``emcal.analysis.RunAnalysis`` the same way
:mod:`paper.repro_analysis` re-based the multi-job aggregation methods. ``compare_min`` /
``categ_min`` are NOT re-added -- ``least_squares_analysis`` doesn't call them.

Runs a scipy ``optimize.least_squares`` fit against the case study's simulator/experimental
data from multiple starting points; its cumulative-best-SSE column is the "true optimum"
GPBO's trajectories converge toward (used by :func:`paper.repro_plotting.
plot_objective_convergence`'s ``ls_reference`` overlay).

NOT part of the installed emcal package. Requires a signac-like project (self.project) --
same as paper.repro_analysis.ReproAnalysis; a paper.project_context.ProjectContext works too.
"""
import os
import json
import math
import time

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.preprocessing import MinMaxScaler

from emcal.analysis import RunAnalysis, load_gz
from emcal.case_studies import get_case_study, make_case_study_simulator, get_cs_class_from_val
from emcal.GPBO_Classes_New import Data, GenMethod


class ReproLS(RunAnalysis):
    """RunAnalysis + the NLS benchmark used as the convergence figures' reference line."""

    # Case-study-specific default number of x-points, used only when no jobs exist yet to
    # borrow the simulator/experimental data from (the __get_simulator_exp_data fallback path).
    _CS_NUM_X = {
        "Simple Linear": 5,
        "Simple Multimodal": 10,
        "ACN-Water": 10,
        "Muller x0": 25,
        "Muller y0": 25,
        "Yield-Loss": 10,
        "Large Linear": 25,
        "BOD Curve": 10,
        "Log Logistic": 10,
        "2D Log Logistic": 25,
    }

    def __init__(self, criteria_dict, project, mode, save_csv, exp_data=None, simulator=None):
        super().__init__(criteria_dict, project, mode, save_csv)
        assert isinstance(exp_data, Data) or exp_data is None, "exp_data must be type Data or None"
        assert simulator is None or hasattr(simulator, "bounds_theta_reg"), (
            "simulator must be a Simulator or None"
        )
        self.iter_param_data = []
        self.iter_sse_data = []
        self.iter_l2_norm = []
        self.iter_count = 0
        self.seed = 1
        # Placeholder that will be overwritten if None
        self.simulator = simulator
        self.exp_data = exp_data
        self.num_x = 10  # Default number of x to generate
        # Default to using noise; overwritten from the simulator/statepoint if available.
        self.with_noise = True

    def __ls_scipy_func(self, theta_guess, exp_data, simulator, with_noise=False):
        """Regression residual function for scipy.optimize.least_squares, also recording
        per-evaluation (theta, sse, scaled-L2-norm) trajectories for the results dataframe."""
        # Repeat the theta best array once for each x value
        # Need to repeat theta_best such that it can be evaluated at every x value in exp_data using simulator.evaluate_model
        t_guess_repeat = np.repeat(theta_guess.reshape(1, -1), exp_data.n_x, axis=0)
        # Add instance of Data class to theta_best
        theta_guess_data = Data(
            t_guess_repeat, exp_data.x_vals, None, None, None, None, None, None,
            simulator.bounds_theta_reg, simulator.bounds_x, 1,
        )
        # Calculate y values and sse for theta_best with/without noise
        if with_noise:
            theta_guess_data.y_vals = simulator.evaluate_model(
                theta_guess_data, simulator.noise_mean, simulator.noise_std, simulator.rng_set
            )
        else:
            theta_guess_data.y_vals = simulator.evaluate_model(
                theta_guess_data, simulator.noise_mean, 0, simulator.rng_set
            )

        error = exp_data.y_vals.flatten() - theta_guess_data.y_vals.flatten()

        # Append intermediate values to list
        self.iter_param_data.append(theta_guess)
        self.iter_sse_data.append(np.sum(error**2))

        # Create scaler to scale between 0 and 1
        scaler = MinMaxScaler()
        scaler.fit([self.simulator.bounds_theta_reg[0], self.simulator.bounds_theta_reg[1]])
        # Calculate scaled l2
        del_theta = scaler.transform(theta_guess.reshape(1, -1)) - scaler.transform(
            self.simulator.theta_true.reshape(1, -1)
        )
        theta_l2_norm = np.linalg.norm(del_theta, ord=2, axis=1) / np.sqrt(len(theta_guess))
        self.iter_l2_norm.append(theta_l2_norm.item())
        self.iter_count += 1

        return error

    def __get_simulator_exp_data(self):
        """Get the simulator/experimental data (and run-count / tolerance) that a BO job for
        this criteria_dict used, so the NLS benchmark is evaluated on the same problem. Falls
        back to auto-generating them (as emcal's pre-trim LS_Analysis did) if no jobs exist yet.
        """
        jobs = sorted(self.project.find_jobs(self.criteria_dict), key=lambda job: job._id)

        valid_files = [
            job.fn("BO_Results.gz") for job in jobs if os.path.exists(job.fn("BO_Results.gz"))
        ]
        if len(valid_files) > 0:
            smallest_file = min(valid_files, key=lambda x: os.path.getsize(x))
            smallest_file_index = valid_files.index(smallest_file)
            job = jobs[smallest_file_index]

            with open(job.fn("signac_statepoint.json"), "r") as json_file:
                sp_data = json.load(json_file)
            tot_runs_cs = sp_data["bo_run_tot"]
            ftol = sp_data["obj_tol"]
            if tot_runs_cs == 1:
                if sp_data["cs_name_val"] in [2, 3] and sp_data["bo_iter_tot"] == 75:
                    tot_runs_cs = 10
                else:
                    tot_runs_cs = 5

            results = load_gz(job.fn("BO_Results.gz"))
            exp_data = results[0].exp_data_class
            simulator = results[0].simulator_class
            if hasattr(simulator, "indeces_to_consider"):
                simulator.indices_to_consider = simulator.indeces_to_consider  # back-compat

        else:
            tot_runs_cs = 5
            simulator = make_case_study_simulator(
                get_case_study(self.criteria_dict["cs_name_val"]), 0, None, self.seed
            )

            cs_name_dict = get_cs_class_from_val(self.criteria_dict["cs_name_val"]).name
            self.num_x = self._CS_NUM_X[cs_name_dict]

            gen_meth_en_theta = GenMethod(2) if self.criteria_dict["cs_name_val"] in [2, 3, 10, 14] else GenMethod(1)
            x_vals = None

            noise_std_pct = 0.01
            self.noise_std_pct = noise_std_pct

            exp_data = simulator.generate_experimental_data(self.num_x, gen_meth_en_theta, x_vals, noise_std_pct)

            if not math.isclose(np.median(exp_data.y_vals), 0):
                noise_std = np.abs(np.median(exp_data.y_vals)) * noise_std_pct
            elif not math.isclose(np.mean(exp_data.y_vals), 0):
                noise_std = np.abs(np.mean(exp_data.y_vals)) * noise_std_pct
            else:
                noise_std = np.max(np.abs(exp_data.y_vals)) * noise_std_pct

            simulator.noise_std = noise_std
            ftol = 1e-7

        self.simulator = simulator
        self.exp_data = exp_data

        return simulator, exp_data, tot_runs_cs, ftol

    def least_squares_analysis(self, tot_runs=None, with_noise=False):
        """Run NLS regression on the case study's model, restarted ``tot_runs`` times from
        random theta samples (matching the problem BO was run against).

        Parameters
        ----------
        tot_runs: int or None, default None
            The number of NLS restarts. If None, inferred from the matching BO job
            (falls back to 5).
        with_noise: bool, default False
            Whether to evaluate the model with simulator noise.

        Returns
        -------
        pd.DataFrame
            Per-restart, per-iteration NLS trajectory (columns include "Run", "Iter",
            "Min Obj Act", "Min Obj Cum.", "Theta Min Obj Cum.", "l2 norm", etc. -- these are
            LS's own result columns, unrelated to the §7 GPBO results_df renames).
        """
        assert isinstance(tot_runs, int) or tot_runs is None, "tot_runs must be int or None"
        if isinstance(tot_runs, int):
            assert tot_runs > 0, "tot_runs must be > 0 if int"
        tot_runs_str = str(tot_runs) if tot_runs is not None else "cs_runs"
        cs_name_dict = {key: self.criteria_dict[key] for key in ["cs_name_val"]}
        noise_str = "_w_noise" if with_noise else "_wo_noise"
        ls_data_path = os.path.join(
            self.make_dir_name_from_criteria(cs_name_dict), "ls_" + tot_runs_str + noise_str + ".csv"
        )
        found_data1, ls_results = self.load_data(ls_data_path)

        if self.save_csv or not found_data1:
            simulator, exp_data, tot_runs_cs, ftol = self.__get_simulator_exp_data()

            num_restarts = tot_runs_cs if tot_runs is None else tot_runs
            len_x = exp_data.n_x

            rng_seed = simulator.sim_seed
            theta_guess = self.simulator.generate_parameter_samples(num_restarts, rng_seed)

            column_names = [
                "Run", "Iter", "Min Obj Act", "Theta Min Obj", "Min Obj Cum.",
                "Theta Min Obj Cum.", "MSE", "l2 norm", "jac evals", "Optimality",
                "Termination", "Run Time", "Max Evals",
            ]
            column_names_iter = [
                "Run", "Iter", "Min Obj Act", "Theta Min Obj", "Min Obj Cum.",
                "Theta Min Obj Cum.", "MSE", "l2 norm",
            ]
            ls_results = pd.DataFrame(columns=column_names)

            for i in range(num_restarts):
                time_start = time.time()
                Solution = optimize.least_squares(
                    self.__ls_scipy_func,
                    theta_guess[i],
                    jac="3-point",
                    bounds=simulator.bounds_theta_reg,
                    method="trf",
                    args=(self.exp_data, self.simulator, with_noise),
                    verbose=0,
                    ftol=ftol,
                )
                time_per_run = time.time() - time_start

                iter_list = np.array(range(self.iter_count)) + 1
                sse_list = np.array(self.iter_sse_data)
                l2_norm_list = self.iter_l2_norm
                param_list = self.iter_param_data

                ls_iter_res = [i + 1, iter_list, sse_list, param_list, None, None, sse_list / len_x, l2_norm_list]
                iter_df = pd.DataFrame([ls_iter_res], columns=column_names_iter)
                iter_df = iter_df.apply(lambda col: col.explode(), axis=0).reset_index(drop=True).copy(deep=True)

                iter_df["Theta Min Obj Cum."] = iter_df["Theta Min Obj"]
                iter_df["Min Obj Cum."] = np.minimum.accumulate(iter_df["Min Obj Act"])

                for j in range(len(iter_df)):
                    if j > 0 and iter_df["Min Obj Cum."].iloc[j] >= iter_df["Min Obj Cum."].iloc[j - 1]:
                        iter_df.at[j, "Theta Min Obj Cum."] = iter_df["Theta Min Obj Cum."].iloc[j - 1].copy()

                iter_df["Run Time"] = time_per_run
                iter_df["Max Evals"] = len(iter_list)
                iter_df["jac evals"] = Solution.njev
                iter_df["Termination"] = Solution.status
                iter_df["Optimality"] = Solution.optimality

                ls_results = pd.concat([ls_results.astype(iter_df.dtypes), iter_df], ignore_index=True)

                self.seed += 1
                self.iter_param_data = []
                self.iter_sse_data = []
                self.iter_l2_norm = []
                self.iter_count = 0

            ls_results = ls_results.reset_index(drop=True)

            if self.save_csv:
                self.save_data(ls_results, ls_data_path)
        elif found_data1:
            for col in ["Theta Min Obj", "Theta Min Obj Cum.", "l2 norm"]:
                try:
                    ls_results[col] = ls_results[col].apply(self.str_to_array_df_col)
                except Exception:
                    pass

        return ls_results
