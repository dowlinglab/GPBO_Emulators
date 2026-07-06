"""Reconstituted multi-job / cross-method analysis for paper reproduction.

Extracted from emcal pre-trim commit 31184f4 (post-rename API), with the §7 results_df
column names applied so it reads the current emcal get_run_dataframe output, re-based onto
the shipped emcal.analysis.RunAnalysis. Re-adds ONLY the multi-job aggregation methods emcal
dropped (the per-run methods + str_to_array_df_col + get_run_dataframe + load_data are
INHERITED from RunAnalysis, deliberately NOT re-added here so we keep emcal's current versions).

NOT part of the installed emcal package. Requires a signac project (self.project).
"""
import os
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from emcal.analysis import RunAnalysis, load_gz
from emcal.case_studies import get_cs_class_from_val


class ReproAnalysis(RunAnalysis):
    """RunAnalysis + the multi-job aggregation methods used by the paper comparison figures."""

    def __init__(self, criteria_dict, project, mode, save_csv):
        super().__init__(criteria_dict, project, mode, save_csv)
        # emcal's RunAnalysis dropped ``study_results_dir`` in the Phase-8.3 dead-code pass
        # (unused by the trimmed per-run methods). The multi-job save-path methods below
        # (get_best_data / get_median_data / get_mean_data) still need it, so re-establish it
        # here via the inherited make_dir_name_from_criteria.
        self.study_results_dir = self.make_dir_name_from_criteria(self.criteria_dict)

    def get_jobs_from_criteria(self, criteria_dict=None):
        """
        Gets a pointer of all jobs
        Parameters
        ----------
        criteria_dict: dict or None, default None
            Dictionary to determine which jobs to analyze. If none, defaults to class value

        Returns
        -------
        jobs: list(siganc.job.Job)
            A list of jobs from Signac that fit criteria dict
        """
        criteria_dict = self.criteria_dict if criteria_dict == None else criteria_dict
        # Find all jobs of a certain cs and method type for the criteria in order of job id
        jobs = sorted(self.project.find_jobs(criteria_dict), key=lambda job: job._id)
        jobs = [job for job in jobs if os.path.exists(job.fn("BO_Results.gz"))]

        return jobs

    def get_df_all_jobs(self, criteria_dict=None, save_csv=False):
        """
        Creates a dataframe of all information for a given experiment

        Parameters
        ----------
        criteria_dict: dict or None, default None
            Dictionary to determine which jobs to analyze. If none defaults to class value
        save_csv: bool, default False
            Whether to save csvs
        Returns
        -------
        df_all_jobs: pd.DataFrame
            A dataframe of the all of the data for the given dictionary
        job_list: list(siganc.job.Job)
            Jobs from Signac that fit criteria dict for the methods in meth_name_val_list
        theta_true_data_w_bnds: tuple(dict, np.ndarray)
            Tuple of a dictionary of true parameter values and bounds for the parameters

        Raises
        ------
        AssertionError
            If job BO.Results.gz file does not exist
            If save_csv is not a boolean
            If criteria_dict is not a dictionary or None

        Notes
        -----
        If criteria_dict is None, the class value is used

        """
        assert isinstance(save_csv, bool), "save_csv must be a boolean"
        assert (
            isinstance(criteria_dict, dict) or criteria_dict is None
        ), "criteria_dict must be a dictionary or None"
        # Intialize dataframe and job list for all jobs in criteria_dict
        df_all_jobs = pd.DataFrame()
        job_list = []

        # Find all jobs of a certain cs and method type for the criteria in order of job id
        if criteria_dict == None:
            jobs = self.get_jobs_from_criteria(self.criteria_dict)
        else:
            jobs = self.get_jobs_from_criteria(criteria_dict)
        theta_true_data = None

        # Loop over each job
        for job in jobs:
            assert os.path.exists(job.fn("BO_Results.gz")), "File must exist!"
            # Add job to job list and set data_file
            job_list += [job]
            data_file = job.fn("BO_Results.gz")

            # # #See if result data exists, if so add it to df
            tab_data_path = os.path.join(job.fn("analysis_data"), "tabulated_data.csv")
            tab_param_path = os.path.join(
                job.fn("analysis_data"), "true_param_data.json"
            )
            tab_bnds_path = os.path.join(job.fn("analysis_data"), "true_bnds_data.pkl")
            found_data1, df_job = self.load_data(tab_data_path)
            found_data2, theta_true_data = self.load_data(tab_param_path)
            found_data3, theta_bnds_data = self.load_data(tab_bnds_path)
            # If results don't exist or we are overwriting our csvs, create them
            if save_csv or not found_data1 or not found_data2 or not found_data3:
                df_job, theta_true_data_w_bnds = self.get_run_dataframe(
                    job, save_csv
                )
                # Change all Theta columns to arrays
                df_job["theta_at_acq"] = df_job["theta_at_acq"].to_numpy()
                df_job["theta_at_min"] = df_job["theta_at_min"].to_numpy()
                df_job["theta_best_gp"] = df_job["theta_best_gp"].to_numpy()
                df_job["theta_best_actual"] = df_job["theta_best_actual"].to_numpy()
                df_job["theta_best_at_acq"] = df_job["theta_best_at_acq"].to_numpy()

            elif found_data1:
                # Apply parsing to relevant columns
                columns_to_convert = [
                    "theta_at_acq",
                    "theta_at_min",
                    "theta_best_gp",
                    "theta_best_actual",
                    "theta_best_at_acq",
                ]
                for col in columns_to_convert:
                    df_job[col] = df_job[col].apply(self.str_to_array_df_col)

                # Add cs name data to the dataframe
                df_job["cs_name_val"] = job.sp.cs_name_val
                df_job["cs_name"] = get_cs_class_from_val(job.sp.cs_name_val).name

            theta_true_data_w_bnds = (theta_true_data, theta_bnds_data)
            # Add job dataframe to dataframe of all jobs
            df_all_jobs = pd.concat([df_all_jobs, df_job], ignore_index=False)

        # Reset index on df_all_jobs after adding all rows
        df_all_jobs = df_all_jobs.reset_index(drop=True)

        # Recover theta_true from the saved BO_Results when we don't already have it (i.e. no
        # cached analysis_data/true_param_data.json). NOTE: the condition was inverted in the
        # original (`is not None`), which only worked because the paper workflow always had the
        # cache pre-populated; on a fresh run (no cache) theta_true_data is None and must be
        # recovered here, else get_best_data's L2-norm step gets (None, bounds).
        if theta_true_data is None:
            results = load_gz(data_file)
            theta_true = results[0].simulator_class.theta_true
            theta_true_names = results[0].simulator_class.theta_true_names
            theta_true_bnds = results[0].simulator_class.bounds_theta_reg
            theta_true_data = dict(zip(theta_true_names, theta_true))
            theta_true_data_w_bnds = (theta_true_data, theta_true_bnds)

        return df_all_jobs, job_list, theta_true_data_w_bnds

    def get_best_all_runs(self, criteria_dict=None):
        """
        Gets the best (as described from self.mode) performing data for each method in the criteria dict

        Returns
        -------
        df_best: pd.DataFrame, The best data for each method
        job_list_best: list, a list of jobs from Signac corresponding to the ones in df_best
        """
        if self.mode == "act":
            obj_col = "best_sse_actual"
        elif self.mode == "acq":
            obj_col = "best_sse_at_acq"
        elif self.mode == "gp":
            obj_col = "best_sse_gp"
        # Get data from Criteria dict if you need it
        df, jobs, theta_true_data_w_bnds = self.get_df_all_jobs(criteria_dict)
        # data_best_path = os.path.join(self.study_results_dir, "best_run_results.csv")
        # data_exists, df_best = self.load_data(data_best_path)
        # if not data_exists or self.save_csv:
        # Start by sorting pd dataframe by lowest obj func value overall, then by BO Iter and Run Number
        df_sorted = df.sort_values(
            by=[
                obj_col,
                "bo_iter",
                "run_number",
            ],
            ascending=True,
        )
        # Then take only the 1st instance for each method, case and run
        df_best = df_sorted.drop_duplicates(
            subset=["method", "run_number"], keep="first"
        ).copy()
        # Calculate the L2 norm of the best runs
        df_best = self.__calc_l2_norm(df_best, theta_true_data_w_bnds)
        # Sort df_best
        df_best = self.sort_by_meth(df_best)

        # Get list of best jobs
        job_list_best = self.__get_job_list(df_best)

        # Put in a csv file in a directory based on the job
        # if self.save_csv:
        #     self.save_data(df_best, data_best_path)

        return df_best, job_list_best

    def get_best_data(self):
        """
        Gets the best (as described from self.mode) performing data for each method in the criteria dict

        Returns
        -------
        df_best: pd.DataFrame
            The best data for each method
        job_list_best: list(signac.job.Job)
            Alist of jobs from Signac corresponding to the ones in df_best
        """
        if self.mode == "act":
            obj_col = "best_sse_actual"
        elif self.mode == "acq":
            obj_col = "best_sse_at_acq"
        elif self.mode == "gp":
            obj_col = "best_sse_gp"
        # Get data from Criteria dict if you need it
        df, jobs, theta_true_data_w_bnds = self.get_df_all_jobs()
        data_best_path = os.path.join(self.study_results_dir, "best_results.csv")
        data_exists, df_best = self.load_data(data_best_path)
        if not data_exists or self.save_csv:
            # Start by sorting pd dataframe by lowest obj func value overall
            df_sorted = df.sort_values(by=[obj_col, "bo_iter"], ascending=True)
            # Then take only the 1st instance for each method
            df_best = df_sorted.drop_duplicates(subset="method", keep="first").copy()
            # Calculate the L2 norm of the best runs
            df_best = self.__calc_l2_norm(df_best, theta_true_data_w_bnds)
            # Sort df_best
            df_best = self.sort_by_meth(df_best)

        # Get list of best jobs
        job_list_best = self.__get_job_list(df_best)

        # Put in a csv file in a directory based on the job
        if self.save_csv:
            self.save_data(df_best, data_best_path)

        return df_best, job_list_best

    def get_median_data(self):
        """
        Gets the median (as described from self.mode) performing data for each method in the criteria dict

        Returns
        -------
        df_median: pd.DataFrame
            The median data for each method
        job_list_med: list(signac.job.Job)
            A list of jobs from Signac corresponding to the ones in df_median
        """
        if self.mode == "act":
            obj_col = "sse_actual"
        elif self.mode == "acq":
            obj_col = "sse_at_acq"
        elif self.mode == "gp":
            obj_col = "sse_gp"
        # Get data from Criteria dict if you need it
        df, jobs, theta_true_data_w_bnds = self.get_df_all_jobs()
        data_path = os.path.join(self.study_results_dir, "median_results.csv")
        data_exists, df_median = self.load_data(data_path)
        if not data_exists or self.save_csv:
            # Initialize df for median values
            df_median = pd.DataFrame()
            # Loop over all methods
            for meth in df["method"].unique():
                # Create a new dataframe w/ just the data for one method in it
                df_meth = df[df["method"] == meth]
                # Add the row corresponding to the median value of SSE to the list
                if isinstance(df_meth[obj_col].iloc[0], np.ndarray):
                    median_sse = df_meth[obj_col].quantile(interpolation="nearest")[0]
                else:
                    median_sse = df_meth[obj_col].quantile(interpolation="nearest")
                # Ensure that only one values is used if there are multiple
                med_df = pd.DataFrame(
                    [df_meth[df_meth[obj_col] == median_sse].iloc[0]],
                    columns=df_meth.columns,
                )
                # Add df to median
                df_median = pd.concat([df_median, med_df])
            # Calculate the L2 Norm for the median values
            df_median = self.__calc_l2_norm(df_median, theta_true_data_w_bnds)
            # Sort df
            df_median = self.sort_by_meth(df_median)

        # Get list of best jobs
        job_list_med = self.__get_job_list(df_median)

        # Put in a csv file in a directory based on the job
        if self.save_csv:
            self.save_data(df_median, data_path)

        return df_median, job_list_med

    def get_mean_data(self):
        """
        Gets the mean (as described from self.mode) performing data for each method in the criteria dict

        Returns
        -------
        df_mean: pd.DataFrame
            The mean data for each method
        job_list_mean: list(signac.job.Job)
            A list of jobs from Signac corresponding to the ones in df_mean
        """
        if self.mode == "act":
            obj_col = "sse_actual"
        elif self.mode == "acq":
            obj_col = "sse_at_acq"
        elif self.mode == "gp":
            obj_col = "sse_gp"
        # Get data from Criteria dict if you need it
        df, jobs, theta_true_data_w_bnds = self.get_df_all_jobs()
        data_path = os.path.join(self.study_results_dir, "mean_results.csv")
        data_exists, df_mean = self.load_data(data_path)
        if not data_exists or self.save_csv:
            # Initialize df for median values
            df_mean = pd.DataFrame()
            # Loop over all methods
            for meth in df["method"].unique():
                # Get dataframe of data for just one method
                df_meth = df[df["method"] == meth]
                # Add find the true mean of the data
                if isinstance(df_meth[obj_col].iloc[0], np.ndarray):
                    df_true_mean = df_meth[obj_col].mean()[0]
                else:
                    df_true_mean = df_meth[obj_col].mean()
                # Find point closest to true mean
                df_closest_to_mean = df_meth.iloc[
                    (df_meth[obj_col] - df_true_mean).abs().argsort()[:1]
                ]
                # Add closest point to mean to df
                df_mean = pd.concat([df_mean, df_closest_to_mean])
            # Calculate the L2 Norm for the mean values
            df_mean = self.__calc_l2_norm(df_mean, theta_true_data_w_bnds)
            # Sort df
            df_mean = self.sort_by_meth(df_mean)

        # Get list of best jobs
        job_list_mean = self.__get_job_list(df_mean)

        # Put in a csv file in a directory based on the job
        if self.save_csv:
            self.save_data(df_mean, data_path)

        return df_mean, job_list_mean

    def __get_job_list(self, df_data):
        """
        Helper function to pull best jobs from a dataframe

        Parameters
        ----------
        df_data: pd.DataFrame, The dataframe to pull the best jobs from

        Returns
        -------
        job_list: list(signac.job.Job)
            A list of jobs from Signac corresponding to the ones in df_data
        """
        assert isinstance(df_data, pd.DataFrame), "df_data must be a pd.DataFrame"
        assert "job_id" in df_data.columns, "Job ID must be in the columns of df_data"
        # Get list of best jobs
        job_list = []
        job_id_list = list(df_data["job_id"])
        for job_id in job_id_list:
            job = self.project.open_job(id=job_id)
            if job:
                job_list.append(job)
        return job_list

    def sort_by_meth(self, df_data):
        """
        Sorts a dataframe by the method used

        Parameters
        ----------
        df_data: pd.DataFrame
            The dataframe to sort

        Returns
        -------
        df_data: pd.DataFrame
            The sorted dataframe

        Raises
        ------
        AssertionError
            If df_data is not a pd.DataFrame
            If "method" is not in the columns of df_data
        """
        assert isinstance(df_data, pd.DataFrame), "df_data must be a pd.DataFrame"
        assert (
            "method" in df_data.columns
        ), "Job ID must be in the columns of df_data"
        # Put rows in order of method
        order = [
            "Conventional",
            "Log Conventional",
            "Independence",
            "Log Independence",
            "Sparse Grid",
            "Monte Carlo",
            "E[SSE]",
        ]
        # Reindex the DataFrame with the specified row order
        df_data["method"] = pd.Categorical(
            df_data["method"], categories=order, ordered=True
        )
        # Sort the DataFrame based on the categorical order
        df_data = df_data.sort_values(by="method")
        return df_data

    def __calc_l2_norm(self, df_data, theta_true_data):
        """
        Calculates the L2 norm of the theta values in a dataframe

        Parameters
        ----------
        df_data: pd.DataFrame
            The dataframe to calculate the L2 norm for
        theta_true: tuple(dict, np.ndarray)
            Tuple of a dictionary of true parameter values and bounds for the parameters

        Returns
        -------
        df_data: pd.DataFrame
            The dataframe with the L2 norm values added
        """
        # Calculate the difference between the true values and the GP best values in the dataframe for each parameter
        theta_min_obj = np.vstack(df_data["theta_at_min"])
        theta_true_dict, theta_bounds = theta_true_data
        theta_true = np.array(list(theta_true_dict.values()), dtype=np.float64)
        # Create scaler to scale values between 0 and 1 based on the bounds
        scaler = MinMaxScaler()
        scaler.fit([theta_bounds[0], theta_bounds[1]])
        # Calculate change in scaled theta for each row in theta_min_obj
        del_theta = scaler.transform(theta_min_obj) - scaler.transform(
            theta_true.reshape(1, -1)
        )
        theta_L2_norm = np.linalg.norm(del_theta, ord=2, axis=1)
        # Normalize scaled L2 norm values by number of dimensions
        num_theta_dims = theta_bounds.shape[1]
        normalized_L2_norms = theta_L2_norm / np.sqrt(num_theta_dims)

        df_data["L2 Norm Theta"] = normalized_L2_norms

        return df_data

