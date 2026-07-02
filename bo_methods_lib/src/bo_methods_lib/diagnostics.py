"""GP-diagnostics API: fit a GP emulator on your sampled data and examine its quality
BEFORE running Bayesian optimization.

DRAFT / first cut -- the report contents and API shape are meant to be refined. Built on
the redesigned emulator API (build_gp_emulator -> split_train_test -> fit -> predict).

Typical use (after generating experimental + simulation data, as in the examples)::

    from bo_methods_lib import diagnostics
    emu = diagnostics.fit_gp(method, simulator, exp_data, sim_data, sim_sse_data, config)
    report = diagnostics.gp_fit_report(emu)
    print(report)
    diagnostics.plot_gp_parity(emu)      # predicted vs. actual on held-out data
"""
from dataclasses import dataclass, field

import numpy as np

from .emulators import build_gp_emulator


@dataclass
class GPFitReport:
    """Held-out fit quality + trained hyperparameters for a GP emulator."""

    n_train: int
    n_test: int
    r2: float          # coefficient of determination on the held-out test set
    rmse: float        # root-mean-square error on the held-out test set
    mape: float        # mean absolute percentage error (%) on the held-out test set
    hyperparameters: list = field(default_factory=list)

    def __str__(self):
        return (
            "GP fit report (held-out test set)\n"
            f"  train / test points : {self.n_train} / {self.n_test}\n"
            f"  R^2                  : {self.r2:.4f}\n"
            f"  RMSE                 : {self.rmse:.6g}\n"
            f"  MAPE                 : {self.mape:.2f}%\n"
            f"  hyperparameters      : {self.hyperparameters}"
        )


def fit_gp(
    method,
    simulator,
    exp_data,
    sim_data,
    sim_sse_data,
    config,
    val_data=None,
    val_sse_data=None,
    sep_fact=0.8,
    shuffle_seed=None,
):
    """
    Build and train the GP emulator for `method` on your sampled data, holding out a test set.

    Parameters mirror what the examples build before constructing a GPBODriver. `sep_fact`
    is the fraction used for TRAINING (default 0.8 -> 20% held out for evaluation), so this
    is deliberately different from a full-data BO run (config.sep_fact).

    Returns
    -------
    GPEmulator (ObjectiveGP or EmulatorGP)
        A fitted emulator with train/test data populated (ready for gp_fit_report /
        plot_gp_parity / predict).
    """
    emulator = build_gp_emulator(
        method,
        sim_data,
        sim_sse_data,
        val_data,
        val_sse_data,
        config.kernel,
        config.lenscl,
        config.outputscl,
        config.retrain_GP,
        config.seed,
        config.normalize,
        simulator.noise_std,
        exp_data.n_x,
    )
    # The train/test split is driven by the source data's sep_fact (not the argument to
    # split_train_test); set it here so a held-out test set exists even if the data was
    # built for a full-data BO run (sep_fact = 1.0).
    emulator.gp_sim_data.sep_fact = sep_fact
    emulator.split_train_test(sep_fact, shuffle_seed)
    emulator.fit()
    return emulator


def _test_pred_actual(emulator):
    """(predicted mean, actual target) on the emulator's held-out test set."""
    gp_mean, _ = emulator.predict(target="test")
    actual = np.asarray(emulator.test_data.y_vals, dtype=float).ravel()
    pred = np.asarray(gp_mean, dtype=float).ravel()
    return pred, actual


def gp_fit_report(emulator):
    """
    Compute held-out fit metrics (R^2 / RMSE / MAPE) + report the trained hyperparameters.

    `emulator` must be fitted with a non-trivial test split (see fit_gp with sep_fact < 1).
    """
    pred, actual = _test_pred_actual(emulator)
    assert len(actual) > 0, "no test data -- fit with sep_fact < 1 to hold out a test set"

    resid = pred - actual
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(resid**2)))
    nonzero = actual != 0
    mape = (
        float(np.mean(np.abs(resid[nonzero] / actual[nonzero])) * 100.0)
        if np.any(nonzero)
        else float("nan")
    )
    hyper = getattr(emulator, "trained_hyperparams", None)
    hyper = list(hyper) if hyper is not None else []
    return GPFitReport(
        n_train=len(np.asarray(emulator.train_data.y_vals).ravel()),
        n_test=len(actual),
        r2=r2,
        rmse=rmse,
        mape=mape,
        hyperparameters=hyper,
    )


def plot_gp_parity(emulator, ax=None):
    """
    Parity plot (GP-predicted vs. actual) on the held-out test set. Returns the Axes.

    Points on the y = x line indicate a well-calibrated GP mean.
    """
    import matplotlib.pyplot as plt  # lazy: plotting is optional

    pred, actual = _test_pred_actual(emulator)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(actual, pred, s=20, alpha=0.7, label="test points")
    lo = float(min(actual.min(), pred.min()))
    hi = float(max(actual.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
    ax.set_xlabel("actual")
    ax.set_ylabel("GP predicted")
    ax.set_title("GP parity (held-out test set)")
    ax.legend()
    return ax
