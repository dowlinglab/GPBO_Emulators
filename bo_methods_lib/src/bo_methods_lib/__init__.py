"""bo_methods_lib — Gaussian-process Bayesian optimization for nonlinear model calibration.

Public API for the core algorithm (signac-free). The analysis/plotting modules
(``analyze_data``, ``GPBO_Classes_plotters``) are intentionally NOT imported here
because they currently depend on signac; import them explicitly if needed (and see
the ``analysis`` optional dependency group). They will be decoupled in a later phase.
"""

from .GPBO_Classes_New import (
    # enums
    Method_name_enum,
    Kernel_enum,
    Gen_meth_enum,
    Obj_enum,
    Ep_enum,
    # core classes
    GPBO_Methods,
    CaseStudyParameters,
    Simulator,
    Data,
    GP_Emulator,
    Type_1_GP_Emulator,
    Type_2_GP_Emulator,
    Expected_Improvement,
    Exploration_Bias,
    BO_Results,
    GPBO_Driver,
)

from .GPBO_Class_fxns import (
    simulator_helper_test_fxns,
    get_cs_class_from_val,
)

try:  # populated by versioningit at build/install time
    from ._version import __version__
except Exception:  # editable/source checkout without a built version file
    __version__ = "0.0.0+unknown"

__all__ = [
    "Method_name_enum",
    "Kernel_enum",
    "Gen_meth_enum",
    "Obj_enum",
    "Ep_enum",
    "GPBO_Methods",
    "CaseStudyParameters",
    "Simulator",
    "Data",
    "GP_Emulator",
    "Type_1_GP_Emulator",
    "Type_2_GP_Emulator",
    "Expected_Improvement",
    "Exploration_Bias",
    "BO_Results",
    "GPBO_Driver",
    "simulator_helper_test_fxns",
    "get_cs_class_from_val",
    "__version__",
]
