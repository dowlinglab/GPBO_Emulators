# bo_methods_lib

Gaussian-process Bayesian optimization (GPBO) methods for nonlinear model calibration —
the library accompanying Carlozo, Wang & Dowling, *"Bayesian Optimization Methods for
Nonlinear Model Calibration"* (Ind. Eng. Chem. Res. 2025).

> Packaging refactor in progress — see `../refactor_notes.md`.

## Install (development)

```bash
pip install -e ".[gpflow,sparsegrid,muller,dev]"
```

The core algorithm currently requires the `gpflow` and `sparsegrid` extras; the Müller
case studies also need `muller` (plus an `ipopt` solver on PATH). See
`devtools/conda-envs/gpbo-dev-SETUP.md` for the validated environment.

## Quick start

```python
import bo_methods_lib as bml
sim = bml.simulator_helper_test_fxns(1, 0, None, 1)   # CS1: Simple Linear
# ... build Data / GPBO_Methods / CaseStudyParameters / GPBO_Driver, then:
# driver.run_bo_restarts(job=None)
```
