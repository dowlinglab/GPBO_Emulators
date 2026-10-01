"""Map a 1-based HPC array-job task ID to a (case_study, method) config pair.

This is the single source of truth a cluster array-job script needs to turn
``$SGE_TASK_ID`` (UGE) / ``$SLURM_ARRAY_TASK_ID`` (Slurm) into one ``paper.sweep --single
CS METHOD`` invocation. It mirrors :data:`paper.sweep.CASE_STUDIES` x
:data:`paper.sweep.METHODS` exactly (same iteration order :func:`paper.sweep.run_sweep`
uses), so the array size and the sweep grid can never drift apart -- there is deliberately
no second, hand-maintained copy of the grid in a shell script.

CLI
---
::

    python -m paper.array_task N        # prints "CS METHOD" for 1-based task N
    python -m paper.array_task --count  # prints the grid size (77), for `qsub -t 1-$(...)`
"""
import sys

from paper.sweep import CASE_STUDIES, METHODS


def grid():
    """The full (case_study, method) grid, in the same order paper.sweep uses."""
    return [(cs, m) for cs in CASE_STUDIES for m in METHODS]


def task_to_config(task_id):
    """1-based array task ID -> (case_study, method). Raises ValueError if out of range."""
    configs = grid()
    if not (1 <= task_id <= len(configs)):
        raise ValueError(
            "task_id {} out of range: grid has {} configs (1..{})".format(
                task_id, len(configs), len(configs)
            )
        )
    return configs[task_id - 1]


def config_to_task(cs_val, method_val):
    """Inverse of task_to_config -- (case_study, method) -> 1-based array task ID.

    Mainly for documentation/debugging (e.g. "which task ID do I resubmit for cs10_m4?").
    """
    return grid().index((cs_val, method_val)) + 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m paper.array_task N | --count")
    if argv[0] in ("-c", "--count"):
        print(len(grid()))
        return 0
    task_id = int(argv[0])
    cs_val, method_val = task_to_config(task_id)
    print("{} {}".format(cs_val, method_val))
    return 0


if __name__ == "__main__":
    sys.exit(main())
