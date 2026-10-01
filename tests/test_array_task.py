"""Tests for paper.array_task (1-based array-job task ID <-> (case_study, method))."""
import subprocess
import sys

import pytest

from paper import array_task
from paper.sweep import CASE_STUDIES, METHODS


def test_grid_matches_sweep_grid():
    g = array_task.grid()
    assert len(g) == len(CASE_STUDIES) * len(METHODS) == 77
    assert g == [(cs, m) for cs in CASE_STUDIES for m in METHODS]


def test_task_to_config_is_1_indexed_and_bijective():
    g = array_task.grid()
    seen = set()
    for task_id in range(1, len(g) + 1):
        cfg = array_task.task_to_config(task_id)
        assert cfg == g[task_id - 1]
        assert cfg not in seen  # bijective: every task maps to a distinct config
        seen.add(cfg)
    assert len(seen) == len(g)


def test_task_to_config_rejects_out_of_range():
    with pytest.raises(ValueError):
        array_task.task_to_config(0)
    with pytest.raises(ValueError):
        array_task.task_to_config(78)


def test_config_to_task_is_the_inverse():
    for task_id in (1, 25, 28, 53, 77):
        cs_val, method_val = array_task.task_to_config(task_id)
        assert array_task.config_to_task(cs_val, method_val) == task_id


def test_known_remaining_configs_map_to_expected_task_ids():
    """Pins the task IDs used in crc/README.md's worked "resubmit just these 3" example --
    if the grid ever changes, this test (not hand arithmetic in a doc) is what breaks."""
    assert array_task.config_to_task(10, 4) == 25
    assert array_task.config_to_task(10, 7) == 28
    assert array_task.config_to_task(14, 4) == 53


def test_cli_prints_cs_and_method(capsys):
    array_task.main(["25"])
    out = capsys.readouterr().out.strip()
    assert out == "10 4"


def test_cli_count(capsys):
    array_task.main(["--count"])
    out = capsys.readouterr().out.strip()
    assert out == "77"


def test_cli_subprocess_smoke():
    """One real subprocess invocation (as a qsub script would call it), end to end."""
    result = subprocess.run(
        [sys.executable, "-m", "paper.array_task", "1"],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "1 1"
