"""Signac-free project handle for local paper-reproduction dry-runs.

A :class:`ProjectContext` iterates a *workspace directory* of job-folders (each holding a
``signac_statepoint.json`` plus the ``BO_Results.gz`` / ``BO_Results_GPs.gz`` an emcal run
produces) and presents the small subset of the signac ``Project``/``Job`` API that the
reconstituted multi-job analysis (:mod:`paper.repro_analysis`) actually uses:

* iteration over jobs,
* :meth:`find_jobs` (statepoint-criteria filter),
* :meth:`open_job` (by id),
* :meth:`fn` (workspace-root path join).

Each yielded job is an ``emcal.analysis.JobContext`` (already signac-free: ``.fn`` / ``.sp`` /
``.statepoint()``), with a ``._id`` alias added for the reconstituted code's ``job._id`` sort key.

This lets the local dry-run + figure development run with **no signac dependency**. signac is
introduced only for the CRC cluster-orchestration stage (Phase 9.5); the analysis/plotting layer
stays signac-agnostic because both a real signac project and this ProjectContext expose the same
tiny interface.
"""
import json
import os

from emcal.analysis import JobContext


class ProjectContext:
    """A signac-free stand-in for a signac ``Project`` over a workspace of job-folders."""

    def __init__(self, workspace_dir):
        self.workspace_dir = str(workspace_dir)
        self._jobs = self._scan()

    def _scan(self):
        """Discover job-folders (those containing a signac_statepoint.json)."""
        jobs = {}
        for name in sorted(os.listdir(self.workspace_dir)):
            job_dir = os.path.join(self.workspace_dir, name)
            sp_file = os.path.join(job_dir, "signac_statepoint.json")
            if os.path.isdir(job_dir) and os.path.exists(sp_file):
                with open(sp_file) as f:
                    statepoint = json.load(f)
                job = JobContext(job_dir, statepoint, job_id=name)
                job._id = name  # signac-compat alias for the reconstituted sort key
                jobs[name] = job
        return jobs

    def __iter__(self):
        return iter(self._jobs.values())

    def __len__(self):
        return len(self._jobs)

    def find_jobs(self, criteria_dict=None):
        """Jobs whose statepoint contains every key:value in ``criteria_dict`` (all if None)."""
        criteria = criteria_dict or {}
        return [
            job for job in self._jobs.values()
            if all(job.sp.get(key) == value for key, value in criteria.items())
        ]

    def open_job(self, id=None):
        """Return the job with the given id (folder name)."""
        return self._jobs[id]

    def fn(self, name=""):
        """Path within the workspace root (mirrors signac ``Project.fn``)."""
        return os.path.join(self.workspace_dir, name)
