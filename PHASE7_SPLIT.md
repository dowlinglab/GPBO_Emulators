# Phase 7 — Clean-slate package repo: split manifest & execution plan

**Status:** PREP ONLY (written 2026-07-02). Nothing has been moved or copied. The actual
repo creation, moving the paper code, and the decisions below need user input (tomorrow).

Goal (from the plan): when the branch installs, imports, examples run, and tests pass,
copy the **package** tree into a fresh directory, `git init`, single initial commit — no
history, no `workspace/`, no result blobs. **This repo (`GPBO_Emulators`) stays untouched
as the full-history archive.**

---

## Bucket A — PACKAGE (copy into the new clean-slate repo)

Everything under `bo_methods_lib/` becomes the **root** of the new repo:

| Path (now) | New repo path | Notes |
|---|---|---|
| `bo_methods_lib/src/bo_methods_lib/` | `src/bo_methods_lib/` | the library |
| `bo_methods_lib/examples/` | `examples/` | 11 case studies + user-model + real-calib + diagnostics + analyze |
| `bo_methods_lib/tests/` | `tests/` | 73 fast + slow unit tests |
| `bo_methods_lib/devtools/` | `devtools/` | golden/analysis verifiers + baselines + conda-envs (maintainer tooling) |
| `bo_methods_lib/pyproject.toml` | `pyproject.toml` | single source of truth |
| `bo_methods_lib/README.md` | `README.md` | package README |
| `bo_methods_lib/LICENSE` | `LICENSE` | MIT |
| `.github/workflows/CI.yml` | `.github/workflows/CI.yml` | **EDIT REQUIRED** (see gotchas) |

New files the clean repo needs (do not exist yet): `.gitignore`, `.gitattributes`
(package-appropriate; see gotchas re: LFS), optionally `CHANGELOG.md`.

## Bucket B — PAPER reproduction (signac + CRC; NOT installed)

These depend on the installed `bo_methods_lib` **and** signac + a populated `workspace/`
(multi-GB, on Google Drive). They are the paper's sweep/figure pipeline. **Decision needed:
do these go into the new repo under `paper/` (non-installed), or stay only in this archive?**

| Path | Kind | Imports |
|---|---|---|
| `make_full_results.py`, `make_bar_charts.py`, `make_line_plots.py`, `make_1obj_hms.py`, `make_1meth_hms.py`, `make_movies_from_hms.py`, `make_muly0_hist.py`, `make_cond_num_data.py` | figure/analysis scripts | `bo_methods_lib` (+ `signac`, except `make_muly0_hist.py`) |
| `make_least_squares_data.py` | **LS/DFO benchmark builder** | `bo_methods_lib` + `signac` — **couples to the deferred §7 column renames** |
| `init_gpborand.py`, `init_gpbo_nonoise.py` | signac project init | `bo_methods_lib` + `signac` |
| `GPBO_rand/`, `GPBO_nonoise/` | signac project dirs (`.signac`, `project_*.py`, CRC `templates/`, `signac_project_document.json`) | signac |
| `submit_job`, `submit_job_long` | CRC cluster submission | — |
| `signac_project_document.json` | signac project doc | — |
| `gpbo-emul.yml` | CRC-prefixed conda env | — |

If moved to the new repo `paper/`: they still `import bo_methods_lib` (works once the
package is installed with `[gpflow,sparsegrid,muller,analysis]`); their signac/workspace
needs are documented as external. They are **not** part of the wheel and **not** covered by
CI. If kept archive-only: the new repo has no `paper/` and the archive remains the sole home
of the reproduction pipeline (matches the original plan wording).

## Bucket C — ARCHIVE-ONLY (stays here, copied nowhere)

- `workspace/` result blobs (not in this checkout; Google Drive) — never copied.
- Refactor working docs: `refactor_notes.md`, `naming_review.md`, `design_proposals.md`,
  and this `PHASE7_SPLIT.md`. (History/rationale; not needed in the distributed package.
  Consider distilling `refactor_notes.md`'s "remaining work" into the new repo's issue
  tracker instead of copying.)
- Top-level `README.md` (the research/archive README).
- `.claude/`.

---

## Execution steps (when greenlit)

1. **Finish the coupled refactors first, on this branch, gated** (recommended order):
   - §7 DataFrame column renames (currently DEFERRED — see `refactor_notes.md`). Do them
     here so the package + `paper/` benchmark builders are renamed in lockstep and can be
     validated against a live signac run before the split.
   - GPPrediction C-part-2 (end internal mutation) — its own gated increment.
   - Regenerate `devtools/baselines/*` after any numeric-neutral rename (column SETS change).
2. Green gate: `pip install -e .[gpflow,dev]`, `pytest` (fast+slow), golden 77/77, net.
3. Create the new repo: copy Bucket A (and Bucket B → `paper/` if chosen) into a fresh dir;
   `git init`; add `.gitignore`/`.gitattributes`; single initial commit.
4. Verify in a clean venv: `pip install .[gpflow,sparsegrid]`, `import bo_methods_lib`, run
   one example, `pytest -m "not slow"`.
5. Build a wheel (`python -m build`), install into a fresh venv, import + run one example.

## Gotchas (must-handle during the split)

- **CI `working-directory`.** `.github/workflows/CI.yml` currently uses
  `working-directory: bo_methods_lib` because the package is nested here. In the new repo
  `bo_methods_lib/` IS the root, so change `working-directory` to `.` (or drop the
  `defaults.run.working-directory` block) and adjust any `-e .` paths accordingly.
- **versioningit.** The build backend derives the version from git tags/history. A
  single-commit repo yields `0.0.0+…`; tag an initial release (e.g. `v0.1.0`) right after
  the first commit, or the wheel version will be a dev placeholder.
- **LFS.** This archive is a Git-LFS repo (post-commit hook warns about it). The clean
  package repo should NOT inherit LFS unless it genuinely ships large binaries — start with
  a plain `.gitattributes` (no LFS filters) and a `.gitignore` covering
  `__pycache__/`, `*.pyc`, `.pytest_cache/`, build artifacts, `*.egg-info/`.
- **Paper `import` paths.** Bucket-B scripts use `import bo_methods_lib` (top-level), so no
  path edits are needed if the package is pip-installed; but any `from ..bo_methods_lib`
  relative imports (none found) or hardcoded workspace paths must be reviewed.
- **`devtools/conda-envs/test_env.yml`** lists pytorch/gpytorch (unused) and predates the
  validated gpflow stack — clean it (or drop it in favor of `gpbo-dev-SETUP.md`) before the
  split so the packaged env file isn't misleading.
- **stale facade.** `src/bo_methods_lib/GPBO_Classes_New.py` is now a thin re-export shim.
  It can stay (zero-churn back-compat) or be deleted with `__init__` pointed at the real
  modules — decide as part of the split (currently kept, per refactor_notes).

## Decisions needed from the user (tomorrow)

1. New repo **name and location** (and remote, if any).
2. **`paper/` in the new repo, or archive-only?** (Bucket B.)
3. **Initial version tag** for versioningit (e.g. `v0.1.0`).
4. Do the deferred **§7 column renames** + **GPPrediction C-part-2** *before* the split
   (recommended, so the coupling is severed cleanly) or after?
