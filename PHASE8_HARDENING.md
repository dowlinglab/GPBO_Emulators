# Phase 8 — emcal quality hardening (audit → tests → cleanup → docs)

Inserted before paper reproduction (now **Phase 9**). Goal: make emcal genuinely
maintainable — no duplicate code, no convention-violating names, no needless complexity;
NumPy-style docstrings + inline comments throughout; and real unit-test coverage that stands
on its own rather than leaning on the golden/net regression gates. Doing this before Phase 9
makes the paper port + figure reproduction far easier (well-documented, well-tested API).

All work happens in the `emcal` repo (Sonnet executes; this Opus/archive session architects +
reviews), gated by golden + net + the growing unit suite. Same map-and-propose → review →
execute-gated rhythm we used for the trim.

## Grounded findings (measured 2026-07-02, emcal post-`dee39e0`)
- **Unit-test coverage baseline: 32%** (fast tests only, `--cov=emcal`). Already-solid pure
  modules: data 97%, results 96%, config 95%, case_studies 93%, methods 100%, enums 89%,
  simulator 74%, exploration 73%. Near-zero (GP/analysis-heavy): **analysis 0%, plotting 0%,
  gpflow_backend 0%, emulators 9%, driver 9%, acquisition 10%, diagnostics 53%.**
- **Bloat hotspots (lines):** emulators 1948, analysis 1456, driver 1430, case_studies 1226,
  plotting 1103, acquisition 906.
- **Primary dedup target — emulators.py:** `ObjectiveGP` and `EmulatorGP` duplicate ~9 method
  pairs (`predict_sse`, `featurize_data`, `expected_improvement`, `calc_best_error`,
  `append_training_point`, `split_train_test`, `get_dim_gp_data`, `__eval_gp_sse_var`,
  `__eval_gp_ei`). Known LSP/duplication issue (refactor_notes "current design problems").
- **Other dup:** `__vector_to_1D_array` defined in BOTH data.py and simulator.py -> one shared helper.
- **Known dead code (from 7C):** `self.__min_obj_class.acq = obj` (driver.py ~597) is now a dead
  write — all readers moved to the `__min_obj_val` companion. 8.1 audit should confirm + remove.
  (7C completed 2026-07-02: predict/predict_sse/expected_improvement are now pure — no Data
  mutation on the compute path; emulators.py is ready for the Type1/2 dedup.)
- **Naming:** largely clean already (the big PEP8 renames are done). Remaining mixed-case are
  domain acronyms (`2D`, `BOD`, `Muller`, `1D`) — audit against `naming_review.md`; expect few
  real violations.

## Proposed sub-phase sequence (RECOMMENDED ordering — see decisions)
Reorders the stated (audit, docs, tests) to **audit → tests → cleanup → docs**, because:
(i) cleanup/dedup is behavior-risky and needs fine-grained tests as a net BEFORE it (golden/net
are coarse, whole-path); (ii) docs should describe the FINAL cleaned code, not transient forms.

- **8.1 Audit (read-only report, map-and-propose).** Inventory: the emulator dup pairs + a
  proposed shared-base design; other dups; naming violations vs naming_review.md; complexity/
  bloat + dead-code hotspots; and a test-gap/coverage plan. No code changes; stop for review.
- **8.2 Build the unit-test net (to the coverage target).** Key lever: introduce a deterministic
  **FakeGPBackend** (the `gp_backend` ABC from Phase 2c makes this clean) returning canned
  mean/var, so emulator + driver ORCHESTRATION logic can be unit-tested fast WITHOUT gpflow.
  Also: pull the signac-free analysis/plotting per-run coverage into pytest via `JobContext`
  fixtures (currently only exercised by the devtools net -> 0% in pytest); unit-test the
  acquisition EI math on synthetic arrays; fill exploration/simulator/diagnostics gaps. Gate:
  target coverage met AND golden/net still green.
- **8.3 Cleanup (gated by 8.2 + golden + net).** Execute the audit's fixes: dedup the emulator
  Type1/2 pairs into a shared base; extract the shared `__vector_to_1D_array`; dead-code removal;
  naming fixes; targeted simplification of complexity hotspots; **AND decompose the driver
  god-class** (~1430 lines -> slim orchestrator + AcquisitionOptimizer / ResultStore / data-prep
  collaborators — DECISION: in scope, done AFTER the 8.2 net incl. FakeGPBackend protects it).
  (7C is NOT here — it is done standalone BEFORE Phase 8; see decisions.) Each a small gated commit.
- **8.4 Docs (last, on final code).** NumPy-style docstrings for every public class/function +
  inline comments on non-obvious logic, across the cleaned modules. (Many already have docstrings
  — audit for completeness/style consistency, don't churn good ones.)

## Coverage target
Proposed: **~80% line coverage from the fast (non-slow) suite.** Realistic because analysis/
plotting/acquisition + emulator/driver orchestration become unit-testable (via JobContext
fixtures + the FakeGPBackend). Genuinely integration-only paths — `gpflow_backend.py` (the real
GP adapter) and the full GP-training loop — stay covered by the slow tests + golden, and are
explicitly excluded from the unit-coverage target rather than faked into a false green.

## Decisions — RESOLVED 2026-07-02
1. **Ordering:** audit → tests → cleanup → docs (docs last; unit-test net before cleanup).
2. **7C:** done STANDALONE, BEFORE Phase 8, under the current golden+net gates (plan-first
   prompt already out with Sonnet). NOT folded into 8.3. Consequence: emulators.py is touched
   by 7C now and again by the 8.3 dedup — accepted.
3. **Cleanup aggressiveness:** AGGRESSIVE — include the driver god-class decomposition in 8.3,
   sequenced after the 8.2 test net (incl. FakeGPBackend) so it is protected.
4. **Coverage target:** ~80% line coverage from the fast (non-slow) suite (baseline 32%);
   gpflow_backend + the real GP-training loop stay integration/slow-covered, excluded from the
   unit target.

## Overall sequence now
7C (standalone, now) → **Phase 8**: 8.1 audit → 8.2 unit-test net (~80%, FakeGPBackend +
JobContext fixtures) → 8.3 cleanup (dedup + dead code + naming + driver decomposition) → 8.4
NumPy docstrings + inline comments → **Phase 9** (paper reproduction).
