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
7C (standalone, DONE) → **Phase 8**: 8.1 audit (DONE) → 8.2 unit-test net (~80%, FakeGPBackend +
JobContext fixtures) → 8.3 cleanup (dedup + dead code + naming + driver decomposition) → 8.4
NumPy docstrings + inline comments → **Phase 9** (paper reproduction).

## 8.1 audit REVIEWED (emcal PHASE8_AUDIT.md, 522 lines) — architect decisions 2026-07-04
Audit reviewed in full against source. Approved. Key calls:

**Designs approved:**
- Emulator dedup: the Template Method design (7 hooks on `GPEmulator` + `_resolve_target`,
  ~150-200 lines up to base) is sound; plus `blockwise_sse(...)` helper (pattern reimplemented
  3x: emulators.py __eval_gp_sse_var + calc_best_error + simulator.to_sse_data) and
  `_utils.vector_to_1D_array` (byte-identical in data.py + simulator.py). 8.3, AFTER FakeGPBackend.
- Driver decomposition: `AcquisitionOptimizer` + `ResultsRowBuilder`; risk-ranked seams accepted
  — NEVER cache `gp_emulator` (re-sync explicitly; riskiest = silent stale-GP on restart 2+),
  pass the rng `Generator` explicitly (don't let the optimizer own it), LEAVE
  `gpbo_res_simple/_GP` on the driver (checkpoint durability). 8.3, AFTER FakeGPBackend.

**8.2 order (from audit §4.6):** quick wins needing NO new infra first —
(1) acquisition EI math (pure arrays, 223 missed), (2) analysis+plotting via a JobContext pytest
fixture ported from devtools/verify_analysis.py (943 missed, unlocks both 0% files),
(5) diagnostics+exploration (88 missed) — gets well up the curve; THEN build FakeGPBackend
(trivial: the 7-method ABC, opaque model/posterior objects, canned mean/covar) to unlock
(3) emulators + (4) driver orchestration (880 missed). FakeGPBackend injected via a new
`backend=` kwarg on `GPEmulator.__init__` defaulting to get_backend("gpflow") — no prod path change.

**Latent bugs found (confirmed):** analysis.py:559 `warnings.warn` with no `import warnings`
(latent NameError — Phase 9 analysis may hit it); enums.py:42/61/81 three chained-comparison
bugs (`x in range(1,4) == False`) making the Kernel/GenMethod/EpSchedule validation `raise`
UNREACHABLE (fixing = behavior change: starts rejecting invalid enum values); dead locals
analysis.py:227-229 (sorted_dict unused), :406 (dirname), acquisition.py:175 (eigvecs). PLAN:
fix as the OPENING of 8.2, each with a pinning unit test (golden+net gated).

**Naming — SAFE vs COUPLED split (critical for Phase 9):**
- SAFE (internal only — fix in 8.3): camelCase locals (scalerX/scalerY, gpKernel, fileObj1/2,
  xP/lngC/lngR), misspellings (`indeces_to_consider`, user-facing `"Aquisition Function"` label),
  stale docstrings (save_path_to, gp_model, e_inc, gen_meth_x), `General_Analysis`/`CSMuller`,
  MSE_*/`__make_BO_results_temp` casing, `_class`-suffixed attrs in results.py, local idx/idc.
- COUPLED — DEFER to Phase 9 lockstep (renaming breaks paper scripts + signac STATEPOINT KEYS +
  archived-pickle reproduction): BOConfig fields `retrain_GP`, `DateTime`, `get_y_sse`, `w_noise`
  (the last two are statepoint keys read as sp_data["w_noise"]/["get_y_sse"]); the
  lenscl/outputscl/tau backend-API family; anything in the MethodName/enum public surface.
  Treat these like the §7 columns were: do them WITH the paper port, validated on a live run.
  DECISIONS CONFIRMED by user 2026-07-04: fix all confirmed latent bugs up front with pinning
  tests (incl. the behavior-changing enums validation); naming = internal-only in 8.3, coupled
  deferred to Phase 9.

## 8.2-a DONE (emcal, 5 commits 53aadd8/0ea7f54/6d19cf8/160fe23/69c9bd0) — reviewed
Bugs fixed with tests (warnings import, enums unreachable validation, dead sorted_dict/dirname/
eigvecs) + the plot_gp_fit single-z_choice/save-path bug. No-infra coverage wins landed:
acquisition 10->98%, diagnostics 53->80/99%, exploration 73->100%, enums ->100%. Gates: golden
9/9, net 13/13, pytest 140 passed.
**COVERAGE REALITY (verified in emcal):** full-suite 89% BUT **fast-suite ('not slow') = 43%**
(target is fast-suite ~80%). analysis/plotting fast-cov is still 14%/8% because 8.2-a's fixtures
train REAL GPs (slow-marked); emulators/driver still 10%/9% fast. So 8.2-b's FakeGPBackend must:
(a) cover emulators + driver orchestration in the FAST suite, AND (b) rebuild the analysis/
plotting JobContext pytest fixture on FakeGPBackend so those tests move slow->fast (the devtools
net keeps the REAL-GP numerical regression; the pytest tests assert structure/shape/no-crash, so
canned values are fine). Estimate: that closes ~1300 missed statements -> fast-suite ~80-83%.

## 8.2-b DONE (emcal, 5 commits c93eb93/8076ff8/aa61b3c/c217753 + report) — reviewed, 8.2 COMPLETE
FakeGPBackend (tests/unit/_fakes.py, test-only; 7-method ABC, opaque model/posterior, canned
mean + diagonal-SPD covar, records calls) injected via a new `backend=None` kwarg threaded
GPEmulator->ObjectiveGP/EmulatorGP->build_gp_emulator->GPBODriver, appended after positional
params so NO prod call site changed (golden 9/9 confirms). **Fast-suite coverage VERIFIED in
emcal: 43% -> 88%** (emulators 15->92, driver 9->85, analysis 14->81, plotting 8->83; gpflow_backend
33% integration-only floor). Non-mutation locked in: test_emulators.py:145-239 assert
Data.gp_mean/gp_var/gp_covar/sse/sse_var/acq stay None after predict/predict_sse/EI. Net 13/13
UNCHANGED (real-GP regression gate intact); full pytest 184. 178 fast / 6 slow now.

### Extra findings to fold into 8.3
- **NumPy deprecation debt (forward-compat bug):** `ndim>0 -> scalar` DeprecationWarnings at
  emulators.py:307/651/1571 and driver.py:953/954/1000/1019 — will ERROR in a future NumPy.
  Fix in 8.3-a (extract scalars explicitly; golden must stay byte-identical).
- **plot_gp_fit near-flat-surface crash** — new latent bug the emcal session spawned as a
  follow-up task; fold into the 8.3 dead-code/bug pass (or fix alongside the other plot_gp_fit
  fixes). Track here so it isn't lost in the emcal-side task list.

## 8.3 sub-step plan (each golden+net gated, protected by the 88% fast net)
- **8.3-a (low-risk cleanup): DONE (emcal a57fde3/8e131c6/6f7a375/e042f18), verified.** Dead
  code removed (dead write, ~25 unused imports, 10 commented blocks, contained unused
  params/attrs); `_utils.vector_to_1D_array` extracted (dups gone from data.py+simulator.py);
  7 NumPy ndim->scalar deprecations fixed (bit-identical; warnings ~7500->71); plot_gp_fit
  flat-surface crash fixed (root cause: 1e-14 absolute nudge below float64 precision at
  magnitude ~337 — now magnitude-relative) + 5 regression tests. Fast-suite 88% held (stmts
  3316->3265), golden 9/9 byte-identical + net 13/13 after every commit. (Pre-existing GP-train
  flakiness in test_evaluate_gp_well_trained[3] confirmed via A/B, not a regression.)
- **8.3-b (emulator dedup, structural): DONE (emcal, 7 hook commits), verified.** 7 hooks
  hoisted to GPEmulator (_resolve_target, append_training_point/_extend_train_data_arrays,
  get_dim_gp_data/_gp_input_dim, featurize_data stub, split_train_test/_select_train_test_rows,
  predict_sse+expected_improvement/_sse_from_prediction+_compute_ei) + blockwise_sse in _utils
  (shared by EmulatorGP._sse_from_prediction/calc_best_error + Simulator.to_sse_data). Each
  hoisted method now defined ONCE on base (verified). emulators.py 1908->1747 (-161). Golden
  9/9 BYTE-IDENTICAL after every hook, net 13/13, fast 183/88% (emulators 92%). calc_best_error
  (#6) left overridden as genuinely divergent, per plan.
- **8.3-c (driver decomposition, riskiest):** AcquisitionOptimizer + ResultsRowBuilder per audit
  §3.8; honor the 5 risk-ranked seams (never cache gp_emulator; pass rng explicitly; keep
  gpbo_res on driver). Protected by driver tests (85%) + golden.
  IN PROGRESS (emcal): Step 0 guard (>=2-restart fresh-GP test), Step 1 ResultsRowBuilder +
  ITERATION_COLUMNS dedup, Step 2 free functions (create_data_instance_from_theta,
  __get_best_error) — all DONE, golden 9/9 byte-identical. **Step 3 (AcquisitionOptimizer)
  design REVIEWED + APPROVED 2026-07-04** with refinements: (1) seam #1 solved via a
  GPBODriver.gp_emulator @property setter that propagates to acq_optimizer + identity-asserts on
  EVERY assignment (superset of the two re-sync sites — better than originally specced);
  (2) do NOT mirror min_obj_* back onto the driver — move the scratch to AcquisitionOptimizer and
  update the 3 identity-assertion lines (test_driver.py:166-168) to target
  driver.acq_optimizer.min_obj_*; keep thin delegating wrappers for the 4 private scipy methods;
  (3) seam #2: thread the SAME rng_set Generator (preserve call order -> golden byte-identical);
  (4) verify the checkpoint/resume path (run(job=...) is golden-UNCOVERED) still pickles + works
  with the new acq_optimizer attr + gp_emulator property, or flag it for Phase 9.
- **8.3-c (driver decomposition): DONE (emcal 1664310/909bdfd/b6e612c/b7f7bf5), verified.**
  driver.py 1480->1160 (-320); new acquisition_optimizer.py (513, 96% fast). Seam #1: gp_emulator
  @property setter re-syncs+identity-asserts on every assignment (verified via a real crash/resume
  test). Seam #2: same rng_set Generator threaded explicitly (golden byte-identical). Seam #3:
  min_obj_* moved fully to AcquisitionOptimizer (0 on driver), 3 test assertions retargeted (no
  mirror). Seams #4/#5 preserved. Resume/pickle path verified (golden-uncovered) via forced
  mid-run crash + fresh-driver resume. golden 9/9, net 13, fast 184/88%.

- **8.3-d + 8.4 (naming + docs) — SCOPE CORRECTED 2026-07-04.** Applying the user's "internal-only,
  defer coupled" decision precisely reveals the truly-safe set is NARROWER than the audit's ~50:
  besides config-fields/statepoint-keys/backend-API, also DEFER to Phase 9 anything **pickled or
  paper-imported**, because Phase 9 Step B reads ARCHIVED .gz pickles and the paper scripts import
  these names:
  - DEFER: public class names imported by paper scripts (`General_Analysis`, `Plotters`, `CSMuller`);
    PICKLED instance attributes (emulators `scalerX`/`scalerY`, `ExpectedImprovement.be_theta`,
    results.py `simulator_class`/`exp_data_class`/`list_gp_emulator_class` — renaming misaligns the
    archived-pickle __dict__ and grows the Step-B shim). These join the Phase-9 coupled bucket.
  - SAFE now (fold into the 8.4 docs pass — no standalone 8.3-d): LOCAL variables (`l`, `xP`,
    `ci_l/ci_u`, `fileObj1/2`, `MSE_*` locals, `ei_temp`), private non-persisted helpers, the
    user-facing `"Aquisition Function"` label typo, and stale/incorrect DOCSTRINGS (save_path_to,
    gp_model, e_inc, gen_meth_x type) — none ripple to API/paper/pickle/statepoint.
- **8.4 (docs + safe naming): DONE (emcal 3c902ce/f58249f/502a2f9/a2d3779), verified.** NumPy
  docstrings filled/standardized across all modules; 5+ stale docstrings fixed (driver gp_model,
  exploration e_inc, simulator gen_meth_x/gen_meth_theta type, data.py `ei`->`acq` assert,
  plotting save_path_to); non-obvious-logic comments (blockwise-SSE math, EI dispatch, BO
  termination, min_obj tracking, RNG seeding); safe renames ("Aquisition"->"Acquisition" label,
  local `l`->`l_param`). Coupled names verified UNTOUCHED (General_Analysis/scalerX/w_noise/
  retrain_GP present). golden 9/9 byte-identical, net 13, fast 184/88%.

## ===== PHASE 8 COMPLETE (2026-07-04) =====
Full hardening arc done: 8.1 audit -> 8.2 test net (32%->88% fast) -> 8.3 dedup + dead-code +
GPBODriver decomposition (emulators 1908->1747, driver 1480->1160, +acquisition_optimizer 513) ->
8.4 docs/comments/safe-naming. Final: 190 tests (184 fast + 6 slow), fast-suite 88%, golden 9/9
byte-identical + net 13/13 green throughout. Latent bugs fixed along the way (warnings NameError,
enums unreachable validation, plot_gp_fit flat-surface crash, numpy ndim->scalar deprecations).
PHASE8_AUDIT.md (emcal root, untracked) is the historical audit record. NEXT: Phase 9 (paper
reproduction) — see PAPER_REPRO_MIGRATION.md; the deferred coupled renames happen there in lockstep.
