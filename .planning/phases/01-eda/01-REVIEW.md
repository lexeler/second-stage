---
phase: 01-eda
reviewed: 2026-05-20T00:00:00Z
depth: standard
files_reviewed: 17
files_reviewed_list:
  - src/config.py
  - src/metrics.py
  - src/model.py
  - src/predict.py
  - src/submit.py
  - src/data/load.py
  - src/data/clean.py
  - src/features/build.py
  - scripts/eda.py
  - scripts/run_pipeline.py
  - tests/conftest.py
  - tests/test_clean.py
  - tests/test_config.py
  - tests/test_data_present.py
  - tests/test_pipeline_e2e.py
  - tests/test_predict.py
  - tests/test_submit.py
findings:
  critical: 0
  warning: 4
  info: 5
  total: 9
  warning_resolved: 4
status: warnings_resolved
---

# Phase 1: Code Review Report

**Reviewed:** 2026-05-20
**Depth:** standard
**Files Reviewed:** 17
**Status:** issues_found

## Summary

Reviewed the Phase-1 vertical slice: raw load -> tidy panel -> trivial last-value
model -> template-joined submission. The slice is functionally correct end to
end: the full test suite passes (14 tests), `scripts/run_pipeline.py` produces a
format-valid `data/test.csv` (18,657 rows, `new_id,rto` header, 330 KB), and the
template join is implemented correctly (the most important pitfall — id
construction vs template join — is handled well, and `usecols=["new_id"]`
correctly sidesteps the `rto_x/rto_y` suffix collision the template's placeholder
`rto` column would otherwise cause).

No correctness BLOCKERS were found. The data was independently verified: no
duplicate `(new_id, year, month)` keys, the template and train `new_id` sets are
identical (18,657 each, zero asymmetric difference), and all count columns are
null-free integers in the raw file, so the `astype("int64")` casts are safe.

The findings below are robustness and maintainability gaps. The most material is
WR-01: the panel-balance guard runs only against `LAST_MONTH`, but neither the
panel guard nor the predict guard verifies that the template's `new_id` set
matches the panel's — id alignment is asserted only at submission-write time, and
only as a no-NaN check, which means a future panel/template drift surfaces late
and with a vague message.

## Warnings

### WR-01: No explicit panel-vs-template id-set alignment check

**Status:** RESOLVED 2026-05-20 (commit cd681df) — symmetric `new_id`
set-equality assert added in `write_submission` before the merge.

**File:** `src/submit.py:50-53`
**Issue:** The submission writer is the *only* place store-id alignment is
verified, and it does so indirectly: `template.merge(pred, how="left")` followed
by `assert out["rto"].notna().all()`. This catches the case where `pred` is
*missing* template ids, but the diagnostic ("some stores have no prediction")
does not reveal *which* ids, *how many*, or whether the mismatch is a panel bug
vs a template bug. It also does not catch the *reverse* asymmetry — `pred`
containing ids that are not in the template — because that case is silently
dropped by the left join. The `validate="one_to_one"` argument guards against
duplicate keys but not against set membership. For a competition where an id
mismatch silently corrupts the score, the alignment should be asserted
explicitly and symmetrically.
**Fix:** Add an explicit set-equality assert before the merge, with a count in
the message:
```python
template = pd.read_csv(template_path, usecols=["new_id"], encoding="utf-8")
missing = set(template["new_id"]) - set(pred["new_id"])
extra = set(pred["new_id"]) - set(template["new_id"])
assert not missing and not extra, (
    f"id mismatch: {len(missing)} template ids absent from pred, "
    f"{len(extra)} pred ids absent from template"
)
out = template.merge(pred, on="new_id", how="left", validate="one_to_one")
```

### WR-02: `validate_submission` default arg writes/reads the repo-level submission path

**Status:** RESOLVED 2026-05-20 (commit cd681df) — destructive defaults of
`write_submission.out_path` and `validate_submission.path` now documented
prominently in their docstrings. Signatures left unchanged to avoid breaking
existing callers.

**File:** `src/submit.py:61` (and `write_submission` at `src/submit.py:30`)
**Issue:** Both `write_submission` and `validate_submission` default `out_path` /
`path` to `SUBMISSION_CSV`, the real repo-level `data/test.csv`. The unit tests
correctly pass `tmp_path`, but any direct call to `validate_submission()` with no
argument silently targets the committed submission file. More subtly,
`write_submission(pred)` with no `out_path` overwrites `data/test.csv` as a side
effect — fine for the pipeline driver, but a footgun for any future caller
(e.g. a CV-scoring helper) that just wants to validate a frame. A function that
mutates a tracked repo file by default is an accident waiting to happen.
**Fix:** Either make `out_path` a required positional parameter on
`write_submission` (the pipeline driver already always knows where it writes), or
at minimum document the destructive default prominently. For `validate_submission`,
a default of `SUBMISSION_CSV` is defensible for a CLI-style check but should be
called out in the docstring as "validates the *committed* submission."

### WR-03: `test_pipeline_e2e.py` hardcodes `.venv/bin/python` and is non-portable

**Status:** RESOLVED 2026-05-20 (commit 03a490f) — replaced the hardcoded
interpreter path with `sys.executable`.

**File:** `tests/test_pipeline_e2e.py:18`
**Issue:** The end-to-end test shells out with a hardcoded interpreter path
`".venv/bin/python"`. This fails on any environment where the virtualenv lives
elsewhere (CI runners, `python -m venv venv`, conda, Windows `.venv/Scripts/`),
producing a `FileNotFoundError`/non-zero exit that masquerades as a pipeline
failure. The test that is meant to prove the pipeline works will instead fail
for an unrelated environmental reason, and the failure message ("run_pipeline.py
exited ...") will misdirect debugging.
**Fix:** Use the interpreter actually running the tests:
```python
import sys
result = subprocess.run(
    [sys.executable, "scripts/run_pipeline.py"],
    cwd=REPO_ROOT, capture_output=True, text=True,
)
```

### WR-04: `to_panel` builds `month` before asserting `year`/`month_num` are valid

**Status:** RESOLVED 2026-05-20 (commit 0df2bd4) — `year`/`month_num` int64
coercion moved above the `month` Period construction.

**File:** `src/data/clean.py:104-111`
**Issue:** `pd.to_datetime(dict(year=..., month=..., day=1))` is called on the
raw `year`/`month_num` columns *before* they are coerced to `int64` (the int
coercion at line 110-111 runs afterward). If a future `train_*.csv` delivery has
a stray null or a non-numeric value in `Год`/`Месяц`, `pd.to_datetime` raises a
generic `ValueError`/`OutOfBoundsDatetime` with no column context, and the
explicit-dtype-coercion safety net (Pitfall 4) never gets a chance to produce
its clearer failure. The balanced-panel assert also runs only after `month` is
built, so a bad calendar value crashes earlier and more cryptically than the
project's "fail loudly with a clear message" discipline intends.
**Fix:** Coerce `year` and `month_num` to `int64` *before* constructing the
`month` Period (move those two casts above line 104), or wrap the `to_datetime`
call so a failure names the offending column.

## Info

### IN-01: `mape()` has no zero-denominator guard despite an unverified assumption

**File:** `src/metrics.py:21`
**Issue:** `mape` divides by `y_true` with no epsilon floor. The docstring states
the РТО target is "strictly positive (verified: min 1.18M)" and defers final
verification to Phase 2 (VALID-02). That is reasonable for Phase 1, but `mape`
is a general-purpose utility that will also be fed *predictions* and CV-fold
slices; nothing structurally prevents a future caller from passing a `y_true`
array containing a zero or NaN, which would silently yield `inf`/`nan` rather
than failing loudly. Low priority while the only caller is offline EDA.
**Fix:** When Phase 2 wires this into CV, add `assert (y_true > 0).all()` at the
top of `mape`, consistent with the project's loud-failure convention.

### IN-02: `test_data_present.py` line-count check is brittle to CSV quoting

**File:** `tests/test_data_present.py:24-25`
**Issue:** The test verifies `train_2.csv` has exactly 485083 *physical lines*
and equates that with 485082 data rows + header. This holds for the current file
(independently confirmed), but a physical-line count is not a row count: if a
future delivery quotes a field containing a newline (RFC-4180 permits this), the
line count diverges from the row count and this test fails for a non-bug, while
a genuinely truncated file with a compensating embedded newline could pass.
**Fix:** Prefer a row-count assertion via `pd.read_csv(...).shape[0]` (or
`sum(1 for _ in csv.reader(f))`), or accept that this is a cheap pre-load smoke
check and note the limitation in the docstring.

### IN-03: `last.rename(columns={TARGET: "rto"})` is dead-by-construction

**File:** `src/model.py:37`
**Issue:** `TARGET` is defined as `"rto"` in config, and the inline comment even
says "no-op if TARGET == 'rto'". The rename is therefore guaranteed dead code
today. It is defensible as a hedge against `TARGET` changing, but as written it
is a silent no-op that a reader must stop and reason about. If the intent is
future-proofing, the column selection two lines above (`["new_id", TARGET]`)
already uses `TARGET`, so the output column would be named `rto` only because of
this rename — meaning the rename is actually load-bearing if `TARGET` ever
changes. The comment understates that. Clarify or simplify.
**Fix:** Either drop the rename and select `["new_id", TARGET]` then assert the
output column is `"rto"`, or keep it and change the comment to "renames the
target column to the submission name `rto` (no-op while TARGET == 'rto')".

### IN-04: `predict_last_value` exposes `last_month` as a parameter that must not vary

**File:** `src/model.py:15,34`
**Issue:** `last_month` is a public parameter defaulting to `LAST_MONTH`, but the
hard assert immediately after (`len(last) == EXPECTED_SUBMISSION_ROWS`) only
holds for `LAST_MONTH` — any other month that does not have all 18,657 stores
would raise. The parameter therefore looks configurable but is effectively
fixed. This is a minor API-honesty issue: a caller passing `"2024-06"` gets an
assertion failure rather than a sensible result or a clear "unsupported" error.
**Fix:** Either drop the parameter (read `LAST_MONTH` directly), or make the
assert message explain that only fully-populated months are valid inputs.

### IN-05: `assert_balanced_panel` does not verify per-month store completeness

**File:** `src/data/clean.py:78-81`
**Issue:** The guard checks 26 rows per store and 26 distinct months globally,
but does not check that *every month* contains all 18,657 stores. With 485,082
rows, 18,657 stores, and 26 months, the row-count and per-store-count asserts
together make a non-rectangular panel arithmetically impossible *given those
exact constants* — so this is currently sound. It is flagged only because the
invariant ("balanced panel") is broader than what is literally asserted, and a
future constant change could open a gap. Very low priority.
**Fix:** Optionally add a symmetric check, e.g.
`assert (df.groupby("month").size() == N_STORES).all()`, to make the guard
self-evidently complete rather than relying on an arithmetic coincidence of the
three constants.

---

_Reviewed: 2026-05-20_
_Reviewer: Claude (gsd-code-reviewer)_
_Depth: standard_
