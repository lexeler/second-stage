# Pitfalls Research

**Domain:** Tabular time-series forecasting ML competition — next-month retail turnover (РТО) prediction for X5/Пятёрочка stores (HSE × X5 «Градиент роста», final stage)
**Researched:** 2026-05-20
**Confidence:** HIGH (MAPE/leakage/CV/extrapolation pitfalls verified against multiple sources and competition postmortems; competition-specific details from PROJECT.md)

This document catalogues the mistakes most likely to wreck this specific submission: forecasting March 2025 РТО for 18,657 stores from a balanced 26-month panel (Jan 2023 – Feb 2025), scored by MAPE on a *partial* leaderboard with the *final* score on all stores. Every pitfall below is mapped to a roadmap phase. Generic ML advice has been excluded — only failure modes that realistically cost MAPE points or disqualify the submission here.

Phase labels used (align roadmap to these):
- **P1 — Data setup & EDA**
- **P2 — Validation harness** (time-based CV mirroring the real prediction gap)
- **P3 — Feature engineering**
- **P4 — Baseline model & first submission**
- **P5 — Model improvement / tuning / ensembling**
- **P6 — Reproducible notebook (Task B) & final submission**

---

## Critical Pitfalls

### Pitfall 1: Target leakage — using March-2025 information to predict March 2025

**What goes wrong:**
The model is trained with features that, in production for the target month, would be computed from data not yet available. Two concrete forms here:
1. **Monthly-varying features for the target month.** The dataset has features that change month-to-month — average promo items per receipt, items per receipt, cancellations, working hours per day. For March 2025 these are unknown (PROJECT.md, Constraints). If the training pipeline feeds month-T features to predict month-T РТО, the model learns to lean on signals it will never have at inference, and validation looks great while the real submission collapses.
2. **Leaking the target through aggregates.** Computing per-store mean РТО, per-region mean РТО, or any rolling/expanding statistic over a window that *includes the target month* injects the answer. The same applies to any feature standardisation (mean/std) fitted over all 26 months including the row being predicted.

**Why it happens:**
The balanced panel makes it trivial to do `groupby('store').transform('mean')` over all rows — it is one line and the leak is invisible. Demo notebooks often align features and target on the same row. People forget that "available at training time" ≠ "available at prediction time."

**How to avoid:**
- Treat the prediction as **strictly one-step-ahead**: features for predicting month T may only use data from months ≤ T-1.
- For monthly-varying features, decide explicitly per feature: either (a) drop them, (b) replace with a lag (Feb-2025 value as a proxy for March), or (c) forecast them first and feed the forecast. Document the choice.
- All lags, rolling means, trends, and growth rates must be computed with a `shift(1)` so the row for month T never sees month T's own value.
- Encode the same feature-construction logic identically for the train rows and the March-2025 inference rows — ideally one function that takes "as-of month" as an argument.
- Build the March-2025 feature row using only data through Feb 2025, exactly as a validation fold would.

**Warning signs:**
- A monthly-varying feature appears among the top feature importances.
- Validation MAPE is dramatically better than the demo baseline (~9.7%) with little effort.
- A "store mean РТО" feature has near-perfect correlation with the target.
- Train and inference feature-building use different code paths.

**Phase to address:** P3 (Feature engineering) — design lag/shift discipline; verified in P2 (validation harness reproduces the inference-time information set).

---

### Pitfall 2: Improper cross-validation — random KFold and a train/validation gap that does not match the real prediction gap

**What goes wrong:**
Random KFold shuffles rows so that, for a given store, the model trains on April 2024 and June 2024 to predict May 2024 — it sees the future. With a balanced panel of 18,657 stores × 26 months, random KFold also puts other-month rows of the *same store* in both train and validation, leaking store-level signal. The validation MAPE becomes meaningless and far too optimistic.

A subtler version: the team does use a time split, but predicts month T+1 from data ending at month T-1 (a 2-month gap) while the real task is exactly a 1-month-ahead forecast — or vice versa. The validation gap must equal the production gap.

**Why it happens:**
`sklearn.model_selection.KFold` / `cross_val_score` is the default everyone reaches for. Tutorials apply it to tabular data without distinguishing panel/time-series structure. The competition data *looks* like plain tabular regression because it is a flat CSV.

**How to avoid:**
- Use an **expanding-window time split**: train on Jan 2023 … month T-1, validate on month T. Roll T forward to create multiple folds (e.g. validate on Oct/Nov/Dec 2024, Jan/Feb 2025).
- The hold-out fold must be a **single future month** for **all stores** — this exactly mirrors "predict March 2025 for all 18,657 stores."
- Match the gap: the task is 1-month-ahead, so the last training month must be exactly the month before the validation month.
- Average MAPE across several validation months and report the variance — a single fold is noisy.
- Never let any row of the validation month (or later) enter training, including for feature construction.

**Warning signs:**
- `KFold`, `cross_val_score`, or `train_test_split` with `shuffle=True` anywhere in the pipeline.
- Validation folds contain rows from the same store and earlier *and later* months.
- Validation MAPE ≪ public leaderboard MAPE once the first submission lands.
- Only one validation month is used, so MAPE estimate has no error bar.

**Phase to address:** P2 (Validation harness) — this is the entire purpose of the phase and must be built before any modelling.

---

### Pitfall 3: Overfitting the public leaderboard (partial-subset trap)

**What goes wrong:**
The competition rules state explicitly: the leaderboard MAPE is computed on a **subset** of stores; the final score is on **all** stores; good public score does NOT guarantee good final score (PROJECT.md, Context + Constraints). With **100 submission attempts** allowed, it is tempting to probe the leaderboard — submit many variants, keep whatever scores best publicly, tune blend weights to the public number. This fits noise in the public subset. On the full store set the model ranks worse — the classic "shakeup."

**Why it happens:**
The public number is immediate and concrete; local CV feels abstract. 100 attempts feels like a resource to spend. Each submission that "improves" the public score feels like progress. The convex scoring formula (100·((100−min(MAPE,100))/100)²) amplifies the temptation because every fraction of a percent matters.

**How to avoid:**
- **Trust your local CV, not the leaderboard.** Pick the final submission by local time-based CV MAPE, decided *before* seeing its public score.
- Treat the public leaderboard as one extra, noisy validation fold — useful as a sanity check that local CV and public score move *together*, not as the optimisation target.
- Spend submissions deliberately: a baseline, a few genuinely different models/feature sets, the final ensemble — not dozens of micro-variations.
- If local CV says model A > model B but the public LB says the opposite, trust local CV (assuming the harness is correct).
- Select 2 candidate final submissions by local CV and accept whatever the private result is.
- Keep a log: for each submission record local CV MAPE and public MAPE; a widening gap between them is the alarm.

**Warning signs:**
- Submission count climbing fast with sub-0.1% public-score "improvements."
- Public MAPE improving while local CV MAPE is flat or worsening.
- Decisions ("keep this feature") justified by public score, not local CV.
- The team cannot say which submission they would pick if the leaderboard were hidden.

**Phase to address:** P5 (Model improvement) — discipline applied throughout; the rule "select by local CV" is set in P2 when the harness is built.

---

### Pitfall 4: Optimizing RMSE/MSE when the metric is MAPE

**What goes wrong:**
Default LightGBM/CatBoost/XGBoost regression objectives minimise squared error (L2). RMSE weights every store by absolute ruble error, so a 656M-ruble store dominates and a 1.2M-ruble store is ignored. MAPE weights every store equally as a *percentage*, so the small store matters as much as the large one. A model tuned for RMSE will systematically over-serve large stores and under-serve small ones, scoring poorly on MAPE even though it "looks accurate" in absolute terms. РТО ranges 1.2M–656M (PROJECT.md) — a ~550× spread — so the mismatch is severe.

**Why it happens:**
RMSE is the out-of-the-box objective and the most familiar regression loss. MAPE is the *evaluation* metric but is not a default training objective. The two are conflated ("lower error is lower error").

**How to avoid:**
- Make the **training objective approximate MAPE**. Practical options, easiest first:
  1. **Train on `log(РТО)`** (or `log1p`). Minimising L2 on the log target ≈ minimising relative/percentage error — the standard, robust trick and a strong default here.
  2. **Sample weighting** `w_i = 1 / РТО_i` with an L1/L2 objective — turns absolute error into relative error.
  3. **MAE objective on the log target** — closer still to MAPE behaviour.
  4. A **custom MAPE objective** with gradient/hessian — possible but numerically fragile (division by target, tiny hessian); only if simpler options plateau.
- Whatever the training objective, **always use a MAPE `feval`/eval metric** for early stopping and model selection so you stop on the real metric.
- Verify on local CV: a log-target model should beat a raw-target L2 model on MAPE.

**Warning signs:**
- Default `objective='regression'` / `'reg:squarederror'` with the raw РТО target.
- Early stopping uses RMSE/L2, not MAPE.
- Large-error stores in the validation residuals are overwhelmingly small-РТО stores.
- Predictions hug a level that minimises absolute error but is biased high for small stores.

**Phase to address:** P4 (Baseline — pick objective/eval metric) and refined in P5 (compare objectives on CV).

---

### Pitfall 5: MAPE asymmetry and small-denominator blow-ups

**What goes wrong:**
MAPE is **not symmetric**: predicting 100 for an actual of 150 is a 33% error, but predicting 150 for an actual of 100 is a 50% error. Same ruble miss, different penalty. MAPE therefore *rewards under-prediction* — an unbiased model is not the MAPE-optimal model; a model biased slightly low scores better. Separately, **small-denominator stores explode the error**: a store with low РТО (near the 1.2M floor) that the model misses by a moderate ruble amount contributes a huge percentage; a handful of such stores can dominate the whole MAPE. The convex scoring formula makes each of these dominated points expensive.

**Why it happens:**
Teams assume the best forecast is the conditional mean (RMSE-optimal) or treat MAPE as if it were symmetric. They optimise average behaviour and ignore the tail of small/volatile stores that drives the score.

**How to avoid:**
- Know the MAPE-optimal point estimate is **below the mean** — roughly the conditional median scaled down. A small downward bias correction, *tuned on local CV*, often gains MAPE. Calibrate the multiplicative correction factor on validation folds, not the leaderboard.
- **Profile error by РТО size**: bucket stores (small / medium / large) and report MAPE per bucket. If small stores carry most of the error, invest there — store-size features, possibly a separate model or size-stratified handling.
- Sample weighting `1/РТО` (Pitfall 4) already pushes the model to care about small stores in percentage terms.
- Sanity-check predictions: a small store predicted near zero or wildly off is a MAPE bomb — clip predictions to a plausible floor (РТО is never below ~1.2M historically).
- Cross-check: report median APE alongside MAPE — a large mean-vs-median gap means a few stores dominate.

**Warning signs:**
- A handful of stores account for most of the validation MAPE.
- Per-bucket MAPE shows small stores 2–3× worse than large stores.
- The model is unbiased on average but still loses MAPE — asymmetry not exploited.
- Any predicted РТО near zero or far outside the historical 1.2M–656M range.

**Phase to address:** P3 (size features) and P5 (bias calibration, per-bucket error analysis, prediction clipping).

---

### Pitfall 6: Target transformation mistakes

**What goes wrong:**
Transforming the target to help MAPE (e.g. `log`) introduces its own traps:
- **Forgetting to invert.** Training on `log(РТО)` but submitting raw log values → predictions ~18 instead of ~88,000,000 → catastrophic MAPE and likely a format/sanity failure.
- **`log` vs `log1p` mismatch.** Using `log1p` to transform but `exp` (not `expm1`) to invert — a small but real bias.
- **Jensen's inequality bias.** `exp(mean of log)` is the geometric mean, which is *below* the arithmetic mean. After back-transformation predictions are systematically biased low. This is sometimes *helpful* for MAPE (Pitfall 5) but must be a *deliberate, measured* choice, not an accidental one.
- **Fitting the transform's parameters on the full data** (e.g. a Box-Cox lambda, or a standardiser) including the validation/target rows — leakage.

**Why it happens:**
Transform and inverse-transform live in different cells / functions and drift apart. The bias from back-transformation is invisible unless you specifically check it. Notebook cells run out of order make it easy to apply a transform twice or not at all.

**How to avoid:**
- Wrap transform + inverse as a **matched pair** (one function each, tested so `inverse(transform(x)) == x`).
- Decide `log` vs `log1p` once; РТО ≥ 1.2M so `log` is fine (no zeros) — keep it simple.
- After back-transformation, **measure bias on local CV** (mean predicted ÷ mean actual). Apply an explicit correction factor if you want unbiasedness, or keep the slight low bias if CV shows it helps MAPE — but make it a logged decision.
- Fit any transform parameters on training rows only.
- Always evaluate CV MAPE in the **original РТО units**, never in transformed space.

**Warning signs:**
- Submitted `rto` values are not in the tens-of-millions range.
- `inverse(transform(x))` does not round-trip in a quick test.
- CV MAPE computed on `log` values rather than on rubles.
- No check of mean(prediction)/mean(actual) after back-transform.

**Phase to address:** P4 (set up the transform pair) and P5 (bias measurement/correction).

---

### Pitfall 7: Distribution shift between train history and the target month + tree extrapolation failure

**What goes wrong:**
March 2025 is the month *after* the training data ends (Feb 2025). Two compounding problems:
1. **Trend / level shift.** РТО generally grows (inflation, network growth, store maturation). If the network's РТО in March 2025 is, say, 5% above the 2024 average, a model that learned the 2023–2024 level under-predicts everything by ~5%.
2. **GBDT cannot extrapolate.** Tree-based models (LightGBM/CatBoost/XGBoost) **cannot predict values beyond the range seen in training** — they interpolate, never extrapolate a trend. If absolute РТО or absolute lags are fed as features, a store on an upward trajectory gets capped at its historical maximum. March seasonality and any growth beyond the 26-month history are systematically missed.

**Why it happens:**
GBDT is the chosen, correct tool for tabular data (PROJECT.md) but its extrapolation limitation is widely under-appreciated — it is the single biggest reason naive tree models lose to growth-rate baselines on trending series. People feed raw levels because that is the natural tabular representation.

**How to avoid:**
- **Predict a ratio/growth, not an absolute level.** Model `РТО_T / РТО_{T-1}` (or `РТО_T / mean(last 3 months)`), then multiply back. Growth ratios stay in a bounded range, so trees interpolate them fine, and the multiply-back carries the trend. This is exactly why the organisers' growth-rate baseline reaches ~9.7% MAPE — beating it usually means *keeping* a ratio framing and adding features on top.
- Alternatively model the **residual** after a simple trend/seasonal baseline (e.g. last-3-month average × month-of-year factor), and have the tree predict only the correction.
- Include **month-of-year** as a feature so March seasonality is learnable from the two prior years (March 2023, March 2024).
- Include **year-over-year** features (РТО same month last year, YoY growth) — directly captures both seasonality and trend.
- On local CV, validate on late months (Dec 2024 / Jan 2025 / Feb 2025) so the harness actually tests forecasting a *trending* future, not a mid-history month.
- Sanity-check: total predicted March 2025 РТО vs total Feb 2025 / total March 2024 — a large unexplained drop signals the extrapolation cap.

**Warning signs:**
- Raw absolute РТО or absolute lags are the model's features; predicted values cluster at or below historical maxima.
- Predicted March 2025 total is below the Feb 2025 total despite a visible upward trend in the panel.
- The model loses to the simple growth-rate baseline on the latest validation months.
- Stores with strong recent growth are all under-predicted.

**Phase to address:** P3 (ratio/residual target framing, YoY & month features) — the most important modelling decision; tested in P2 on late-month folds.

---

### Pitfall 8: High-cardinality categorical handling and target-encoding leakage

**What goes wrong:**
The data has high-/medium-cardinality categoricals — region (67 values), населённый пункт (locality, likely thousands), plus categorical "Дата открытия" and "Торговая площадь" (PROJECT.md). Two failure modes:
1. **Target-encoding leakage.** Replacing a category with the mean РТО of that category, computed over the **whole dataset including the row being encoded** (or including the validation month), leaks the target. CV looks excellent; the real submission does not. With locality cardinality near one-store-per-category, a naive target encoding essentially memorises the answer.
2. **Wrong encoding for the tool.** One-hot encoding a thousands-cardinality locality explodes the feature matrix; label-encoding it and feeding it as numeric to XGBoost imposes a meaningless order. CatBoost handles categoricals natively with ordered target statistics (leak-resistant) — not using that is a missed, safe win.

**Why it happens:**
Target encoding is a known competition booster, so people apply it fast and globally. The leakage is invisible because train metrics improve. Locality cardinality is easy to underestimate.

**How to avoid:**
- For target encoding, compute category means **out-of-fold**: for each CV fold, encode the validation rows using only training-fold rows; for the March-2025 inference rows, encode using the full training history. Never let a row see its own target.
- Add **smoothing** (blend category mean toward the global mean, weighted by category count) so rare localities (count 1–2) do not get an unregularised, overfit encoding.
- Prefer **CatBoost** for the raw categoricals — its ordered target statistics are leak-resistant by construction; pass `cat_features` and let it handle region/locality.
- For LightGBM, use its native categorical support (`categorical_feature`) rather than one-hot for high cardinality.
- Consider geo/socio numeric features (population, households, traffic) as a *leak-free* substitute for raw locality identity — they carry the same signal without the cardinality risk.

**Warning signs:**
- Target encoding fitted with `groupby(cat).target.mean()` on the full frame, then merged back.
- A target-encoded feature dominates importance and CV MAPE jumps unrealistically.
- Localities with a single store have encoding values equal to that store's exact РТО.
- One-hot expansion creates thousands of columns; or label-encoded locality treated as ordered numeric.

**Phase to address:** P3 (Feature engineering — encoding strategy); leak-check enforced by the P2 harness.

---

### Pitfall 9: Non-reproducibility — unseeded randomness and out-of-order notebook cells

**What goes wrong:**
Task B requires that a sequential top-to-bottom run of the notebook reproduces **exactly** the submitted `test.csv`, with a fixed random seed and `pip list` output (PROJECT.md, Constraints). Failure modes:
- LightGBM/XGBoost/CatBoost `random_state`/`seed` not set → different trees each run → different predictions.
- `numpy`/`random`/data-split randomness unseeded.
- The notebook was developed by running cells out of order; a clean sequential run errors or produces a different file (a variable was set in a cell that ran earlier but appears later).
- The winning submission was produced by an experiment that was edited/overwritten afterward — the notebook no longer regenerates it.
- LightGBM multithreading: with some settings results vary across runs/thread counts.

**Why it happens:**
Notebooks invite non-linear exploration. Reproducibility is deferred to the end (PROJECT.md explicitly: notebook formatted last), by which point the exact code that made the chosen submission may be lost. Seeds feel like a formality until the verification step fails.

**How to avoid:**
- Set a single `SEED` constant at the top; pass it to every model (`random_state`/`seed`/`random_seed`), to numpy, to `random`, and to any split. Set `deterministic=True` / fixed `num_threads` for LightGBM where determinism depends on it.
- From P4 onward, keep the submission-generating code as a script or a notebook that is **periodically run clean, top-to-bottom**, and confirm the output `test.csv` is byte-identical.
- Version every submission file together with the exact code that produced it (even a copied folder per submission).
- Before final delivery, **restart kernel → run all → diff the produced `test.csv` against the uploaded one**.
- Capture `pip list` (or freeze the venv) as part of the notebook so the environment is pinned.

**Warning signs:**
- Two runs of the same code give different predictions / different CV MAPE.
- The notebook only runs if cells are executed in a remembered non-linear order.
- No `SEED` constant; model calls omit `random_state`.
- The team cannot point to the exact code that generated their best submission.

**Phase to address:** P6 (Reproducible notebook) for final packaging — but the `SEED` discipline and "keep code that made each submission" must start in P4, or P6 becomes a rescue operation.

---

### Pitfall 10: Submission-format errors

**What goes wrong:**
The submission must be `test.csv` with columns `new_id` and `rto`, **exactly 18,657 data rows, no header, file < 1 MB** (PROJECT.md). Concrete ways to fail:
- Wrong row count — duplicated stores, a missing store, or an accidental extra/joined row.
- Wrong `new_id` order or `new_id` values not matching the expected test IDs — a misaligned `merge`/`concat` silently shifts predictions onto the wrong stores (every prediction "valid" but assigned to the wrong store → huge MAPE).
- Header written when none is expected (`to_csv(..., header=False)` omitted), or vice versa.
- File > 1 MB from too many decimal places / scientific notation / index column written (`index=False` forgotten).
- Predicted `rto` as a string, in log space, negative, or NaN.
- Wrong column names/order vs the provided template (`test (3).csv`).

**Why it happens:**
Format handling is an afterthought done in the final minutes. Pandas writes an index column by default. A `merge` that changes row order is easy to miss when the file still "looks right."

**How to avoid:**
- Build the submission **from the provided template** (`test (3).csv`): read its `new_id` column, join predictions onto it by `new_id`, and assert the join is 1:1 with no nulls — guarantees correct IDs, order, and count.
- Write a **format-validation function** run before every submission: assert exactly 18,657 rows, exact column set/order, no header (or header — match the template), no NaN/negative/zero-ish `rto`, file size < 1 MB, values in a plausible range (~1M–700M).
- Use `to_csv(index=False)` and a fixed numeric format (e.g. 2 decimals) to keep size small and avoid scientific notation.
- Generate and validate a valid submission in **P4** (first end-to-end run) so the format is proven long before the deadline.
- Diff the final file's `new_id` column against the template to confirm identical order.

**Warning signs:**
- `merge`/`concat` in submission code without an assert on resulting row count.
- `to_csv` without `index=False`; file size creeping toward 1 MB.
- Submission code first written near the deadline.
- Public score implausibly bad (~100% MAPE) on a model with good local CV — a strong sign of `new_id` misalignment.

**Phase to address:** P4 (build + validate format on the first submission) and P6 (final verification).

---

## Technical Debt Patterns

Shortcuts that seem reasonable but create long-term problems.

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Random KFold "just to get a number" | Fast, one line | Meaningless optimistic MAPE; every later decision is misguided | Never — build the time split first (P2) |
| Feature engineering on the full concatenated panel before splitting | Simple, vectorised | Silent target/standardisation leakage; CV detached from reality | Only if every transform is `shift`-guarded and fitted on train rows only |
| Skipping the log/ratio target, training raw РТО with L2 | Works immediately, gives a number | RMSE-shaped model loses MAPE; large stores dominate; trees cap trends | As a throwaway P4 baseline only; never the final model |
| Tuning blend weights / feature choices to the public leaderboard | Public score ticks up | Overfits the partial subset; shakeup on the full set | Never — select by local CV |
| Deferring the reproducible notebook entirely to the end | More modelling time now | Best-submission code may be unrecoverable; verification fails at deadline | Polishing can wait; `SEED` + keeping submission-generating code cannot — start P4 |
| Naive global target encoding for region/locality | Big CV jump, easy | Leakage; collapses on the full store set | Only out-of-fold + smoothed, or use CatBoost native categoricals |
| Hand-tuning hyperparameters by eyeballing one validation month | Quick | Overfits one noisy fold; unstable on March 2025 | Only with multi-month CV averaging and variance reported |

## "Looks Done But Isn't" Checklist

Things that appear complete but are missing critical pieces.

- [ ] **Validation harness:** Often missing the gap match — verify the last training month is exactly 1 month before the validation month, and the fold is a whole future month for all stores.
- [ ] **Feature pipeline:** Often missing `shift(1)` on a lag/rolling feature — verify no feature for month T uses data from month ≥ T; verify the March-2025 row is built only from data ≤ Feb 2025.
- [ ] **Monthly-varying features:** Often silently used for the target month — verify each of {promo items, items per receipt, cancellations, working hours} is either dropped or replaced by a lag for March 2025.
- [ ] **Training objective:** Often left at RMSE/L2 — verify the objective approximates MAPE (log target or `1/РТО` weights) AND that early stopping uses a MAPE eval metric.
- [ ] **Target transform:** Often missing the inverse or biased after back-transform — verify `inverse(transform(x))` round-trips and mean(pred)/mean(actual) is measured on CV.
- [ ] **Target encoding:** Often leaky — verify category means are out-of-fold and smoothed; verify single-store localities don't memorise the target.
- [ ] **Reproducibility:** Often fails a clean run — verify Restart→Run All reproduces a byte-identical `test.csv`; verify every model call has a seed.
- [ ] **Submission file:** Often misaligned or oversized — verify exactly 18,657 rows, `new_id` order matches the template, no index column, < 1 MB, `rto` values in ~1M–700M range, no NaN/negatives.
- [ ] **Model selection:** Often done by public LB — verify the chosen final submission was picked by local CV MAPE before its public score was known.
- [ ] **Trend handling:** Often capped by tree extrapolation — verify the model predicts a ratio/residual (not raw level), and predicted March-2025 total is consistent with the panel's trend.

## Recovery Strategies

When pitfalls occur despite prevention, how to recover.

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Target leakage discovered late | MEDIUM | Remove/lag the leaking feature; rebuild features with `shift` discipline; re-run full CV — every prior CV number is void and must be recomputed |
| Random KFold used as the harness | MEDIUM | Discard all CV-based conclusions; build the expanding-window time split; re-evaluate every model and feature decision against it |
| Public-LB overfitting suspected (shakeup risk) | LOW | Stop probing; re-rank all candidate submissions by local CV; pick final by CV only; ignore public ordering |
| RMSE-trained model, MAPE metric | LOW | Switch to log target or `1/РТО` weights + MAPE eval metric; retrain (boosting is fast on this dataset) |
| Transform not inverted in submission | LOW | Apply the inverse; re-validate format and value range; resubmit (attempts are plentiful — 100 allowed) |
| Trees capping the trend | MEDIUM | Re-frame target as growth ratio or residual-over-baseline; add YoY/month features; retrain and re-validate on late months |
| Leaky target encoding | MEDIUM | Replace with out-of-fold + smoothed encoding or CatBoost native categoricals; recompute CV |
| Notebook not reproducible at deadline | HIGH | Reconstruct submission-generating code from saved artifacts; if the exact best-submission code is lost, fall back to the best *reproducible* model — potentially a worse score |
| Submission format wrong | LOW | Rebuild from the template, run the format-validation function, resubmit (if before deadline) |

## Pitfall-to-Phase Mapping

How roadmap phases should address these pitfalls.

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| 1. Target leakage (future / target-month info) | P3 (feature design); P2 (harness mirrors inference info set) | No monthly-varying feature for target month in top importances; March-2025 row built only from ≤ Feb 2025 data |
| 2. Improper cross-validation | P2 (validation harness) | No shuffled splits; folds are single future months; train ends 1 month before validation month; multi-month MAPE with variance reported |
| 3. Public-leaderboard overfitting | P2 (set "select by CV" rule); P5 (apply throughout) | Final submission chosen by local CV before public score seen; CV-vs-public gap logged and stable |
| 4. Optimizing RMSE instead of MAPE | P4 (objective + eval metric); P5 (compare objectives) | Training objective approximates MAPE; early stopping on MAPE; log-target beats raw-L2 on CV |
| 5. MAPE asymmetry & small-denominator blow-ups | P3 (size features); P5 (bias calibration, per-bucket analysis) | Per-РТО-bucket MAPE reported; bias-correction factor tuned on CV; predictions clipped to plausible floor |
| 6. Target transformation mistakes | P4 (transform pair); P5 (bias check) | `inverse(transform(x))` round-trips; CV MAPE in ruble units; mean(pred)/mean(actual) measured |
| 7. Distribution shift + tree extrapolation | P3 (ratio/residual target, YoY & month features); P2 (late-month folds) | Model predicts ratio/residual not raw level; beats growth-rate baseline on Dec/Jan/Feb folds; March total consistent with trend |
| 8. High-cardinality / target-encoding leakage | P3 (encoding strategy) | Encodings out-of-fold + smoothed, or CatBoost native categoricals; single-store localities not memorised |
| 9. Non-reproducibility | P4 (SEED + keep submission code); P6 (final packaging) | Restart→Run All reproduces byte-identical `test.csv`; every model seeded; `pip list` captured |
| 10. Submission-format errors | P4 (build + validate format); P6 (final check) | Format-validation function passes: 18,657 rows, correct `new_id` order, no header/index, < 1 MB, valid `rto` range |

## Sources

- [Pitfalls of MAPE as a forecast accuracy metric — Madhura Ganguly, Medium](https://gangulym23.medium.com/pitfalls-of-mape-as-a-forecast-accuracy-metric-decff6877265)
- [Pitfalls using MAPE as forecast accuracy metric — alitiq Documentation](https://docs.alitiq.com/knowledge/2024/10/16/pitfalls-using-mape-as-forecast-accuracy-metric/)
- [MAPE and the Makridakis Competitions: Why Metrics Matter — Valeriy Manokhin, Medium](https://valeman.medium.com/mape-and-the-makridakis-competitions-why-metrics-matter-a3eba777ebe9)
- [Time Series Forecast Error Metrics you should know — Towards Data Science](https://towardsdatascience.com/time-series-forecast-error-metrics-you-should-know-cc88b8c67f27/)
- [Learnings from Kaggle's Forecasting Competitions — arXiv 2009.07701](https://arxiv.org/pdf/2009.07701)
- [Time Series Cross-Validation: Best Practices — Medium (Paco Sun)](https://medium.com/@pacosun/respect-the-order-cross-validation-in-time-series-7d12beab79a1)
- [Prevent Data Leakage in Cross-Validation — Medium (Paco Sun)](https://medium.com/@pacosun/split-smart-avoiding-data-leakage-in-cross-validation-894863a93553)
- [Kaggle Handbook: Tips & Tricks To Survive a Kaggle Shake-up — Ertuğrul Demir, Medium](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-tips-tricks-to-survive-a-kaggle-shake-up-23675beed05e)
- [The dangers of overfitting: a Kaggle postmortem — Greg Park](https://gregpark.io/blog/Kaggle-Psychopathy-Postmortem)
- [shakeup — Kaggle leaderboard shake-up analysis, GitHub (davidthaler)](https://github.com/davidthaler/shakeup)
- [K-Fold Target Encoding for High Cardinality Features — Mukesh Kumar, Medium](https://medium.com/accredian/k-fold-target-encoding-for-high-cardinality-features-b7f82f6efb77)
- [Regularized target encoding outperforms traditional methods — arXiv 2104.00629](https://arxiv.org/pdf/2104.00629)
- [Honey, I shrunk the target variable (log transform & MAPE) — Florian Wilhelm](https://florianwilhelm.info/2020/05/honey_i_shrunk_the_target_variable/)
- [Custom Objective and Evaluation Metric — XGBoost documentation](https://xgboost.readthedocs.io/en/stable/tutorials/custom_metric_obj.html)
- [Forecasting with XGBoost and LightGBM (tree extrapolation limits) — Skforecast Docs](https://skforecast.org/0.13.0/user_guides/forecasting-xgboost-lightgbm)
- [Sales forecasting in retail: what we learned from the M5 competition — Artefact, Medium](https://medium.com/artefact-engineering-and-data-science/sales-forecasting-in-retail-what-we-learned-from-the-m5-competition-445c5911e2f6)
- [Time-Series Forecasting: Comparing Transform Techniques for Tree-Based Models — Snowflake Engineering Blog](https://www.snowflake.com/en/engineering-blog/time-series-forecasting-comparing-transform-techniques-tree-based-models/)

---
*Pitfalls research for: tabular monthly retail-turnover forecasting competition (HSE × X5 «Градиент роста»)*
*Researched: 2026-05-20*
