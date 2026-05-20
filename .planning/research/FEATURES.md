# Feature Research

**Domain:** Tabular ML — monthly retail-store turnover (РТО) forecasting, single-month horizon, balanced panel
**Researched:** 2026-05-20
**Confidence:** HIGH (core techniques verified across multiple sources incl. M5 competition post-mortems, CatBoost/XGBoost/LightGBM official docs, scikit-learn docs)

> Scope note: "Features" here means BOTH ML feature-engineering techniques AND solution capabilities
> (validation design, target transforms, ensembling, tuning). All are categorized as table stakes,
> differentiators, or anti-features for a competitive X5 hackathon solution.

---

## The Defining Constraint (read this first)

The single fact that shapes every decision below: **for the target month (March 2025), the four
monthly-varying columns — avg promo items/receipt, avg items/receipt, avg cancellations, working
hours/day — DO NOT EXIST.** They are present for all 26 training months but absent for the prediction
month.

This is a *train/inference feature mismatch*. A model trained naively on those columns will lean on
them heavily (they correlate with current РТО) and then have nothing to feed them at inference. Every
feature-engineering choice must answer: "Can I compute this for March 2025 using only Jan 2023 – Feb
2025 history plus static store attributes?" If not, the feature is unusable as-is. The strategies for
this are spelled out in the dedicated section below — it is the highest-leverage problem in the project.

---

## Feature Landscape

### Table Stakes (Solution Is Weak Without These)

Omitting any of these means losing to the ≈9.7% MAPE baseline or barely matching it. None are optional.

| Feature / Capability | Why Expected | Complexity | Notes |
|---|---|---|---|
| **РТО lag features** (lag-1, lag-2, lag-3, lag-6, lag-12, lag-13) | Last-month and same-month-last-year turnover are the dominant predictors; the demo baseline is literally a growth rate over lags | LOW | All computable for March 2025 from history. lag-1 = Feb 2025, lag-12 = Mar 2024, lag-13 = Feb 2024. Build via `groupby(new_id).shift(k)`. |
| **Rolling-window stats on РТО** (mean/std/min/max over last 3, 6, 12 months) | Smooths month-to-month noise, captures recent level and volatility; near-universal in M5 top solutions | LOW–MED | Window must end at lag-1 (use closed/shifted window) to stay leak-free. std captures store volatility — useful since MAPE penalizes errors on stable stores. |
| **Year-over-year & month-over-month growth ratios** | The organizers' baseline is a growth-rate model; ratios normalize across the 1.2M–656M РТО range so the model learns relative dynamics | LOW | `РТО_lag1 / РТО_lag13`, `РТО_lag12 / РТО_lag24` (24 months available), `mean(last 3) / mean(prev 3)`. Watch division by zero (no zeros in target here, but guard anyway). |
| **Month / seasonality encoding** | March has its own seasonal level; 26 months gives 2 full cycles + 2 extra months to learn it | LOW | Pass `Месяц` as categorical to CatBoost, OR cyclical sin/cos, OR explicit "same-month historical mean" per store. For boosting, plain integer/categorical month is enough; sin/cos mainly helps linear models. |
| **Static store features used directly** (region, settlement, population, households, traffic, площадь category, registers, alcohol flag, nearby POIs) | These are fully known for March 2025 and explain large РТО differences between stores; free signal | LOW | These never have the unknown-future problem — they are constant per store. |
| **Per-store target-derived aggregates** (store's own mean/median/trend of РТО over full history) | Encodes "how big is this store" — the strongest store-identity signal; substitutes for a store-ID embedding | LOW | `groupby(new_id).РТО` mean/median over months strictly before target. This is leak-free *because* the target month is excluded. Critically valuable. |
| **Native categorical handling for region (67 values), settlement, площадь, открытие** | High-cardinality categoricals must be encoded without leakage; region especially | LOW (CatBoost) / MED (manual) | **Recommendation: use CatBoost with `cat_features`** — ordered target statistics handle 67-value region natively, leak-free, no preprocessing. For LightGBM use native `categorical_feature`. Avoid one-hot for region. |
| **Honest time-based validation** (train ≤ Jan 2025 → validate Feb 2025, the most recent month) | The public leaderboard is partial; PROJECT.md explicitly forbids tuning to it. A held-out *last month* is the only trustworthy estimate of March performance | MED | Validation must replicate the inference setup exactly: drop the monthly-varying columns for the validation month too, or it overstates accuracy. This is the #1 self-deception risk. |
| **MAPE-aware target handling** | Metric is MAPE and the scoring curve is convex — every saved percent matters more. MSE-trained models over-weight the 656M stores | MED | Either log-transform the target (MSE on log ≈ relative error), train on `РТО/РТО_lag1` ratio, or apply sample weights ∝ 1/РТО. See Target Transformation section. |
| **Gradient boosting model** (CatBoost and/or LightGBM) | Standard for tabular regression at this size (485k rows, ~24 cols); fast, strong, handles mixed types | LOW | CatBoost first (best categorical handling, robust defaults). LightGBM as a second, decorrelated model for ensembling. |
| **Reproducible pipeline** (fixed seed, deterministic feature build, `pip list`) | Required for Task B prize verification; a non-reproducible notebook is disqualified regardless of MAPE | LOW | Fix `random_state`/`seed` everywhere; avoid nondeterministic ops; pin versions. |

### Differentiators (Win Competitions / Beat the Baseline by Margin)

These are where points are gained beyond a competent baseline. Prioritize by effort/reward.

| Feature / Capability | Value Proposition | Complexity | Notes |
|---|---|---|---|
| **Lag/rolling features built on the *monthly-varying* columns** (promo, items/receipt, cancellations, hours) instead of the raw columns | Converts unusable future-unknown columns into usable history: their lag-1, lag-12, rolling means ARE known for March 2025 | MED | This is the key trick. Don't feed raw promo for March (doesn't exist) — feed `promo_lag1`, `promo_lag12`, `promo_roll3_mean`. Recovers most of the lost signal. See dedicated section. |
| **Predict the growth ratio, not absolute РТО** (target = `РТО_target / РТО_lag1`, multiply back) | Removes store-size scale entirely; model only learns *change*, which is what's hard. Directly aligned with MAPE and the organizers' baseline framing | MED | Strong, low-risk. Back-transform: `pred_РТО = ratio_pred * РТО_Feb2025`. Anchor (lag-1) is always known. Combine with sane ratio clipping. |
| **Log-transform target with MSE objective** | Makes the loss approximate relative error; stabilizes the heavy РТО skew so big stores don't dominate gradients | LOW | `y = log(РТО)`, predict, `exp()` back. Apply a small variance/Jensen correction if optimizing pure MAPE (the median-vs-mean effect). Cheap, robust, works well with ratio approach too. |
| **Out-of-fold / smoothed target encoding for region** (if not using CatBoost native) | If using LightGBM/XGBoost, K-fold or leave-one-out target encoding of region/settlement with global-mean smoothing extracts more than label encoding | MED | Formula: `enc = (n·cat_mean + k·global_mean)/(n+k)`. MUST be out-of-fold or LOO to avoid leakage. Largely redundant if CatBoost native handles it — pick one. |
| **Trend / slope features** (linear-regression slope of РТО over last 6/12 months per store) | Captures whether a store is growing or declining — directly improves the directional part of the forecast | MED | Fit slope per store on trailing window; one scalar feature. Also "months since РТО peak", "current vs trailing-max ratio". |
| **Multi-model ensemble / blending** (CatBoost + LightGBM + XGBoost, weighted average) | Decorrelated GBMs reduce variance; typical 0.1–0.5% metric gain, and the convex scoring curve makes that gain disproportionately valuable near the prize threshold | MED | Simple weighted average or rank-average of 2–3 strong, *different* models. Tune weights on the held-out month, not the leaderboard. |
| **Stacking with out-of-fold predictions** (meta-model on base-model OOF preds) | Can beat a flat blend when base models have systematically different errors | HIGH | Only worth it after blending is done and validated. OOF generation must respect time order. Risk: overfits the small validation set — diminishing returns in a 10-day project. |
| **Hyperparameter tuning** (Optuna / grid on depth, learning rate, leaves, L2, iterations) | Default GBM params are decent but tuning depth/regularization/early-stopping on the held-out month yields a real, repeatable gain | MED | Use early stopping on the validation month. Tune modestly — over-tuning to one validation month is itself overfitting. Fix the search seed for reproducibility. |
| **Store-cluster / segment aggregate features** (mean РТО growth by region, by площадь category, by settlement type for the target month's history) | Borrows strength across similar stores ("global model" cross-series learning) — helps stores with noisy individual history | MED | e.g. region-level average MoM growth into Feb 2025 as a feature. Must be computed only from data before the target month. |
| **Calendar / structural features** (days in month, store age in months from `Дата открытия` category, working-days proxy) | March has 31 days vs Feb 28 — a meaningful turnover difference; store maturity affects growth | LOW | Days-in-month is fully known. Store age derivable from the open-date category + current month. |
| **Recursive forecasting awareness** (single-step only here) | The horizon is exactly one month, so no recursion is needed — but knowing this lets you use lag-1 directly and confidently | LOW | M5 found recursive models more accurate but unstable; for a 1-step horizon the question is moot — a direct single-step model is correct and simplest. |

### Anti-Features (Tempting, but Deliberately DO NOT Do)

| Anti-Feature | Why It's Tempting | Why It's Problematic | Do This Instead |
|---|---|---|---|
| **Feeding raw monthly-varying columns** (promo, items/receipt, cancellations, hours) **as same-month features** | They correlate strongly with current РТО; model loves them in CV | They are *absent* for March 2025. The model will silently break or you must impute — imputation guesses degrade accuracy and inflate CV vs LB gap | Replace with their **lags and rolling stats** (which exist for March), or drop them. Validate with them dropped for the validation month too. |
| **Tuning anything to the public leaderboard** | The LB gives instant feedback and feels like progress | LB is scored on a *subset* of stores; final score is on all 18,657. PROJECT.md explicitly bans this. Optimizing LB = overfitting a partial sample | Trust the held-out-last-month validation. Use LB only as a loose sanity check (1–2 submissions). |
| **Random K-fold CV (shuffled rows across months)** | Standard sklearn habit; gives smooth-looking scores | Leaks future into past — a store's Mar 2024 row predicts its Jan 2024 row. CV will look great and March will be a shock | Time-based split: train on earlier months, validate on the latest month(s). |
| **Plain target encoding computed on the full dataset** | Simple one-liner; powerful for region | Direct target leakage — encodes each row using its own target. Massive train/val gap | CatBoost native ordered TS, OR out-of-fold / leave-one-out encoding with smoothing. |
| **One-hot encoding region (67) / settlement** | Familiar, "safe" default | 67+ sparse columns, slower training, weaker splits, overfitting on rare regions; settlement cardinality far worse | CatBoost/LightGBM native categorical handling. |
| **Deep learning / time-series transformers (N-BEATS, TFT, LSTM)** | "State of the art" for sequences; sounds impressive | Overkill for 485k tabular rows; slow to iterate; PROJECT.md explicitly out-of-scope; GBM wins tabular benchmarks at this scale anyway | Gradient boosting. |
| **Long-horizon recursive multi-step machinery** | Common in forecasting tutorials | The horizon is a single month — recursion adds error accumulation and complexity for zero benefit | Direct single-step model with lag-1 as input. |
| **Heavy stacking (multi-layer meta-models) early** | Kaggle folklore says stacking wins | Tiny gains, large overfit risk on one validation month, eats days of the 10-day budget | Get one solid model + a 2–3 model blend first; stack only if time remains. |
| **Predicting absolute РТО with a plain MSE objective and no transform** | Default GBM regression setup | MSE chases the 656M stores; MAPE (and the convex score) cares about *every* store's percentage error equally. Big stores get over-fit, small stores under-served | Log-transform OR ratio target OR `1/РТО` sample weights — align the loss with MAPE. |
| **Imputing the unknown March monthly features with the dataset mean** | Quick fix to keep the columns | A flat constant for all 18,657 stores destroys the column's signal and creates a train/inference distribution shift | Use lags of those columns, or drop them outright. |
| **Inventing/scraping external data** | More features = better, usually | Explicitly disallowed; risks disqualification; not reproducible for Task B | Use only `train_2.csv`; extract more from history instead. |
| **Maximizing leaderboard submissions (100 available)** | "Why not use them all" | Each submission tempts LB-chasing; encourages overfitting the partial set | Submit deliberately — a few checkpoints tied to validation improvements. |

---

## The Unknown-Monthly-Features Problem (Dedicated Strategy)

**Problem restated:** Columns `avg promo items/receipt`, `avg items/receipt`, `avg cancellations`,
`working hours/day` exist for Jan 2023–Feb 2025 but are missing for March 2025 (the prediction month).

**Why a naive model fails:** Boosting will assign high importance to these same-month columns because
they co-move with same-month РТО. At inference there is no March value to supply. Options that *fail*:
imputing a constant (distribution shift, signal destroyed) or leaving them NaN with values trained in
(model's learned reliance has nothing to act on).

**Concrete strategies (in recommended priority order):**

1. **Lag the volatile columns (primary strategy).** For each monthly-varying column, create
   `col_lag1`, `col_lag12`, `col_roll3_mean`, `col_roll6_mean`. These are computed from history and
   are fully available for March 2025 (`promo_lag1` = Feb 2025 promo, etc.). Then **drop the raw
   same-month columns entirely.** This converts unusable features into usable ones and recovers most
   of their predictive value. Complexity: MED. Highest reward.

2. **Validate with the same columns dropped.** When holding out Feb 2025 as the validation month,
   the validation rows must NOT see same-month volatile columns either — only their lags. Otherwise
   CV is optimistic and won't predict March. This is a correctness requirement, not an option.

3. **Predict a ratio / use log target so the anchor carries the level.** With target =
   `РТО / РТО_lag1`, the model only needs to predict *change*; the always-known lag-1 supplies the
   level. This reduces dependence on any same-month signal. Complexity: MED.

4. **Optional: forecast the volatile columns first (two-stage).** Build a small model to predict
   March's promo/items/etc. from their own history, then feed predictions into the РТО model.
   Complexity: HIGH, modest reward — usually not worth it in a 10-day budget; the lag approach
   captures most of the benefit. Treat as a stretch experiment only.

**Decision:** Strategies 1 + 2 + 3 are table stakes / strong differentiators and should all be done.
Strategy 4 is optional and low-priority.

---

## Target Transformation for MAPE (Dedicated Note)

MAPE weights every store's percentage error equally; a plain MSE objective does not. Three compatible
approaches, best combined:

- **Log-transform** `y = log(РТО)` → predict → `exp()`. MSE-on-log approximates relative error.
  Note the Jensen/median-vs-mean effect: `exp(mean of log)` estimates the geometric mean / median, so
  for pure MAPE optimization a small negative variance correction can be applied — but in practice the
  raw log model is already a strong MAPE performer. Complexity: LOW. Confidence: HIGH.
- **Ratio target** `y = РТО / РТО_lag1` → predict → multiply by `РТО_lag1`. Removes store scale,
  aligns naturally with both MAPE and the organizers' growth-rate baseline. Complexity: MED.
- **Sample weighting** `weight ∝ 1/РТО` with a normal objective — makes the optimizer care
  proportionally about small stores. Complexity: LOW. A simpler alternative to a custom MAPE objective.

A custom MAPE objective (gradient/hessian) is possible in XGBoost/LightGBM but MAPE is not twice-
differentiable cleanly (constant-magnitude gradient, ~zero hessian) — it tends to be unstable. Prefer
log-transform or ratio target plus an MAE/Huber objective over a hand-rolled MAPE loss. Use MAPE only
as the *evaluation* metric / early-stopping metric.

---

## Feature Dependencies

```
Honest time-based validation (last-month holdout)
    └──required by──> Hyperparameter tuning (needs a trustworthy signal)
    └──required by──> Ensemble weight selection
    └──required by──> Target-transform choice (must be A/B'd on a real holdout)

РТО lag features
    └──required by──> Rolling-window stats (windows are over lagged values)
    └──required by──> Growth-rate / YoY ratio features
    └──required by──> Ratio target (target = РТО / РТО_lag1)
    └──required by──> Trend / slope features

Lag features on monthly-varying columns
    └──depends on──> "raw same-month volatile columns dropped" decision
    └──enables────> usable signal for the March 2025 prediction row

CatBoost native categorical handling
    ──conflicts with / replaces──> manual out-of-fold target encoding
        (do ONE, not both, for region/settlement)

Out-of-fold predictions
    └──required by──> Stacking meta-model

Single solid model + blend
    └──prerequisite of──> Stacking (don't stack before a blend works)
```

### Dependency Notes

- **Time-based validation gates everything tunable.** Tuning, ensembling, and target-transform
  selection are only meaningful if measured on a leak-free last-month holdout. Build validation first.
- **Lag features are the root** of rolling stats, growth ratios, trend features, and the ratio
  target. They are the first feature-engineering task.
- **Volatile-column lags depend on the drop decision.** Decide early: raw same-month volatile
  columns are dropped; only their lags/rollings survive. This decision propagates to the validation
  design (validation month must also have them dropped).
- **CatBoost native vs manual target encoding is an either/or.** Doing both double-encodes region and
  wastes effort. With CatBoost as the primary model, prefer native handling.
- **Stacking depends on a working blend and on OOF predictions.** It is last, optional, and time-
  budget-gated.

---

## MVP Definition

### Launch With (v1 — first submission that beats the ≈9.7% baseline)

- [ ] Time-based split (train ≤ Jan 2025, validate Feb 2025) with volatile columns dropped for the validation month — *the trust anchor*
- [ ] РТО lag features (1, 2, 3, 6, 12, 13) — *dominant predictors*
- [ ] Rolling РТО stats (mean/std over 3, 6, 12 months, leak-free closed window) — *recent level & volatility*
- [ ] YoY and MoM growth ratios — *the baseline's core idea, scale-normalized*
- [ ] All static store features passed through — *free, fully-known signal*
- [ ] Per-store historical РТО mean/median — *store-identity signal*
- [ ] CatBoost with native `cat_features` for region/settlement/площадь/открытие/месяц — *leak-free high-cardinality handling*
- [ ] Raw monthly-varying columns dropped; their lag-1 / lag-12 / rolling means added instead — *solves the unknown-future problem*
- [ ] Log-transform OR ratio target — *MAPE alignment*
- [ ] Reproducible build: fixed seed, deterministic feature pipeline — *Task B requirement, do from day one*

### Add After Validation (v1.x — once v1 beats baseline on the holdout)

- [ ] Trend / slope features per store (6- and 12-month) — trigger: v1 stable, want directional accuracy
- [ ] LightGBM as a second model + simple weighted blend — trigger: CatBoost validated, want variance reduction
- [ ] Hyperparameter tuning with early stopping (Optuna) — trigger: feature set frozen
- [ ] Store-segment / region-level aggregate growth features — trigger: individual-store noise visible in errors
- [ ] Calendar features (days-in-month, store age) — trigger: cheap, add anytime

### Future Consideration (v2+ — only if time remains in the 10 days)

- [ ] Stacking meta-model on OOF predictions — defer: small gain, overfit risk on one holdout month
- [ ] Two-stage forecasting of the volatile columns themselves — defer: high effort, lag approach already captures most value
- [ ] Custom MAPE objective with tuned gradient/hessian — defer: unstable; log/ratio target is the safer route
- [ ] Multi-window ensemble (models trained to different cutoff months) — defer: nice robustness, not essential

---

## Feature Prioritization Matrix

| Feature / Capability | Model Value | Implementation Cost | Priority |
|---|---|---|---|
| Time-based last-month validation | HIGH | MEDIUM | P1 |
| РТО lag features (1,2,3,6,12,13) | HIGH | LOW | P1 |
| Rolling РТО stats (mean/std/min/max) | HIGH | LOW | P1 |
| YoY / MoM growth ratios | HIGH | LOW | P1 |
| Static store features pass-through | HIGH | LOW | P1 |
| Per-store historical РТО aggregates | HIGH | LOW | P1 |
| CatBoost native categorical handling | HIGH | LOW | P1 |
| Lags of monthly-varying columns (+ drop raw) | HIGH | MEDIUM | P1 |
| Log-transform / ratio target for MAPE | HIGH | MEDIUM | P1 |
| Reproducible deterministic pipeline | HIGH | LOW | P1 |
| Trend / slope features | MEDIUM | MEDIUM | P2 |
| LightGBM second model + blend | MEDIUM | MEDIUM | P2 |
| Hyperparameter tuning (Optuna + early stopping) | MEDIUM | MEDIUM | P2 |
| Store-segment aggregate growth features | MEDIUM | MEDIUM | P2 |
| Calendar features (days-in-month, store age) | LOW–MEDIUM | LOW | P2 |
| Out-of-fold target encoding (if not CatBoost native) | MEDIUM | MEDIUM | P3 (skip if CatBoost) |
| Stacking meta-model | LOW–MEDIUM | HIGH | P3 |
| Two-stage volatile-column forecasting | LOW–MEDIUM | HIGH | P3 |
| Custom MAPE gradient/hessian objective | LOW | HIGH | P3 |

**Priority key:** P1 = must have for the first competitive submission · P2 = add once P1 validated ·
P3 = nice to have, time-budget permitting.

---

## Competitor / Reference Approach Analysis

| Technique | M5 (Walmart) top solutions | Generic retail GBM forecasting | Our X5 approach |
|---|---|---|---|
| Core model | LightGBM ensembles (per store / category / dept) | CatBoost / LightGBM / XGBoost | CatBoost primary + LightGBM for blend |
| Dominant features | Lag + rolling-window aggregations on sales & price | Lags, rolling means, calendar | РТО lags + rollings + growth ratios + static geo |
| Categorical handling | Calendar/categorical features, native or encoded | CatBoost native target statistics | CatBoost native `cat_features` (region 67-value) |
| Horizon strategy | 28-day, recursive vs direct (recursive better, unstable) | Varies | Single-step direct — no recursion needed |
| Target handling | Sales level; some tweedie/weighting | Log or level | Log-transform OR ratio target (MAPE-aligned) |
| Validation | Hold out latest period, mimic competition window | Walk-forward / expanding window | Hold out Feb 2025, volatile cols dropped |
| Ensembling | Equal-weighted average of many LightGBMs | Blend / stack | 2–3 model weighted blend; stack only if time |
| Future covariates | Known calendar/price provided; unknown ones lagged | Lag unknown drivers | Lag the 4 volatile columns; drop raw same-month |

Key transferable lesson from M5: the highest-importance features were *lag and rolling-window
transformations of the target*, and winners favored equal-weighted blends of decorrelated GBMs over
elaborate stacking. Both apply directly here.

---

## Sources

- M5 competition learnings — Artefact engineering blog: https://medium.com/artefact-engineering-and-data-science/sales-forecasting-in-retail-what-we-learned-from-the-m5-competition-445c5911e2f6
- "Learnings from Kaggle's Forecasting Competitions" (arXiv 2009.07701): https://arxiv.org/pdf/2009.07701
- M5 accuracy competition results & findings (ScienceDirect): https://www.sciencedirect.com/science/article/pii/S0169207021001874
- CatBoost categorical features (official docs): https://catboost.ai/docs/en/features/categorical-features
- CatBoost one-hot vs target encoding (GeeksforGeeks): https://www.geeksforgeeks.org/machine-learning/catboosts-categorical-encoding-one-hot-vs-target-encoding/
- Target transformation & percentage-error metrics — Florian Wilhelm: https://florianwilhelm.info/2020/05/honey_i_shrunk_the_target_variable/
- XGBoost custom objective & metric (official docs): https://xgboost.readthedocs.io/en/stable/tutorials/custom_metric_obj.html
- LightGBM parameters (official docs): https://lightgbm.readthedocs.io/en/latest/Parameters.html
- Lagged features for time series forecasting (scikit-learn docs): https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html
- K-fold / leave-one-out target encoding for overfitting (category_encoders issue #133): https://github.com/scikit-learn-contrib/categorical-encoding/issues/133
- Ensembling with blending and stacking — The Kaggle Book, Ch.10: https://www.oreilly.com/library/view/the-kaggle-book/9781835083208/Text/Chapter_10.xhtml
- Local vs. Global Models for Hierarchical Forecasting (arXiv 2411.06394): https://arxiv.org/abs/2411.06394
- Walk-forward / time-series cross-validation (MachineLearningMastery): https://machinelearningmastery.com/backtest-machine-learning-models-time-series-forecasting/

---
*Feature research for: tabular monthly retail-store turnover forecasting (X5 «Градиент роста» hackathon)*
*Researched: 2026-05-20*
