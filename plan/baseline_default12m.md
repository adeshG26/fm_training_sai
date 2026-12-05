# Plan: Baselines for the default-in-12-months MLP

## Context

The MLP trained on foundation-model embeddings ([train_mlp_default12m.py](../train_mlp_default12m.py)) got these pooled out-of-fold results:

| Metric | Value | 95% range |
|---|---|---|
| ROC AUC | 0.765 | 0.70–0.82 |
| PR AUC | 0.015 | |
| recall@5% | 0.21 (9 of 42 defaulters) | |
| Brier | 0.082 | |

These numbers mean little without a point of comparison. The repo already has everything needed to build baselines:
- the labels at `pragmatiq/data/client/labels/default_12m.parquet` (9,246 customers, 42 defaulters, one cut date of 2027-10-01);
- the raw tables in [data/](../../data/), whose `customer_id` matches the label `user_id` for 100% of customers;
- LightGBM, already installed in `pragmatiq/.venv`.

**Question this answers:** do the embeddings beat ordinary feature engineering, and do they add anything on top of it?

## Step 0: Save this plan into the repo

Create the folder `fm_training_sai/plan/` and save this plan there as `fm_training_sai/plan/baseline_default12m.md`.

## Step 1: Point-in-time feature build

New file `fm_training_sai/build_features_default12m.py`. It writes one row per customer to `fm_training_sai/outputs/features_default12m.parquet`.

**Leakage rule.** The raw data runs to 2028-09-30, and about 30% of its rows fall after the cut date. That is exactly the 12-month window the label covers.
- Every table is filtered to rows strictly before `CUT = 2027-10-01`, the same constant as [pragmatiq/precut.py](../pragmatiq/precut.py).
- Snapshots: use the latest `snapshot_date` before the cut.
- Events: use look-back windows of 3, 6 and 12 months ending at the cut.
- The script asserts that no row it used is dated on or after the cut.

**Features by table** (about 60–100 columns in total):

| Table | Features |
|---|---|
| `product_snapshot` (latest before cut, aggregated over the customer's products) | `max(days_delinquent)`, `sum(overdue_amount)`, `max(instalments_missed_count)`, utilisation (`current_balance / credit_limit`), product count by `product_type`, share of products with a missed or late `last_payment_status` |
| `product_snapshot` (trend over the previous 6 and 12 months) | max DPD seen, number of months with DPD > 0, change in utilisation |
| `customer_snapshot` (latest before cut) | `credit_score_bureau`, `credit_score_internal`, `total_aum`, `wealth_band`, `age_band`, the `has_*` holding flags, `risk_profile_code` |
| `customer_profile` | `income_band`, `employment_status`, `occupation_category`, `kyc_risk_rating`, `cust_segment`, tenure in days at the cut |
| `collections_case` + `collections_case_snapshot` | case count, max `case_open_dpd`, outstanding amount at assignment, broken-promise count, amount collected |
| `product_event` | number of limit decreases or increases, applications and their rejection rate |
| `txn_event` (3, 6 and 12-month windows) | transaction count and value, debit/credit ratio, decline count (especially insufficient-funds declines), mean and minimum `balance_before`, change between the 3-month and 12-month windows |

**Fields excluded as possible leaks:** `customer_profile` columns that describe state after the cut (`relationship_close_date`, `customer_is_active`, `is_cust_stat_clr_y_n`). These are kept only if their date is earlier than the cut.

**Handling large tables:** `txn_event` (383 MB) and `interaction_event` (162 MB) are read one file at a time, keeping only the needed columns. `session` and `interaction_event` are skipped in this first version.

Categorical columns are stored as the pandas `category` type so LightGBM can handle them natively. Missing values stay as NaN.

## Step 2: Training and evaluation script

New file `fm_training_sai/train_baselines_default12m.py`.

**Reused unchanged from `train_mlp_default12m.py`** (imported, not copied): `load_data`, `ranking_metrics`, `bootstrap_ranges`, `threshold_metrics`, `best_f1_threshold`, `plot_eval`.

**Identical evaluation protocol, so the numbers compare directly with the MLP:**
- `StratifiedKFold(5, shuffle=True, random_state=0)` over the same rows;
- an inner stratified 20% validation split, used for early stopping and threshold selection;
- pooled out-of-fold metrics and 1,000 bootstrap resamples.

**Models, chosen with `--model`:**

| Model | Input | Settings |
|---|---|---|
| `lr_emb` | embeddings | `StandardScaler` + `LogisticRegression(C=1.0)`, matching notebook 04 |
| `lgbm_feat` | hand-made features | LightGBM, ~15 leaves, `min_child_samples` ≈ 50, strong regularisation, early stopping on validation average precision, `scale_pos_weight` off by default |
| `lgbm_feat_emb` | features + 192 embedding columns | same LightGBM settings |

`scale_pos_weight` is off by default so the Brier score stays meaningful.

**Outputs:** each run writes to `outputs/<model>_default12m/`, using the same files as the MLP run: `metrics.json`, `per_fold_metrics.csv`, `oof_predictions.parquet`, plots and, for LightGBM, `feature_importance.csv`.

## Step 3: Comparison report

New file `fm_training_sai/compare_runs.py`. It reads every `outputs/*_default12m/metrics.json` and prints one table with these columns:

- ROC AUC and its 95% range
- PR AUC
- recall@5%
- lift@5%
- KS
- Brier

It also runs a paired bootstrap on the out-of-fold scores (MLP against each baseline) and reports the AUC difference with its 95% range. If that range includes 0, the two models count as a tie. With only 42 positives, differences smaller than about 0.05 are expected to be ties.

## Commands for you to run

I don't launch these myself.

```bash
cd fm_training_sai
pragmatiq/.venv/bin/python build_features_default12m.py
pragmatiq/.venv/bin/python train_baselines_default12m.py --model lr_emb
pragmatiq/.venv/bin/python train_baselines_default12m.py --model lgbm_feat
pragmatiq/.venv/bin/python train_baselines_default12m.py --model lgbm_feat_emb
pragmatiq/.venv/bin/python compare_runs.py
```

## Verification

**Leakage check.** The feature script prints the latest date it used from every table; each must be earlier than 2027-10-01. If `lgbm_feat` reaches an AUC above about 0.95, treat that as a leak until proven otherwise, and look at the top features in `feature_importance.csv`.

**Alignment check.** All runs must contain the same customers (n = 9,246 with 42 positives) and use the same fold assignments. `compare_runs.py` asserts that the `fold` column in each `oof_predictions.parquet` matches the MLP's.

**Sanity check.** Every model's pooled out-of-fold ROC AUC must be above 0.5.

## How to read the outcome

| Result | Meaning |
|---|---|
| `lgbm_feat` ≥ MLP | The embeddings don't yet beat plain features. |
| `lgbm_feat_emb` > `lgbm_feat` | The embeddings add signal on top of plain features: the best case for the foundation model. |
| `lr_emb` ≈ MLP | The MLP's extra capacity isn't helping, so a linear model on the embeddings is enough. |
