"""Baselines for the default-in-12-months task, evaluated exactly like train_mlp_default12m.py.

Same customers, same row order, same StratifiedKFold(5, shuffle, random_state=0) outer folds,
same inner 20% stratified validation split (random_state=fold), same metrics and bootstrap,
so the numbers line up one-to-one with outputs/mlp_default12m.

Models (--model)
    lr_emb         StandardScaler + LogisticRegression(C=1.0) on the 192-dim embeddings (as notebook 04)
    lgbm_feat      LightGBM on hand-made point-in-time features (build_features_default12m.py)
    lgbm_feat_emb  LightGBM on features + embeddings

Outputs (in outputs/<model>_default12m/)
    metrics.json, per_fold_metrics.csv, oof_predictions.parquet, plots/evaluation.png,
    feature_importance.csv (LightGBM only)

Run from fm_training_sai/:
    pragmatiq/.venv/bin/python build_features_default12m.py        # once
    pragmatiq/.venv/bin/python train_baselines_default12m.py --model lgbm_feat
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# reuse the MLP script's data loading, metrics and plots so both are measured identically
from train_mlp_default12m import (
    PRAG,
    best_f1_threshold,
    bootstrap_ranges,
    load_data,
    plot_eval,
    ranking_metrics,
    threshold_metrics,
)

HERE = Path(__file__).resolve().parent
MODELS = ("lr_emb", "lgbm_feat", "lgbm_feat_emb")


def parse_args() -> argparse.Namespace:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", choices=MODELS, required=True)
    a.add_argument("--embeddings", type=Path, default=PRAG / "embeddings.parquet")
    a.add_argument("--labels", type=Path, default=PRAG / "data/client/labels/default_12m.parquet")
    a.add_argument("--features", type=Path, default=HERE / "outputs/features_default12m.parquet")
    a.add_argument("--out", type=Path, default=None, help="default: outputs/<model>_default12m")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--val-frac", type=float, default=0.2)
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="LightGBM seed ensemble per fold")
    a.add_argument("--top-frac", type=float, default=0.05)
    a.add_argument("--n-boot", type=int, default=1000)
    # LightGBM: small trees + strong regularisation, only ~27 positives per training part
    a.add_argument("--lr", type=float, default=0.02)
    a.add_argument("--num-leaves", type=int, default=15)
    a.add_argument("--min-child-samples", type=int, default=50)
    a.add_argument("--feature-fraction", type=float, default=0.7)
    a.add_argument("--lambda-l2", type=float, default=10.0)
    a.add_argument("--max-rounds", type=int, default=2000)
    a.add_argument("--early-stop", type=int, default=100)
    a.add_argument("--scale-pos-weight", type=float, default=1.0,
                   help="1.0 = no reweighting, keeps probabilities calibrated (Brier meaningful)")
    a.add_argument("--C", type=float, default=1.0, help="LogisticRegression inverse regularisation")
    args = a.parse_args()
    args.out = args.out or HERE / f"outputs/{args.model}_default12m"
    return args


def build_matrix(args, x_emb: np.ndarray, ids: pd.DataFrame) -> pd.DataFrame:
    """Design matrix in the SAME row order as load_data() (so the folds match the MLP run)."""
    emb = pd.DataFrame(x_emb, columns=[f"emb_{i}" for i in range(x_emb.shape[1])])
    if args.model == "lr_emb":
        return emb
    feats = pd.read_parquet(args.features)
    X = ids.merge(feats, left_on="user_id", right_on="customer_id", how="left", validate="one_to_one")
    assert (X.user_id.to_numpy() == ids.user_id.to_numpy()).all(), "row order changed in merge"
    missing = X.customer_id.isna().sum()
    print(f"features: {feats.shape[1] - 1} columns | labelled customers without a feature row: {missing}")
    X = X.drop(columns=["user_id", "customer_id"]).reset_index(drop=True)
    if args.model == "lgbm_feat_emb":
        X = pd.concat([X, emb], axis=1)
    return X


def fit_predict_lr(args, Xa, ya, Xv, Xt):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=5000))
    m.fit(Xa, ya)
    return m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1], None, [None]


def fit_predict_lgbm(args, Xa, ya, Xv, yv, Xt):
    pv, pt, imps, iters = np.zeros(len(Xv)), np.zeros(len(Xt)), [], []
    for s in args.seeds:
        params = dict(objective="binary", learning_rate=args.lr, num_leaves=args.num_leaves,
                      min_child_samples=args.min_child_samples, feature_fraction=args.feature_fraction,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=args.lambda_l2,
                      scale_pos_weight=args.scale_pos_weight, metric="average_precision",
                      seed=s, deterministic=True, num_threads=4, verbose=-1)
        dtr = lgb.Dataset(Xa, ya)
        dva = lgb.Dataset(Xv, yv, reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round=args.max_rounds, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(args.early_stop, verbose=False)])
        pv += booster.predict(Xv, num_iteration=booster.best_iteration)
        pt += booster.predict(Xt, num_iteration=booster.best_iteration)
        imps.append(pd.Series(booster.feature_importance("gain"), index=Xa.columns))
        iters.append(booster.best_iteration)
    n = len(args.seeds)
    return pv / n, pt / n, sum(imps) / n, iters


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plots").mkdir(exist_ok=True)
    t0 = time.time()
    print(f"model: {args.model} | out: {args.out}")

    x_emb, y, ids = load_data(args.embeddings, args.labels)
    X = build_matrix(args, x_emb, ids)
    print(f"design matrix: {X.shape}")
    frac = args.top_frac

    oof = np.full(len(y), np.nan)
    fold_of = np.full(len(y), -1, dtype=int)
    oof_pred_label = np.zeros(len(y), dtype=int)
    fold_rows, importances = [], []

    # identical splits to train_mlp_default12m.py (split depends only on len and y)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
    for k, (tr_idx, te_idx) in enumerate(skf.split(x_emb, y)):
        a_idx, v_idx = train_test_split(tr_idx, test_size=args.val_frac, stratify=y[tr_idx], random_state=k)
        Xa, Xv, Xt = X.iloc[a_idx], X.iloc[v_idx], X.iloc[te_idx]
        ya, yv, yt = y[a_idx], y[v_idx], y[te_idx]

        if args.model == "lr_emb":
            pv, pt, imp, iters = fit_predict_lr(args, Xa, ya, Xv, Xt)
        else:
            pv, pt, imp, iters = fit_predict_lgbm(args, Xa, ya, Xv, yv, Xt)
            importances.append(imp)

        thr = best_f1_threshold(yv, pv)
        oof[te_idx], fold_of[te_idx] = pt, k
        oof_pred_label[te_idx] = (pt >= thr).astype(int)
        row = {"fold": k, "n_test": len(te_idx), "pos_test": int(yt.sum()), "best_iters": iters,
               **ranking_metrics(yt, pt, frac),
               **{f"thr_{kk}": vv for kk, vv in threshold_metrics(yt, pt, thr).items()}}
        fold_rows.append(row)
        print(f"fold {k + 1}/{args.folds}: test pos {int(yt.sum())} | ROC-AUC {row['roc_auc']:.4f} | "
              f"PR-AUC {row['pr_auc']:.4f} | recall@{frac:.0%} {row[f'recall@{frac:.0%}']:.3f} | iters {iters}")

    assert not np.isnan(oof).any()
    pooled = ranking_metrics(y, oof, frac)
    ranges = bootstrap_ranges(y, oof, frac, args.n_boot)
    tn, fp, fn, tp = confusion_matrix(y, oof_pred_label, labels=[0, 1]).ravel()
    pooled_thr = {"precision": float(precision_score(y, oof_pred_label, zero_division=0)),
                  "recall": float(recall_score(y, oof_pred_label, zero_division=0)),
                  "f1": float(f1_score(y, oof_pred_label, zero_division=0)),
                  "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}
    fold_df = pd.DataFrame(fold_rows)
    summary = {
        "pooled_oof": pooled,
        "pooled_oof_95pct_bootstrap": ranges,
        "pooled_oof_at_val_threshold": pooled_thr,
        "per_fold_mean_std": {m: [float(fold_df[m].mean()), float(fold_df[m].std())]
                              for m in ["roc_auc", "pr_auc", f"recall@{frac:.0%}", "ks", "brier"]},
        "data": {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
                 "n_columns": int(X.shape[1])},
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "runtime_sec": round(time.time() - t0, 1),
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    fold_df.to_csv(args.out / "per_fold_metrics.csv", index=False)
    pd.DataFrame({"user_id": ids.user_id, "label": y.astype(int), "score": oof, "fold": fold_of}) \
        .to_parquet(args.out / "oof_predictions.parquet", index=False)
    plot_eval(y, oof, args.out / "plots", float(y.mean()))
    if importances:
        imp = (sum(importances) / len(importances)).sort_values(ascending=False)
        imp.rename("gain").rename_axis("feature").reset_index().to_csv(args.out / "feature_importance.csv", index=False)

    print(f"\n================ {args.model}: pooled out-of-fold ================")
    for m in ["roc_auc", "pr_auc", f"recall@{frac:.0%}"]:
        lo, hi = ranges[m]
        print(f"{m:14} {pooled[m]:.4f}  (95% range {lo:.4f}-{hi:.4f})")
    for m in [f"precision@{frac:.0%}", f"lift@{frac:.0%}", "ks", "brier"]:
        print(f"{m:14} {pooled[m]:.4f}")
    print(f"caught in top {frac:.0%}: {pooled['caught_in_top']}")
    if importances:
        print("\ntop 15 features by gain:")
        print(imp.head(15).round(1).to_string())
    if pooled["roc_auc"] > 0.95:
        print("\nWARNING: ROC-AUC > 0.95 with 42 positives is suspicious -> check top features for leakage.")
    print(f"\nsaved to {args.out}  ({summary['runtime_sec']} s)")


if __name__ == "__main__":
    main()
