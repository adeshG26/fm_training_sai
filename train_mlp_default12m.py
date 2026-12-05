"""Train an MLP on foundation-model embeddings to predict default in the next 12 months.

Follows notebook 04_downstream_tasks_my_execution.ipynb (section 3.5) and adds the pieces a
full training run needs: reproducible seeds, stratified cross-validation (only 42 defaulters,
so one train/test split is too noisy), train-only scaling, class weighting, LR scheduling,
gradient clipping, early stopping on validation PR-AUC, a threshold picked on validation data,
bootstrap confidence ranges, saved models and plots.

Inputs
    pragmatiq/embeddings.parquet                      user_id, embedding (192 floats)
    pragmatiq/data/client/labels/default_12m.parquet  user_id, eval_ts, label
    outputs/features_default12m.parquet               only with --inputs feat / feat_emb
                                                      (from build_features_default12m.py)

Outputs (in --out)
    metrics.json            all metrics (pooled out-of-fold + per fold + config)
    per_fold_metrics.csv    one row per fold
    oof_predictions.parquet user_id, label, score, fold  (every customer scored once,
                            by the model that never saw it)
    fold_<k>/model.pt       weights + scaler + threshold for that fold
    plots/*.png             loss / PR-AUC curves, ROC, PR curve, score histogram

Run from fm_training_sai/:
    pragmatiq/.venv/bin/python train_mlp_default12m.py
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write plots to files; no display needed on the VM
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PRAG = HERE / "pragmatiq"


# --------------------------------------------------------------------------------------
# 0. Config
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--embeddings", type=Path, default=PRAG / "embeddings.parquet")
    a.add_argument("--labels", type=Path, default=PRAG / "data/client/labels/default_12m.parquet")
    a.add_argument("--inputs", choices=["emb", "feat", "feat_emb"], default="emb",
                   help="emb = embeddings only (original run); feat = hand-made features only; "
                        "feat_emb = both. Features come from build_features_default12m.py")
    a.add_argument("--features", type=Path, default=HERE / "outputs/features_default12m.parquet")
    a.add_argument("--out", type=Path, default=None,
                   help="default: outputs/mlp_default12m (emb), outputs/mlp_<inputs>_default12m otherwise")
    a.add_argument("--folds", type=int, default=5, help="outer stratified CV folds")
    a.add_argument("--val-frac", type=float, default=0.2, help="share of each training fold held out for early stopping")
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="train one MLP per seed in every fold and average their scores (an ensemble)")
    a.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    a.add_argument("--dropout", type=float, default=0.3)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--weight-decay", type=float, default=1e-3)
    a.add_argument("--batch-size", type=int, default=256)
    a.add_argument("--max-epochs", type=int, default=200)
    a.add_argument("--patience", type=int, default=20, help="epochs without val PR-AUC gain before stopping")
    a.add_argument("--grad-clip", type=float, default=1.0)
    a.add_argument("--pos-weight", type=str, default="auto",
                   help="'auto' = negatives/positives in the training part, or a number, or 'none'")
    a.add_argument("--top-frac", type=float, default=0.05, help="k for recall@k / precision@k")
    a.add_argument("--n-boot", type=int, default=1000)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = a.parse_args()
    if args.out is None:
        name = "mlp" if args.inputs == "emb" else f"mlp_{args.inputs}"
        args.out = HERE / f"outputs/{name}_default12m"
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------------------
# 1. Data: join labels and embeddings by user_id (never by row order)
# --------------------------------------------------------------------------------------
def load_data(emb_path: Path, labels_path: Path):
    labels = pd.read_parquet(labels_path)
    emb = pd.read_parquet(emb_path)

    # one row per customer; if a customer had several rows, they default if any row says so
    labels = labels.groupby("user_id", as_index=False).agg(label=("label", "max"), eval_ts=("eval_ts", "first"))
    assert emb.user_id.is_unique, "duplicate user_id in embeddings"

    df = labels.merge(emb, on="user_id", how="inner")
    x = np.stack(df.embedding.to_numpy()).astype("float32")
    y = df.label.to_numpy().astype("float32")

    print(f"labels: {len(labels):,} customers | embeddings: {len(emb):,} | joined: {len(df):,}")
    print(f"missing embedding for {len(labels) - len(df):,} labelled customers")
    print(f"defaulters: {int(y.sum())} ({y.mean():.3%}) | cut date(s): {sorted(df.eval_ts.astype(str).unique())}")
    print(f"X shape: {x.shape}")

    # basic sanity checks
    assert np.isfinite(x).all(), "NaN/inf in embeddings"
    assert set(np.unique(y)) <= {0.0, 1.0}, "labels must be 0/1"
    return x, y, df[["user_id"]].reset_index(drop=True)


def feature_matrix(features_path: Path, ids: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Hand-made features as an MLP-ready float matrix, rows in the same order as `ids`.

    Only label-free, per-row transformations happen here (no statistics are learned from the
    data); missing values stay NaN and are filled per fold from the training part in main().
      - categorical columns -> one-hot (plus a column for "missing")
      - numeric columns     -> signed log1p, so heavy-tailed money amounts don't dominate
      - every numeric column with any missing value -> extra 0/1 "was missing" column
    """
    feats = pd.read_parquet(features_path)
    df = ids.merge(feats, left_on="user_id", right_on="customer_id", how="left", validate="one_to_one")
    assert (df.user_id.to_numpy() == ids.user_id.to_numpy()).all(), "row order changed in merge"
    df = df.drop(columns=["user_id", "customer_id"])

    cat_cols = [c for c in df if not pd.api.types.is_numeric_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype)]
    num = df.drop(columns=cat_cols).astype("float64")
    num = np.sign(num) * np.log1p(num.abs())
    miss = num.isna()
    miss = miss.loc[:, miss.any()].astype("float64").add_suffix("__missing")
    onehot = pd.get_dummies(df[cat_cols].astype("object"), dummy_na=True, dtype="float64")
    onehot = onehot.loc[:, onehot.nunique() > 1]  # drop constant columns
    out = pd.concat([num, miss, onehot], axis=1)
    print(f"features: {num.shape[1]} numeric + {miss.shape[1]} missing-flags + {onehot.shape[1]} one-hot "
          f"= {out.shape[1]} columns ({len(cat_cols)} categorical source columns)")
    return out.to_numpy(dtype="float32"), list(out.columns)


# --------------------------------------------------------------------------------------
# 2. Metrics
# --------------------------------------------------------------------------------------
def top_k_idx(p: np.ndarray, frac: float) -> np.ndarray:
    k = max(1, int(round(frac * len(p))))
    return np.argsort(-p, kind="stable")[:k]


def recall_at(y, p, frac):
    return float(y[top_k_idx(p, frac)].sum() / max(y.sum(), 1))


def precision_at(y, p, frac):
    return float(y[top_k_idx(p, frac)].mean())


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def threshold_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def best_f1_threshold(y, p) -> float:
    """Threshold that maximises F1. Picked on VALIDATION data, then applied to test."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)]) if len(thr) else 0.5


def ranking_metrics(y, p, frac):
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        f"recall@{frac:.0%}": recall_at(y, p, frac),
        f"precision@{frac:.0%}": precision_at(y, p, frac),
        f"lift@{frac:.0%}": precision_at(y, p, frac) / max(float(y.mean()), 1e-12),
        "ks": ks_stat(y, p),
        "brier": float(brier_score_loss(y, p)),
        "caught_in_top": f"{int(y[top_k_idx(p, frac)].sum())} of {int(y.sum())}",
    }


def bootstrap_ranges(y, p, frac, n_boot, seed=0):
    """Resample customers with replacement; report the middle 95% of each metric."""
    rng = np.random.default_rng(seed)
    acc = {"roc_auc": [], "pr_auc": [], f"recall@{frac:.0%}": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0 or y[i].sum() == len(i):
            continue
        acc["roc_auc"].append(roc_auc_score(y[i], p[i]))
        acc["pr_auc"].append(average_precision_score(y[i], p[i]))
        acc[f"recall@{frac:.0%}"].append(recall_at(y[i], p[i], frac))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


# --------------------------------------------------------------------------------------
# 3. Model
# --------------------------------------------------------------------------------------
class MLP(torch.nn.Module):
    def __init__(self, d_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.net = torch.nn.Sequential(*layers)
        # He init for ReLU layers; final bias set to the base rate is done in train_one
        for m in self.net:
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(1)  # logits


@torch.no_grad()
def predict(model, x: torch.Tensor, batch=8192) -> np.ndarray:
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + batch])) for i in range(0, len(x), batch)]).cpu().numpy()


def train_one(xa, ya, xv, yv, args, seed):
    """Train one MLP. Early stopping on validation PR-AUC; returns best model and history."""
    set_seed(seed)
    dev = args.device
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    xa_t, ya_t, xv_t, yv_t = t(xa), t(ya), t(xv), t(yv)

    model = MLP(xa.shape[1], args.hidden, args.dropout).to(dev)

    # class imbalance: weight positive mistakes by neg/pos in the training part
    n_pos = float(ya.sum())
    if args.pos_weight == "none":
        pw = None
    elif args.pos_weight == "auto":
        pw = t([(len(ya) - n_pos) / max(n_pos, 1.0)])
    else:
        pw = t([float(args.pos_weight)])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    plain_bce = torch.nn.BCEWithLogitsLoss()  # unweighted, for a readable val loss

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # lower the LR when validation PR-AUC stops improving
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)

    gen = torch.Generator().manual_seed(seed)
    best_score, best_state, best_epoch, waited = -np.inf, None, 0, 0
    hist = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "val_roc_auc": [], "lr": []}

    for epoch in range(args.max_epochs):
        # ---- train one epoch (mini-batches, shuffled) ----
        model.train()
        tot, n = 0.0, 0
        for idx in torch.randperm(len(xa_t), generator=gen).split(args.batch_size):
            if len(idx) < 2:  # BatchNorm needs >1 row
                continue
            idx = idx.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xa_t[idx]), ya_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)

        # ---- validate ----
        model.eval()
        with torch.no_grad():
            v_logits = model(xv_t)
            v_loss = plain_bce(v_logits, yv_t).item()
        pv = torch.sigmoid(v_logits).cpu().numpy()
        v_pr = average_precision_score(yv, pv)
        v_roc = roc_auc_score(yv, pv)

        hist["train_loss"].append(tot / max(n, 1))
        hist["val_loss"].append(v_loss)
        hist["val_pr_auc"].append(float(v_pr))
        hist["val_roc_auc"].append(float(v_roc))
        hist["lr"].append(opt.param_groups[0]["lr"])
        sched.step(v_pr)

        # ---- early stopping on val PR-AUC (the metric we care about for a rare class) ----
        if v_pr > best_score + 1e-4:
            best_score, best_epoch, waited = v_pr, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, hist, best_epoch


# --------------------------------------------------------------------------------------
# 4. Plots
# --------------------------------------------------------------------------------------
def plot_histories(fold_hists, out: Path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for name, h in fold_hists:
        ax[0].plot(h["train_loss"], alpha=0.6, label=name)
        ax[1].plot(h["val_loss"], alpha=0.6, label=name)
        ax[2].plot(h["val_pr_auc"], alpha=0.6, label=name)
    ax[0].set_title("train loss (weighted BCE)")
    ax[1].set_title("val loss (plain BCE)")
    ax[2].set_title("val PR-AUC (early-stopping metric)")
    for a in ax:
        a.set_xlabel("epoch")
    ax[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=120)
    plt.close(fig)


def plot_eval(y, p, out: Path, base_rate: float):
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(fpr, tpr)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title=f"ROC (AUC {roc_auc_score(y, p):.3f})", xlabel="false positive rate", ylabel="true positive rate")
    ax[1].plot(rec, prec)
    ax[1].axhline(base_rate, color="k", ls="--", lw=0.8, label="random")
    ax[1].set(title=f"Precision-Recall (AP {average_precision_score(y, p):.3f})", xlabel="recall", ylabel="precision")
    ax[1].legend()
    ax[2].hist(p[y == 0], bins=50, alpha=0.6, density=True, label="non-default")
    ax[2].hist(p[y == 1], bins=50, alpha=0.6, density=True, label="default")
    ax[2].set(title="score distribution", xlabel="predicted probability")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 5. Main: stratified K-fold, inner val split, seed ensemble, metrics
# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plots").mkdir(exist_ok=True)
    print(f"device: {args.device} | out: {args.out}")
    t0 = time.time()

    x, y, ids = load_data(args.embeddings, args.labels)
    if args.inputs != "emb":
        xf, _ = feature_matrix(args.features, ids)
        x = xf if args.inputs == "feat" else np.hstack([xf, x])
        print(f"inputs: {args.inputs} | X shape: {x.shape} | missing cells: {np.isnan(x).mean():.1%}")
    frac = args.top_frac

    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_of = np.full(len(y), -1, dtype=int)
    oof_pred_label = np.zeros(len(y), dtype=int)
    fold_rows, fold_hists = [], []

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
    for k, (tr_idx, te_idx) in enumerate(skf.split(x, y)):
        print(f"\n===== fold {k + 1}/{args.folds}: train {len(tr_idx):,} ({int(y[tr_idx].sum())} pos) "
              f"| test {len(te_idx):,} ({int(y[te_idx].sum())} pos) =====")

        # inner split of the training fold: train part + validation part (for early stopping
        # and for choosing the decision threshold). The test fold is never touched here.
        a_idx, v_idx = train_test_split(tr_idx, test_size=args.val_frac, stratify=y[tr_idx], random_state=k)

        # missing values filled with the training part's median (embeddings have none, so the
        # original emb-only run is unchanged); scaler also fitted on the training part only
        # -> no information from val/test leaks in
        fill = np.nan_to_num(np.nanmedian(x[a_idx], axis=0), nan=0.0) if np.isnan(x).any() else np.zeros(x.shape[1])
        xk = np.where(np.isnan(x), fill, x)
        scaler = StandardScaler().fit(xk[a_idx])
        xa, xv, xt = (scaler.transform(xk[i]).astype("float32") for i in (a_idx, v_idx, te_idx))
        if args.inputs != "emb":  # rare extreme feature values would otherwise dominate a few units
            xa, xv, xt = (np.clip(m, -5, 5) for m in (xa, xv, xt))
        ya, yv, yt = y[a_idx], y[v_idx], y[te_idx]

        pv_sum, pt_sum, states, epochs = np.zeros(len(v_idx)), np.zeros(len(te_idx)), [], []
        xv_t = torch.as_tensor(xv, device=args.device)
        xt_t = torch.as_tensor(xt, device=args.device)
        for s in args.seeds:
            model, hist, best_ep = train_one(xa, ya, xv, yv, args, seed=1000 * k + s)
            pv_sum += predict(model, xv_t)
            pt_sum += predict(model, xt_t)
            states.append({kk: vv.cpu() for kk, vv in model.state_dict().items()})
            epochs.append(best_ep + 1)
            fold_hists.append((f"f{k}s{s}", hist))
            print(f"  seed {s}: best epoch {best_ep + 1:3d} / ran {len(hist['val_pr_auc']):3d} | "
                  f"val PR-AUC {max(hist['val_pr_auc']):.4f} | val ROC-AUC {hist['val_roc_auc'][best_ep]:.4f}")

        pv, pt = pv_sum / len(args.seeds), pt_sum / len(args.seeds)

        # decision threshold chosen on validation, applied unchanged to the test fold
        thr = best_f1_threshold(yv, pv)
        oof[te_idx] = pt
        fold_of[te_idx] = k
        oof_pred_label[te_idx] = (pt >= thr).astype(int)

        row = {"fold": k, "n_test": len(te_idx), "pos_test": int(yt.sum()), "best_epochs": epochs,
               **ranking_metrics(yt, pt, frac), **{f"thr_{kk}": vv for kk, vv in threshold_metrics(yt, pt, thr).items()}}
        fold_rows.append(row)
        print(f"  fold test: ROC-AUC {row['roc_auc']:.4f} | PR-AUC {row['pr_auc']:.4f} | "
              f"recall@{frac:.0%} {row[f'recall@{frac:.0%}']:.3f} | caught {row['caught_in_top']}")

        fd = args.out / f"fold_{k}"
        fd.mkdir(exist_ok=True)
        torch.save({"state_dicts": states, "seeds": args.seeds, "hidden": args.hidden, "dropout": args.dropout,
                    "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "threshold": thr,
                    "fill_values": fill, "inputs": args.inputs, "d_in": x.shape[1]}, fd / "model.pt")

    assert not np.isnan(oof).any()

    # ---- pooled out-of-fold metrics: every customer scored once, by a model that never saw it ----
    pooled = ranking_metrics(y, oof, frac)
    ranges = bootstrap_ranges(y, oof, frac, args.n_boot)
    # threshold metrics on pooled OOF use each fold's own validation-chosen threshold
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
        "data": {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean())},
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "runtime_sec": round(time.time() - t0, 1),
    }

    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    fold_df.to_csv(args.out / "per_fold_metrics.csv", index=False)
    pd.DataFrame({"user_id": ids.user_id, "label": y.astype(int), "score": oof, "fold": fold_of}) \
        .to_parquet(args.out / "oof_predictions.parquet", index=False)
    plot_histories(fold_hists, args.out / "plots")
    plot_eval(y, oof, args.out / "plots", float(y.mean()))

    # ---- console report ----
    print("\n================ RESULTS (pooled out-of-fold, all customers) ================")
    for m in ["roc_auc", "pr_auc", f"recall@{frac:.0%}"]:
        lo, hi = ranges[m]
        print(f"{m:14} {pooled[m]:.4f}  (95% range {lo:.4f}-{hi:.4f})")
    for m in [f"precision@{frac:.0%}", f"lift@{frac:.0%}", "ks", "brier"]:
        print(f"{m:14} {pooled[m]:.4f}")
    print(f"caught in top {frac:.0%}: {pooled['caught_in_top']}  (random would be {frac:.0%} of them)")
    print(f"at val-chosen thresholds: precision {pooled_thr['precision']:.3f} recall {pooled_thr['recall']:.3f} "
          f"f1 {pooled_thr['f1']:.3f} | TP {tp} FP {fp} FN {fn} TN {tn}")
    print("\nper fold:")
    print(fold_df[["fold", "pos_test", "roc_auc", "pr_auc", f"recall@{frac:.0%}", "caught_in_top"]].to_string(index=False))
    print(f"\nsaved to {args.out}  ({summary['runtime_sec']} s)")


if __name__ == "__main__":
    main()
