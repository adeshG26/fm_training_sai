"""Compare every outputs/*_default12m run against the MLP, side by side.

1. One table of pooled out-of-fold metrics (with bootstrap 95% ranges) per run.
2. A PAIRED bootstrap against the reference run (default: mlp): the same resampled customers
   are scored by both models, so the difference's range reflects the model gap, not just the
   noise of having only 42 defaulters. If the range includes 0 the two models are a tie.

Run from fm_training_sai/:
    pragmatiq/.venv/bin/python compare_runs.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent


def recall_at(y, p, frac):
    k = max(1, int(round(frac * len(p))))
    return y[np.argsort(-p, kind="stable")[:k]].sum() / max(y.sum(), 1)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--outputs", type=Path, default=HERE / "outputs")
    a.add_argument("--ref", default="mlp", help="run name (folder without _default12m) to compare against")
    a.add_argument("--n-boot", type=int, default=2000)
    a.add_argument("--top-frac", type=float, default=0.05)
    args = a.parse_args()
    frac = args.top_frac
    rk = f"recall@{frac:.0%}"

    runs = {d.name.removesuffix("_default12m"): d for d in sorted(args.outputs.glob("*_default12m"))
            if (d / "metrics.json").exists() and (d / "oof_predictions.parquet").exists()}
    assert args.ref in runs, f"reference run '{args.ref}' not found in {args.outputs} (found {list(runs)})"

    # ---- 1. metrics table ----
    rows = []
    for name, d in runs.items():
        m = json.loads((d / "metrics.json").read_text())
        p, r = m["pooled_oof"], m["pooled_oof_95pct_bootstrap"]
        rows.append({"run": name,
                     "roc_auc": f"{p['roc_auc']:.3f} ({r['roc_auc'][0]:.3f}-{r['roc_auc'][1]:.3f})",
                     "pr_auc": round(p["pr_auc"], 4),
                     rk: f"{p[rk]:.3f} ({p['caught_in_top']})",
                     f"lift@{frac:.0%}": round(p[f"lift@{frac:.0%}"], 2),
                     "ks": round(p["ks"], 3),
                     "brier": round(p["brier"], 4)})
    print("pooled out-of-fold metrics (95% bootstrap range in brackets)\n")
    print(pd.DataFrame(rows).to_string(index=False))
    base = json.loads((runs[args.ref] / "metrics.json").read_text())["data"]["base_rate"]
    print(f"\nbrier of a constant base-rate guess: {base * (1 - base):.4f}  (a model above this is miscalibrated)")

    # ---- 2. paired bootstrap vs reference ----
    ref = pd.read_parquet(runs[args.ref] / "oof_predictions.parquet")
    y = ref.label.to_numpy()
    rng = np.random.default_rng(0)
    idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(args.n_boot)) if 0 < y[i].sum() < len(i)]

    out = []
    for name, d in runs.items():
        if name == args.ref:
            continue
        o = pd.read_parquet(d / "oof_predictions.parquet")
        m = ref.merge(o, on="user_id", suffixes=("_ref", ""), validate="one_to_one")
        # alignment checks: same customers, same labels, same fold assignment
        assert len(m) == len(ref) == len(o), f"{name}: different customers than {args.ref}"
        assert (m.label_ref == m.label).all(), f"{name}: labels differ from {args.ref}"
        assert (m.fold_ref == m.fold).all(), f"{name}: fold assignment differs from {args.ref}"
        yy, pr, po = m.label.to_numpy(), m.score_ref.to_numpy(), m.score.to_numpy()
        for metric, fn in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score),
                           (rk, lambda a, b: recall_at(a, b, frac))]:
            diffs = np.array([fn(yy[i], po[i]) - fn(yy[i], pr[i]) for i in idx])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            point = fn(yy, po) - fn(yy, pr)
            verdict = "tie" if lo <= 0 <= hi else (f"{name} better" if lo > 0 else f"{args.ref} better")
            out.append({"run": name, "metric": metric, f"diff vs {args.ref}": round(point, 4),
                        "95% range": f"{lo:+.4f} .. {hi:+.4f}", "verdict": verdict})

    print(f"\npaired bootstrap ({len(idx)} resamples): run minus {args.ref}\n")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
