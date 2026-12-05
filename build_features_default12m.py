"""Build point-in-time tabular features for the default-in-12-months baseline.

One row per customer, computed ONLY from rows dated strictly before the label cut date
(CUT = 2027-10-01, same as pragmatiq/precut.py). The raw tables run to 2028-09-30, i.e. into
the 12-month window the label is measured over, so every table is filtered before use and
the latest date used from each table is printed and asserted < CUT at the end.

Inputs   ../data/<table>/c*.parquet   (raw tables; customers are sharded across the files)
Output   outputs/features_default12m.parquet   customer_id + ~150 feature columns

Run from fm_training_sai/:
    pragmatiq/.venv/bin/python build_features_default12m.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CUT = pd.Timestamp("2027-10-01")  # eval_ts in the label files
MONTH = pd.DateOffset(months=1)

USED_MAX: dict[str, pd.Timestamp] = {}  # table/column -> latest timestamp actually used (leakage report)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def files(data: Path, table: str) -> list[Path]:
    fs = sorted((data / table).glob("*.parquet"))
    assert fs, f"no parquet files in {data / table}"
    return fs


def decimals_to_float(t: pa.Table) -> pa.Table:
    for i, f in enumerate(t.schema):
        if pa.types.is_decimal(f.type):
            t = t.set_column(i, f.name, pc.cast(t.column(i), pa.float64()))
    return t


def read(data: Path, table: str, cols: list[str]) -> pd.DataFrame:
    return pd.concat([decimals_to_float(pq.read_table(f, columns=cols)).to_pandas() for f in files(data, table)],
                     ignore_index=True)


def before_cut(df: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
    """Parse `col` as datetime, keep rows strictly before CUT, record the latest date kept."""
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    df = df[df[col] < CUT]
    USED_MAX[f"{name}.{col}"] = df[col].max()
    return df


def latest(df: pd.DataFrame, key: str, ts: str) -> pd.DataFrame:
    return df.sort_values(ts, kind="stable").groupby(key, as_index=False).tail(1)


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("float64")


# --------------------------------------------------------------------------------------
# product_snapshot: delinquency, utilisation, payment behaviour
# --------------------------------------------------------------------------------------
def product_features(data: Path) -> pd.DataFrame:
    cols = ["product_id", "customer_id", "snapshot_date", "product_type", "product_status", "current_balance",
            "credit_limit", "interest_rate_pct", "days_delinquent", "overdue_amount", "instalments_missed_count",
            "principal_amount", "instalment_amount", "last_payment_status", "minimum_due"]
    ps = before_cut(read(data, "product_snapshot", cols), "snapshot_date", "product_snapshot")
    for c in ["current_balance", "credit_limit", "interest_rate_pct", "overdue_amount", "principal_amount",
              "instalment_amount", "minimum_due"]:
        ps[c] = num(ps[c])

    def snapshot_aggs(snap: pd.DataFrame, p: str) -> pd.DataFrame:
        cc = snap[snap.product_type == "CREDIT_CARD"]
        util = (cc.current_balance / cc.credit_limit.where(cc.credit_limit > 0)).clip(lower=0)
        g = snap.groupby("customer_id")
        out = pd.DataFrame({
            f"{p}n_products": g.size(),
            f"{p}n_active": g.product_status.apply(lambda s: (s == "ACTIVE").sum()),
            f"{p}n_bad_status": g.product_status.apply(lambda s: s.isin(["BLOCKED", "SUSPENDED", "CHARGED_OFF"]).sum()),
            f"{p}n_dormant": g.product_status.apply(lambda s: (s == "DORMANT").sum()),
            f"{p}max_dpd": g.days_delinquent.max(),
            f"{p}sum_overdue": g.overdue_amount.sum(min_count=1),
            f"{p}max_missed_instalments": g.instalments_missed_count.max(),
            f"{p}sum_balance": g.current_balance.sum(min_count=1),
            f"{p}sum_min_due": g.minimum_due.sum(min_count=1),
            f"{p}sum_loan_principal": g.principal_amount.sum(min_count=1),
            f"{p}sum_instalment": g.instalment_amount.sum(min_count=1),
            f"{p}mean_interest_rate": g.interest_rate_pct.mean(),
        })
        ccg = cc.assign(util=util).groupby("customer_id")
        out[f"{p}cc_util"] = ccg.current_balance.sum(min_count=1) / ccg.credit_limit.sum(min_count=1).where(lambda s: s > 0)
        out[f"{p}cc_max_util"] = ccg.util.max()
        out[f"{p}cc_sum_limit"] = ccg.credit_limit.sum(min_count=1)
        pay = pd.crosstab(snap.customer_id, snap.last_payment_status)
        for s in ["FULL", "PARTIAL", "MINIMUM", "MISSED"]:
            out[f"{p}n_pay_{s.lower()}"] = pay[s] if s in pay else 0
        return out

    # state at the cut: latest snapshot of every product
    now = latest(ps, "product_id", "snapshot_date")
    feats = snapshot_aggs(now, "ps_")
    types = pd.crosstab(now.customer_id, now.product_type).add_prefix("ps_n_type_")
    types.columns = types.columns.str.lower()
    feats = feats.join(types)

    # state 6 months before the cut -> trend
    then = latest(ps[ps.snapshot_date < CUT - 6 * MONTH], "product_id", "snapshot_date")
    old = snapshot_aggs(then, "ps6m_")[["ps6m_cc_util", "ps6m_max_dpd", "ps6m_sum_balance", "ps6m_cc_sum_limit"]]
    feats = feats.join(old)
    feats["ps_cc_util_change_6m"] = feats.ps_cc_util - feats.ps6m_cc_util
    feats["ps_balance_change_6m"] = feats.ps_sum_balance - feats.ps6m_sum_balance
    feats["ps_cc_limit_change_6m"] = feats.ps_cc_sum_limit - feats.ps6m_cc_sum_limit

    # history windows
    ps["ym"] = ps.snapshot_date.dt.to_period("M")
    for w in (6, 12):
        h = ps[ps.snapshot_date >= CUT - w * MONTH]
        g = h.groupby("customer_id")
        feats[f"ps_max_dpd_{w}m"] = g.days_delinquent.max()
        feats[f"ps_months_dpd_pos_{w}m"] = h[h.days_delinquent > 0].groupby("customer_id").ym.nunique()
        feats[f"ps_months_dpd30_{w}m"] = h[h.days_delinquent >= 30].groupby("customer_id").ym.nunique()
        feats[f"ps_max_missed_{w}m"] = g.instalments_missed_count.max()
        for s in ["MISSED", "MINIMUM"]:
            feats[f"ps_months_pay_{s.lower()}_{w}m"] = \
                h[h.last_payment_status == s].groupby("customer_id").ym.nunique()
    zero_fill = [c for c in feats if c.startswith(("ps_months_", "ps_n_"))]
    feats[zero_fill] = feats[zero_fill].fillna(0)
    return feats


# --------------------------------------------------------------------------------------
# customer_snapshot: scores, wealth, holdings
# --------------------------------------------------------------------------------------
def customer_snapshot_features(data: Path) -> pd.DataFrame:
    cols = ["customer_id", "snapshot_date", "age_band", "has_checking", "has_debit", "has_credit", "has_wallet",
            "has_mortgage", "has_consumer_loan", "y_n_eligible_mortgage", "credit_score_bureau",
            "credit_score_internal", "total_aum", "wealth_band", "risk_profile_code"]
    cs = before_cut(read(data, "customer_snapshot", cols), "snapshot_date", "customer_snapshot")
    for c in ["credit_score_bureau", "credit_score_internal", "total_aum"]:
        cs[c] = num(cs[c])
    now = latest(cs, "customer_id", "snapshot_date").set_index("customer_id")
    then = latest(cs[cs.snapshot_date < CUT - 12 * MONTH], "customer_id", "snapshot_date").set_index("customer_id")

    out = pd.DataFrame(index=now.index)
    for c in ["credit_score_bureau", "credit_score_internal", "total_aum"]:
        out[f"cs_{c}"] = now[c]
    for c in ["has_checking", "has_debit", "has_credit", "has_wallet", "has_mortgage", "has_consumer_loan"]:
        out[f"cs_{c}"] = now[c].astype(float)
    for c in ["age_band", "wealth_band", "risk_profile_code", "y_n_eligible_mortgage"]:
        out[f"cs_{c}"] = now[c].astype("category")
    out["cs_bureau_change_12m"] = now.credit_score_bureau - then.credit_score_bureau.reindex(now.index)
    out["cs_internal_change_12m"] = now.credit_score_internal - then.credit_score_internal.reindex(now.index)
    out["cs_aum_change_12m"] = now.total_aum - then.total_aum.reindex(now.index)
    out["cs_days_since_snapshot"] = (CUT - now.snapshot_date).dt.days
    return out


# --------------------------------------------------------------------------------------
# customer_profile: static attributes (state-after-cut columns excluded)
# --------------------------------------------------------------------------------------
def profile_features(data: Path) -> pd.DataFrame:
    cp = read(data, "customer_profile",
              ["customer_id", "cust_segment", "relationship_open_date", "acc_cre_ts", "relationship_close_date",
               "residence_country", "employment_status", "occupation_category", "income_band", "kyc_status",
               "kyc_risk_rating", "kyc_last_review_date", "preferred_contact_channel", "marketing_consent"])
    cp = cp.set_index("customer_id")
    out = pd.DataFrame(index=cp.index)
    for c in ["cust_segment", "residence_country", "employment_status", "occupation_category", "income_band",
              "kyc_status", "kyc_risk_rating", "preferred_contact_channel"]:
        out[f"cp_{c}"] = cp[c].astype("category")
    out["cp_marketing_consent"] = cp.marketing_consent.astype(float)

    created = pd.to_datetime(cp.acc_cre_ts)
    opened = pd.to_datetime(cp.relationship_open_date)
    out["cp_tenure_days"] = (CUT - created.where(created < CUT)).dt.days
    out["cp_relationship_days"] = (CUT - opened.where(opened < CUT)).dt.days
    # only facts known before the cut: a close / review date after the cut is treated as unknown
    closed = pd.to_datetime(cp.relationship_close_date)
    out["cp_closed_before_cut"] = (closed < CUT).astype(float)
    review = pd.to_datetime(cp.kyc_last_review_date)
    out["cp_days_since_kyc_review"] = (CUT - review.where(review < CUT)).dt.days
    USED_MAX["customer_profile.acc_cre_ts"] = created[created < CUT].max()
    # deliberately NOT used: customer_is_active, is_cust_stat_clr_y_n (undated current state -> possible leak)
    return out


# --------------------------------------------------------------------------------------
# collections_case + collections_case_snapshot
# --------------------------------------------------------------------------------------
def collections_features(data: Path) -> pd.DataFrame:
    cc = read(data, "collections_case", ["collection_case_id", "customer_id", "case_open_timestamp", "case_open_dpd",
                                         "outstanding_at_assignment", "promise_made_timestamp",
                                         "arrangement_start_date"])
    cc = before_cut(cc, "case_open_timestamp", "collections_case")
    cc["outstanding_at_assignment"] = num(cc.outstanding_at_assignment)
    g = cc.groupby("customer_id")
    out = pd.DataFrame({
        "col_n_cases": g.size(),
        "col_n_cases_12m": cc[cc.case_open_timestamp >= CUT - 12 * MONTH].groupby("customer_id").size(),
        "col_max_open_dpd": g.case_open_dpd.max(),
        "col_sum_outstanding": g.outstanding_at_assignment.sum(min_count=1),
        "col_days_since_last_case": (CUT - g.case_open_timestamp.max()).dt.days,
    })
    pm = pd.to_datetime(cc.promise_made_timestamp)
    out["col_n_promises"] = cc[pm < CUT].groupby("customer_id").size()
    arr = pd.to_datetime(cc.arrangement_start_date)
    out["col_n_arrangements"] = cc[arr < CUT].groupby("customer_id").size()

    snap = read(data, "collections_case_snapshot", ["snapshot_date", "collection_case_id", "collection_stage",
                                                    "case_status", "promise_status", "dpd_at_action",
                                                    "action_amount_collected", "writeoff_amount"])
    snap = before_cut(snap, "snapshot_date", "collections_case_snapshot")
    snap = snap.merge(cc[["collection_case_id", "customer_id"]], on="collection_case_id", how="inner")
    for c in ["action_amount_collected", "writeoff_amount"]:
        snap[c] = num(snap[c])
    sg = snap.groupby("customer_id")
    out["col_n_broken_promise_cases"] = snap[snap.promise_status == "BROKEN"].groupby("customer_id").collection_case_id.nunique()
    out["col_max_dpd_at_action"] = sg.dpd_at_action.max()
    out["col_sum_collected"] = sg.action_amount_collected.sum(min_count=1)
    out["col_sum_writeoff"] = sg.writeoff_amount.sum(min_count=1)
    out["col_n_hard_stage_cases"] = snap[snap.collection_stage.isin(["HARD", "LEGAL", "AGENCY"])] \
        .groupby("customer_id").collection_case_id.nunique()
    last = latest(snap, "collection_case_id", "snapshot_date")
    out["col_n_open_at_cut"] = last[last.case_status == "OPEN"].groupby("customer_id").size()
    return out.fillna({c: 0 for c in out if c.startswith("col_n_")})


# --------------------------------------------------------------------------------------
# product_event: limit changes, delinquency transitions, applications
# --------------------------------------------------------------------------------------
def product_event_features(data: Path) -> pd.DataFrame:
    pe = read(data, "product_event", ["customer_id", "event_date", "event_type", "initiated_by", "old_limit",
                                      "new_limit", "dpd_reset_flag", "application_id", "final_outcome"])
    pe = before_cut(pe, "event_date", "product_event")
    pe["old_limit"], pe["new_limit"] = num(pe.old_limit), num(pe.new_limit)
    r12 = pe.event_date >= CUT - 12 * MONTH
    lim = pe.event_type == "LIMIT_CHANGE"

    def cnt(mask) -> pd.Series:
        return pe[mask].groupby("customer_id").size()

    out = pd.DataFrame({
        "pe_n_limit_decrease_12m": cnt(lim & r12 & (pe.new_limit < pe.old_limit)),
        "pe_n_limit_increase_12m": cnt(lim & r12 & (pe.new_limit > pe.old_limit)),
        "pe_n_bank_limit_decrease": cnt(lim & (pe.new_limit < pe.old_limit) & (pe.initiated_by == "BANK")),
        "pe_n_delinq_transition_12m": cnt((pe.event_type == "DELINQUENCY_TRANSITION") & r12),
        "pe_n_delinq_transition_all": cnt(pe.event_type == "DELINQUENCY_TRANSITION"),
        "pe_n_restructure": cnt(pe.event_type == "RESTRUCTURE"),
        "pe_n_writeoff": cnt(pe.event_type == "WRITE_OFF"),
        "pe_n_status_change_12m": cnt((pe.event_type == "STATUS_CHANGE") & r12),
        "pe_n_closure_12m": cnt((pe.event_type == "CLOSURE") & r12),
        "pe_n_dpd_reset": cnt(pe.dpd_reset_flag.isin(["Y", "TRUE", "True", "1"])),
    })
    apps = pe[pe.final_outcome.notna()]
    a12 = apps[apps.event_date >= CUT - 12 * MONTH]
    out["pe_n_apps_12m"] = a12.groupby("customer_id").application_id.nunique()
    out["pe_n_apps_rejected_12m"] = a12[a12.final_outcome == "REJECTED"].groupby("customer_id").application_id.nunique()
    out["pe_n_apps_rejected_all"] = apps[apps.final_outcome == "REJECTED"].groupby("customer_id").application_id.nunique()
    out = out.fillna(0)
    out["pe_app_reject_rate_12m"] = out.pe_n_apps_rejected_12m / out.pe_n_apps_12m.where(out.pe_n_apps_12m > 0)
    return out


# --------------------------------------------------------------------------------------
# txn_event: cash flow, declines, balances (3 / 6 / 12-month windows), one file at a time
# --------------------------------------------------------------------------------------
def txn_features(data: Path) -> pd.DataFrame:
    cols = ["customer_id", "event_timestamp", "record_available_timestamp", "record_type", "amount",
            "balance_before", "decision", "decline_category", "debit_credit_indicator", "posting_status",
            "transaction_type"]
    lo = (CUT - 12 * MONTH).to_pydatetime()
    hi = CUT.to_pydatetime()
    parts, last_txn = [], []
    for f in files(data, "txn_event"):
        # event AND availability must be before the cut (a record that only became visible after the
        # cut could not have been used to score the customer at the cut)
        t = pq.read_table(f, columns=cols, filters=[("event_timestamp", "<", hi),
                                                    ("record_available_timestamp", "<", hi)])
        df = decimals_to_float(t).to_pandas()
        last_txn.append(df.groupby("customer_id").event_timestamp.max())
        df = df[df.event_timestamp >= lo]
        USED_MAX["txn_event.event_timestamp"] = max(USED_MAX.get("txn_event.event_timestamp", pd.Timestamp.min),
                                                    df.event_timestamp.max())
        USED_MAX["txn_event.record_available_timestamp"] = max(
            USED_MAX.get("txn_event.record_available_timestamp", pd.Timestamp.min), df.record_available_timestamp.max())

        df["amount"] = df.amount.abs()
        posted = (df.record_type == "POSTING") & (df.posting_status == "POSTED")
        auth = df.record_type == "AUTHORIZATION"
        tt = df.transaction_type
        v = pd.DataFrame({"customer_id": df.customer_id, "ts": df.event_timestamp})
        v["out_amt"] = df.amount.where(posted & (df.debit_credit_indicator == "D"), 0.0)
        v["out_n"] = (posted & (df.debit_credit_indicator == "D")).astype(float)
        v["in_amt"] = df.amount.where(posted & (df.debit_credit_indicator == "C"), 0.0)
        v["in_n"] = (posted & (df.debit_credit_indicator == "C")).astype(float)
        v["auth_n"] = auth.astype(float)
        v["decl_n"] = (auth & (df.decision == "DECLINED")).astype(float)
        v["nsf_n"] = (df.decline_category == "INSUFFICIENT_FUNDS").astype(float)
        v["limit_exc_n"] = (df.decline_category == "LIMIT_EXCEEDED").astype(float)
        for name, typ in [("fee", "FEE"), ("interest", "INTEREST"), ("loan_repay", "LOAN_REPAYMENT"),
                          ("card_payment", "CARD_PAYMENT"), ("deposit", "DEPOSIT"), ("cash_wd", "WITHDRAWAL")]:
            v[f"{name}_amt"] = df.amount.where(posted & (tt == typ), 0.0)
        v["collections_pay_n"] = (posted & (tt == "COLLECTIONS_PAYMENT")).astype(float)
        bal = df.balance_before.where(posted)
        v["bal"] = bal
        v["bal_neg"] = (bal < 0).astype(float).where(bal.notna())

        sum_cols = [c for c in v if c not in ("customer_id", "ts", "bal", "bal_neg")]
        for w in (3, 6, 12):
            vw = v[v.ts >= CUT - w * MONTH]
            g = vw.groupby("customer_id")
            a = g[sum_cols].sum().add_prefix("tx_").add_suffix(f"_{w}m")
            a[f"tx_bal_mean_{w}m"] = g.bal.mean()
            a[f"tx_bal_min_{w}m"] = g.bal.min()
            a[f"tx_bal_neg_share_{w}m"] = g.bal_neg.mean()
            parts.append((w, a))

    # customers are sharded across files (no overlap), so per-file results can be concatenated
    out = pd.concat([pd.concat([a for ww, a in parts if ww == w]) for w in (3, 6, 12)], axis=1)
    out["tx_days_since_last"] = (CUT - pd.concat(last_txn)).dt.days
    count_like = [c for c in out if c.startswith("tx_") and ("_n_" in c or "_amt_" in c)]
    out[count_like] = out[count_like].fillna(0)

    # trends and ratios: last 3 months against the 12-month monthly run-rate
    for c in ["out_amt", "in_amt", "decl_n", "nsf_n"]:
        out[f"tx_{c}_trend_3v12"] = (out[f"tx_{c}_3m"] * 4 + 1) / (out[f"tx_{c}_12m"] + 1)
    for w in (3, 12):
        out[f"tx_out_in_ratio_{w}m"] = (out[f"tx_out_amt_{w}m"] + 1) / (out[f"tx_in_amt_{w}m"] + 1)
        out[f"tx_decline_rate_{w}m"] = out[f"tx_decl_n_{w}m"] / out[f"tx_auth_n_{w}m"].where(out[f"tx_auth_n_{w}m"] > 0)
    return out


# --------------------------------------------------------------------------------------
def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", type=Path, default=HERE.parent / "data")
    a.add_argument("--out", type=Path, default=HERE / "outputs/features_default12m.parquet")
    args = a.parse_args()
    t0 = time.time()

    blocks = []
    for name, fn in [("customer_profile", profile_features), ("customer_snapshot", customer_snapshot_features),
                     ("product_snapshot", product_features), ("collections", collections_features),
                     ("product_event", product_event_features), ("txn_event", txn_features)]:
        t = time.time()
        b = fn(args.data)
        b.index.name = "customer_id"
        print(f"{name:18} {b.shape[1]:4d} features for {len(b):6,} customers  ({time.time() - t:.0f}s)")
        blocks.append(b)

    # base = every customer in the profile table; customers with no rows in a table get NaN
    # (or 0 for counts in tables where "no row" really means "none happened")
    feats = blocks[0].join(blocks[1:], how="left")
    for c in feats:
        if c.startswith(("col_n_", "pe_n_")):
            feats[c] = feats[c].fillna(0)
    feats = feats.replace([np.inf, -np.inf], np.nan)

    print("\nleakage check: latest timestamp used from each table (must be < cut", CUT.date(), ")")
    for k, v in sorted(USED_MAX.items()):
        print(f"  {k:45} {v}")
        assert pd.isna(v) or v < CUT, f"LEAK: {k} uses data from {v}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.reset_index().to_parquet(args.out, index=False)
    print(f"\nsaved {feats.shape[0]:,} customers x {feats.shape[1]} features -> {args.out}  ({time.time() - t0:.0f}s)")
    print(f"columns with >50% missing: {int((feats.isna().mean() > 0.5).sum())}")


if __name__ == "__main__":
    main()
