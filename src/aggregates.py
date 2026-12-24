"""ClaimShield - provider, procedure and monthly aggregates for BI & reporting.

All aggregates are built from the scored book (model + rule outputs only). Ground-truth
labels are never joined here, so every number shown to an auditor is 'what we know
before the audit'.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_CONFIRMATION_RATE,
    DEFAULT_RECOVERY_RATE,
    PROCESSED_DIR,
    RAW_DIR,
    ensure_dirs,
)


def _weighted_or_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0, np.nan)


def _mode_or(series: pd.Series, default: str = "Unknown") -> str:
    s = series.dropna()
    if s.empty:
        return default
    m = s.mode()
    return str(m.iloc[0]) if len(m) else default


def read_assumptions() -> tuple[float, float]:
    """Confirmation / recovery assumptions from the latest model metrics (with defaults)."""
    conf, rec = DEFAULT_CONFIRMATION_RATE, DEFAULT_RECOVERY_RATE
    p = PROCESSED_DIR / "model_metrics.json"
    if p.exists():
        try:
            a = json.loads(p.read_text(encoding="utf-8")).get("assumptions", {})
            conf = float(a.get("confirmation_rate", conf))
            rec = float(a.get("recovery_rate", rec))
        except Exception:
            pass
    return conf, rec


def add_derived(scored: pd.DataFrame, assumptions: tuple[float, float] | None = None) -> pd.DataFrame:
    """Derived columns shared by all aggregates."""
    df = scored.copy()
    conf, rec = assumptions if assumptions is not None else read_assumptions()
    df["estimated_savings"] = df["exposure_amount"] * conf * rec
    df["high_risk_flag"] = df["risk_band"].isin(["Critical", "High"]).astype(int)
    df["critical_flag"] = (df["risk_band"] == "Critical").astype(int)
    df["excess_flag"] = (df["claim_to_benchmark"] > 1.35).astype(int)
    df["admission_month"] = pd.to_datetime(df["admission_date"]).dt.strftime("%Y-%m")
    return df


def build_hospital_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("hospital_id", observed=True)
    out = pd.DataFrame({
        "claims": g["claim_id"].count(),
        "claim_amount": g["claim_amount"].sum(),
        "paid_amount": g["paid_amount"].sum(),
        "exposure_amount": g["exposure_amount"].sum(),
        "estimated_savings": g["estimated_savings"].sum(),
        "high_risk_claims": g["high_risk_flag"].sum(),
        "critical_claims": g["critical_flag"].sum(),
        "avg_risk_score": g["risk_score"].mean(),
        "avg_claim_amount": g["claim_amount"].mean(),
        "avg_ratio": g["claim_to_benchmark"].mean(),
        "excess_share": g["excess_flag"].mean(),
        "duplicate_suspects": g["is_dup_suspect"].sum(),
        "non_affiliated_claims": g["is_non_affiliated_doctor"].sum(),
        "mismatch_share": g["category_mismatch"].mean(),
        "gap2_share": g["is_clinical_gap2"].mean(),
    }).reset_index()
    out["pct_high_risk"] = _weighted_or_ratio(out["high_risk_claims"], out["claims"])
    out["exposure_per_claim"] = _weighted_or_ratio(out["exposure_amount"], out["claims"])
    out["exposure_pct_of_claimed"] = _weighted_or_ratio(out["exposure_amount"], out["claim_amount"])
    meta = df.groupby("hospital_id", observed=True)[["hospital_name", "city", "hospital_tier", "network_status"]].first().reset_index()
    out = out.merge(meta, on="hospital_id", how="left")
    raw_h = pd.read_csv(RAW_DIR / "hospitals.csv", dtype={"hospital_id": str})[["hospital_id", "state", "bed_count", "accreditation"]]
    out = out.merge(raw_h, on="hospital_id", how="left")
    out = out.rename(columns={"hospital_tier": "tier"})
    out = out.sort_values("exposure_amount", ascending=False).reset_index(drop=True)
    out.insert(0, "hospital_rank_by_exposure", np.arange(1, len(out) + 1))
    cols = ["hospital_id", "hospital_name", "city", "state", "tier", "bed_count", "accreditation", "network_status",
            "claims", "claim_amount", "paid_amount", "exposure_amount", "estimated_savings", "high_risk_claims",
            "critical_claims", "pct_high_risk", "avg_risk_score", "avg_claim_amount", "avg_ratio", "excess_share",
            "duplicate_suspects", "non_affiliated_claims", "mismatch_share", "gap2_share", "exposure_per_claim",
            "exposure_pct_of_claimed", "hospital_rank_by_exposure"]
    return out[cols]


def build_doctor_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("doctor_id", observed=True)
    out = pd.DataFrame({
        "claims": g["claim_id"].count(),
        "claim_amount": g["claim_amount"].sum(),
        "paid_amount": g["paid_amount"].sum(),
        "exposure_amount": g["exposure_amount"].sum(),
        "estimated_savings": g["estimated_savings"].sum(),
        "high_risk_claims": g["high_risk_flag"].sum(),
        "critical_claims": g["critical_flag"].sum(),
        "avg_risk_score": g["risk_score"].mean(),
        "avg_ratio": g["claim_to_benchmark"].mean(),
        "excess_share": g["excess_flag"].mean(),
        "duplicate_suspects": g["is_dup_suspect"].sum(),
        "non_affiliated_claims": g["is_non_affiliated_doctor"].sum(),
        "hospitals_billed": g["hospital_id"].nunique(),
        "primary_doctor_name": g["doctor_name"].first(),
        "specialization": g["procedure_category"].agg(_mode_or),
    }).reset_index()
    out["pct_high_risk"] = out["high_risk_claims"] / out["claims"]
    out["non_affiliated_share"] = out["non_affiliated_claims"] / out["claims"]
    out["exposure_per_claim"] = out["exposure_amount"] / out["claims"]
    # top hospital by claims and share of doctor's volume there
    top_h = df.groupby(["doctor_id", "hospital_id"], observed=True).size().reset_index(name="n").sort_values(["doctor_id", "n"], ascending=[True, False])
    top_h = top_h.drop_duplicates("doctor_id").rename(columns={"hospital_id": "top_hospital_id", "n": "top_hospital_claims"})
    out = out.merge(top_h, on="doctor_id", how="left")
    out["top_hospital_share"] = out["top_hospital_claims"] / out["claims"]
    hnames = df[["hospital_id", "hospital_name"]].drop_duplicates().rename(columns={"hospital_id": "top_hospital_id", "hospital_name": "top_hospital_name"})
    out = out.merge(hnames, on="top_hospital_id", how="left")
    out = out.rename(columns={"primary_doctor_name": "doctor_name"})
    out = out.sort_values("exposure_amount", ascending=False).reset_index(drop=True)
    out.insert(0, "doctor_rank_by_exposure", np.arange(1, len(out) + 1))
    cols = ["doctor_id", "doctor_name", "specialization", "claims", "claim_amount", "paid_amount", "exposure_amount",
            "estimated_savings", "high_risk_claims", "critical_claims", "pct_high_risk", "avg_risk_score", "avg_ratio",
            "excess_share", "duplicate_suspects", "non_affiliated_claims", "non_affiliated_share", "hospitals_billed",
            "top_hospital_id", "top_hospital_name", "top_hospital_share", "exposure_per_claim", "doctor_rank_by_exposure"]
    return out[cols]


def build_pair_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Doctor x hospital pair watchlist with a transparent ring-signal score (0-100)."""
    keys = ["doctor_id", "hospital_id"]
    g = df.groupby(keys, observed=True)
    out = pd.DataFrame({
        "claims": g["claim_id"].count(),
        "claim_amount": g["claim_amount"].sum(),
        "paid_amount": g["paid_amount"].sum(),
        "exposure_amount": g["exposure_amount"].sum(),
        "estimated_savings": g["estimated_savings"].sum(),
        "high_risk_claims": g["high_risk_flag"].sum(),
        "critical_claims": g["critical_flag"].sum(),
        "avg_risk_score": g["risk_score"].mean(),
        "avg_ratio": g["claim_to_benchmark"].mean(),
        "excess_share": g["excess_flag"].mean(),
        "gap2_share": g["is_clinical_gap2"].mean(),
        "mismatch_share": g["category_mismatch"].mean(),
        "non_affiliated_claims": g["is_non_affiliated_doctor"].sum(),
        "non_affiliated_share": g["is_non_affiliated_doctor"].mean(),
        "duplicate_suspects": g["is_dup_suspect"].sum(),
    }).reset_index()
    meta = df.groupby(keys, observed=True)[["doctor_name", "hospital_name", "city", "hospital_tier", "procedure_category"]].agg(
        {"doctor_name": "first", "hospital_name": "first", "city": "first", "hospital_tier": "first", "procedure_category": _mode_or}
    ).reset_index().rename(columns={"procedure_category": "main_category"})
    out = out.merge(meta, on=keys, how="left")
    out["pct_high_risk"] = out["high_risk_claims"] / out["claims"]

    doc_claims = df.groupby("doctor_id", observed=True)["claim_id"].count().rename("doctor_total_claims")
    hosp_claims = df.groupby("hospital_id", observed=True)["claim_id"].count().rename("hospital_total_claims")
    out = out.merge(doc_claims, on="doctor_id", how="left").merge(hosp_claims, on="hospital_id", how="left")
    out["pair_share_of_doctor"] = out["claims"] / out["doctor_total_claims"]
    out["pair_share_of_hospital"] = out["claims"] / out["hospital_total_claims"]

    # Ring-signal score with empirical-Bayes shrinkage: single-claim pairs must not look
    # like rings just because their only claim is high-risk. Each rate is shrunk toward
    # the book average with a prior weight of 8 claims, and the score requires volume.
    m = 8.0
    base_high = float(df["high_risk_flag"].mean())
    base_excess = float(df["excess_flag"].mean())
    base_gap2 = float(df["is_clinical_gap2"].mean())
    base_mismatch = float(df["category_mismatch"].mean())
    n_claims = out["claims"].astype(float)
    out["shrunk_high_share"] = (out["high_risk_claims"] + m * base_high) / (n_claims + m)
    out["shrunk_excess_share"] = (out["excess_share"] * n_claims + m * base_excess) / (n_claims + m)
    out["shrunk_gap2_share"] = (out["gap2_share"] * n_claims + m * base_gap2) / (n_claims + m)
    out["shrunk_mismatch_share"] = (out["mismatch_share"] * n_claims + m * base_mismatch) / (n_claims + m)

    volume_score = np.minimum(np.log1p(out["claims"]) / np.log1p(300.0), 1.0)
    out["volume_score"] = volume_score.round(4)
    out["ring_signal_score"] = (100.0 * (
        0.40 * out["shrunk_high_share"]
        + 0.20 * out["shrunk_excess_share"]
        + 0.15 * out["shrunk_gap2_share"]
        + 0.10 * out["shrunk_mismatch_share"]
        + 0.15 * volume_score
    )).round(1)
    out["ring_tier"] = np.select(
        [(out["ring_signal_score"] >= 45) & (out["claims"] >= 15),
         (out["ring_signal_score"] >= 28) & (out["claims"] >= 8)],
        ["Priority investigation", "Enhanced monitoring"], default="Routine",
    )
    out["ring_suspect"] = (out["ring_tier"] == "Priority investigation").astype(int)
    out = out.sort_values(["ring_signal_score", "claims"], ascending=False).reset_index(drop=True)
    out.insert(0, "pair_rank", np.arange(1, len(out) + 1))
    cols = ["pair_rank", "doctor_id", "doctor_name", "hospital_id", "hospital_name", "city", "hospital_tier", "main_category",
            "claims", "claim_amount", "paid_amount", "exposure_amount", "estimated_savings", "high_risk_claims", "critical_claims",
            "pct_high_risk", "avg_risk_score", "avg_ratio", "excess_share", "gap2_share", "mismatch_share",
            "non_affiliated_claims", "non_affiliated_share", "duplicate_suspects", "doctor_total_claims",
            "hospital_total_claims", "pair_share_of_doctor", "pair_share_of_hospital", "volume_score",
            "shrunk_high_share", "ring_signal_score", "ring_tier", "ring_suspect"]
    return out[cols]


def build_procedure_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("procedure_code", observed=True)
    out = pd.DataFrame({
        "claims": g["claim_id"].count(),
        "avg_claim_amount": g["claim_amount"].mean(),
        "median_claim_amount": g["claim_amount"].median(),
        "p25_claim_amount": g["claim_amount"].quantile(0.25),
        "p75_claim_amount": g["claim_amount"].quantile(0.75),
        "p90_claim_amount": g["claim_amount"].quantile(0.90),
        "avg_ratio": g["claim_to_benchmark"].mean(),
        "p90_ratio": g["claim_to_benchmark"].quantile(0.90),
        "excess_share": g["excess_flag"].mean(),
        "total_claim_amount": g["claim_amount"].sum(),
        "paid_amount": g["paid_amount"].sum(),
        "exposure_amount": g["exposure_amount"].sum(),
        "estimated_savings": g["estimated_savings"].sum(),
        "high_risk_claims": g["high_risk_flag"].sum(),
        "critical_claims": g["critical_flag"].sum(),
        "avg_risk_score": g["risk_score"].mean(),
        "avg_los_days_actual": g["los_days"].mean(),
    }).reset_index()
    out["pct_high_risk"] = out["high_risk_claims"] / out["claims"]
    meta = df.groupby("procedure_code", observed=True)[["procedure_name", "procedure_category", "procedure_complexity", "benchmark_cost", "avg_los_days"]].first().reset_index()
    out = out.merge(meta, on="procedure_code", how="left")
    out["benchmark_gap_pct"] = (out["avg_claim_amount"] / out["benchmark_cost"].replace(0, np.nan) - 1.0) * 100.0
    out["exposure_per_claim"] = out["exposure_amount"] / out["claims"]
    out = out.sort_values("exposure_amount", ascending=False).reset_index(drop=True)
    cols = ["procedure_code", "procedure_name", "procedure_category", "procedure_complexity", "benchmark_cost", "avg_los_days",
            "claims", "avg_claim_amount", "median_claim_amount", "p25_claim_amount", "p75_claim_amount", "p90_claim_amount",
            "avg_ratio", "p90_ratio", "benchmark_gap_pct", "excess_share", "total_claim_amount", "paid_amount",
            "exposure_amount", "estimated_savings", "exposure_per_claim", "high_risk_claims", "critical_claims",
            "pct_high_risk", "avg_risk_score", "avg_los_days_actual"]
    return out[cols].rename(columns={
        "procedure_category": "category", "procedure_complexity": "complexity", "avg_los_days": "benchmark_avg_los",
    })


def build_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("admission_month", observed=True)
    out = pd.DataFrame({
        "claims": g["claim_id"].count(),
        "claim_amount": g["claim_amount"].sum(),
        "paid_amount": g["paid_amount"].sum(),
        "exposure_amount": g["exposure_amount"].sum(),
        "estimated_savings": g["estimated_savings"].sum(),
        "high_risk_claims": g["high_risk_flag"].sum(),
        "critical_claims": g["critical_flag"].sum(),
        "duplicate_suspects": g["is_dup_suspect"].sum(),
        "avg_risk_score": g["risk_score"].mean(),
        "avg_claim_amount": g["claim_amount"].mean(),
    }).reset_index()
    out["pct_high_risk"] = out["high_risk_claims"] / out["claims"]
    out["exposure_pct_of_claimed"] = out["exposure_amount"] / out["claim_amount"].replace(0, np.nan)
    for col, name in [("exposure_amount", "exposure_mom_pct"), ("claim_amount", "claim_amount_mom_pct"),
                      ("paid_amount", "paid_mom_pct"), ("claims", "claims_mom_pct")]:
        out[name] = (out[col].pct_change() * 100.0).round(2)
    out["month_label"] = pd.to_datetime(out["admission_month"] + "-01").dt.strftime("%b %Y")
    out = out.sort_values("admission_month").reset_index(drop=True)
    return out


DUP_ENRICHED_EXTRA = [
    "hospital_name", "city", "doctor_name", "procedure_name", "duplicate_risk_score", "duplicate_risk_band",
    "duplicate_status", "duplicate_paid", "duplicate_exposure", "primary_status", "primary_risk_score",
    "primary_paid", "amount_at_risk",
]


def build_duplicate_pairs_enriched(df: pd.DataFrame, dup_pairs: pd.DataFrame) -> pd.DataFrame:
    if dup_pairs.empty:
        return pd.DataFrame(columns=list(dup_pairs.columns) + [c for c in DUP_ENRICHED_EXTRA if c not in dup_pairs.columns])
    d = dup_pairs.copy()
    look = df.set_index("claim_id")
    hosp_look = df.drop_duplicates("hospital_id").set_index("hospital_id")
    d["hospital_name"] = d["hospital_id"].map(hosp_look["hospital_name"])
    d["city"] = d["hospital_id"].map(hosp_look["city"])
    d["doctor_name"] = d["duplicate_claim_id"].map(look["doctor_name"])
    proc_look = df.drop_duplicates("procedure_code").set_index("procedure_code")
    d["procedure_name"] = d["procedure_code"].map(proc_look["procedure_name"])
    d["duplicate_risk_score"] = d["duplicate_claim_id"].map(look["risk_score"])
    d["duplicate_risk_band"] = d["duplicate_claim_id"].map(look["risk_band"])
    d["duplicate_status"] = d["duplicate_claim_id"].map(look["claim_status"])
    d["duplicate_paid"] = d["duplicate_claim_id"].map(look["paid_amount"])
    d["duplicate_exposure"] = d["duplicate_claim_id"].map(look["exposure_amount"])
    d["primary_status"] = d["primary_claim_id"].map(look["claim_status"])
    d["primary_risk_score"] = d["primary_claim_id"].map(look["risk_score"])
    d["primary_paid"] = d["primary_claim_id"].map(look["paid_amount"])
    d["amount_at_risk"] = d["duplicate_claim_amount"]
    d = d.sort_values(["duplicate_risk_score", "amount_at_risk"], ascending=False).reset_index(drop=True)
    return d


def build_book_summary(df: pd.DataFrame) -> dict:
    n = len(df)
    total_claimed = float(df["claim_amount"].sum())
    total_paid = float(df["paid_amount"].sum())
    exposure = float(df["exposure_amount"].sum())
    high = int(df["high_risk_flag"].sum())
    crit = int(df["critical_flag"].sum())
    top5_n = int(np.ceil(0.05 * n))
    top5 = df.nsmallest(top5_n, "audit_rank")
    return {
        "total_claims": int(n),
        "total_claim_amount": total_claimed,
        "total_paid_amount": total_paid,
        "total_exposure": exposure,
        "exposure_pct_of_claimed": exposure / total_claimed,
        "expected_savings": float(df["estimated_savings"].sum()),
        "high_risk_claims": high,
        "critical_claims": crit,
        "high_risk_share": high / n,
        "critical_share": crit / n,
        "avg_risk_score": float(df["risk_score"].mean()),
        "duplicate_suspects": int(df["is_dup_suspect"].sum()),
        "ring_suspect_pairs": None,
        "top5_claims": top5_n,
        "top5_exposure": float(top5["exposure_amount"].sum()),
        "top5_expected_savings": float(top5["estimated_savings"].sum()),
        "top250_exposure": float(df.nsmallest(250, "audit_rank")["exposure_amount"].sum()),
        "top250_expected_savings": float(df.nsmallest(250, "audit_rank")["estimated_savings"].sum()),
        "confirmation_rate": DEFAULT_CONFIRMATION_RATE,
        "recovery_rate": DEFAULT_RECOVERY_RATE,
        "first_admission": pd.to_datetime(df["admission_date"]).min().strftime("%Y-%m-%d"),
        "last_admission": pd.to_datetime(df["admission_date"]).max().strftime("%Y-%m-%d"),
    }


def build_aggregates() -> dict:
    ensure_dirs()
    scored = pd.read_parquet(PROCESSED_DIR / "claims_scored.parquet")
    df = add_derived(scored, read_assumptions())

    hosp = build_hospital_summary(df)
    docs = build_doctor_summary(df)
    pairs = build_pair_summary(df)
    procs = build_procedure_summary(df)
    monthly = build_monthly_summary(df)
    from src.config import ID_TYPES
    dup_pairs_raw = pd.read_csv(PROCESSED_DIR / "duplicate_pairs.csv", dtype=ID_TYPES)
    dups = build_duplicate_pairs_enriched(df, dup_pairs_raw)
    book = build_book_summary(df)
    book["ring_suspect_pairs"] = int(pairs["ring_suspect"].sum())

    hosp.to_csv(PROCESSED_DIR / "hospital_summary.csv", index=False)
    docs.to_csv(PROCESSED_DIR / "doctor_summary.csv", index=False)
    pairs.to_csv(PROCESSED_DIR / "pair_summary.csv", index=False)
    procs.to_csv(PROCESSED_DIR / "procedure_summary.csv", index=False)
    monthly.to_csv(PROCESSED_DIR / "monthly_summary.csv", index=False)
    dups.to_csv(PROCESSED_DIR / "duplicate_pairs_enriched.csv", index=False)
    (PROCESSED_DIR / "book_summary.json").write_text(json.dumps(book, indent=2), encoding="utf-8")
    return {"hospital": hosp, "doctor": docs, "pair": pairs, "procedure": procs,
            "monthly": monthly, "duplicates": dups, "book": book}


if __name__ == "__main__":
    res = build_aggregates()
    print(json.dumps({k: v for k, v in res["book"].items() if k not in ("total_claim_amount", "total_paid_amount")},
                     indent=2, default=str))
    print("\nTop 6 doctor-hospital pairs by ring signal:")
    print(res["pair"][["pair_rank", "doctor_name", "doctor_id", "hospital_name", "city", "claims", "high_risk_claims",
                       "pct_high_risk", "excess_share", "avg_ratio", "ring_signal_score", "ring_tier"]].head(6).to_string(index=False))
    print("\nTop 5 procedures by exposure:")
    print(res["procedure"][["procedure_name", "claims", "avg_claim_amount", "benchmark_cost", "avg_ratio", "excess_share",
                            "exposure_amount", "pct_high_risk"]].head(5).round(2).to_string(index=False))
    print("\nMonthly:")
    print(res["monthly"][["admission_month", "claims", "claim_amount", "exposure_amount", "high_risk_claims", "exposure_mom_pct"]].tail(4).round(1).to_string(index=False))
