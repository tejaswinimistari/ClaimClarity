"""ClaimShield - monthly leakage report generator (Markdown, per month + latest)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, REPORTS_DIR, ensure_dirs, is_synthetic_active, read_active_meta
from src.aggregates import add_derived, read_assumptions


def cr(x: float) -> str:
    return f"Rs {x / 1e7:,.2f} Cr"


def inr(x: float) -> str:
    return f"Rs {x:,.0f}"


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def md_table(df: pd.DataFrame, headers: dict[str, str] | None = None) -> str:
    cols = list(df.columns)
    head = [headers.get(c, c) if headers else c for c in cols]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _month_report(month: str, mrow: pd.Series, prev_row: pd.Series | None, mdf: pd.DataFrame,
                  monthly: pd.DataFrame, dups: pd.DataFrame, book: dict, metrics: dict) -> str:
    label = mrow["month_label"]
    exposure = float(mrow["exposure_amount"])
    savings = float(mrow["estimated_savings"])
    n_claims = int(mrow["claims"])
    high = int(mrow["high_risk_claims"])
    crit = int(mrow["critical_claims"])
    mom = mrow.get("exposure_mom_pct", np.nan)
    mom_txt = "n/a (first month)" if pd.isna(mom) else f"{mom:+.1f}% vs previous month"

    # ---- hospital table ----
    hs = (mdf.groupby("hospital_id", observed=True)
          .agg(hospital=("hospital_name", "first"), city=("city", "first"), claims=("claim_id", "size"),
               claimed=("claim_amount", "sum"), exposure=("exposure_amount", "sum"),
               high_risk=("high_risk_flag", "sum"), avg_risk=("risk_score", "mean"))
          .reset_index())
    hs["high_risk_pct"] = hs["high_risk"] / hs["claims"] * 100
    hs = hs.sort_values("exposure", ascending=False).head(6)
    hs_tbl = pd.DataFrame({
        "Hospital": hs["hospital"], "City": hs["city"], "Claims": hs["claims"],
        "Claimed": [cr(v) for v in hs["claimed"]], "Exposure": [cr(v) for v in hs["exposure"]],
        "High/Critical": hs["high_risk"], "High-risk %": [f"{v:.1f}%" for v in hs["high_risk_pct"]],
    })
    top_h_share = float(hs["exposure"].iloc[0] / exposure) if len(hs) and exposure > 0 else 0.0
    top_h_name = str(hs["hospital"].iloc[0]) if len(hs) else "-"

    # ---- procedure table ----
    ps = (mdf.groupby("procedure_code", observed=True)
          .agg(procedure=("procedure_name", "first"), claims=("claim_id", "size"), avg_billed=("claim_amount", "mean"),
               benchmark=("benchmark_cost", "first"), avg_ratio=("claim_to_benchmark", "mean"),
               exposure=("exposure_amount", "sum"), high_risk=("high_risk_flag", "mean"))
          .reset_index().sort_values("exposure", ascending=False).head(6))
    ps_tbl = pd.DataFrame({
        "Procedure": ps["procedure"], "Claims": ps["claims"], "Avg billed": [inr(v) for v in ps["avg_billed"]],
        "Benchmark": [inr(v) for v in ps["benchmark"]], "Billed vs benchmark": [f"{v:.2f}x" for v in ps["avg_ratio"]],
        "High-risk %": [f"{v * 100:.1f}%" for v in ps["high_risk"]], "Exposure": [cr(v) for v in ps["exposure"]],
    })

    # ---- doctor-hospital watchlist for the month ----
    pw = (mdf.groupby(["doctor_id", "hospital_id"], observed=True)
          .agg(doctor=("doctor_name", "first"), hospital=("hospital_name", "first"), claims=("claim_id", "size"),
               high_risk=("high_risk_flag", "sum"), avg_ratio=("claim_to_benchmark", "mean"),
               exposure=("exposure_amount", "sum")).reset_index())
    pw = pw[pw["claims"] >= 5].copy()
    pw["high_risk_pct"] = pw["high_risk"] / pw["claims"] * 100
    pw = pw.sort_values(["high_risk_pct", "exposure"], ascending=[False, False]).head(5)
    pw_tbl = pd.DataFrame({
        "Doctor": pw["doctor"], "Hospital": pw["hospital"], "Claims": pw["claims"],
        "High/Critical": pw["high_risk"], "High-risk %": [f"{v:.0f}%" for v in pw["high_risk_pct"]],
        "Avg billed vs benchmark": [f"{v:.2f}x" for v in pw["avg_ratio"]], "Exposure": [cr(v) for v in pw["exposure"]],
    }) if len(pw) else pd.DataFrame({"Note": ["No doctor-hospital pair reached the 5-claim watchlist threshold this month."]})

    # ---- duplicates submitted in the month ----
    if len(dups) and "duplicate_submitted" in dups.columns:
        dm = dups[dups["duplicate_submitted"].astype(str).str[:7] == month].sort_values("duplicate_exposure", ascending=False).head(6)
    else:
        dm = pd.DataFrame()
    if len(dm):
        dm_tbl = pd.DataFrame({
            "Group": dm["dup_group_id"], "Original claim": dm["primary_claim_id"], "Duplicate claim": dm["duplicate_claim_id"],
            "Hospital": dm["hospital_name"], "Amount at risk": [cr(v) for v in dm["duplicate_claim_amount"]],
            "Admission gap (days)": dm["admission_gap_days"], "Amount diff %": [f"{v:.1f}%" for v in dm["amount_diff_pct"]],
            "Duplicate risk": dm["duplicate_risk_band"],
        })
        dup_n = int((dups["duplicate_submitted"].astype(str).str[:7] == month).sum())
        dup_exposure = float(dups.loc[dups["duplicate_submitted"].astype(str).str[:7] == month, "duplicate_exposure"].sum())
    else:
        dm_tbl = pd.DataFrame({"Note": ["No near-duplicate clusters were submitted this month."]})
        dup_n, dup_exposure = 0, 0.0

    # ---- audit worklist ----
    wk = mdf.nsmallest(10, "audit_rank")
    wk_tbl = pd.DataFrame({
        "Rank": wk["audit_rank"], "Claim": wk["claim_id"], "Band": wk["risk_band"], "Score": [f"{v:.1f}" for v in wk["risk_score"]],
        "Hospital": wk["hospital_name"], "Procedure": wk["procedure_name"], "Claim": [inr(v) for v in wk["claim_amount"]],
        "Exposure": [inr(v) for v in wk["exposure_amount"]], "Exposure basis": wk["exposure_reason"],
        "Top driver": wk["top_driver_1"],
    })

    # ---- trend ----
    last12 = monthly.tail(12)
    trend_tbl = pd.DataFrame({
        "Month": last12["month_label"], "Claims": last12["claims"],
        "Claimed": [cr(v) for v in last12["claim_amount"]],
        "Exposure": [cr(v) for v in last12["exposure_amount"]],
        "High-risk claims": last12["high_risk_claims"],
        "Exposure MoM": [("" if pd.isna(v) else f"{v:+.1f}%") for v in last12["exposure_mom_pct"]],
    })

    ev = metrics["evaluation"]
    avail = ev.get("availability", {})
    has_val = bool(avail.get("validation", "roc_auc" in ev))
    bt5 = next((b for b in metrics.get("backtest_whatif_oot", []) if abs(b["audit_pct"] - 0.05) < 1e-9), None) if has_val else None
    conf, rec = book["confirmation_rate"], book["recovery_rate"]
    meta = read_active_meta()
    synthetic = is_synthetic_active(meta)
    if synthetic:
        book_line = "Indian health insurance claims (synthetic demonstration book)"
    else:
        nm = meta.get("name") or "Uploaded claims dataset"
        cmpy = meta.get("company") or ""
        book_line = f"{nm}" + (f" ({cmpy})" if cmpy else "")

    oot_bullet = (
        f"- **OOT validation benchmark:** auditing the top 5% of claims by ClaimClarity Risk Score captured "
        f"**{pct(bt5['leakage_capture_rate'])} of actual leakage** at **{pct(bt5['precision'])} precision** "
        f"(ROC-AUC {ev['roc_auc']:.3f}, PR-AUC {ev['pr_auc']:.3f} on the holdout)."
        if bt5 is not None else
        "- **Validation:** this dataset was uploaded without a complete labelled holdout, so no out-of-time accuracy metrics are reported; the risk ranking combines rule-calibrated Logistic Regression and Isolation Forest signals."
    )

    lines = [
        f"# ClaimClarity Monthly Leakage Report - {label}",
        "",
        f"**Reporting month:** {month} &nbsp;|&nbsp; **Book:** {book_line} &nbsp;|&nbsp; "
        f"**Prepared by:** ClaimClarity audit analytics",
        "",
        "## 1. Executive summary",
        "",
        f"- **{n_claims:,} claims** admitted in {label}, billed at **{cr(float(mrow['claim_amount']))}** "
        f"({cr(float(mrow['paid_amount']))} settled).",
        f"- **Leakage exposure identified: {cr(exposure)}** across rule-flagged claims, equal to "
        f"**{pct(exposure / float(mrow['claim_amount']))}** of the month's billed value ({mom_txt}).",
        f"- **High-priority queue:** {high:,} High/Critical claims (**{pct(high / n_claims)}** of the month), "
        f"including {crit:,} Critical claims that should be held before payment.",
        f"- **Estimated recoverable savings: {cr(savings)}** = exposure x {int(conf * 100)}% confirmation x {int(rec * 100)}% recovery.",
        f"- **Concentration:** the top hospital by exposure ({top_h_name}) accounts for **{pct(top_h_share)}** of the month's exposure; "
        f"{dup_n} near-duplicate resubmissions worth **{cr(dup_exposure)}** were detected in the month.",
        oot_bullet,
        "",
        "## 2. Risk mix for the month",
        "",
        md_table(_band_mix(mdf), {"risk_band": "Risk band", "claims": "Claims", "claim_share": "Share of claims",
                                   "claimed": "Claimed", "exposure": "Exposure", "avg_risk": "Avg risk score"}),
        "",
        "## 3. Where the exposure sits - top hospitals",
        "",
        md_table(hs_tbl),
        "",
        "## 4. Procedure-wise cost benchmarking - top procedures by exposure",
        "",
        md_table(ps_tbl),
        "",
        "## 5. Doctor-hospital watchlist (>= 5 claims this month, ranked by high-risk share)",
        "",
        md_table(pw_tbl),
        "",
        "## 6. Near-duplicate clusters submitted this month",
        "",
        md_table(dm_tbl),
        "",
        "## 7. Audit worklist - first 10 claims to review",
        "",
        md_table(wk_tbl),
        "",
        "## 8. Twelve-month leakage trend",
        "",
        md_table(trend_tbl),
        "",
        "## 9. Recommended actions",
        "",
        "1. **Hold Critical claims before settlement** and route them to the special investigations unit within 24 hours.",
        "2. **Issue a hospital notice** where a single provider contributes more than 20% of monthly exposure, requesting medical records for sampled claims.",
        "3. **Verify the doctor-hospital watchlist pairs** against the empanelment master and credentialing records.",
        "4. **Block the duplicate clusters** from resubmission and recover any already-paid duplicate amounts.",
        "5. **Recalibrate the benchmark rates** for procedures showing sustained billed-vs-benchmark ratios above 1.15x.",
        "",
        "## 10. Methodology",
        "",
        "- **Risk score (0-100):** 80% Logistic Regression fraud probability + 20% Isolation Forest anomaly percentile. "
        "Bands: Critical = top 2%, High = next 6%, Medium = next 17%, Low = remaining 75%.",
        "- **Exposure** is a pre-payment rule-based estimate of the amount at risk: duplicate resubmission (100% of claim), "
        "non-empanelled doctor (100%), complex procedure on a mild diagnosis (80%), or billed above 1.25x the tier-adjusted "
        "benchmark (excess only). The largest applicable basis is used.",
        f"- **Savings** assume {int(conf * 100)}% of audited exposure is confirmed as leakage and {int(rec * 100)}% of confirmed leakage is recovered.",
    ]
    if synthetic:
        lines.append(
            "- **Synthetic demonstration book:** fraud archetypes and benign look-alikes are deliberately injected. "
            "Out-of-time validation uses labels that are never visible to the model or this report. Real-world precision "
            "will be lower and must be monitored after go-live."
        )
    else:
        lines.append(
            "- **Uploaded dataset:** figures reflect the uploaded claims normalized to the ClaimClarity schema; "
            "labels, when absent, are not used and no holdout accuracy is claimed."
        )
    lines += [
        "- Amounts are in Indian rupees (INR); 1 crore = 10,000,000.",
        "",
    ]
    return "\n".join(lines)


def _band_mix(mdf: pd.DataFrame) -> pd.DataFrame:
    order = ["Critical", "High", "Medium", "Low"]
    g = mdf.groupby("risk_band", observed=True).agg(
        claims=("claim_id", "size"), claimed=("claim_amount", "sum"), exposure=("exposure_amount", "sum"), avg_risk=("risk_score", "mean")
    ).reindex(order).fillna(0)
    out = pd.DataFrame({
        "risk_band": order,
        "claims": g["claims"].astype(int).to_numpy(),
        "claim_share": [f"{v * 100:.1f}%" for v in (g["claims"] / max(len(mdf), 1)).to_numpy()],
        "claimed": [cr(v) for v in g["claimed"].to_numpy()],
        "exposure": [cr(v) for v in g["exposure"].to_numpy()],
        "avg_risk": [f"{v:.1f}" for v in g["avg_risk"].to_numpy()],
    })
    return out


def build_monthly_reports() -> dict:
    ensure_dirs()
    out_dir = REPORTS_DIR / "monthly"
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_csv(PROCESSED_DIR / "monthly_summary.csv")
    scored = add_derived(pd.read_parquet(PROCESSED_DIR / "claims_scored.parquet"), read_assumptions())
    dups_path = PROCESSED_DIR / "duplicate_pairs_enriched.csv"
    dups = pd.read_csv(dups_path) if dups_path.exists() else pd.DataFrame()
    book = json.loads((PROCESSED_DIR / "book_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    for old in out_dir.glob("ClaimShield_Monthly_Leakage_Report_*.md"):
        try:
            old.unlink()
        except OSError:
            pass

    paths = []
    for i, mrow in monthly.iterrows():
        month = str(mrow["admission_month"])
        mdf = scored[scored["admission_month"] == month]
        prev_row = monthly.iloc[i - 1] if i > 0 else None
        text = _month_report(month, mrow, prev_row, mdf, monthly, dups, book, metrics)
        p = out_dir / f"ClaimShield_Monthly_Leakage_Report_{month}.md"
        p.write_text(text, encoding="utf-8")
        paths.append(p)

    latest_month = str(monthly["admission_month"].iloc[-1])
    latest_text = (out_dir / f"ClaimShield_Monthly_Leakage_Report_{latest_month}.md").read_text(encoding="utf-8")
    (REPORTS_DIR / "ClaimShield_Monthly_Leakage_Report_LATEST.md").write_text(latest_text, encoding="utf-8")
    monthly.to_csv(REPORTS_DIR / "monthly_leakage_index.csv", index=False, encoding="utf-8-sig")
    return {"months": list(monthly["admission_month"]), "latest": latest_month, "n_reports": len(paths)}


if __name__ == "__main__":
    res = build_monthly_reports()
    print(f"Generated {res['n_reports']} monthly reports; latest = {res['latest']}")
