"""ClaimShield - Power BI export: star schema CSVs, DAX measures and report theme."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.aggregates import add_derived, read_assumptions
from src.config import (
    POWERBI_DIR,
    PROCESSED_DIR,
    ensure_dirs,
)

BAND_ORDER = {"Critical": 1, "High": 2, "Medium": 3, "Low": 4}
BAND_ACTION = {
    "Critical": "Hold payment and audit before settlement",
    "High": "Audit within 48 hours; request medical records",
    "Medium": "Sample audit / automated secondary review",
    "Low": "Auto-adjudicate; monitor",
}


def _d(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def build_powerbi_export() -> dict:
    ensure_dirs()
    scored = pd.read_parquet(PROCESSED_DIR / "claims_scored.parquet")
    df = add_derived(scored)

    # ---------------- FactClaims ----------------
    fact = pd.DataFrame({
        "claim_id": df["claim_id"],
        "admission_date": _d(df["admission_date"]),
        "discharge_date": _d(df["discharge_date"]),
        "claim_submitted_date": _d(df["claim_submitted_date"]),
        "admission_month": df["admission_month"],
        "hospital_id": df["hospital_id"],
        "doctor_id": df["doctor_id"],
        "procedure_code": df["procedure_code"],
        "patient_id": df["patient_id"],
        "patient_age": df["patient_age"].astype(int),
        "gender": df["gender"],
        "policy_type": df["policy_type"],
        "hospital_tier": df["hospital_tier"],
        "network_status": df["network_status"],
        "diagnosis_category": df["diagnosis_category"],
        "diagnosis_severity": df["diagnosis_severity"],
        "procedure_category": df["procedure_category"],
        "procedure_complexity": df["procedure_complexity"],
        "claim_status": df["claim_status"],
        "claim_amount": df["claim_amount"].astype("int64"),
        "paid_amount": df["paid_amount"].astype("int64"),
        "benchmark_cost": df["benchmark_cost"].astype("int64"),
        "los_days": df["los_days"].astype(int),
        "claim_to_benchmark": df["claim_to_benchmark"].round(4),
        "exposure_amount": df["exposure_amount"].round(0).astype("int64"),
        "exposure_reason": df["exposure_reason"],
        "estimated_savings": df["estimated_savings"].round(0).astype("int64"),
        "lr_prob": df["lr_prob"].round(6),
        "if_anomaly_pct": df["if_anomaly_pct"].round(4),
        "risk_score": df["risk_score"],
        "risk_band": df["risk_band"],
        "risk_band_order": df["risk_band"].map(BAND_ORDER).astype(int),
        "high_risk_flag": df["high_risk_flag"].astype(int),
        "audit_rank": df["audit_rank"].astype(int),
        "is_dup_suspect": df["is_dup_suspect"].astype(int),
        "dup_group_id": df["dup_group_id"].fillna(""),
        "is_non_affiliated_doctor": df["is_non_affiliated_doctor"].astype(int),
        "is_clinical_gap2": df["is_clinical_gap2"].astype(int),
        "category_mismatch": df["category_mismatch"].astype(int),
        "top_driver_1": df["top_driver_1"].fillna(""),
        "top_driver_1_shap": df["top_driver_1_shap"].round(3),
        "top_driver_2": df["top_driver_2"].fillna(""),
        "top_driver_3": df["top_driver_3"].fillna(""),
        "top_drivers_text": df["top_drivers_text"].fillna(""),
    })
    fact.to_csv(POWERBI_DIR / "FactClaims.csv", index=False, encoding="utf-8-sig")

    # ---------------- Dimensions ----------------
    hs = pd.read_csv(PROCESSED_DIR / "hospital_summary.csv")
    dim_h = hs[["hospital_id", "hospital_name", "city", "state", "tier", "bed_count", "accreditation", "network_status",
                "claims", "exposure_amount", "high_risk_claims", "pct_high_risk", "avg_risk_score", "hospital_rank_by_exposure"]].copy()
    dim_h = dim_h.rename(columns={"claims": "hospital_claims", "exposure_amount": "hospital_exposure",
                                  "high_risk_claims": "hospital_high_risk_claims", "avg_risk_score": "hospital_avg_risk"})
    dim_h.to_csv(POWERBI_DIR / "DimHospitals.csv", index=False, encoding="utf-8-sig")

    ds = pd.read_csv(PROCESSED_DIR / "doctor_summary.csv")
    dim_d = ds[["doctor_id", "doctor_name", "specialization", "hospitals_billed", "top_hospital_id", "top_hospital_name",
                "claims", "exposure_amount", "high_risk_claims", "pct_high_risk", "avg_risk_score", "non_affiliated_share"]].copy()
    dim_d = dim_d.rename(columns={"claims": "doctor_claims", "exposure_amount": "doctor_exposure",
                                  "high_risk_claims": "doctor_high_risk_claims", "avg_risk_score": "doctor_avg_risk"})
    dim_d.to_csv(POWERBI_DIR / "DimDoctors.csv", index=False, encoding="utf-8-sig")

    ps = pd.read_csv(PROCESSED_DIR / "procedure_summary.csv")
    dim_p = ps[["procedure_code", "procedure_name", "category", "complexity", "benchmark_cost", "benchmark_avg_los",
                "claims", "avg_claim_amount", "median_claim_amount", "p90_claim_amount", "avg_ratio", "excess_share",
                "total_claim_amount", "exposure_amount", "pct_high_risk", "avg_risk_score"]].copy()
    dim_p = dim_p.rename(columns={"claims": "procedure_claims", "exposure_amount": "procedure_exposure",
                                  "avg_risk_score": "procedure_avg_risk"})
    dim_p.to_csv(POWERBI_DIR / "DimProcedures.csv", index=False, encoding="utf-8-sig")

    band_rows = []
    for b in ["Critical", "High", "Medium", "Low"]:
        sub = df[df["risk_band"] == b]
        band_rows.append({
            "risk_band": b, "band_order": BAND_ORDER[b],
            "definition": {"Critical": "Top 2% by risk score", "High": "Next 6% (top 8% cumulative)",
                           "Medium": "Next 17% (top 25% cumulative)", "Low": "Remaining 75%"}[b],
            "recommended_action": BAND_ACTION[b],
            "claims": len(sub), "exposure_amount": float(sub["exposure_amount"].sum()),
        })
    pd.DataFrame(band_rows).to_csv(POWERBI_DIR / "DimRiskBand.csv", index=False, encoding="utf-8-sig")

    adm = pd.to_datetime(df["admission_date"])
    start = adm.min().normalize().replace(day=1)
    end = adm.max().normalize() + pd.offsets.MonthEnd(1)
    dates = pd.date_range(start, end, freq="D")
    dim_date = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d")})
    dt = pd.to_datetime(dim_date["Date"])
    dim_date["Year"] = dt.dt.year
    dim_date["Quarter"] = "Q" + dt.dt.quarter.astype(str)
    dim_date["QuarterName"] = dt.dt.year.astype(str) + "-Q" + dt.dt.quarter.astype(str)
    dim_date["MonthNumber"] = dt.dt.month
    dim_date["MonthName"] = dt.dt.strftime("%B")
    dim_date["MonthShort"] = dt.dt.strftime("%b")
    dim_date["MonthYear"] = dt.dt.strftime("%b %Y")
    dim_date["YearMonth"] = dt.dt.strftime("%Y-%m")
    dim_date["MonthEnd"] = (dt + pd.offsets.MonthEnd(0)).dt.strftime("%Y-%m-%d")
    dim_date["WeekdayName"] = dt.dt.strftime("%A")
    dim_date["IsWeekend"] = (dt.dt.day_of_week >= 5).astype(int)
    dim_date.to_csv(POWERBI_DIR / "DimDate.csv", index=False, encoding="utf-8-sig")

    # ---------------- supporting tables ----------------
    dups = pd.read_csv(PROCESSED_DIR / "duplicate_pairs_enriched.csv")
    dup_cols = ["dup_group_id", "primary_claim_id", "duplicate_claim_id", "duplicate_risk_score", "duplicate_risk_band",
                "duplicate_status", "duplicate_paid", "duplicate_exposure", "primary_status", "primary_paid",
                "hospital_name", "doctor_name", "procedure_name", "admission_gap_days", "amount_diff_pct", "submission_gap_days"]
    for c in dup_cols:
        if c not in dups.columns:
            dups[c] = ""
    dups[dup_cols].to_csv(POWERBI_DIR / "DuplicatePairs.csv", index=False, encoding="utf-8-sig")

    ms = pd.read_csv(PROCESSED_DIR / "monthly_summary.csv")
    ms.to_csv(POWERBI_DIR / "MonthlySummary.csv", index=False, encoding="utf-8-sig")

    pairs = pd.read_csv(PROCESSED_DIR / "pair_summary.csv")
    pairs.to_csv(POWERBI_DIR / "PairWatchlist.csv", index=False, encoding="utf-8-sig")

    # ---------------- DAX measures ----------------
    conf, rec = read_assumptions()
    dax = DAX_MEASURES.replace("{{CONFIRM}}", f"{conf:.2f}").replace("{{RECOVER}}", f"{rec:.2f}")
    (POWERBI_DIR / "measures.dax").write_text(dax, encoding="utf-8")

    theme = {
        "name": "ClaimClarity Executive",
        "dataColors": ["#0B1F3A", "#0E7C7B", "#C0392B", "#E67E22", "#F1C40F", "#27AE60", "#5D6D7E", "#8E44AD", "#16A085", "#D35400"],
        "foreground": "#1B2631",
        "foregroundNeutralSecondary": "#5D6D7E",
        "background": "#FFFFFF",
        "backgroundLight": "#F4F6F9",
        "backgroundNeutral": "#D5DBDB",
        "tableAccent": "#0E7C7B",
        "good": "#27AE60",
        "neutral": "#F1C40F",
        "bad": "#C0392B",
    }
    (POWERBI_DIR / "ClaimShield_Theme.json").write_text(json.dumps(theme, indent=2), encoding="utf-8")

    return {"fact_rows": len(fact), "files": sorted(p.name for p in POWERBI_DIR.glob("*"))}


DAX_MEASURES = """// ============================================================================
// ClaimClarity - Power BI DAX measures
// Prerequisite: mark DimDate[Date] as the date table; relationship DimDate[Date]
// (1) -> FactClaims[admission_date] (*), single direction. Other dimensions relate
// on hospital_id / doctor_id / procedure_code / risk_band to FactClaims.
// Assumptions: confirmation rate = {{CONFIRM}}, recovery rate = {{RECOVER}}
// ============================================================================

// ---------- Core volume & value ----------
Total Claims = COUNTROWS(FactClaims)

Total Claimed = SUM(FactClaims[claim_amount])

Total Paid = SUM(FactClaims[paid_amount])

Exposure Amount = SUM(FactClaims[exposure_amount])

Estimated Savings = SUM(FactClaims[estimated_savings])

Average Claim Amount = DIVIDE([Total Claimed], [Total Claims])

Avg Risk Score = AVERAGE(FactClaims[risk_score])

Exposure % of Claimed = DIVIDE([Exposure Amount], [Total Claimed])

// ---------- Risk mix ----------
High Risk Claims =
CALCULATE([Total Claims], KEEPFILTERS(FactClaims[risk_band] IN {"Critical", "High"}))

Critical Claims =
CALCULATE([Total Claims], KEEPFILTERS(FactClaims[risk_band] = "Critical"))

High Risk % = DIVIDE([High Risk Claims], [Total Claims])

Critical % = DIVIDE([Critical Claims], [Total Claims])

High Risk Claimed =
CALCULATE([Total Claimed], KEEPFILTERS(FactClaims[risk_band] IN {"Critical", "High"}))

High Risk Exposure =
CALCULATE([Exposure Amount], KEEPFILTERS(FactClaims[risk_band] IN {"Critical", "High"}))

Exposure per High Risk Claim = DIVIDE([High Risk Exposure], [High Risk Claims])

// ---------- Leakage typologies ----------
Duplicate Suspects =
CALCULATE([Total Claims], KEEPFILTERS(FactClaims[is_dup_suspect] = 1))

Duplicate Exposure =
CALCULATE([Exposure Amount], KEEPFILTERS(FactClaims[is_dup_suspect] = 1))

Clinical Mismatch Claims =
CALCULATE([Total Claims], KEEPFILTERS(FactClaims[is_clinical_gap2] = 1))

Clinical Mismatch Exposure =
CALCULATE([Exposure Amount], KEEPFILTERS(FactClaims[is_clinical_gap2] = 1))

Non-Empanelled Billing Claims =
CALCULATE([Total Claims], KEEPFILTERS(FactClaims[is_non_affiliated_doctor] = 1))

Non-Empanelled Exposure =
CALCULATE([Exposure Amount], KEEPFILTERS(FactClaims[is_non_affiliated_doctor] = 1))

// ---------- What-if: audit the top X% of the whole book (static 5% version) ----------
Top 5% Claims = ROUNDUP(COUNTROWS(ALL(FactClaims)) * 0.05, 0)

Top 5% Exposure =
CALCULATE(
    [Exposure Amount],
    FILTER(ALL(FactClaims), FactClaims[audit_rank] <= [Top 5% Claims])
)

Top 5% Expected Savings = [Top 5% Exposure] * {{CONFIRM}} * {{RECOVER}}

// ---------- MoM trend (needs DimDate marked as date table) ----------
Claims MoM % =
VAR cur = [Total Claims]
VAR prev = CALCULATE([Total Claims], DATEADD(DimDate[Date], -1, MONTH))
RETURN DIVIDE(cur - prev, prev)

Exposure MoM % =
VAR cur = [Exposure Amount]
VAR prev = CALCULATE([Exposure Amount], DATEADD(DimDate[Date], -1, MONTH))
RETURN DIVIDE(cur - prev, prev)

// ---------- Dynamic what-if (see docs/powerbi_build_guide.md) ----------
// 1) Modelling -> New parameter -> Numeric range: "Audit Coverage %" from 0.01 to 0.25,
//    increment 0.005, default 0.05. Power BI creates table 'Audit Coverage'[Audit Coverage].
// 2) Add calculated table:
//      AuditScenario = SELECTCOLUMNS(GENERATESERIES(0.005, 0.25, 0.005), "Audit %", [Value])
// 3) Add these measures and plot [Savings Curve] against AuditScenario[Audit %].
Audit List Size =
VAR pct = SELECTEDVALUE('Audit Coverage'[Audit Coverage], 0.05)
RETURN ROUNDUP(COUNTROWS(ALL(FactClaims)) * pct, 0)

Audit List Exposure =
CALCULATE(
    [Exposure Amount],
    FILTER(ALL(FactClaims), FactClaims[audit_rank] <= [Audit List Size])
)

Audit List Expected Savings = [Audit List Exposure] * {{CONFIRM}} * {{RECOVER}}

Savings Curve =
SUMX(
    AuditScenario,
    VAR pct = AuditScenario[Audit %]
    VAR n = ROUNDUP(COUNTROWS(ALL(FactClaims)) * pct, 0)
    VAR expo = CALCULATE([Exposure Amount], FILTER(ALL(FactClaims), FactClaims[audit_rank] <= n))
    RETURN expo * {{CONFIRM}} * {{RECOVER}}
)
"""


if __name__ == "__main__":
    res = build_powerbi_export()
    print(f"Power BI export: {res['fact_rows']} fact rows")
    for f in res["files"]:
        print("  -", f)
