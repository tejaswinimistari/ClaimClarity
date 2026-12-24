"""ClaimShield - load raw, scored and aggregated tables into a SQLite analytics database."""
from __future__ import annotations

import sqlite3

import pandas as pd

from src.aggregates import read_assumptions
from src.config import DB_PATH, PROCESSED_DIR, RAW_DIR, SQL_DIR, ensure_dirs

CORE_COLUMNS = {
    "hospitals": ["hospital_id", "hospital_name", "city", "state", "tier", "bed_count", "accreditation", "network_status"],
    "doctors": ["doctor_id", "doctor_name", "specialization", "primary_hospital_id", "secondary_hospital_id", "experience_years"],
    "procedures": ["procedure_code", "procedure_name", "category", "benchmark_cost", "avg_los_days", "complexity"],
    "patients": ["patient_id", "age", "gender", "city", "state", "policy_id", "policy_type", "sum_insured", "policy_start_date"],
    "claims": ["claim_id", "patient_id", "hospital_id", "doctor_id", "procedure_code", "diagnosis_category",
               "diagnosis_severity", "admission_date", "discharge_date", "los_days", "claim_submitted_date",
               "submission_lag_days", "claim_amount", "approved_amount", "paid_amount", "claim_status"],
}
SUMMARY_TABLES = [
    "hospital_summary", "doctor_summary", "pair_summary", "procedure_summary",
    "monthly_summary", "duplicate_pairs_enriched", "risk_band_summary",
]


def _iso(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def build_sqlite_scored() -> pd.DataFrame:
    s = pd.read_parquet(PROCESSED_DIR / "claims_scored.parquet")
    conf, rec = read_assumptions()
    slim = pd.DataFrame({
        "claim_id": s["claim_id"],
        "admission_date": _iso(s["admission_date"]),
        "admission_month": pd.to_datetime(s["admission_date"]).dt.strftime("%Y-%m"),
        "claim_submitted_date": _iso(s["claim_submitted_date"]),
        "patient_id": s["patient_id"],
        "hospital_id": s["hospital_id"],
        "doctor_id": s["doctor_id"],
        "procedure_code": s["procedure_code"],
        "hospital_tier": s["hospital_tier"],
        "network_status": s["network_status"],
        "procedure_category": s["procedure_category"],
        "procedure_complexity": s["procedure_complexity"],
        "diagnosis_category": s["diagnosis_category"],
        "diagnosis_severity": s["diagnosis_severity"],
        "claim_status": s["claim_status"],
        "claim_amount": s["claim_amount"].astype("int64"),
        "paid_amount": s["paid_amount"].astype("int64"),
        "benchmark_cost": s["benchmark_cost"].astype("int64"),
        "los_days": s["los_days"].astype(int),
        "claim_to_benchmark": s["claim_to_benchmark"].round(4),
        "exposure_amount": s["exposure_amount"].round(0).astype("int64"),
        "exposure_reason": s["exposure_reason"],
        "estimated_savings": (s["exposure_amount"] * conf * rec).round(0).astype("int64"),
        "risk_score": s["risk_score"],
        "risk_band": s["risk_band"],
        "lr_prob": s["lr_prob"],
        "if_anomaly_pct": s["if_anomaly_pct"],
        "audit_rank": s["audit_rank"].astype(int),
        "is_dup_suspect": s["is_dup_suspect"].astype(int),
        "is_non_affiliated_doctor": s["is_non_affiliated_doctor"].astype(int),
        "is_clinical_gap2": s["is_clinical_gap2"].astype(int),
        "category_mismatch": s["category_mismatch"].astype(int),
        "top_drivers_text": s["top_drivers_text"],
    })
    return slim


def build_database() -> dict:
    ensure_dirs()
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript((SQL_DIR / "01_schema.sql").read_text(encoding="utf-8"))
        for table, cols in CORE_COLUMNS.items():
            df = pd.read_csv(RAW_DIR / f"{table}.csv")
            df[cols].to_sql(table, conn, if_exists="append", index=False, chunksize=1000)

        build_sqlite_scored().to_sql("claims_scored", conn, if_exists="replace", index=False, chunksize=1000)
        for table in SUMMARY_TABLES:
            pd.read_csv(PROCESSED_DIR / f"{table}.csv").to_sql(table, conn, if_exists="replace", index=False, chunksize=1000)

        conn.executescript((SQL_DIR / "02_views_indexes.sql").read_text(encoding="utf-8"))
        conn.commit()
        counts = {}
        for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            counts[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        conn.execute("VACUUM")
    finally:
        conn.close()
    return {"db_path": str(DB_PATH), "tables": counts}


if __name__ == "__main__":
    res = build_database()
    print("SQLite database:", res["db_path"])
    for t, c in res["tables"].items():
        print(f"  {t:<26} {c:>7,} rows")
