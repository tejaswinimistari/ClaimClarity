"""ClaimShield - feature engineering, duplicate detection and exposure rules.

Every feature here is computed ONLY from fields an insurer's claims system would have
before payment (no ground-truth labels). Peer/hospital/doctor benchmarks use
leave-one-out means so a claim never inflates its own peer baseline.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_BENCHMARK_MULTIPLE,
    PROCESSED_DIR,
    RAW_DIR,
    UNNECESSARY_EXPOSURE_RATE,
    ensure_dirs,
)

# ----------------------------------------------------------------------------
# Feature specification
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "claim_amount",
    "log_claim_amount",
    "claim_to_benchmark",
    "claim_to_tier_benchmark",
    "excess_over_benchmark",
    "amount_per_day",
    "los_days",
    "los_to_avg_ratio",
    "submission_lag_days",
    "is_weekend_admission",
    "patient_age",
    "policy_sum_insured",
    "sum_insured_utilization",
    "over_sum_insured",
    "doctor_experience_years",
    "complexity_idx",
    "severity_idx",
    "clinical_gap",
    "is_clinical_gap2",
    "category_mismatch",
    "is_non_affiliated_doctor",
    "is_dup_suspect",
    "dup_group_size",
    "dup_days_gap",
    "dup_amount_diff_pct",
    "patient_claim_count",
    "doctor_volume",
    "doctor_avg_ratio_loo",
    "doctor_excess_share_loo",
    "doctor_hospitals_count",
    "doctor_hospital_share",
    "doctor_nonaffiliated_share_loo",
    "pair_volume",
    "pair_avg_ratio_loo",
    "pair_excess_share_loo",
    "pair_gap2_share_loo",
    "pair_cat_mismatch_share_loo",
    "hospital_volume",
    "hospital_avg_ratio_loo",
    "hospital_excess_share_loo",
    "hospital_gap2_share_loo",
    "hospital_cat_mismatch_share_loo",
    "hospital_dup_suspect_share_loo",
    "hospital_proc_avg_ratio_loo",
]

CATEGORICAL_FEATURES = [
    "procedure_category",
    "procedure_complexity",
    "hospital_tier",
    "policy_type",
    "network_status",
]

FEATURE_LABELS = {
    "claim_amount": "Claim amount",
    "log_claim_amount": "Log claim amount",
    "claim_to_benchmark": "Claim vs benchmark rate",
    "claim_to_tier_benchmark": "Claim vs tier-adjusted benchmark",
    "excess_over_benchmark": "Amount above benchmark",
    "amount_per_day": "Billed amount per hospital day",
    "los_days": "Length of stay (days)",
    "los_to_avg_ratio": "LOS vs procedure average",
    "submission_lag_days": "Days from discharge to submission",
    "is_weekend_admission": "Weekend admission",
    "patient_age": "Patient age",
    "policy_sum_insured": "Policy sum insured",
    "sum_insured_utilization": "Share of sum insured consumed",
    "over_sum_insured": "Claim exceeds sum insured",
    "doctor_experience_years": "Doctor experience (years)",
    "complexity_idx": "Procedure complexity",
    "severity_idx": "Diagnosis severity",
    "clinical_gap": "Complexity minus diagnosis severity",
    "is_clinical_gap2": "Complex procedure on mild diagnosis",
    "category_mismatch": "Procedure-diagnosis category mismatch",
    "is_non_affiliated_doctor": "Doctor not empanelled at hospital",
    "is_dup_suspect": "Near-duplicate resubmission",
    "dup_group_size": "Duplicate cluster size",
    "dup_days_gap": "Admission gap to original claim (days)",
    "dup_amount_diff_pct": "Amount difference to original claim (%)",
    "patient_claim_count": "Patient claims in period",
    "doctor_volume": "Doctor claim volume",
    "doctor_avg_ratio_loo": "Doctor avg billing vs benchmark (peer excl. self)",
    "doctor_excess_share_loo": "Doctor share of high-billing claims (peer excl. self)",
    "doctor_hospitals_count": "Hospitals where doctor billed",
    "doctor_hospital_share": "Share of doctor's claims at this hospital",
    "doctor_nonaffiliated_share_loo": "Doctor's non-empanelled billing share (peer excl. self)",
    "pair_volume": "Doctor-hospital pair claim volume",
    "pair_avg_ratio_loo": "Pair avg billing vs benchmark (peer excl. self)",
    "pair_excess_share_loo": "Pair share of high-billing claims (peer excl. self)",
    "pair_gap2_share_loo": "Pair share of complex-on-mild claims (peer excl. self)",
    "pair_cat_mismatch_share_loo": "Pair share of category mismatches (peer excl. self)",
    "hospital_volume": "Hospital claim volume",
    "hospital_avg_ratio_loo": "Hospital avg billing vs benchmark (peer excl. self)",
    "hospital_excess_share_loo": "Hospital share of high-billing claims (peer excl. self)",
    "hospital_gap2_share_loo": "Hospital share of complex-on-mild claims (peer excl. self)",
    "hospital_cat_mismatch_share_loo": "Hospital share of category mismatches (peer excl. self)",
    "hospital_dup_suspect_share_loo": "Hospital share of duplicate suspects (peer excl. self)",
    "hospital_proc_avg_ratio_loo": "Same hospital & procedure avg ratio (peer excl. self)",
    # one-hot columns are mapped dynamically in model.py
}

CATEGORY_LABELS = {
    "procedure_complexity": {
        "Routine": "Routine procedure", "Moderate": "Moderate procedure", "Complex": "Complex procedure",
    },
    "hospital_tier": {"Tier-1 Metro": "Tier-1 metro hospital", "Tier-2": "Tier-2 hospital", "Tier-3": "Tier-3 hospital"},
    "policy_type": {"Retail": "Retail policy", "Group": "Group policy", "Government": "Government scheme"},
    "network_status": {"Network": "Network hospital", "Non-Network": "Non-network hospital"},
    "procedure_category": {c: f"{c} procedure" for c in [
        "Cardiology", "Orthopedics", "Oncology", "General Surgery", "Maternity",
        "Neurology", "Urology", "ENT", "Ophthalmology", "Diagnostics",
    ]},
}

SEVERITY_IDX = {"Mild": 1, "Moderate": 2, "Severe": 3}
COMPLEXITY_IDX = {"Routine": 1, "Moderate": 2, "Complex": 3}

PAIR_COLUMNS = [
    "dup_group_id", "dup_group_size", "primary_claim_id", "duplicate_claim_id", "patient_id",
    "hospital_id", "procedure_code", "primary_admission", "duplicate_admission", "admission_gap_days",
    "primary_claim_amount", "duplicate_claim_amount", "amount_diff_pct", "submission_gap_days",
    "primary_submitted", "duplicate_submitted",
]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_raw() -> dict[str, pd.DataFrame]:
    from src.config import ID_TYPES
    raw = {name: pd.read_csv(RAW_DIR / f"{name}.csv", dtype=ID_TYPES)
           for name in ("claims", "hospitals", "doctors", "procedures", "patients")}
    raw["claims"] = raw["claims"].sort_values("claim_id").reset_index(drop=True)
    return raw


# ----------------------------------------------------------------------------
# Near-duplicate detection
# ----------------------------------------------------------------------------
def detect_near_duplicates(claims: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find near-duplicate claims and identify the likely resubmission(s).

    Two claims are linked when they share patient, hospital and procedure AND:
      * admission dates are within 3 days, and
      * billed amounts differ by no more than 8% of the larger amount.

    Linked claims are grouped transitively (union-find). Within a group the earliest
    submitted claim (tie-break: lowest claim_id) is treated as the index claim and
    every later one as a duplicate suspect.
    """
    df = claims[["claim_id", "patient_id", "hospital_id", "procedure_code", "admission_date", "claim_submitted_date", "claim_amount"]].copy()
    df["admission_date"] = pd.to_datetime(df["admission_date"])
    df["claim_submitted_date"] = pd.to_datetime(df["claim_submitted_date"])
    df = df.reset_index(drop=True)
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    adm = df["admission_date"].to_numpy()
    amt = df["claim_amount"].to_numpy(dtype=float)
    linked = 0
    for _, block in df.groupby(["patient_id", "procedure_code", "hospital_id"], sort=False).groups.items():
        idx = np.asarray(list(block))
        if len(idx) < 2:
            continue
        for a in range(len(idx)):
            i = idx[a]
            for b in range(a + 1, len(idx)):
                j = idx[b]
                days = abs((adm[i] - adm[j]) / np.timedelta64(1, "D"))
                if days > 3:
                    continue
                diff = abs(amt[i] - amt[j]) / max(amt[i], amt[j])
                if diff <= 0.08:
                    union(int(i), int(j))
                    linked += 1

    roots = np.array([find(i) for i in range(n)])
    groups: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(roots):
        groups[r].append(i)

    out = pd.DataFrame(index=df.index)
    out["dup_group_id"] = ""
    out["dup_group_size"] = 1
    out["is_dup_suspect"] = 0
    out["dup_primary_claim_id"] = ""
    out["dup_days_gap"] = 0.0
    out["dup_amount_diff_pct"] = 0.0
    out["dup_submission_gap_days"] = 0
    pairs = []
    gnum = 0
    for r, members in groups.items():
        if len(members) < 2:
            continue
        gnum += 1
        gid = f"DUP-{gnum:04d}"
        sub = df.loc[members].sort_values(["claim_submitted_date", "claim_id"])
        primary = sub.index[0]
        out.loc[members, "dup_group_id"] = gid
        out.loc[members, "dup_group_size"] = len(members)
        for m in members:
            if m == primary:
                continue
            out.loc[m, "is_dup_suspect"] = 1
            out.loc[m, "dup_primary_claim_id"] = df.at[primary, "claim_id"]
            d_gap = abs((df.at[m, "admission_date"] - df.at[primary, "admission_date"]).days)
            out.loc[m, "dup_days_gap"] = float(d_gap)
            a_hi = max(float(df.at[m, "claim_amount"]), float(df.at[primary, "claim_amount"]), 1e-9)
            out.loc[m, "dup_amount_diff_pct"] = float(abs(df.at[m, "claim_amount"] - df.at[primary, "claim_amount"]) / a_hi * 100.0)
            s_gap_raw = (df.at[m, "claim_submitted_date"] - df.at[primary, "claim_submitted_date"]).days
            s_gap = 0 if pd.isna(s_gap_raw) else int(s_gap_raw)
            out.loc[m, "dup_submission_gap_days"] = s_gap
            pairs.append({
                "dup_group_id": gid,
                "dup_group_size": len(members),
                "primary_claim_id": df.at[primary, "claim_id"],
                "duplicate_claim_id": df.at[m, "claim_id"],
                "patient_id": df.at[m, "patient_id"],
                "hospital_id": df.at[m, "hospital_id"],
                "procedure_code": df.at[m, "procedure_code"],
                "primary_admission": df.at[primary, "admission_date"].strftime("%Y-%m-%d"),
                "duplicate_admission": df.at[m, "admission_date"].strftime("%Y-%m-%d"),
                "admission_gap_days": int(d_gap),
                "primary_claim_amount": int(df.at[primary, "claim_amount"]),
                "duplicate_claim_amount": int(df.at[m, "claim_amount"]),
                "amount_diff_pct": round(float(out.loc[m, "dup_amount_diff_pct"]), 2),
                "submission_gap_days": int(s_gap),
                "primary_submitted": df.at[primary, "claim_submitted_date"].strftime("%Y-%m-%d"),
                "duplicate_submitted": df.at[m, "claim_submitted_date"].strftime("%Y-%m-%d"),
            })
    out.insert(0, "claim_id", df["claim_id"])
    pairs_df = pd.DataFrame(pairs, columns=PAIR_COLUMNS) if pairs else pd.DataFrame(columns=PAIR_COLUMNS)
    out = out.set_index("claim_id")
    return out, pairs_df


# ----------------------------------------------------------------------------
# Leave-one-out group aggregates
# ----------------------------------------------------------------------------
def _loo_mean(df: pd.DataFrame, keys: list[str], value: str) -> pd.Series:
    """Mean of `value` over the same key group EXCLUDING the current row (NaN if group size 1)."""
    grp = df.groupby(keys, sort=False)[value]
    total = grp.transform("sum")
    count = grp.transform("count")
    others = count - 1
    loo = (total - df[value]) / others.replace(0, np.nan)
    return loo.astype(float)


def _loo_share(df: pd.DataFrame, keys: list[str], flag: str) -> pd.Series:
    return _loo_mean(df, keys, flag)


# ----------------------------------------------------------------------------
# Feature builder
# ----------------------------------------------------------------------------
def build_features(raw: dict[str, pd.DataFrame] | None = None, save: bool = True) -> dict[str, pd.DataFrame | dict]:
    ensure_dirs()
    if raw is None:
        raw = load_raw()
    claims = raw["claims"].sort_values("claim_id").reset_index(drop=True).copy()
    hosp = raw["hospitals"]
    docs = raw["doctors"]
    proc = raw["procedures"]
    pat = raw["patients"]

    n = len(claims)
    # ---------------- duplicate detection (first, since peer features use it) ----------------
    from src.config import read_active_meta
    meta = read_active_meta()
    match_input = claims.copy()
    if meta.get("source_type") == "upload":
        incomplete = claims.hospital_id.eq("H000") | claims.procedure_code.eq("PRC000")
        match_input.loc[incomplete, "patient_id"] = "__incomplete_" + claims.loc[incomplete, "claim_id"]
    dup, dup_pairs = detect_near_duplicates(match_input)

    f = claims[["claim_id", "patient_id", "hospital_id", "doctor_id", "procedure_code",
                "diagnosis_category", "diagnosis_severity", "claim_amount", "claim_status"]].copy()
    f["admission_date"] = pd.to_datetime(claims["admission_date"])
    f["discharge_date"] = pd.to_datetime(claims["discharge_date"])
    f["claim_submitted_date"] = pd.to_datetime(claims["claim_submitted_date"])
    f["los_days"] = (f["discharge_date"] - f["admission_date"]).dt.days.astype(int)
    f["submission_lag_days"] = (f["claim_submitted_date"] - f["discharge_date"]).dt.days.astype(int)
    f["paid_amount"] = claims["paid_amount"].to_numpy()

    # ---------------- dimension joins ----------------
    f = f.merge(pat[["patient_id", "age", "gender", "policy_type", "sum_insured"]], on="patient_id", how="left")
    f = f.merge(hosp[["hospital_id", "hospital_name", "city", "tier", "network_status", "accreditation"]], on="hospital_id", how="left")
    f = f.merge(docs[["doctor_id", "doctor_name", "specialization", "primary_hospital_id", "secondary_hospital_id", "experience_years"]], on="doctor_id", how="left")
    f = f.merge(proc[["procedure_code", "procedure_name", "category", "benchmark_cost", "avg_los_days", "complexity"]], on="procedure_code", how="left")

    for col, default in (("age", 45.0), ("sum_insured", 1.0), ("experience_years", 10.0)):
        f[col] = pd.to_numeric(f[col], errors="coerce").fillna(default)
    f["sum_insured"] = f["sum_insured"].clip(lower=1.0)
    f["benchmark_cost"] = pd.to_numeric(f["benchmark_cost"], errors="coerce").fillna(1.0).clip(lower=1.0)
    f["avg_los_days"] = pd.to_numeric(f["avg_los_days"], errors="coerce").fillna(1.0).clip(lower=0.0)
    for col, default in (("tier", "Tier-2"), ("network_status", "Network"), ("category", "General Medicine"),
                         ("complexity", "Moderate"), ("diagnosis_severity", "Moderate")):
        f[col] = f[col].where(f[col].notna(), default).astype(str)
    for col in ("hospital_name", "city", "doctor_name", "specialization", "procedure_name", "gender", "policy_type"):
        f[col] = f[col].fillna("Unknown" if col in ("city", "gender", "policy_type") else "").astype(str)
    f["patient_age"] = f["age"].astype(int)
    f["policy_sum_insured"] = f["sum_insured"].astype(float)
    f["doctor_experience_years"] = f["experience_years"].astype(int)
    f["hospital_tier"] = f["tier"]
    f["procedure_category"] = f["category"]
    f["procedure_complexity"] = f["complexity"]
    f["diagnosis_category"] = f["diagnosis_category"].fillna("Unknown").astype(str)

    # ---------------- basic claim signals ----------------
    f["log_claim_amount"] = np.log1p(f["claim_amount"].astype(float))
    f["claim_to_benchmark"] = f["claim_amount"].astype(float) / f["benchmark_cost"].astype(float)
    f["excess_over_benchmark"] = np.maximum(f["claim_amount"].astype(float) - f["benchmark_cost"].astype(float), 0.0)
    f["los_to_avg_ratio"] = (f["los_days"] + 0.5) / (f["avg_los_days"] + 0.5)
    f["amount_per_day"] = f["claim_amount"].astype(float) / np.maximum(f["los_days"], 1)
    f["is_weekend_admission"] = (f["admission_date"].dt.day_of_week >= 5).astype(int)
    f["sum_insured_utilization"] = f["claim_amount"].astype(float) / f["policy_sum_insured"]
    f["over_sum_insured"] = (f["claim_amount"] > f["policy_sum_insured"]).astype(int)
    f["complexity_idx"] = f["procedure_complexity"].map(COMPLEXITY_IDX).fillna(2).astype(int)
    f["severity_idx"] = f["diagnosis_severity"].map(SEVERITY_IDX).fillna(2).astype(int)
    f["clinical_gap"] = f["complexity_idx"] - f["severity_idx"]
    f["is_clinical_gap2"] = (f["clinical_gap"] >= 2).astype(int)
    f["category_mismatch"] = (f["procedure_category"] != f["diagnosis_category"]).astype(int)
    affiliated = (f["hospital_id"] == f["primary_hospital_id"]) | (f["hospital_id"] == f["secondary_hospital_id"].fillna(""))
    f["is_non_affiliated_doctor"] = (~affiliated).astype(int)
    if meta.get("source_type") == "upload":
        unknown = f.doctor_id.isin(meta.get("unverified_doctors", []) + ["D000"]) | f.hospital_id.eq("H000")
        f.loc[unknown, "is_non_affiliated_doctor"] = 0

    # ---------------- duplicate features ----------------
    f = f.merge(dup.reset_index(), on="claim_id", how="left")

    # ---------------- peer benchmarks (all leave-one-out) ----------------
    # Tier-level robust benchmark (median across the tier; 9% fraud cannot move a median)
    tier_med = f.groupby("hospital_tier")["claim_to_benchmark"].transform("median")
    tier_med = tier_med.fillna(f["claim_to_benchmark"].median()).fillna(1.0)
    tier_med = tier_med.where(tier_med > 0, 1.0)
    f["tier_median_ratio"] = tier_med.astype(float)
    f["claim_to_tier_benchmark"] = f["claim_to_benchmark"] / f["tier_median_ratio"]

    global_ratio = float(f["claim_to_benchmark"].mean())
    if not np.isfinite(global_ratio):
        global_ratio = 1.0
    flags = pd.DataFrame({
        "excess_flag": (f["claim_to_benchmark"] > 1.35).astype(float),
        "gap2_flag": f["is_clinical_gap2"].astype(float),
        "mismatch_flag": f["category_mismatch"].astype(float),
        "nonaff_flag": f["is_non_affiliated_doctor"].astype(float),
        "dup_flag": f["is_dup_suspect"].astype(float),
        "ratio": f["claim_to_benchmark"].astype(float),
    }, index=f.index)

    # volumes
    f["patient_claim_count"] = f.groupby("patient_id")["claim_id"].transform("count").astype(int)
    f["doctor_volume"] = f.groupby("doctor_id")["claim_id"].transform("count").astype(int)
    f["hospital_volume"] = f.groupby("hospital_id")["claim_id"].transform("count").astype(int)
    f["pair_volume"] = f.groupby(["doctor_id", "hospital_id"])["claim_id"].transform("count").astype(int)
    f["doctor_hospitals_count"] = f.groupby("doctor_id")["hospital_id"].transform("nunique").astype(int)
    f["doctor_hospital_share"] = f["pair_volume"] / f["doctor_volume"]

    # doctor aggregates
    tmp = flags.assign(doc=f["doctor_id"].to_numpy())
    f["doctor_avg_ratio_loo"] = _loo_mean(tmp, ["doc"], "ratio").fillna(global_ratio).to_numpy()
    f["doctor_excess_share_loo"] = _loo_share(tmp, ["doc"], "excess_flag").fillna(0.0).to_numpy()
    f["doctor_nonaffiliated_share_loo"] = _loo_share(tmp, ["doc"], "nonaff_flag").fillna(float(flags["nonaff_flag"].mean())).to_numpy()

    # doctor-hospital pair aggregates
    tmp = flags.assign(doc=f["doctor_id"].to_numpy(), hosp=f["hospital_id"].to_numpy())
    f["pair_avg_ratio_loo"] = _loo_mean(tmp, ["doc", "hosp"], "ratio").fillna(f["doctor_avg_ratio_loo"]).to_numpy()
    f["pair_excess_share_loo"] = _loo_share(tmp, ["doc", "hosp"], "excess_flag").fillna(f["doctor_excess_share_loo"]).to_numpy()
    f["pair_gap2_share_loo"] = _loo_share(tmp, ["doc", "hosp"], "gap2_flag").fillna(0.0).to_numpy()
    f["pair_cat_mismatch_share_loo"] = _loo_share(tmp, ["doc", "hosp"], "mismatch_flag").fillna(0.0).to_numpy()

    # hospital aggregates
    tmp = flags.assign(hosp=f["hospital_id"].to_numpy())
    f["hospital_avg_ratio_loo"] = _loo_mean(tmp, ["hosp"], "ratio").fillna(global_ratio).to_numpy()
    f["hospital_excess_share_loo"] = _loo_share(tmp, ["hosp"], "excess_flag").fillna(0.0).to_numpy()
    f["hospital_gap2_share_loo"] = _loo_share(tmp, ["hosp"], "gap2_flag").fillna(0.0).to_numpy()
    f["hospital_cat_mismatch_share_loo"] = _loo_share(tmp, ["hosp"], "mismatch_flag").fillna(0.0).to_numpy()
    f["hospital_dup_suspect_share_loo"] = _loo_share(tmp, ["hosp"], "dup_flag").fillna(0.0).to_numpy()

    # same hospital + procedure peer ratio
    tmp = flags.assign(hosp=f["hospital_id"].to_numpy(), proc=f["procedure_code"].to_numpy())
    hp_loo = _loo_mean(tmp, ["hosp", "proc"], "ratio")
    f["hospital_proc_avg_ratio_loo"] = hp_loo.fillna(f["hospital_avg_ratio_loo"]).to_numpy()

    # ---------------- rule-based leakage exposure (pre-payment estimate) ----------------
    allowed_amount = f["benchmark_cost"].astype(float) * f["tier_median_ratio"] * ALLOWED_BENCHMARK_MULTIPLE
    excess_exposure = np.maximum(f["claim_amount"].astype(float) - allowed_amount, 0.0)
    duplicate_exposure = np.where(f["is_dup_suspect"] == 1, f["claim_amount"].astype(float), 0.0)
    unnecessary_exposure = np.where(f["is_clinical_gap2"] == 1, f["claim_amount"].astype(float) * UNNECESSARY_EXPOSURE_RATE, 0.0)
    phantom_exposure = np.where(f["is_non_affiliated_doctor"] == 1, f["claim_amount"].astype(float), 0.0)

    comps = np.vstack([duplicate_exposure, phantom_exposure, unnecessary_exposure, excess_exposure]).T
    choice = np.argmax(comps, axis=1)
    max_exposure = comps[np.arange(n), choice]
    reasons = np.array([
        "Near-duplicate resubmission",
        "Doctor not empanelled at hospital",
        "Complex procedure on mild diagnosis",
        "Billed above peer-tier benchmark",
    ], dtype=object)
    exposure_reason = np.where(max_exposure > 0, reasons[choice], "No rule-based exposure")
    f["allowed_amount"] = allowed_amount.astype(float)
    f["excess_exposure"] = excess_exposure.astype(float)
    f["duplicate_exposure"] = duplicate_exposure.astype(float)
    f["unnecessary_exposure"] = unnecessary_exposure.astype(float)
    f["phantom_exposure"] = phantom_exposure.astype(float)
    f["exposure_amount"] = max_exposure.astype(float)
    f["exposure_reason"] = exposure_reason

    # ---------------- assemble output ----------------
    id_cols = [
        "claim_id", "patient_id", "hospital_id", "doctor_id", "procedure_code",
        "admission_date", "discharge_date", "claim_submitted_date", "diagnosis_category",
        "diagnosis_severity", "claim_status", "claim_amount", "paid_amount",
    ]
    dim_cols = [
        "patient_age", "gender", "policy_type", "policy_sum_insured", "hospital_name", "city",
        "hospital_tier", "network_status", "doctor_name", "procedure_name",
        "procedure_category", "procedure_complexity", "benchmark_cost", "avg_los_days", "tier_median_ratio",
    ]
    dup_cols = ["dup_group_id", "dup_group_size", "is_dup_suspect", "dup_primary_claim_id",
                "dup_days_gap", "dup_amount_diff_pct", "dup_submission_gap_days"]
    exposure_cols = ["allowed_amount", "excess_exposure", "duplicate_exposure", "unnecessary_exposure",
                     "phantom_exposure", "exposure_amount", "exposure_reason"]
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    out = pd.concat([f[id_cols + dim_cols + dup_cols + exposure_cols],
                     f[feature_cols].drop(columns=[c for c in feature_cols if c in id_cols + dim_cols + dup_cols + exposure_cols], errors="ignore")],
                    axis=1)
    # de-duplicate column names while keeping first occurrence
    out = out.loc[:, ~out.columns.duplicated()].copy()

    spec = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "category_labels": CATEGORY_LABELS,
        "n_claims": int(n),
        "n_dup_groups": int(len(dup_pairs)),
        "n_dup_suspects": int(f["is_dup_suspect"].sum()),
        "total_exposure": float(f["exposure_amount"].sum()),
    }
    if save:
        out.to_parquet(PROCESSED_DIR / "features.parquet", index=False)
        dup_pairs.to_csv(PROCESSED_DIR / "duplicate_pairs.csv", index=False)
        (PROCESSED_DIR / "feature_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return {"features": out, "dup_pairs": dup_pairs, "spec": spec, "claims": claims}


if __name__ == "__main__":
    res = build_features()
    df = res["features"]
    print(f"features: {df.shape}")
    print(f"dup groups: {res['spec']['n_dup_groups']}  suspects: {res['spec']['n_dup_suspects']}")
    print(f"rule exposure total: Rs {df['exposure_amount'].sum()/1e7:.2f} Cr")
    # quick quality check vs ground truth (not used as features; validation only, labeled books present)
    truth_path = RAW_DIR / "claim_ground_truth.csv"
    if not truth_path.exists():
        print("no ground-truth labels present; skipping label quality check")
        raise SystemExit(0)
    truth = pd.read_csv(truth_path)
    m = df[["claim_id", "is_dup_suspect", "exposure_amount", "exposure_reason"]].merge(truth, on="claim_id")
    if "is_dup_suspect" not in df.columns or "fraud_type" not in m.columns or not (m["fraud_type"] == "duplicate").any():
        print("ground-truth label check not applicable to this book")
        raise SystemExit(0)
    dup_t = m[m["fraud_type"] == "duplicate"]
    print("duplicate recall:", round(dup_t["is_dup_suspect"].mean(), 4), "false positives:", int(((m["is_dup_suspect"] == 1) & (m["fraud_type"] != "duplicate")).sum()))
    print(m.groupby("fraud_type")[["exposure_amount"]].agg(["count", "mean", "sum"]).round(0).to_string())
