"""ClaimShield - end-to-end quality gates (plain asserts, no pytest needed).

Run from the project root:

    .\\.venv\\Scripts\\python.exe tests\\test_pipeline.py

Tests generate an isolated demo, exercise explicit uploads and verify
the contract: raw integrity, hidden-truth isolation, score/exposure arithmetic,
duplicate & ring recovery, holdout metrics, SHAP additivity, aggregates, SQL,
Power BI pack, reports, upload normalisation, session isolation and the
available Streamlit pages (via AppTest).
"""
from __future__ import annotations

import glob
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import subprocess
import tempfile
from tests import check_session

_fixture = tempfile.TemporaryDirectory(prefix="casebook-tests-")
OUTPUT = Path(_fixture.name)
RAW = OUTPUT / "data" / "raw"
PROCESSED = OUTPUT / "data" / "processed"
POWERBI = OUTPUT / "data" / "powerbi"
REPORTS = OUTPUT / "reports"
SQL_DIR = REPORTS / "sql"
MONTHLY_DIR = REPORTS / "monthly"
DB_PATH = OUTPUT / "data" / "claimshield.db"

SEED = 42
N_CLAIMS = 29_266
N_PATIENTS = 12_000
N_PATIENTS_WITH_CLAIMS = 10_101
TOTAL_CLAIMED = 2_506_292_400.0
TOTAL_PAID = 2_246_599_500.0
TOTAL_EXPOSURE = 393_923_192.8678086
TOTAL_LEAKAGE = 224_602_642.0
CONF, REC = 0.70, 0.80
SAVE_FACTOR = CONF * REC

PAGE_LABELS = [
    "Executive Overview",
    "Audit Worklist",
    "What-If Simulator",
    "Providers & Ring Signals",
    "Duplicate Detection",
    "Procedure Benchmarking",
    "Model Performance",
    "Monthly Report",
    "Upload Data",
]

TRUTH_TOKENS = ("fraud", "leakage", "should_have_paid", "ring_id", "clean_amount", "ground_truth", "truth")
EXPOSURE_LABELS = {
    0: "Near-duplicate resubmission",
    1: "Doctor not empanelled at hospital",
    2: "Complex procedure on mild diagnosis",
    3: "Billed above peer-tier benchmark",
}

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def approx(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


def r6(x):
    """Round to 2 decimals so 8.8, 8.80 and 10.0 compare equal to the docs."""
    return round(float(x), 2)


def assert_no_truth_cols(columns, label):
    bad = [str(c) for c in columns if any(tok in str(c).lower() for tok in TRUTH_TOKENS)]
    assert not bad, f"{label} leaks hidden-truth columns: {bad}"


# --------------------------------------------------------------------------- #
# 1. Raw data + hidden truth
# --------------------------------------------------------------------------- #
@test
def test_raw_files_and_integrity():
    required = [
        "claims.csv", "hospitals.csv", "doctors.csv", "procedures.csv", "patients.csv",
        "claim_ground_truth.csv", "ground_truth_rings.csv", "generation_summary.json",
    ]
    for name in required:
        assert (RAW / name).exists(), f"missing raw file {name}"
    assert (POWERBI / "FactClaims.csv").exists(), "pipeline outputs missing"

    claims = pd.read_csv(RAW / "claims.csv")
    patients = pd.read_csv(RAW / "patients.csv")
    hospitals = pd.read_csv(RAW / "hospitals.csv")
    doctors = pd.read_csv(RAW / "doctors.csv")
    procedures = pd.read_csv(RAW / "procedures.csv")
    truth = pd.read_csv(RAW / "claim_ground_truth.csv")
    rings = pd.read_csv(RAW / "ground_truth_rings.csv")
    gen = json.loads((RAW / "generation_summary.json").read_text(encoding="utf-8"))

    # Shapes / keys / nulls
    assert len(claims) == N_CLAIMS and claims["claim_id"].is_unique
    assert claims["claim_id"].is_monotonic_increasing and claims["claim_id"].iloc[0] == "CLM100001"
    assert not claims.isna().any().any(), "claims.csv has nulls"
    assert len(patients) == N_PATIENTS and patients["patient_id"].is_unique and not patients.isna().any().any()
    assert len(hospitals) == 60 and hospitals["hospital_id"].is_unique and not hospitals.isna().any().any()
    assert len(doctors) == 664 and doctors["doctor_id"].is_unique
    assert len(procedures) == 40 and procedures["procedure_code"].is_unique and not procedures.isna().any().any()
    assert doctors["secondary_hospital_id"].isna().sum() == 485, "expected part-time secondary-hospital nulls"
    assert not doctors[["doctor_id", "doctor_name", "primary_hospital_id", "experience_years"]].isna().any().any()

    # Master dimensions
    assert hospitals["tier"].value_counts().to_dict() == {"Tier-1 Metro": 30, "Tier-2": 20, "Tier-3": 10}
    assert procedures["category"].nunique() == 10
    assert procedures["complexity"].value_counts().to_dict() == {"Complex": 14, "Moderate": 14, "Routine": 12}
    assert (procedures["benchmark_cost"] >= 6500).all() and (procedures["benchmark_cost"] <= 620000).all()
    assert set(patients["policy_type"]) <= {"Retail", "Group", "Government"}
    assert set(patients["gender"]) <= {"Male", "Female", "Other"}

    # Foreign keys
    assert set(claims["patient_id"]) <= set(patients["patient_id"])
    assert set(claims["hospital_id"]) <= set(hospitals["hospital_id"])
    assert set(claims["doctor_id"]) <= set(doctors["doctor_id"])
    assert set(claims["procedure_code"]) <= set(procedures["procedure_code"])
    assert set(doctors["primary_hospital_id"]) <= set(hospitals["hospital_id"])
    assert set(doctors["secondary_hospital_id"].dropna()) <= set(hospitals["hospital_id"])
    assert claims["patient_id"].nunique() == N_PATIENTS_WITH_CLAIMS
    assert claims["patient_id"].value_counts().min() == 1 and claims["patient_id"].value_counts().max() == 19

    # Dates / money invariants
    adm = pd.to_datetime(claims["admission_date"])
    dis = pd.to_datetime(claims["discharge_date"])
    sub = pd.to_datetime(claims["claim_submitted_date"])
    assert adm.min() == pd.Timestamp("2024-01-01") and adm.max() <= pd.Timestamp("2025-06-30")
    assert adm.dt.strftime("%Y-%m").nunique() == 18
    assert (dis >= adm).all(), "discharge before admission"
    assert (sub >= adm - pd.Timedelta(days=1)).all(), "submitted well before admission"
    assert (sub - adm).dt.days.max() <= 90
    assert ((dis - adm).dt.days == claims["los_days"]).all()
    assert ((sub - dis).dt.days == claims["submission_lag_days"]).all()
    assert (claims["los_days"] >= 0).all()
    assert (claims["claim_amount"] > 0).all() and (claims["claim_amount"] % 100 == 0).all()
    assert (claims["approved_amount"] >= 0).all() and (claims["paid_amount"] >= 0).all()
    assert (claims["approved_amount"] <= claims["claim_amount"]).all()
    assert (claims["paid_amount"] <= claims["claim_amount"]).all()
    assert claims["claim_amount"].sum() == TOTAL_CLAIMED
    assert claims["paid_amount"].sum() == TOTAL_PAID

    status = claims["claim_status"]
    assert status.value_counts().to_dict() == {"Paid": 24_503, "Partially Paid": 2_302, "Under Review": 1_629, "Rejected": 832}
    assert (claims.loc[status == "Paid", "paid_amount"] == claims.loc[status == "Paid", "claim_amount"]).all()
    pp = claims[status == "Partially Paid"]
    assert len(pp) == 2_302 and (pp["paid_amount"] > 0).all() and (pp["paid_amount"] < pp["claim_amount"]).all()
    assert (claims.loc[status.isin(["Under Review", "Rejected"]), "paid_amount"] == 0).all()
    assert (claims.loc[status.isin(["Under Review", "Rejected"]), "approved_amount"] == 0).all()

    # Hidden truth (validation only)
    assert len(truth) == N_CLAIMS and set(truth["claim_id"]) == set(claims["claim_id"])
    assert set(truth["is_fraud"].unique()) == {0, 1}
    assert int(truth["is_fraud"].sum()) == 2_575
    assert truth["fraud_type"].value_counts().to_dict() == {
        "none": 26_691, "upcoding": 728, "collusion_ring": 560,
        "duplicate": 556, "unnecessary_procedure": 409, "phantom_billing": 322,
    }
    assert (truth.loc[truth["is_fraud"] == 0, "fraud_type"] == "none").all()
    assert (truth.loc[truth["is_fraud"] == 1, "fraud_type"] != "none").all()
    assert (truth.loc[truth["is_fraud"] == 0, "fraud_type"] == "none").all()
    assert (truth["leakage_amount"] >= 0).all() and (truth["leakage_amount"] <= truth["paid_amount"]).all()
    assert truth.loc[truth["paid_amount"] == 0, "leakage_amount"].abs().max() == 0
    assert truth.loc[truth["is_fraud"] == 0, "leakage_amount"].abs().max() == 0
    assert truth["leakage_amount"].sum() == TOTAL_LEAKAGE
    assert approx(truth["leakage_amount"].sum() / claims["paid_amount"].sum(), 0.10, 0.0005)
    # truth amounts must equal the public claims table
    merged = truth[["claim_id", "claim_amount", "paid_amount"]].merge(
        claims[["claim_id", "claim_amount", "paid_amount"]], on="claim_id", suffixes=("_t", "_c")
    )
    assert len(merged) == N_CLAIMS
    assert (merged["claim_amount_t"] == merged["claim_amount_c"]).all()
    assert (merged["paid_amount_t"] == merged["paid_amount_c"]).all()

    # Rings
    assert len(rings) == 4 and set(rings["ring_id"]) == {"RING-1", "RING-2", "RING-3", "RING-4"}
    assert rings["hospital_id"].nunique() == 4 and rings["doctor_id"].nunique() == 4
    assert set(rings["doctor_id"]) <= set(doctors["doctor_id"]) and set(rings["hospital_id"]) <= set(hospitals["hospital_id"])
    fraud = truth[truth["is_fraud"] == 1]
    ring_claims = fraud[fraud["fraud_type"] == "collusion_ring"]
    assert (ring_claims["ring_id"].notna()).all() and len(ring_claims) == 560
    assert ring_claims.groupby("ring_id").size().to_dict() == {f"RING-{i}": 140 for i in range(1, 5)}
    assert truth.loc[truth["fraud_type"] != "collusion_ring", "ring_id"].isna().all()

    # Generator summary
    assert gen["seed"] == SEED and gen["n_claims"] == N_CLAIMS and gen["n_patients"] == N_PATIENTS
    assert gen["n_hospitals"] == 60 and gen["n_doctors"] == 664 and gen["n_procedures"] == 40
    assert gen["period"] == ["2024-01-01", "2025-06-30"]
    assert gen["total_leakage"] == int(TOTAL_LEAKAGE) and gen["fraud_claims"] == 2_575
    assert r6(gen["fraud_rate_pct"]) == 8.8 and r6(gen["leakage_pct_of_paid"]) == 10.0
    assert len(gen["ring_pairs"]) == 4


# --------------------------------------------------------------------------- #
# 2. Scored table contract
# --------------------------------------------------------------------------- #
@test
def test_scored_contract_and_formula():
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet")
    book = json.loads((PROCESSED / "book_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((PROCESSED / "model_metrics.json").read_text(encoding="utf-8"))

    assert sc.shape == (N_CLAIMS, 91), f"unexpected claims_scored shape {sc.shape}"
    assert sc["claim_id"].is_unique and set(sc["claim_id"]) == set(pd.read_csv(RAW / "claims.csv")["claim_id"])
    assert_no_truth_cols(sc.columns, "claims_scored.parquet")
    assert not sc[["risk_score", "lr_prob", "if_anomaly_pct", "risk_band", "audit_rank",
                   "exposure_amount", "exposure_reason", "top_driver_1"]].isna().any().any()

    # Probabilities / scores
    assert sc["lr_prob"].between(0, 1).all() and sc["if_anomaly_pct"].between(0, 1).all()
    assert r6(sc["lr_prob"].min()) >= 0 and r6(sc["lr_prob"].max()) <= 1
    assert sc["risk_score"].between(0, 100).all()
    w = metrics["final_model"]["risk_weights"]
    assert approx(w["logistic_regression_prob"], 0.80, 1e-12) and approx(w["isolation_forest_percentile"], 0.20, 1e-12)
    recomputed = 100.0 * (w["logistic_regression_prob"] * sc["lr_prob"] + w["isolation_forest_percentile"] * sc["if_anomaly_pct"])
    score_err = float((sc["risk_score"] - recomputed).abs().max())
    assert score_err <= 0.011, f"score formula drift {score_err}"
    assert abs(float(sc["risk_score"].mean()) - book["avg_risk_score"]) < 0.01

    # Audit rank: permutation 1..N, descending by (rounded) score; scored table is stored in rank order
    assert sorted(sc["audit_rank"].tolist()) == list(range(1, N_CLAIMS + 1))
    assert (sc["audit_rank"].to_numpy() == np.arange(1, N_CLAIMS + 1)).all(), "claims_scored.parquet is not sorted by audit_rank"
    ranked = sc.sort_values("audit_rank")
    assert (np.diff(ranked["risk_score"].to_numpy()) <= 0).all(), "audit_rank is not monotonic in risk_score"
    assert int(ranked.iloc[0]["audit_rank"]) == 1 and ranked.iloc[0]["risk_score"] == 100.0
    assert ranked.iloc[0]["claim_id"] == "CLM124955"

    # Risk bands
    counts = sc["risk_band"].value_counts().to_dict()
    assert counts == {"Critical": 586, "High": 1_756, "Medium": 4_975, "Low": 21_949}, counts
    assert (counts["Critical"] + counts["High"]) / N_CLAIMS == book["high_risk_share"]
    thr = metrics["final_model"]["risk_band_thresholds"]
    assert thr["Critical"] == 98.82 and thr["High"] == 58.57 and thr["Medium"] == 16.09
    pred = np.select(
        [sc["risk_score"] >= thr["Critical"], sc["risk_score"] >= thr["High"], sc["risk_score"] >= thr["Medium"]],
        ["Critical", "High", "Medium"], "Low",
    )
    mismatches = int((pred != sc["risk_band"].to_numpy()).sum())
    assert mismatches <= 10, f"band cut drift: {mismatches} rows differ from rounded-score thresholds"
    for lo, hi in [("Critical", "High"), ("High", "Medium"), ("Medium", "Low")]:
        assert sc.loc[sc["risk_band"] == lo, "risk_score"].min() >= sc.loc[sc["risk_band"] == hi, "risk_score"].max() - 0.011
    means = sc.groupby("risk_band")["risk_score"].mean()
    assert means["Critical"] > means["High"] > means["Medium"] > means["Low"]
    assert r6(means["Critical"]) == 99.52 and r6(means["High"]) == 87.92
    assert r6(means["Medium"]) == 22.11 and r6(means["Low"]) == 8.02

    # Book summary totals are consistent with the scored table
    assert book["total_claims"] == N_CLAIMS
    assert approx(sc["claim_amount"].sum(), book["total_claim_amount"], 1e-6)
    assert approx(sc["paid_amount"].sum(), book["total_paid_amount"], 1e-6)
    assert approx(sc["claim_amount"].sum(), TOTAL_CLAIMED, 1e-6)
    assert approx(sc["paid_amount"].sum(), TOTAL_PAID, 1e-6)
    assert approx(book["total_claim_amount"], TOTAL_CLAIMED, 1e-6)
    assert approx(book["total_exposure"], TOTAL_EXPOSURE, 1e-4)
    assert approx(sc["exposure_amount"].sum(), TOTAL_EXPOSURE, 1e-4)
    assert approx(book["exposure_pct_of_claimed"], 0.15717, 0.0001)
    assert approx(book["expected_savings"], TOTAL_EXPOSURE * SAVE_FACTOR, 1e-3)
    assert approx(book["high_risk_claims"], 2_342, 0) and approx(book["critical_claims"], 586, 0)
    assert approx(book["critical_share"], 0.02, 0.0005) and approx(book["high_risk_share"], 0.08, 0.0005)
    assert book["duplicate_suspects"] == 706 and book["ring_suspect_pairs"] == 4
    assert book["first_admission"] == "2024-01-01" and book["last_admission"] == "2025-06-30"

    # Top-5% and top-250 headline figures straight from audit_rank
    top5 = sc.nsmallest(int(np.ceil(0.05 * N_CLAIMS)), "audit_rank")
    assert len(top5) == 1_464
    assert approx(top5["exposure_amount"].sum(), book["top5_exposure"], 1e-4)
    assert approx(book["top5_expected_savings"], book["top5_exposure"] * SAVE_FACTOR, 1e-2)
    assert r6(book["top5_expected_savings"] / 1e7) == 9.43 and r6(book["top5_exposure"] / 1e7) == 16.83
    top250 = sc.nsmallest(250, "audit_rank")
    assert approx(top250["exposure_amount"].sum(), book["top250_exposure"], 1e-4)
    assert approx(book["top250_expected_savings"], book["top250_exposure"] * SAVE_FACTOR, 1e-2)
    assert r6(book["top250_exposure"] / 1e7) == 5.93 and r6(book["top250_expected_savings"] / 1e7) == 3.32

    # No post-adjudication fields are model features
    spec = json.loads((PROCESSED / "feature_spec.json").read_text(encoding="utf-8"))
    feats = set(spec["numeric_features"]) | set(spec["categorical_features"])
    assert len(spec["numeric_features"]) == 44 and len(spec["categorical_features"]) == 5
    for banned in ["paid_amount", "approved_amount", "claim_status", "is_fraud", "fraud_type", "leakage_amount"]:
        assert banned not in feats, f"{banned} must not be a model feature"
    feats_df = pd.read_parquet(PROCESSED / "features.parquet")
    assert len(feats_df) == N_CLAIMS and feats_df.shape[1] == 79
    assert set(spec["numeric_features"]) <= set(feats_df.columns)
    assert set(spec["categorical_features"]) <= set(feats_df.columns)
    # One synthetic row per raw claim; no truth columns
    assert_no_truth_cols(feats_df.columns, "features.parquet")


# --------------------------------------------------------------------------- #
# 3. Exposure rules
# --------------------------------------------------------------------------- #
@test
def test_exposure_rules():
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet")

    # Rule inputs
    assert ((sc["clinical_gap"] >= 2).astype(int) == sc["is_clinical_gap2"]).all()
    assert ((sc["complexity_idx"] - sc["severity_idx"]) - sc["clinical_gap"]).abs().max() == 0
    assert set(sc["is_clinical_gap2"].unique()) <= {0, 1}
    assert set(sc["is_dup_suspect"].unique()) <= {0, 1}
    assert set(sc["is_non_affiliated_doctor"].unique()) <= {0, 1}
    assert set(sc["category_mismatch"].unique()) <= {0, 1}
    assert (sc["claim_to_benchmark"] - sc["claim_amount"] / sc["benchmark_cost"]).abs().max() < 1e-9
    assert (sc["benchmark_cost"] > 0).all()
    assert (sc["tier_median_ratio"] > 0).all()
    # tier median ratio is constant per tier and matches the book values
    tmr = sc.groupby("hospital_tier")["tier_median_ratio"].first().round(3).to_dict()
    assert tmr == {"Tier-1 Metro": 1.069, "Tier-2": 0.914, "Tier-3": 0.822}, tmr

    # Component recomputation (exact float arithmetic)
    allowed = sc["benchmark_cost"] * sc["tier_median_ratio"] * 1.25
    assert (sc["allowed_amount"] - allowed).abs().max() < 1e-6
    excess = np.maximum(sc["claim_amount"] - allowed, 0.0)
    assert (sc["excess_exposure"] - excess).abs().max() < 1e-6
    dup = np.where(sc["is_dup_suspect"] == 1, sc["claim_amount"], 0.0)
    assert (sc["duplicate_exposure"] - dup).abs().max() < 1e-6
    unnec = np.where(sc["is_clinical_gap2"] == 1, 0.80 * sc["claim_amount"], 0.0)
    assert (sc["unnecessary_exposure"] - unnec).abs().max() < 1e-6
    phantom = np.where(sc["is_non_affiliated_doctor"] == 1, sc["claim_amount"], 0.0)
    assert (sc["phantom_exposure"] - phantom).abs().max() < 1e-6

    # Exposure = max(components), first-wins tie-break order dup > phantom > unnecessary > excess
    comp = sc[["duplicate_exposure", "phantom_exposure", "unnecessary_exposure", "excess_exposure"]].to_numpy(dtype=float)
    winner = np.argmax(comp, axis=1)
    max_comp = comp.max(axis=1)
    assert (sc["exposure_amount"] - max_comp).abs().max() < 1e-6
    labels = np.array([EXPOSURE_LABELS[i] for i in range(4)])
    expected_reason = np.where(max_comp > 0, labels[winner], "No rule-based exposure")
    assert (expected_reason == sc["exposure_reason"].to_numpy()).all(), "exposure_reason does not match winning component"

    rc = sc["exposure_reason"].value_counts().to_dict()
    assert rc == {
        "No rule-based exposure": 25_109,
        "Billed above peer-tier benchmark": 1_449,
        "Complex procedure on mild diagnosis": 1_085,
        "Doctor not empanelled at hospital": 917,
        "Near-duplicate resubmission": 706,
    }, rc
    exp_cr = sc.groupby("exposure_reason")["exposure_amount"].sum() / 1e7
    assert r6(exp_cr["Complex procedure on mild diagnosis"]) == 21.76
    assert r6(exp_cr["Doctor not empanelled at hospital"]) == 10.03
    assert r6(exp_cr["Near-duplicate resubmission"]) == 5.14
    assert r6(exp_cr["Billed above peer-tier benchmark"]) == 2.47
    assert r6(sc["exposure_amount"].sum() / 1e7) == 39.39
    # Duplicate suspects always carry a full-claim exposure under the duplicate basis
    d = sc[sc["is_dup_suspect"] == 1]
    assert len(d) == 706 and (d["exposure_reason"] == "Near-duplicate resubmission").all()
    assert (d["exposure_amount"] == d["claim_amount"]).all()
    assert r6(d["exposure_amount"].sum() / 1e7) == 5.14

    # Expected savings factor (book + top-5%)
    book = json.loads((PROCESSED / "book_summary.json").read_text(encoding="utf-8"))
    assert approx(book["confirmation_rate"], CONF, 1e-12) and approx(book["recovery_rate"], REC, 1e-12)
    assert approx(book["expected_savings"], sc["exposure_amount"].sum() * SAVE_FACTOR, 1e-2)
    assert r6(book["expected_savings"] / 1e7) == 22.06
    assert r6(book["top5_expected_savings"] / 1e7) == 9.43


# --------------------------------------------------------------------------- #
# 4. Duplicate / near-duplicate detection
# --------------------------------------------------------------------------- #
@test
def test_duplicates_against_hidden_truth():
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet").set_index("claim_id")
    truth = pd.read_csv(RAW / "claim_ground_truth.csv").set_index("claim_id")
    pairs = pd.read_csv(PROCESSED / "duplicate_pairs.csv")
    enr = pd.read_csv(PROCESSED / "duplicate_pairs_enriched.csv")

    suspects = sc[sc["is_dup_suspect"] == 1]
    assert len(suspects) == 706 and len(pairs) == 706 and len(enr) == 706
    assert pairs["duplicate_claim_id"].is_unique and enr["duplicate_claim_id"].is_unique
    assert set(pairs["duplicate_claim_id"]) == set(suspects.index)
    assert not set(pairs["primary_claim_id"]) & set(pairs["duplicate_claim_id"]), "a suspect cannot be a primary"
    assert (sc.loc[pairs["primary_claim_id"], "is_dup_suspect"].to_numpy() == 0).all()
    assert (sc.loc[pairs["duplicate_claim_id"], "dup_primary_claim_id"].to_numpy() == pairs["primary_claim_id"].to_numpy()).all()
    assert (sc.loc[pairs["duplicate_claim_id"], "dup_group_size"].to_numpy() == pairs["dup_group_id"].map(pairs.groupby("dup_group_id").size() + 1).to_numpy()).all()

    # Cluster structure: 702 clusters = 698 pairs + 4 triples
    sizes = pairs.groupby("dup_group_id").size() + 1
    assert len(sizes) == 702
    assert sizes.value_counts().to_dict() == {2: 698, 3: 4}
    assert 698 + 4 == 702 and 698 * 2 + 4 * 3 == 706 + 702

    # Link rule (transitive union-find can chain one triple member to 4 days from the primary)
    assert (pairs["amount_diff_pct"] <= 8.0).all() and (pairs["amount_diff_pct"] >= 0).all()
    assert int((pairs["amount_diff_pct"] == 0).sum()) == 22  # identical-bill resubmissions are valid pairs
    assert (pairs["admission_gap_days"] <= 3).mean() >= 0.99
    assert pairs["admission_gap_days"].max() <= 4
    assert (pairs["submission_gap_days"] >= 0).all()
    assert (pd.to_datetime(pairs["primary_submitted"]) <= pd.to_datetime(pairs["duplicate_submitted"])).all()
    # same patient / hospital / procedure as the linked primary
    prim = sc.loc[pairs["primary_claim_id"], ["patient_id", "hospital_id", "procedure_code"]].to_numpy()
    dupl = sc.loc[pairs["duplicate_claim_id"], ["patient_id", "hospital_id", "procedure_code"]].to_numpy()
    assert (prim == dupl).all()

    # Recall against hidden truth: all 556 injected duplicates found; 150 benign look-alikes flagged
    types = truth.loc[suspects.index, "fraud_type"]
    assert types.value_counts().to_dict() == {"duplicate": 556, "none": 150}
    injected = int((truth["fraud_type"] == "duplicate").sum())
    assert injected == 556 and int((types == "duplicate").sum()) == injected, "duplicate recall < 100%"
    assert int(truth.loc[truth["fraud_type"] == "duplicate", "is_fraud"].sum()) == 556

    # Duplicate exposure
    assert (suspects["exposure_reason"] == "Near-duplicate resubmission").all()
    assert approx(suspects["exposure_amount"].sum(), 51_357_700.0, 1e-2)
    assert r6(suspects["exposure_amount"].sum() / 1e7) == 5.14

    # Enrichment is complete and aligned
    for col in ["hospital_name", "city", "doctor_name", "procedure_name", "duplicate_risk_score",
                "duplicate_risk_band", "duplicate_status", "duplicate_exposure"]:
        assert enr[col].notna().all(), f"duplicate_pairs_enriched.{col} has nulls"
    assert (enr["duplicate_exposure"].to_numpy() == sc.loc[enr["duplicate_claim_id"], "exposure_amount"].to_numpy()).all()
    assert (enr["amount_at_risk"].to_numpy() == enr["duplicate_claim_amount"].to_numpy()).all()
    assert set(enr["duplicate_risk_band"]) <= {"Critical", "High", "Medium", "Low"}
    assert (enr["procedure_name"].astype(str).str.len() > 2).all()

    # The benign look-alikes score lower than injected duplicates (model separates the rule's FPs)
    mean_risk = sc.loc[suspects.index].groupby(types)["risk_score"].mean()
    assert mean_risk["duplicate"] > mean_risk["none"] + 10


# --------------------------------------------------------------------------- #
# 5. Hidden truth sanity (validation only)
# --------------------------------------------------------------------------- #
@test
def test_hidden_truth_sanity():
    truth = pd.read_csv(RAW / "claim_ground_truth.csv")
    rings = pd.read_csv(RAW / "ground_truth_rings.csv")
    gen = json.loads((RAW / "generation_summary.json").read_text(encoding="utf-8"))

    assert int(truth["is_fraud"].sum()) == 2_575
    assert r6(truth["is_fraud"].mean() * 100) == 8.80
    by_type = truth[truth["is_fraud"] == 1].groupby("fraud_type").agg(
        claims=("claim_id", "size"), paid=("paid_amount", "sum"), leakage=("leakage_amount", "sum")
    )
    assert by_type["claims"].to_dict() == {
        "collusion_ring": 560, "duplicate": 556, "phantom_billing": 322,
        "unnecessary_procedure": 409, "upcoding": 728,
    }
    cr = lambda x: round(float(x) / 1e7, 2)
    assert cr(by_type.loc["collusion_ring", "leakage"]) == 3.45 and cr(by_type.loc["collusion_ring", "paid"]) == 10.22
    assert cr(by_type.loc["duplicate", "leakage"]) == 4.19 and cr(by_type.loc["duplicate", "paid"]) == 4.19
    assert cr(by_type.loc["phantom_billing", "leakage"]) == 4.72
    assert cr(by_type.loc["unnecessary_procedure", "leakage"]) == 7.57
    assert cr(by_type.loc["upcoding", "leakage"]) == 2.53
    assert cr(by_type["leakage"].sum()) == 22.46
    assert cr(by_type["paid"].sum()) == 36.31  # round(363,053,000 / 1e7, 2)
    # 142 fraud-flagged claims were never paid, so realised leakage is below paid fraud amount
    assert int(((truth["is_fraud"] == 1) & (truth["paid_amount"] == 0)).sum()) == 142
    assert r6(by_type["leakage"].sum() / TOTAL_PAID * 100) == 10.0

    # Evidence that the ground truth is not stored anywhere operational: spot-check summary CSVs & audit list
    for name in ["hospital_summary.csv", "doctor_summary.csv", "pair_summary.csv", "procedure_summary.csv",
                 "monthly_summary.csv", "risk_band_summary.csv", "duplicate_pairs_enriched.csv"]:
        cols = pd.read_csv(PROCESSED / name, nrows=1).columns
        assert_no_truth_cols(cols, name)
    # whatif_curve.csv holds only pre-payment facts + a model flag count (no label columns)
    curve_cols = set(pd.read_csv(PROCESSED / "whatif_curve.csv", nrows=1).columns)
    assert not curve_cols & {"is_fraud", "fraud_type", "leakage_amount", "should_have_paid", "ring_id", "clean_amount"}
    audit_cols = set(pd.read_csv(REPORTS / "audit_list_top250.csv", nrows=1).columns)
    assert not audit_cols & {"is_fraud", "fraud_type", "leakage_amount", "should_have_paid", "ring_id", "clean_amount"}
    # Ring metadata matches the watchlist CSV
    assert len(rings) == 4
    pair = pd.read_csv(PROCESSED / "pair_summary.csv")
    got = pair[pair["ring_tier"] == "Priority investigation"][["doctor_id", "hospital_id"]].sort_values(["doctor_id", "hospital_id"]).reset_index(drop=True)
    exp = rings[["doctor_id", "hospital_id"]].sort_values(["doctor_id", "hospital_id"]).reset_index(drop=True)
    assert got.equals(exp), "Priority pairs != injected rings"


# --------------------------------------------------------------------------- #
# 6. Holdout metrics, top-k and what-if
# --------------------------------------------------------------------------- #
@test
def test_holdout_metrics_and_topk():
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    metrics = json.loads((PROCESSED / "model_metrics.json").read_text(encoding="utf-8"))
    ev = metrics["evaluation"]
    oot = pd.read_parquet(PROCESSED / "oot_predictions.parquet")
    topk = pd.read_csv(PROCESSED / "topk_metrics.csv")
    curve = pd.read_csv(PROCESSED / "whatif_curve.csv")
    backtest = pd.read_csv(PROCESSED / "whatif_backtest.csv")
    hl = metrics["headline"]

    # Split
    assert ev["n_train"] == 19_070 and ev["n_test"] == 10_196
    raw_claims = pd.read_csv(RAW / "claims.csv", parse_dates=["admission_date"])
    expected_test_ids = set(raw_claims.loc[raw_claims["admission_date"] >= "2025-01-01", "claim_id"])
    expected_train_ids = set(raw_claims["claim_id"]) - expected_test_ids
    assert len(expected_test_ids) == 10_196 and len(expected_train_ids) == 19_070
    assert len(oot) == ev["n_test"] and set(oot["claim_id"]) == expected_test_ids
    oot_dates = pd.to_datetime(oot["admission_date"])
    assert oot_dates.min() >= pd.Timestamp("2025-01-01") and oot_dates.max() <= pd.Timestamp("2025-06-30")
    assert len(set(oot["claim_id"]) & expected_train_ids) == 0
    assert approx(ev["fraud_rate_train"], 0.08726, 0.0002) and approx(ev["fraud_rate_test"], 0.08935, 0.0002)
    assert int(oot["is_fraud"].sum()) == 911
    assert oot["audit_rank_oot"].is_unique and sorted(oot["audit_rank_oot"].tolist()) == list(range(1, 10_197))
    assert oot[["claim_id", "admission_date", "hospital_id", "procedure_code", "claim_amount", "paid_amount",
                "exposure_amount", "is_fraud", "fraud_type", "leakage_amount", "lr_prob", "if_anomaly_pct",
                "risk_score"]].notna().all().all()

    # ROC / PR / Brier are reported on the calibrated LR probability
    auc = roc_auc_score(oot["is_fraud"], oot["lr_prob"])
    ap = average_precision_score(oot["is_fraud"], oot["lr_prob"])
    brier = brier_score_loss(oot["is_fraud"], oot["lr_prob"])
    assert approx(auc, ev["roc_auc"], 1e-9) and approx(auc, 0.98958, 0.0001)
    assert approx(ap, ev["pr_auc"], 1e-9) and approx(ap, 0.93192, 0.0005)
    assert approx(brier, ev["brier"], 1e-9) and brier < 0.02
    assert auc >= 0.95 and ap >= 0.90, "holdout discrimination below credible bar"
    assert auc > roc_auc_score(oot["is_fraud"], oot["risk_score"]), "blended ranking ROC is lower than LR (expected, blend optimises rupees)"
    assert np.isfinite(oot["lr_prob"]).all() and oot["lr_prob"].between(0, 1).all()
    assert np.isfinite(oot["if_anomaly_pct"]).all() and oot["if_anomaly_pct"].between(0, 1).all()

    # Threshold metrics @0.50
    pred = (oot["lr_prob"] >= 0.5).astype(int)
    tp = int(((pred == 1) & (oot["is_fraud"] == 1)).sum())
    fp = int(((pred == 1) & (oot["is_fraud"] == 0)).sum())
    fn = int(((pred == 0) & (oot["is_fraud"] == 1)).sum())
    tn = int(((pred == 0) & (oot["is_fraud"] == 0)).sum())
    assert [tn, fp, fn, tp] == [9187, 98, 153, 758]
    assert tn + fp + fn + tp == 10_196
    assert ev["confusion_matrix_at_0_5"] == [[tn, fp], [fn, tp]]
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    assert approx(precision, ev["precision_at_0_5"], 1e-9) and approx(precision, 0.88551, 0.0001)
    assert approx(recall, ev["recall_at_0_5"], 1e-9) and approx(recall, 0.83205, 0.0001)
    assert approx(f1, ev["f1_at_0_5"], 1e-9) and approx(f1, 0.85795, 0.0001)
    assert approx(ev["best_f1"], 0.87949, 0.0001) and approx(ev["best_f1_threshold"], 0.32264, 0.0005)
    assert approx(ev["best_f1_precision"], 0.85879, 0.0001) and approx(ev["best_f1_recall"], 0.90121, 0.0001)

    # Top-k ranked by Risk Score, recomputed directly from holdout predictions
    order = oot.sort_values(["risk_score", "claim_id"], ascending=[False, True]).reset_index(drop=True)
    n = len(order)
    total_fraud = int(order["is_fraud"].sum())
    total_leak = float(order["leakage_amount"].sum())
    tk = metrics["topk_risk_score_oot"]
    assert [r["audit_pct"] for r in tk] == [0.01, 0.02, 0.05, 0.10, 0.20]
    for row in tk:
        k = int(np.ceil(row["audit_pct"] * n))
        sel = order.head(k)
        assert row["claims_audited"] == k
        assert row["fraud_claims_found"] == int(sel["is_fraud"].sum())
        assert approx(row["precision"], sel["is_fraud"].mean(), 1e-6)
        assert approx(row["recall"], sel["is_fraud"].sum() / total_fraud, 1e-6)
        assert approx(row["lift"], row["precision"] / (total_fraud / n), 1e-6)
        assert approx(row["leakage_captured"], float(sel["leakage_amount"].sum()), 1e-6)
        assert approx(row["leakage_capture_rate"], float(sel["leakage_amount"].sum()) / total_leak, 1e-6)
        assert approx(row["exposure_audited"], float(sel["exposure_amount"].sum()), 1e-4)
    r05 = next(r for r in tk if r["audit_pct"] == 0.05)
    assert r05["claims_audited"] == 510 and r05["fraud_claims_found"] == 494
    assert approx(r05["precision"], 0.96863, 0.0001) and approx(r05["recall"], 0.54226, 0.0001)
    assert approx(r05["leakage_captured"], 50_787_713.0, 1e-3) and approx(r05["leakage_capture_rate"], 0.63860, 0.0001)
    assert approx(r05["lift"], 10.84, 0.01)
    assert approx(hl["oot_top5_precision"], r05["precision"], 1e-9)
    assert approx(hl["oot_top5_recall"], r05["recall"], 1e-9)
    assert approx(hl["oot_top5_leakage_captured"], r05["leakage_captured"], 1e-9)
    # monotonic recall in coverage
    assert [r["recall"] for r in tk] == sorted(r["recall"] for r in tk)

    # LR-only comparison row
    lr = metrics["topk_lr_only_oot"]
    assert [r["audit_pct"] for r in lr] == [0.01, 0.02, 0.05, 0.10]
    order_lr = oot.sort_values(["lr_prob", "claim_id"], ascending=[False, True]).reset_index(drop=True)
    for row in lr:
        k = int(np.ceil(row["audit_pct"] * n))
        sel = order_lr.head(k)
        assert row["claims_audited"] == k
        assert row["fraud_claims_found"] == int(sel["is_fraud"].sum())
        assert approx(row["leakage_captured"], float(sel["leakage_amount"].sum()), 1e-6)
        assert approx(row["precision"], sel["is_fraud"].mean(), 1e-6)
    lr05 = next(r for r in lr if r["audit_pct"] == 0.05)
    assert lr05["claims_audited"] == 510 and lr05["fraud_claims_found"] == 495
    assert approx(lr05["leakage_captured"], 48_527_679.0, 1e-3)
    assert r05["leakage_captured"] > lr05["leakage_captured"], "blend should capture more leakage rupees than LR-only at 5%"
    assert approx(lr05["leakage_capture_rate"], 0.61018, 0.0001)

    # topk_metrics.csv: 5 blended rows + 4 LR-only rows
    assert len(topk) == 9
    assert topk["model"].value_counts().to_dict() == {
        "Risk Score (LR + Isolation Forest)": 5, "Logistic Regression only": 4,
    }
    m05 = topk[np.isclose(topk["audit_pct"], 0.05)].set_index("model")
    assert len(m05) == 2
    assert r6(m05.loc["Risk Score (LR + Isolation Forest)", "precision"] * 100) == 96.86
    assert r6(m05.loc["Logistic Regression only", "precision"] * 100) == 97.06
    assert approx(float(m05.loc["Logistic Regression only", "leakage_captured"]), 48_527_679.0, 1e-3)
    assert approx(float(m05.loc["Risk Score (LR + Isolation Forest)", "leakage_captured"]), 50_787_713.0, 1e-3)

    # what-if curve on the full book (uses audit_rank + exposure rules only)
    assert len(curve) == 15
    expected_grid = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25]
    assert curve["audit_pct"].tolist() == expected_grid
    assert curve["audit_pct"].is_monotonic_increasing
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet")
    ranked = sc.sort_values("audit_rank")
    for _, row in curve.iterrows():
        k = int(np.ceil(row["audit_pct"] * N_CLAIMS))
        sel = ranked.head(k)
        assert int(row["claims_audited"]) == k, (row["audit_pct"], k)
        assert approx(row["exposure_audited"], float(sel["exposure_amount"].sum()), 1e-3)
        assert approx(row["expected_savings"], float(sel["exposure_amount"].sum()) * SAVE_FACTOR, 1e-2)
        assert int(row["critical_claims"]) == int((sel["risk_band"] == "Critical").sum())
        assert int(row["high_claims"]) == int((sel["risk_band"] == "High").sum())
    c05 = curve[np.isclose(curve["audit_pct"], 0.05)].iloc[0]
    assert int(c05["claims_audited"]) == 1_464
    assert approx(c05["exposure_audited"], 168_308_084.868, 0.01)
    assert approx(c05["expected_savings"], 94_252_527.526, 0.01)
    assert int(c05["critical_claims"]) == 586 and int(c05["high_claims"]) == 878
    assert approx(c05["avg_risk_score"], 97.7771, 0.001)
    c25 = curve[np.isclose(curve["audit_pct"], 0.25)].iloc[0]
    assert int(c25["claims_audited"]) == 7_317 and r6(c25["exposure_audited"] / 1e7) == 38.84
    # whatif curve is monotonic in exposure and savings
    assert curve["exposure_audited"].is_monotonic_increasing and curve["expected_savings"].is_monotonic_increasing
    # headline block
    assert hl["audit_pct"] == 0.05 and hl["top5_claims"] == 1_464
    assert approx(hl["top5_exposure"], float(c05["exposure_audited"]), 1e-3)
    assert approx(hl["top5_expected_savings"], float(c05["expected_savings"]), 1e-3)
    assert hl["top5_critical"] == 586 and hl["top250_claims"] == 250
    assert approx(hl["top5_avg_risk"], float(c05["avg_risk_score"]), 1e-6)

    # Holdout what-if backtest at 5%
    assert len(backtest) == 15
    b05 = next(r for r in metrics["backtest_whatif_oot"] if r["audit_pct"] == 0.05)
    assert b05["claims_audited"] == 510 and b05["fraud_claims_found"] == 494
    assert approx(b05["leakage_captured"], 50_787_713.0, 1e-3)
    assert approx(b05["exposure_audited"], 59_883_340.50651443, 1e-4)
    assert approx(b05["rule_estimated_savings"], b05["exposure_audited"] * SAVE_FACTOR, 1e-3)
    assert approx(b05["actual_vs_rule_estimate"], b05["leakage_captured"] / b05["rule_estimated_savings"], 1e-6)
    assert approx(b05["actual_vs_rule_estimate"], 1.51, 0.01)
    b05_csv = backtest[np.isclose(backtest["audit_pct"], 0.05)].iloc[0]
    assert int(b05_csv["claims_audited"]) == 510 and approx(b05_csv["actual_vs_rule_estimate"], 1.51, 0.01)
    assert not backtest["rule_estimated_savings"].isna().any()

    # Model config echoed in metrics
    fm = metrics["final_model"]
    assert fm["logistic_regression"] == {"C": 1.0, "solver": "lbfgs", "n_features_transformed": 65}
    assert fm["isolation_forest"]["n_estimators"] == 300 and approx(fm["isolation_forest"]["contamination"], 0.08, 1e-12)
    assert len(fm["isolation_forest"]["features"]) == 44
    assert approx(metrics["assumptions"]["confirmation_rate"], CONF, 1e-12)
    assert approx(metrics["assumptions"]["recovery_rate"], REC, 1e-12)


# --------------------------------------------------------------------------- #
# 7. SHAP explainability
# --------------------------------------------------------------------------- #
@test
def test_shap_explainability():
    metrics = json.loads((PROCESSED / "model_metrics.json").read_text(encoding="utf-8"))
    meta = json.loads((PROCESSED / "shap_meta.json").read_text(encoding="utf-8"))
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet").set_index("claim_id")
    sv = pd.read_parquet(PROCESSED / "shap_values.parquet").set_index("claim_id")
    imp = pd.read_csv(PROCESSED / "shap_importance.csv")

    assert sv.shape == (N_CLAIMS, 65), sv.shape
    assert list(sv.columns) == list(meta["raw_names"]), "SHAP columns do not match shap_meta.raw_names order"
    assert len(meta["pretty_names"]) == 65 and len(meta["raw_names"]) == 65
    assert set(sv.index) == set(sc.index) and len(sv.index) == N_CLAIMS
    assert np.isfinite(sv.to_numpy(dtype=np.float32)).all()

    # Align to the scored table order and check exactness of the linear decomposition
    A = sv.reindex(sc.index).to_numpy(dtype=np.float64)
    p = sc["lr_prob"].to_numpy(dtype=np.float64)
    base = float(meta["base_value_log_odds"])
    assert approx(base, float(metrics["final_model"]["shap_base_value_log_odds"]), 1e-12)
    assert base < -5.0
    assert float(meta["additivity_max_error"]) < 1e-9, "exact float64 SHAP additivity should be machine precision"
    pred_logit = base + A.sum(axis=1)
    mask = (p > 1e-4) & (p < 1.0 - 1e-4)
    assert mask.sum() > 25_000
    logit = np.log(p[mask] / (1.0 - p[mask]))
    max_err = float(np.abs(pred_logit[mask] - logit).max())
    assert max_err < 0.02, f"float32 SHAP additivity error {max_err:.4f} too large"
    # store drift must be small (claimed ~0.0048); guard against a broken model/SHAP mismatch
    assert max_err < 0.01

    # Top-3 positive drivers stored per claim match the SHAP matrix
    pretty = np.array(meta["pretty_names"])
    order = np.argsort(-A, axis=1)[:, :3]
    assert (pretty[order[:, 0]] == sc["top_driver_1"].to_numpy()).mean() == 1.0
    assert (pretty[order[:, 1]] == sc["top_driver_2"].to_numpy()).mean() >= 0.999
    assert (pretty[order[:, 2]] == sc["top_driver_3"].to_numpy()).mean() >= 0.999
    for i in (1, 2, 3):
        assert sc[f"top_driver_{i}"].notna().all() and sc[f"top_driver_{i}_shap"].notna().all()
    assert np.abs(sc["top_driver_1_shap"].to_numpy() - np.round(sv.reindex(sc.index).max(axis=1).to_numpy(), 3)).max() < 1e-9
    assert (sc["top_driver_1_shap"] > 0).all(), "every claim should have a positive top driver"
    assert (sc["top_driver_1_shap"] >= sc["top_driver_2_shap"] - 1e-9).all()
    assert (sc["top_driver_2_shap"] >= sc["top_driver_3_shap"] - 1e-9).all()
    assert all(str(t).startswith(str(d)) for t, d in zip(sc["top_drivers_text"], sc["top_driver_1"]))
    for t in sc["top_drivers_text"].head(200):
        assert "(+" in str(t) and str(t).count(";") == 2

    # Importance table
    assert list(imp.columns) == ["raw_feature", "feature", "mean_abs_shap", "mean_shap", "direction", "importance_share_pct"]
    assert len(imp) == 65 and set(imp["raw_feature"]) == set(meta["raw_names"])
    assert imp["mean_abs_shap"].is_monotonic_decreasing
    assert approx(imp["importance_share_pct"].sum(), 100.0, 0.05)
    assert set(imp["direction"]).issubset({1, -1, 0})
    # recompute mean |SHAP| and share from the matrix
    mean_abs = np.abs(A).mean(axis=0)
    top = imp.iloc[0]
    ref_abs = float(np.abs(sv[top["raw_feature"]].to_numpy(dtype=np.float64)).mean())
    assert approx(top["mean_abs_shap"], ref_abs, 0.01)
    assert approx(top["mean_abs_shap"] / mean_abs.sum() * 100, top["importance_share_pct"], 0.02)
    assert imp.iloc[0]["feature"] == "Hospital avg billing vs benchmark (peer excl. self)"
    assert imp.iloc[1]["feature"] == "Claim vs benchmark rate"
    assert imp.iloc[2]["feature"] == "Doctor-hospital pair claim volume"
    assert imp.iloc[0]["importance_share_pct"] > imp.iloc[1]["importance_share_pct"] > imp.iloc[2]["importance_share_pct"]
    assert imp.head(10)["importance_share_pct"].sum() > 50.0, "model should not be dominated by a single feature"
    assert r6(imp.head(10)["importance_share_pct"].sum()) == 53.98


# --------------------------------------------------------------------------- #
# 8. Aggregates + ring watchlist
# --------------------------------------------------------------------------- #
@test
def test_aggregates():
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet")
    sc["estimated_savings"] = sc["exposure_amount"] * SAVE_FACTOR
    sc["high_risk_flag"] = sc["risk_band"].isin(["Critical", "High"]).astype(int)

    hosp = pd.read_csv(PROCESSED / "hospital_summary.csv")
    docs = pd.read_csv(PROCESSED / "doctor_summary.csv")
    procs = pd.read_csv(PROCESSED / "procedure_summary.csv")
    monthly = pd.read_csv(PROCESSED / "monthly_summary.csv")
    bands = pd.read_csv(PROCESSED / "risk_band_summary.csv")

    assert len(hosp) == 60 and len(docs) == 664 and len(procs) == 40 and len(monthly) == 18 and len(bands) == 4
    agg_frames = [("hospital_summary", hosp), ("doctor_summary", docs), ("procedure_summary", procs, "total_claim_amount"),
                  ("monthly_summary", monthly)]
    for item in agg_frames:
        name, df = item[0], item[1]
        claim_col = item[2] if len(item) > 2 else "claim_amount"
        assert_no_truth_cols(df.columns, name)
        assert int(df["claims"].sum()) == N_CLAIMS, f"{name} claim count does not add up"
        assert approx(df[claim_col].sum(), TOTAL_CLAIMED, 1.0), name
        assert approx(df["paid_amount"].sum(), TOTAL_PAID, 1.0), name
        assert approx(df["exposure_amount"].sum(), TOTAL_EXPOSURE, 1.0), name
        assert approx(df["estimated_savings"].sum(), TOTAL_EXPOSURE * SAVE_FACTOR, 1.0), name
        mom_cols = ["exposure_mom_pct", "claim_amount_mom_pct", "paid_mom_pct", "claims_mom_pct"]
        base_cols = [c for c in df.columns if c not in mom_cols]
        assert df[base_cols].notna().all().all(), f"{name} contains nulls"
        if name == "monthly_summary":
            assert df.iloc[0][mom_cols].isna().all(), "first month should have no MoM"
            assert df.iloc[1:][mom_cols].notna().all().all(), "later months must have MoM values"

    # Per-entity values
    assert set(hosp["hospital_id"]) == set(sc["hospital_id"]) and hosp["hospital_id"].is_unique
    assert set(docs["doctor_id"]) == set(sc["doctor_id"]) and docs["doctor_id"].is_unique
    assert set(procs["procedure_code"]) == set(sc["procedure_code"]) and procs["procedure_code"].is_unique
    assert (docs["claims"] > 0).all()

    # Top hospitals by exposure (from the book)
    top_h = hosp.sort_values("exposure_amount", ascending=False).head(5)
    assert top_h["hospital_name"].tolist() == [
        "Swasthya Health City", "Sanjeevani Care Hospital", "Vindhya Medical Centre",
        "Kriti Medical Centre", "Nirmal Life Medical Centre",
    ]
    assert r6(top_h.iloc[0]["exposure_amount"] / 1e7) == 3.12
    assert int(top_h.iloc[0]["claims"]) == 1_195
    assert r6(top_h.iloc[1]["exposure_amount"] / 1e7) == 2.60
    # Highest-exposure procedure
    top_p = procs.sort_values("exposure_amount", ascending=False).iloc[0]
    assert top_p["procedure_name"].startswith("PTCA") and r6(top_p["exposure_amount"] / 1e7) == 4.56
    # Monthly trend
    assert monthly["admission_month"].tolist() == [f"2024-{m:02d}" for m in range(1, 13)] + [f"2025-{m:02d}" for m in range(1, 7)]
    assert int(monthly.iloc[-1]["claims"]) == 1_719
    assert approx(monthly.iloc[-1]["claim_amount"], 150_400_000, 2_000_000)  # ~ Rs 15.04 Cr
    assert r6(monthly.iloc[-1]["claim_amount"] / 1e7) == 15.04
    assert r6(monthly.iloc[-1]["exposure_amount"] / 1e7) == 2.26
    assert r6(monthly.iloc[-1]["exposure_mom_pct"]) == -5.3
    assert pd.isna(monthly.iloc[0]["exposure_mom_pct"])  # first month has no prior
    assert monthly["exposure_amount"].max() == monthly.loc[monthly["admission_month"] == "2025-02", "exposure_amount"].iloc[0]
    assert r6(monthly["exposure_amount"].max() / 1e7) == 2.61
    assert approx(monthly.loc[monthly["admission_month"] == "2024-07", "exposure_mom_pct"].iloc[0], 68.7, 0.05)
    # Bands (risk_band_summary carries rounded rupee columns: claim_amount, exposure, avg_risk)
    assert_no_truth_cols(bands.columns, "risk_band_summary")
    bands_i = bands.set_index("risk_band")
    assert int(bands["claims"].sum()) == N_CLAIMS and int(bands["claim_amount"].sum()) == TOTAL_CLAIMED
    assert approx(bands["claim_amount"].sum(), TOTAL_CLAIMED, 1.0)
    assert approx(bands["exposure"].sum(), TOTAL_EXPOSURE, 1.0)
    assert bands["claim_share_pct"].sum() > 99.99
    assert bands_i.loc["Critical", "claims"] == 586 and bands_i.loc["High", "claims"] == 1_756
    assert bands_i.loc["Medium", "claims"] == 4_975 and bands_i.loc["Low", "claims"] == 21_949
    assert r6(bands_i.loc["Critical", "exposure"] / 1e7) == 9.80
    assert r6(bands_i.loc["High", "exposure"] / 1e7) == 14.79
    assert r6(bands_i.loc["Medium", "exposure"] / 1e7) == 14.25
    assert r6(bands_i.loc["Low", "exposure"] / 1e7) == 0.55
    assert r6(bands_i.loc["Critical", "avg_risk"]) == 99.52


@test
def test_ring_watchlist_matches_injected_rings():
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet")
    pairs = pd.read_csv(PROCESSED / "pair_summary.csv")
    rings = pd.read_csv(RAW / "ground_truth_rings.csv")

    assert_no_truth_cols(pairs.columns, "pair_summary.csv")
    assert len(pairs) == 1_741
    assert pairs["pair_rank"].tolist() == list(range(1, 1_742))
    assert pairs["doctor_id"].nunique() * pairs["hospital_id"].nunique() >= 1_741
    assert (pairs["claims"].sum() == N_CLAIMS)
    # one row per observed doctor-hospital pair
    observed = sc.groupby(["doctor_id", "hospital_id"]).size()
    assert len(observed) == 1_741

    # Empirical-Bayes ring score recomputation for every pair with >= 8 claims
    base_high = sc["risk_band"].isin(["Critical", "High"]).mean()
    base_excess = (sc["claim_to_benchmark"] > 1.35).mean()
    base_gap2 = sc["is_clinical_gap2"].mean()
    base_mismatch = sc["category_mismatch"].mean()
    assert r6(base_high * 100) == 8.00 and r6(base_excess * 100) == 5.43
    assert r6(base_gap2 * 100) == 3.81 and r6(base_mismatch * 100) == 9.37
    w = pairs[pairs["claims"] >= 8].copy()
    assert len(w) == 744
    g = sc.groupby(["doctor_id", "hospital_id"])
    chk = pd.DataFrame({
        "claims_c": g.size(),
        "high_c": g["risk_band"].apply(lambda s: int(s.isin(["Critical", "High"]).sum())),
        "excess_c": g["claim_to_benchmark"].apply(lambda s: int((s > 1.35).sum())),
        "gap2_c": g["is_clinical_gap2"].sum(),
        "mismatch_c": g["category_mismatch"].sum(),
    })
    w = w.join(chk, on=["doctor_id", "hospital_id"])
    assert (w["claims"] == w["claims_c"]).all()
    m = 8.0
    vol = np.minimum(np.log1p(w["claims"]) / np.log1p(300.0), 1.0)
    assert np.abs(vol - w["volume_score"]).max() < 1e-3  # stored rounded to 4 dp
    shrunk_high = (w["high_c"] + m * base_high) / (w["claims"] + m)
    shrunk_excess = (w["excess_c"] + m * base_excess) / (w["claims"] + m)
    shrunk_gap2 = (w["gap2_c"] + m * base_gap2) / (w["claims"] + m)
    shrunk_mis = (w["mismatch_c"] + m * base_mismatch) / (w["claims"] + m)
    assert np.abs(shrunk_high - w["shrunk_high_share"]).max() < 1e-9
    score = 100.0 * (0.40 * shrunk_high + 0.20 * shrunk_excess + 0.15 * shrunk_gap2 + 0.10 * shrunk_mis + 0.15 * vol)
    assert np.abs(np.round(score, 1) - w["ring_signal_score"]).max() <= 0.05
    # pct_high_risk is stored as a 0-1 share in pair_summary (same convention as the other rate columns)
    assert np.abs(w["pct_high_risk"] - w["high_c"] / w["claims"]).max() < 0.0005
    assert w["pct_high_risk"].between(0, 1).all()
    assert r6(w.sort_values("pair_rank").iloc[0]["pct_high_risk"] * 100) == 70.74

    # Tier thresholds: Priority >= 45 & claims >= 15; Enhanced >= 28 & claims >= 8; else Routine
    exp_tier = np.select(
        [(w["ring_signal_score"] >= 45) & (w["claims"] >= 15), (w["ring_signal_score"] >= 28) & (w["claims"] >= 8)],
        ["Priority investigation", "Enhanced monitoring"], "Routine",
    )
    assert (exp_tier == w["ring_tier"].to_numpy()).all()
    assert (w.loc[w["claims"] < 15, "ring_tier"] == "Routine").all() or (w["claims"] >= 8).all()
    assert int(pairs["ring_suspect"].sum()) == 4
    assert set(pairs["ring_suspect"].unique()) <= {0, 1}

    # Only the four injected rings are Priority, and they are the top four by score
    prio = pairs[pairs["ring_tier"] == "Priority investigation"].sort_values("pair_rank")
    assert len(prio) == 4 and prio["pair_rank"].tolist() == [1, 2, 3, 4]
    got_keys = set(zip(prio["doctor_id"], prio["hospital_id"]))
    exp_keys = set(zip(rings["doctor_id"], rings["hospital_id"]))
    assert got_keys == exp_keys, "Priority pairs do not match the four injected doctor-hospital rings"
    assert prio["ring_signal_score"].round(1).tolist() == [56.0, 54.4, 53.9, 50.2]
    assert prio["ring_tier"].eq("Priority investigation").all() and prio["ring_suspect"].eq(1).all()
    assert (pairs["ring_tier"] == "Enhanced monitoring").sum() == 0
    assert pairs.iloc[4]["ring_signal_score"] == 26.4 and pairs.iloc[4]["ring_tier"] == "Routine"
    # pairs are ranked by ring_signal_score (then claims)
    assert pairs["ring_signal_score"].round(1).is_monotonic_decreasing
    # ring tier names in ground truth match pair summary names
    for _, r in rings.iterrows():
        row = pairs[(pairs["doctor_id"] == r["doctor_id"]) & (pairs["hospital_id"] == r["hospital_id"])]
        assert len(row) == 1 and row.iloc[0]["doctor_name"] == r["doctor_name"] and row.iloc[0]["hospital_name"] == r["hospital_name"]
        assert row.iloc[0]["city"] == r["city"] and row.iloc[0]["main_category"] == r["category"]


# --------------------------------------------------------------------------- #
# 9. Power BI pack
# --------------------------------------------------------------------------- #
@test
def test_powerbi_pack():
    expected = {
        "FactClaims.csv": (N_CLAIMS, 44), "DimHospitals.csv": (60, 14), "DimDoctors.csv": (664, 12),
        "DimProcedures.csv": (40, 16), "DimRiskBand.csv": (4, 6), "DimDate.csv": (578, 12),
        "DuplicatePairs.csv": (706, 16), "MonthlySummary.csv": (18, 18), "PairWatchlist.csv": (1_741, 33),
    }
    for name, shape in expected.items():
        p = POWERBI / name
        assert p.exists(), f"missing {name}"
        df = pd.read_csv(p)
        assert df.shape == shape, f"{name}: expected {shape}, got {df.shape}"
    assert (POWERBI / "measures.dax").exists() and (POWERBI / "ClaimShield_Theme.json").exists()

    fact = pd.read_csv(POWERBI / "FactClaims.csv")
    assert_no_truth_cols(fact.columns, "FactClaims.csv")
    assert set(fact["claim_id"]) == set(pd.read_csv(RAW / "claims.csv")["claim_id"])
    assert approx(fact["claim_amount"].sum(), TOTAL_CLAIMED, 1e-3)
    assert approx(fact["paid_amount"].sum(), TOTAL_PAID, 1e-3)
    # Power BI export rounds rupee columns to whole rupees: allow sub-rupee drift per row
    assert approx(fact["exposure_amount"].sum(), TOTAL_EXPOSURE, 50.0)
    assert (fact["estimated_savings"] - fact["exposure_amount"] * SAVE_FACTOR).abs().max() <= 1.0
    assert r6(fact["exposure_amount"].sum() / 1e7) == 39.39 and r6(fact["estimated_savings"].sum() / 1e7) == 22.06
    assert fact["risk_band"].value_counts().to_dict() == {"Critical": 586, "High": 1_756, "Medium": 4_975, "Low": 21_949}
    assert sorted(fact["audit_rank"].tolist()) == list(range(1, N_CLAIMS + 1))
    assert fact["top_driver_1"].notna().all() and fact["risk_band_order"].notna().all()
    assert set(fact["risk_band_order"].unique()) == {1, 2, 3, 4}
    assert fact[["admission_date", "discharge_date", "claim_submitted_date"]].notna().all().all()
    # band order: Critical=1 ... Low=4
    assert fact.groupby("risk_band")["risk_band_order"].first().to_dict() == {"Critical": 1, "High": 2, "Medium": 3, "Low": 4}
    top5_bi = fact.nsmallest(1_464, "audit_rank")
    assert approx(top5_bi["exposure_amount"].sum(), 168_308_084.868, 20.0)
    assert approx(top5_bi["estimated_savings"].sum(), 94_252_527.526, 50.0)

    # DimDate: contiguous calendar, 18 admission months + buffer
    dd = pd.read_csv(POWERBI / "DimDate.csv")
    dts = pd.to_datetime(dd["Date"])
    assert dts.min() == pd.Timestamp("2024-01-01") and dts.max() == pd.Timestamp("2025-07-31")
    assert dts.is_unique and (dts.sort_values().diff().dropna() == pd.Timedelta(days=1)).all()
    assert dd["YearMonth"].nunique() == 19 and dd["MonthYear"].iloc[0] == "Jan 2024"

    # DimRiskBand
    rb = pd.read_csv(POWERBI / "DimRiskBand.csv").sort_values("band_order")
    assert rb["risk_band"].tolist() == ["Critical", "High", "Medium", "Low"]
    assert rb["claims"].astype(int).tolist() == [586, 1_756, 4_975, 21_949]
    assert rb[["definition", "recommended_action"]].notna().all().all()

    # DuplicatePairs + PairWatchlist + MonthlySummary
    dp = pd.read_csv(POWERBI / "DuplicatePairs.csv")
    assert dp["duplicate_claim_id"].is_unique and not dp.isna().any().any()
    assert approx(dp["duplicate_exposure"].sum(), 51_357_700.0, 1e-2)
    pw = pd.read_csv(POWERBI / "PairWatchlist.csv")
    assert pw["pair_rank"].tolist() == list(range(1, 1_742))
    assert (pw["claims"] >= 8).sum() == 744 and (pw["ring_tier"] == "Priority investigation").sum() == 4
    assert (pw["ring_tier"] == "Enhanced monitoring").sum() == 0
    ms = pd.read_csv(POWERBI / "MonthlySummary.csv")
    assert int(ms["claims"].sum()) == N_CLAIMS and approx(ms["claim_amount"].sum(), TOTAL_CLAIMED, 1e-3)
    assert ms["admission_month"].nunique() == 18

    # DAX measures: 30 named measures, with the what-if + MoM logic present
    dax = (POWERBI / "measures.dax").read_text(encoding="utf-8")
    names = []
    for line in dax.splitlines():
        m = re.match(r"^([A-Za-z][A-Za-z0-9 %/\-]*?)\s*=\s*(.*)$", line)
        if m and not m.group(1).strip().startswith("VAR"):
            names.append(m.group(1).strip())
    assert len(names) == 30 and len(set(names)) == 30, f"expected 30 unique measures, got {len(set(names))}"
    required = [
        "Total Claims", "Total Claimed", "Total Paid", "Exposure Amount", "Estimated Savings",
        "Average Claim Amount", "Avg Risk Score", "Exposure % of Claimed",
        "High Risk Claims", "Critical Claims", "High Risk %", "Critical %", "High Risk Claimed",
        "High Risk Exposure", "Exposure per High Risk Claim",
        "Duplicate Suspects", "Duplicate Exposure", "Clinical Mismatch Claims", "Clinical Mismatch Exposure",
        "Non-Empanelled Billing Claims", "Non-Empanelled Exposure",
        "Top 5% Claims", "Top 5% Exposure", "Top 5% Expected Savings",
        "Claims MoM %", "Exposure MoM %",
        "Audit List Size", "Audit List Exposure", "Audit List Expected Savings", "Savings Curve",
    ]
    for m in required:
        assert m in names, f"missing DAX measure {m}"
    assert "0.70 * 0.80" in dax
    assert "ROUNDUP(COUNTROWS(ALL(FactClaims)) * 0.05, 0)" in dax
    assert "DATEADD(DimDate[Date], -1, MONTH)" in dax
    assert "SELECTEDVALUE('Audit Coverage'[Audit Coverage], 0.05)" in dax
    assert "GENERATESERIES(0.005, 0.25, 0.005)" in dax
    assert "KEEPFILTERS(FactClaims[risk_band] IN {\"Critical\", \"High\"})" in dax
    assert "SUMX(" in dax and "AuditScenario" in dax

    # Theme JSON is valid and carries the navy/teal palette
    theme = json.loads((POWERBI / "ClaimShield_Theme.json").read_text(encoding="utf-8"))
    assert theme.get("name") and len(theme.get("dataColors", [])) >= 6
    assert "#0B1F3A" in [c.upper() for c in theme["dataColors"]] or "#0B1F3A" in json.dumps(theme).upper()


# --------------------------------------------------------------------------- #
# 10. SQLite database + views
# --------------------------------------------------------------------------- #
@test
def test_sqlite_views():
    assert DB_PATH.exists() and DB_PATH.stat().st_size > 5_000_000
    con = sqlite3.connect(str(DB_PATH))
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        views = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='view'")}
        assert tables == {
            "claims", "claims_scored", "doctor_summary", "doctors", "duplicate_pairs_enriched",
            "hospital_summary", "hospitals", "monthly_summary", "pair_summary", "patients",
            "procedure_summary", "procedures", "risk_band_summary",
        }
        assert views == {
            "vw_audit_worklist", "vw_duplicate_pairs", "vw_hospital_outliers", "vw_monthly_leakage",
            "vw_procedure_benchmark", "vw_ring_watchlist", "vw_risk_band_mix",
        }
        idx = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'")]
        assert len(idx) >= 1, "expected indexes on analytical tables"

        counts = {"claims": N_CLAIMS, "claims_scored": N_CLAIMS, "hospitals": 60, "doctors": 664,
                  "procedures": 40, "patients": N_PATIENTS, "hospital_summary": 60, "doctor_summary": 664,
                  "pair_summary": 1_741, "procedure_summary": 40, "monthly_summary": 18, "risk_band_summary": 4,
                  "duplicate_pairs_enriched": 706}
        for t, n in counts.items():
            got = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            assert got == n, f"{t}: {got} rows != {n}"

        view_counts = {"vw_audit_worklist": N_CLAIMS, "vw_duplicate_pairs": 706, "vw_hospital_outliers": 60,
                       "vw_monthly_leakage": 18, "vw_procedure_benchmark": 40, "vw_ring_watchlist": 744,
                       "vw_risk_band_mix": 4}
        for v, n in view_counts.items():
            got = con.execute(f"SELECT COUNT(*) FROM {v}").fetchone()[0]
            assert got == n, f"{v}: {got} rows != {n}"

        # Zero hidden-truth columns anywhere in the database
        claim_grain = {"claims", "claims_scored", "vw_audit_worklist"}
        for (obj,) in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')"):
            cols = [r[1] for r in con.execute(f"PRAGMA table_info('{obj}')")]
            # Model outputs (e.g. avg_fraud_probability, fraud flags) are allowed; hidden labels are not.
            bad = [c for c in cols if c.lower() in {
                "is_fraud", "fraud_type", "leakage_amount", "should_have_paid", "ring_id",
                "clean_amount", "_clean_amount", "clean_payable", "_approval_ratio",
            } or any(tok in c.lower() for tok in ("leakage", "should_have", "ground_truth", "clean_amount"))]
            assert not bad, f"SQLite {obj} leaks hidden-truth columns: {bad}"
            assert len(cols) >= 5, f"{obj} looks empty"
            if obj in claim_grain:
                assert "claim_id" in cols, f"{obj} has no claim_id"
            if obj in {"duplicate_pairs_enriched", "vw_duplicate_pairs"}:
                assert {"primary_claim_id", "duplicate_claim_id"} <= set(cols)
        assert_no_truth_cols([r[1] for r in con.execute("PRAGMA table_info(claims)")], "SQLite claims")

        # SQLite stores rupee columns rounded to whole rupees; view totals must match the fact table exactly
        sqlite_expo = con.execute("SELECT SUM(exposure_amount) FROM claims_scored").fetchone()[0]
        assert approx(sqlite_expo, TOTAL_EXPOSURE, 50.0)
        assert con.execute("SELECT CAST(SUM(claim_amount) AS INTEGER) FROM claims_scored").fetchone()[0] == int(TOTAL_CLAIMED)
        assert con.execute("SELECT COUNT(*) FROM vw_audit_worklist WHERE risk_band='Critical'").fetchone()[0] == 586
        top = con.execute("SELECT claim_id, risk_score, audit_rank FROM vw_audit_worklist ORDER BY audit_rank LIMIT 1").fetchone()
        assert top == ("CLM124955", 100.0, 1), top
        assert con.execute("SELECT SUM(claims) FROM vw_risk_band_mix").fetchone()[0] == N_CLAIMS
        assert con.execute("SELECT SUM(exposure_amount) FROM vw_hospital_outliers").fetchone()[0] == sqlite_expo
        assert con.execute("SELECT SUM(claims) FROM vw_monthly_leakage").fetchone()[0] == N_CLAIMS
        assert con.execute("SELECT SUM(claims) FROM vw_procedure_benchmark").fetchone()[0] == N_CLAIMS
        assert con.execute("SELECT COUNT(*) FROM vw_ring_watchlist WHERE ring_tier='Priority investigation'").fetchone()[0] == 4
        assert con.execute("SELECT COUNT(*) FROM vw_ring_watchlist WHERE ring_tier='Enhanced monitoring'").fetchone()[0] == 0
        assert con.execute("SELECT ROUND(SUM(duplicate_exposure), 2) FROM vw_duplicate_pairs").fetchone()[0] == 51_357_700.0
    finally:
        con.close()


# --------------------------------------------------------------------------- #
# 11. SQL analyst library
# --------------------------------------------------------------------------- #
@test
def test_sql_queries():
    sql_text = (ROOT / "sql" / "analytics_queries.sql").read_text(encoding="utf-8")
    names = re.findall(r"^-- @query:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", sql_text, flags=re.M)
    assert len(names) == 15 and len(set(names)) == 15, names
    expected = [
        "book_kpis", "risk_band_mix", "monthly_leakage_trend", "top_audit_worklist", "whatif_top_pct",
        "hospital_outliers", "procedure_cost_benchmarking", "duplicate_clusters", "ring_watchlist",
        "non_empanelled_billing", "clinical_mismatch_by_hospital", "channel_mix", "tier_analysis",
        "doctor_volume_outliers", "data_quality_checks",
    ]
    assert names == expected
    files = sorted(p.stem for p in SQL_DIR.glob("*.csv"))
    assert files == sorted(expected), f"SQL output CSVs mismatch: {files}"
    assert (REPORTS / "sql_analysis.md").exists() and (REPORTS / "sql_analysis.md").stat().st_size > 2_000
    assert "whatif_top_pct" in (REPORTS / "sql_analysis.md").read_text(encoding="utf-8")

    kpi = pd.read_csv(SQL_DIR / "book_kpis.csv")
    assert len(kpi) == 1
    k = kpi.iloc[0]
    assert int(k["claims"]) == N_CLAIMS and r6(k["claimed_cr"]) == 250.63 and r6(k["paid_cr"]) == 224.66
    assert r6(k["exposure_cr"]) == 39.39 and r6(k["est_savings_cr"]) == 22.06
    assert r6(k["exposure_pct_of_claimed"]) == 15.72 and int(k["high_risk_claims"]) == 2_342
    assert r6(k["high_risk_pct"]) == 8.0 and r6(k["avg_risk_score"]) == 17.04

    rm = pd.read_csv(SQL_DIR / "risk_band_mix.csv")
    assert len(rm) == 4 and int(rm["claims"].sum()) == N_CLAIMS
    assert rm.sort_values("band_order")["risk_band"].tolist() == ["Critical", "High", "Medium", "Low"]
    assert int(rm.loc[rm["risk_band"] == "Critical", "claims"].iloc[0]) == 586

    mt = pd.read_csv(SQL_DIR / "monthly_leakage_trend.csv")
    assert len(mt) == 18 and int(mt["claims"].sum()) == N_CLAIMS
    assert r6(mt.iloc[-1]["claimed_cr"]) == 15.04 and r6(mt.iloc[-1]["exposure_cr"]) == 2.26

    wl = pd.read_csv(SQL_DIR / "top_audit_worklist.csv")
    assert len(wl) == 25 and wl["audit_rank"].tolist() == list(range(1, 26))
    assert wl.iloc[0]["claim_id"] == "CLM124955"
    assert_no_truth_cols(wl.columns, "top_audit_worklist.csv")

    wp = pd.read_csv(SQL_DIR / "whatif_top_pct.csv")
    assert len(wp) == 6 and np.allclose(wp["audit_pct"], [0.01, 0.02, 0.05, 0.10, 0.15, 0.20])
    for _, row in wp.iterrows():
        n = int(row["claims_audited"])
        assert n == int(np.ceil(row["audit_pct"] * N_CLAIMS)), f"ceil mismatch at {row['audit_pct']}: {n}"
    w05 = wp[np.isclose(wp["audit_pct"], 0.05)].iloc[0]
    assert int(w05["claims_audited"]) == 1_464 and int(w05["total_claims"]) == N_CLAIMS
    assert approx(w05["cumulative_exposure"], 168_308_080, 1.0) and r6(w05["pct_of_book"]) == 5.0
    assert approx(w05["expected_savings"], 168_308_080 * SAVE_FACTOR, 2.0)
    assert r6(w05["pct_of_total_exposure"]) == 42.7
    # expected savings column is exposure * 0.56 at rounded-savings precision for every row
    assert np.allclose(wp["expected_savings"], wp["cumulative_exposure"] * SAVE_FACTOR, atol=2.0)
    assert wp["cumulative_exposure"].is_monotonic_increasing

    ho = pd.read_csv(SQL_DIR / "hospital_outliers.csv")
    assert len(ho) == 15 and list(ho.columns)[:6] == ["hospital_name", "city", "tier", "claims", "claimed_cr", "exposure_cr"]
    assert ho.iloc[0]["hospital_name"] == "Swasthya Health City" and r6(ho.iloc[0]["exposure_cr"]) == 3.12
    assert ho.iloc[0]["claims"] == 1195 and r6(ho.iloc[1]["exposure_cr"]) == 2.60
    assert ho["exposure_cr"].is_monotonic_decreasing
    pb = pd.read_csv(SQL_DIR / "procedure_cost_benchmarking.csv")
    assert len(pb) == 15 and pb.iloc[0]["procedure_name"].startswith("PTCA") and r6(pb.iloc[0]["exposure_cr"]) == 4.56
    assert pb["exposure_cr"].is_monotonic_decreasing
    dc = pd.read_csv(SQL_DIR / "duplicate_clusters.csv")
    assert len(dc) == 20 and "procedure_name" in dc.columns and dc["procedure_name"].notna().all()
    rw = pd.read_csv(SQL_DIR / "ring_watchlist.csv")
    assert len(rw) == 4 and rw["ring_tier"].eq("Priority investigation").all()
    assert rw["ring_signal_score"].round(1).tolist() == [56.0, 54.4, 53.9, 50.2]
    assert set(rw["doctor_name"]) == {"Dr. Kavita Khanna", "Dr. Vivaan Yadav", "Dr. Aarti Singh", "Dr. Manoj Nair"}
    ne = pd.read_csv(SQL_DIR / "non_empanelled_billing.csv")
    assert len(ne) == 15 and "claims" in ne.columns and ne["claims"].sum() > 0
    cm = pd.read_csv(SQL_DIR / "clinical_mismatch_by_hospital.csv")
    assert len(cm) == 12 and (cm["pct_complex_on_mild"].between(0, 100)).all()
    ch = pd.read_csv(SQL_DIR / "channel_mix.csv")
    assert len(ch) == 2 and int(ch["claims"].sum()) == N_CLAIMS
    tier = pd.read_csv(SQL_DIR / "tier_analysis.csv")
    assert len(tier) == 3 and int(tier["claims"].sum()) == N_CLAIMS
    assert r6(tier.set_index("hospital_tier").loc["Tier-1 Metro", "exposure_cr"]) == 29.94
    dv = pd.read_csv(SQL_DIR / "doctor_volume_outliers.csv")
    assert len(dv) == 12 and (dv["doctor_claims"] > 0).all()

    dq = pd.read_csv(SQL_DIR / "data_quality_checks.csv")
    assert len(dq) == 8 and list(dq.columns) == ["check_name", "violations"]
    assert (dq["violations"].astype(int) == 0).all(), dq.to_string()
    assert {"discharge before admission", "paid amount exceeds claim amount", "duplicate claim_id"} <= set(dq["check_name"])


# --------------------------------------------------------------------------- #
# 12. Reports: exec summary, model card, audit list, monthly
# --------------------------------------------------------------------------- #
@test
def test_reports_and_monthly():
    sc = pd.read_parquet(PROCESSED / "claims_scored.parquet")
    book = json.loads((PROCESSED / "book_summary.json").read_text(encoding="utf-8"))

    # Executive summary
    es = (REPORTS / "executive_summary.md").read_text(encoding="utf-8")
    assert len(es) > 3_000 and es.startswith("# ClaimClarity - Executive Summary")
    for needle in ["29,266", "Rs 250.63 Cr", "Rs 224.66 Cr", "Rs 39.39 Cr", "15.7%", "Rs 9.43 Cr", "Rs 16.83 Cr",
                   "Rs 5.93 Cr", "Rs 3.32 Cr", "2,342", "586", "706", "702 clusters", "698 pairs", "4 triples",
                   "2,575", "Rs 22.46 Cr", "10.0%", "1,464", "0.990", "0.932", "63.9%", "96.9%"]:
        assert needle in es, f"executive summary missing {needle!r}"

    # Model card
    mc = (REPORTS / "model_card.md").read_text(encoding="utf-8")
    assert len(mc) > 6_000 and mc.startswith("# ClaimClarity Model Card")
    for needle in ["29,266", "Paid 83.7%", "Partially Paid 7.9%", "Under Review 5.6%", "Rejected 2.8%",
                   "0.9896", "0.9319", "0.0178", "9,187", "96.9%", "63.9%", "Rs 5.08 Cr", "1.51",
                   "Isolation Forest", "SHAP", "Leakage-safe", "Limitations"]:
        assert needle.lower() in mc.lower(), f"model card missing {needle!r}"
    # status mix reflects claims.csv, not a stale placeholder
    claims = pd.read_csv(RAW / "claims.csv")
    mix = claims["claim_status"].value_counts(normalize=True) * 100
    for st in ["Paid", "Partially Paid", "Under Review", "Rejected"]:
        assert f"{st} {mix[st]:.1f}%" in mc, f"model card status mix stale for {st}"

    # Audit list top 250
    al = pd.read_csv(REPORTS / "audit_list_top250.csv")
    assert al.shape == (250, 32), al.shape
    assert_no_truth_cols(al.columns, "audit_list_top250.csv")
    assert al["audit_rank"].tolist() == list(range(1, 251))
    assert al["risk_score"].is_monotonic_decreasing
    assert al["claim_id"].is_unique and al["claim_id"].iloc[0] == "CLM124955"
    assert approx(al["exposure_amount"].sum(), book["top250_exposure"], 1e-2)
    assert approx(al["exposure_amount"].sum() * SAVE_FACTOR, book["top250_expected_savings"], 1e-2)
    assert al[["hospital_name", "doctor_name", "procedure_name", "city", "procedure_category",
               "exposure_reason", "top_driver_1", "top_drivers_text"]].notna().all().all()
    assert (al["exposure_amount"] <= al["claim_amount"] + 1e-6).all()
    # matches the scored table's rank-1..250
    ref = sc.sort_values("audit_rank").head(250)
    assert al["claim_id"].tolist() == ref["claim_id"].tolist()
    assert np.abs(al["risk_score"].to_numpy() - ref["risk_score"].to_numpy()).max() < 1e-9

    # Monthly reports (18) + LATEST + index
    idx = pd.read_csv(REPORTS / "monthly_leakage_index.csv")
    months = [f"2024-{m:02d}" for m in range(1, 13)] + [f"2025-{m:02d}" for m in range(1, 7)]
    assert len(idx) == 18 and idx["admission_month"].tolist() == months
    assert int(idx["claims"].sum()) == N_CLAIMS
    assert approx(idx["exposure_amount"].sum(), TOTAL_EXPOSURE, 1.0)
    assert list(idx.columns) == ["admission_month", "claims", "claim_amount", "paid_amount", "exposure_amount",
                                 "estimated_savings", "high_risk_claims", "critical_claims", "duplicate_suspects",
                                 "avg_risk_score", "avg_claim_amount", "pct_high_risk", "exposure_pct_of_claimed",
                                 "exposure_mom_pct", "claim_amount_mom_pct", "paid_mom_pct", "claims_mom_pct",
                                 "month_label"]
    mfiles = sorted(glob.glob(str(MONTHLY_DIR / "ClaimShield_Monthly_Leakage_Report_*.md")))
    assert len(mfiles) == 18
    expected_names = [f"ClaimShield_Monthly_Leakage_Report_{m}.md" for m in months]
    assert [os.path.basename(p) for p in mfiles] == expected_names
    for mi, path in zip(months, mfiles):
        txt = Path(path).read_text(encoding="utf-8")
        assert len(txt) > 2_500
        for i in range(1, 11):
            assert f"## {i}. " in txt, f"{os.path.basename(path)} missing section {i}"
        assert f"Report - " in txt
        # No hidden-truth wording in operational monthly reports
        for banned in ["Hidden ground truth", "is_fraud", "leakage_amount", "ground truth"]:
            assert banned.lower() not in txt.lower(), f"{os.path.basename(path)} leaks truth wording {banned!r}"
    latest = (REPORTS / "ClaimShield_Monthly_Leakage_Report_LATEST.md").read_text(encoding="utf-8")
    assert latest == Path(mfiles[-1]).read_text(encoding="utf-8"), "LATEST monthly report is stale"
    assert "Jun 2025" in latest and "1,719" in latest and "15.04" in latest and "2.26" in latest
    row_last = idx.iloc[-1]
    assert int(row_last["claims"]) == 1_719 and r6(row_last["claim_amount"] / 1e7) == 15.04
    assert r6(row_last["exposure_amount"] / 1e7) == 2.26 and r6(row_last["exposure_mom_pct"]) == -5.3
    assert int(row_last["duplicate_suspects"]) == 50
    # index agrees with monthly_summary.csv
    ms = pd.read_csv(PROCESSED / "monthly_summary.csv")
    assert np.allclose(idx["claims"].to_numpy(), ms["claims"].to_numpy())
    assert np.allclose(idx["exposure_amount"].to_numpy(), ms["exposure_amount"].to_numpy())

    # Docs + README exist and are substantive
    for rel, min_size in [("README.md", 3_000), ("docs/methodology.md", 5_000), ("docs/data_dictionary.md", 5_000),
                          ("docs/powerbi_build_guide.md", 5_000), ("docs/interview_guide.md", 5_000),
                          ("tests/test_pipeline.py", 10_000), ("requirements.txt", 100), (".gitignore", 100)]:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size >= min_size, f"missing/empty {rel} ({p.stat().st_size if p.exists() else 0} bytes)"
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ["pandas==", "numpy==", "scikit-learn==", "shap==", "streamlit==", "plotly==", "pyarrow==", "scipy=="]:
        assert pkg in req, f"requirements.txt missing {pkg}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in ["docs/methodology.md", "docs/data_dictionary.md", "docs/powerbi_build_guide.md", "docs/interview_guide.md"]:
        assert link in readme, f"README does not link {link}"
    assert "10,101" in readme and "29,266" in readme


# --------------------------------------------------------------------------- #
# 13. Streamlit dashboard - all 9 pages render without exceptions
# --------------------------------------------------------------------------- #
@test
def test_dashboard_pages():
    check_session.sample()


test(check_session.flexible)
test(check_session.formats)
test(check_session.complaints)
test(check_session.insurance)
test(check_session.isolation)


# --------------------------------------------------------------------------- #
# 14. Upload normalisation - real company schemas, labels and edge cases
# --------------------------------------------------------------------------- #
def _unlabeled_claims_frame(n: int = 150, seed: int = 7, single_day: bool = False) -> pd.DataFrame:
    """Deterministic unlabeled company claims export with non-canonical column names."""
    rng = np.random.default_rng(seed)
    if single_day:
        adm = pd.Series(pd.to_datetime(["2025-02-10"] * n))
    else:
        dates = pd.date_range("2025-01-01", "2025-03-31", freq="D")
        adm = pd.Series(pd.to_datetime(rng.choice(dates, n)))
    los = rng.integers(1, 9, n)
    dis = adm + pd.to_timedelta(los, unit="D")
    hids = [f"HOSP{i:02d}" for i in range(1, 7)]
    dids = [f"DOC{i:03d}" for i in range(1, 10)]
    pcodes = [f"PROC{i:02d}" for i in range(1, 13)]
    proc_names = ["Cardiac Bypass", "Angioplasty", "Knee Replacement", "Cataract Surgery", "Dialysis Session",
                  "Appendectomy", "MRI Brain", "Normal Delivery", "Chemotherapy Cycle", "Spine Surgery",
                  "Gallbladder Removal", "Physiotherapy Package"]
    cats = ["Cardiac", "Cardiac", "Orthopedic", "Ophthalmology", "Nephrology", "General Surgery", "Diagnostics",
            "Maternity", "Oncology", "Orthopedic", "General Surgery", "Rehab"]
    base = np.array([450000, 280000, 320000, 65000, 18000, 95000, 22000, 55000, 120000, 380000, 85000, 15000], dtype=float)
    pidx = rng.integers(0, len(pcodes), n)
    amt = (base[pidx] * rng.uniform(0.7, 1.8, n)).round(0)
    sev = rng.choice(["Mild", "Moderate", "Severe"], n, p=[0.4, 0.4, 0.2])
    status = rng.choice(["Paid", "Paid", "Paid", "Partially Paid", "Under Review", "Rejected"], n)
    n_dup = min(12, n - (n % 2))
    for i in range(0, n_dup, 2):
        adm.iloc[i + 1] = adm.iloc[i] + pd.Timedelta(days=int(rng.integers(0, 3)))
        dis.iloc[i + 1] = adm.iloc[i + 1] + pd.Timedelta(days=int((dis.iloc[i] - adm.iloc[i]).days))
        amt[i + 1] = round(float(amt[i]) * (1 + rng.uniform(-0.05, 0.05)))
    df = pd.DataFrame({
        "Claim Number": [f"UCLM{i:06d}" for i in range(1, n + 1)],
        "Member ID": [f"MEM{rng.integers(1, 70):04d}" for _ in range(n)],
        "Provider ID": rng.choice(hids, n),
        "Treating Doctor ID": rng.choice(dids, n),
        "Procedure Code": [pcodes[i] for i in pidx],
        "Procedure Name": [proc_names[i] for i in pidx],
        "Diagnosis Category": [cats[i] for i in pidx],
        "Diagnosis Severity": sev,
        "Date of Admission": adm.dt.strftime("%Y-%m-%d").to_numpy(),
        "Discharge Date": dis.dt.strftime("%Y-%m-%d").to_numpy(),
        "Settlement Amount": amt,
        "Billed Amount": (amt * rng.uniform(1.0, 1.15, n)).round(0),
        "Claim Status": status,
    })
    for i in range(0, n_dup, 2):
        cols = ["Member ID", "Provider ID", "Treating Doctor ID", "Procedure Code", "Procedure Name",
                "Diagnosis Category", "Date of Admission", "Discharge Date"]
        df.loc[i + 1, cols] = df.loc[i, cols].to_numpy()
        df.loc[i + 1, "Billed Amount"] = df.loc[i, "Billed Amount"]
        df.loc[i + 1, "Settlement Amount"] = df.loc[i, "Settlement Amount"]
    return df


def _csv_bytes(df: pd.DataFrame, sep: str = ",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode("utf-8")


@test
def test_upload_normalisation_and_aliases():
    from src import ingest

    df = _unlabeled_claims_frame()
    payload = ingest.build_payload(
        [("company_export.tsv", _csv_bytes(df, sep="\t"))],
        dataset_name="Acme FY25 claims", company="Acme Health Insurance",
    )
    meta, claims, tables = payload["meta"], payload["tables"]["claims"], payload["tables"]
    assert meta["label_mode"] == "unlabeled" and payload["labels"] is None
    assert meta["name"] == "Acme FY25 claims" and meta["company"] == "Acme Health Insurance"
    assert meta["period"] == ["2025-01-01", "2025-03-31"], meta["period"]
    assert len(claims) == len(df) == 150
    assert set(ingest.CLAIMS_COLS).issubset(claims.columns)
    assert_no_truth_cols(claims.columns, "normalised upload claims")
    assert claims["claim_id"].iloc[0] == "UCLM000001"
    assert int(claims["claim_amount"].iloc[0]) == int(df["Billed Amount"].iloc[0])
    assert int(claims["paid_amount"].iloc[0]) == int(df["Settlement Amount"].iloc[0])
    assert claims["admission_date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()
    # dimensions derived from claims when no dimension files were uploaded
    assert set(tables["hospitals"]["hospital_id"]) == set(claims["hospital_id"])
    assert set(tables["doctors"]["doctor_id"]) == set(claims["doctor_id"])
    assert set(tables["procedures"]["procedure_code"]) == set(claims["procedure_code"])
    assert len(tables["hospitals"]) == 6 and len(tables["doctors"]) == 9 and len(tables["procedures"]) == 12
    assert set(tables["patients"]["patient_id"]) == set(claims["patient_id"])
    assert any("bed count" in w for w in meta["warnings"])
    assert any("age" in w for w in meta["warnings"])
    assert all(len(t) > 0 for t in tables.values())


@test
def test_upload_labels_and_overrides():
    from src import ingest

    df = _unlabeled_claims_frame(n=80, seed=11)
    # --- labels embedded in the claims file (fraud_flag / fraud_category / leakage) ---
    emb = df.copy()
    emb["fraud_flag"] = 0
    emb["fraud_category"] = "none"
    emb["leakage_amount"] = 0
    for i, cat, leak in [(0, "upcoding", 12000), (1, "phantom_billing", 5000), (2, "unnecessary", 8000)]:
        emb.loc[i, "fraud_flag"] = 1
        emb.loc[i, "fraud_category"] = cat
        emb.loc[i, "leakage_amount"] = leak
    payload = ingest.build_payload([("claims_with_labels.csv", _csv_bytes(emb))],
                                   dataset_name="Labeled embedded", company="Acme")
    meta, claims, labels = payload["meta"], payload["tables"]["claims"], payload["labels"]
    assert meta["label_mode"] == "labeled" and labels is not None and len(labels) == 80
    assert list(labels.columns) == ingest.LABEL_COLS
    assert_no_truth_cols(claims.columns, "claims with embedded labels after split")
    assert not any(c in claims.columns for c in ("fraud_flag", "fraud_category", "leakage_amount", "is_fraud"))
    assert int(labels["is_fraud"].sum()) == 3
    assert labels["fraud_type"].tolist()[:3] == ["upcoding", "phantom_billing", "unnecessary"]
    assert labels["leakage_amount"].tolist()[:3] == [12000, 5000, 8000]
    paid0 = int(claims.loc[0, "paid_amount"])
    assert int(labels.loc[0, "should_have_paid"]) == max(paid0 - 12000, 0)
    assert int(labels.loc[3, "leakage_amount"]) == 0 and labels.loc[3, "fraud_type"] == "none"
    assert any("taken from label column" in w for w in meta["warnings"])

    # --- separate labels file with alias column names ---
    ids = df["Claim Number"].tolist()
    lab = pd.DataFrame({
        "Claim Ref": ids,
        "Fraud Flag": [1 if i in (0, 5, 9) else 0 for i in range(len(ids))],
        "Fraud Category": ["upcoding" if i in (0, 5, 9) else "none" for i in range(len(ids))],
        "Leakage": [4000 if i in (0, 5, 9) else 0 for i in range(len(ids))],
        "Ring Code": ["RING-A" if i == 5 else "" for i in range(len(ids))],
    })
    payload2 = ingest.build_payload(
        [("company_claims.csv", _csv_bytes(df)), ("investigation_labels.csv", _csv_bytes(lab))],
        dataset_name="Labeled separate", company="Acme",
    )
    assert payload2["meta"]["label_mode"] == "labeled"
    assert len(payload2["labels"]) == len(ids) and int(payload2["labels"]["is_fraud"].sum()) == 3
    assert payload2["labels"].loc[5, "fraud_type"] == "upcoding"
    assert payload2["labels"].loc[5, "leakage_amount"] == 4000
    assert payload2["labels"].loc[5, "ring_id"] == "RING-A"
    assert (payload2["labels"].loc[~payload2["labels"]["claim_id"].isin([ids[0], ids[5], ids[9]]), "leakage_amount"] == 0).all()

    # --- partial label coverage falls back to unlabeled with a warning ---
    partial = lab.iloc[:30].copy()
    p3 = ingest.build_payload([("company_claims.csv", _csv_bytes(df)), ("labels.csv", _csv_bytes(partial))])
    assert p3["meta"]["label_mode"] == "unlabeled" and p3["labels"] is None
    assert any("full coverage" in w for w in p3["meta"]["warnings"])

    # --- one-class labels fall back to unlabeled with a warning ---
    one = lab.copy()
    one["Fraud Flag"] = 0
    one["Fraud Category"] = "none"
    one["Leakage"] = 0
    p4 = ingest.build_payload([("company_claims.csv", _csv_bytes(df)), ("labels.csv", _csv_bytes(one))])
    assert p4["meta"]["label_mode"] == "unlabeled" and p4["labels"] is None
    assert any("only one class" in w for w in p4["meta"]["warnings"])

    # --- manual mapping override for unrecognised column names ---
    odd = pd.DataFrame({
        "Claim Ref": df["Claim Number"],
        "Member Ref": df["Member ID"],
        "Proc Code": df["Procedure Code"],
        "Service Cost": df["Billed Amount"],
        "Start Date": df["Date of Admission"],
    })
    try:
        ingest.build_payload([("odd_claims.csv", _csv_bytes(odd))])
        raise AssertionError("unrecognised amount/date columns should require a manual mapping")
    except ingest.IngestError as exc:
        assert "claim amount" in str(exc).lower() or "admission date" in str(exc).lower()
    p5 = ingest.build_payload(
        [("odd_claims.csv", _csv_bytes(odd))],
        overrides={"claims": {"claim_amount": "Service Cost", "admission_date": "Start Date"}},
    )
    c5 = p5["tables"]["claims"]
    assert len(c5) == len(odd)
    assert int(c5["claim_amount"].iloc[0]) == int(df["Billed Amount"].iloc[0])
    assert c5["admission_date"].iloc[0] == df["Date of Admission"].iloc[0]


@test
def test_upload_edge_cases_and_dimensions():
    from src import ingest
    from src.config import resolve_oot_start

    df = _unlabeled_claims_frame(n=40, seed=5)
    # too few rows
    try:
        ingest.build_payload([("tiny.csv", _csv_bytes(df.head(12)))])
        raise AssertionError("fewer than 20 claims must be rejected")
    except ingest.IngestError as exc:
        assert "at least 20" in str(exc)

    # invalid rows dropped; what remains below the minimum is rejected
    bad = df.head(22).copy()
    bad.loc[0, "Date of Admission"] = "not-a-date"
    bad.loc[1, "Billed Amount"] = np.nan
    bad.loc[2, "Billed Amount"] = 0
    try:
        ingest.build_payload([("bad_rows.csv", _csv_bytes(bad))])
        raise AssertionError("19 usable rows must be rejected")
    except ingest.IngestError as exc:
        assert "at least 20" in str(exc)
    ok = df.head(25).copy()
    ok.loc[0, "Date of Admission"] = "not-a-date"
    ok.loc[1, "Billed Amount"] = np.nan
    ok.loc[2, "Billed Amount"] = 0
    p_ok = ingest.build_payload([("some_bad_rows.csv", _csv_bytes(ok))])
    assert len(p_ok["tables"]["claims"]) == 22
    assert any("3 row(s) were dropped" in w for w in p_ok["meta"]["warnings"])

    # missing required columns
    try:
        ingest.build_payload([("no_amount.csv", _csv_bytes(df.drop(columns=["Billed Amount"])))])
        raise AssertionError("missing claim amount must be rejected")
    except ingest.IngestError as exc:
        assert "claim amount" in str(exc).lower()
    try:
        ingest.build_payload([("no_dates.csv", _csv_bytes(df.drop(columns=["Date of Admission", "Discharge Date"])))])
        raise AssertionError("missing admission/submission date must be rejected")
    except ingest.IngestError as exc:
        assert "admission date" in str(exc).lower()

    # submission date fallback, generated claim/patient IDs, duplicate claim IDs
    mini = pd.DataFrame({
        "Claim Number": [f"C{i}" for i in range(1, 31)],
        "Submission Date": pd.date_range("2025-01-01", periods=30, freq="5D").strftime("%Y-%m-%d"),
        "Billed Amount": [10000 + i * 500 for i in range(30)],
        "Provider ID": ["H1"] * 30,
    })
    mini.loc[1, "Claim Number"] = "C1"  # duplicate claim id
    p_fb = ingest.build_payload([("submitted_only.csv", _csv_bytes(mini))])
    c_fb = p_fb["tables"]["claims"]
    assert len(c_fb) == 29
    assert any("submitted date was used" in w for w in p_fb["meta"]["warnings"])
    assert any("duplicate claim_id" in w for w in p_fb["meta"]["warnings"])
    assert c_fb["admission_date"].iloc[0] == "2025-01-01"
    assert c_fb["claim_submitted_date"].iloc[0] == "2025-01-01"
    no_ids = mini.drop(columns=["Claim Number"]).reset_index(drop=True)
    p_ids = ingest.build_payload([("no_ids.csv", _csv_bytes(no_ids))])
    c_ids = p_ids["tables"]["claims"]
    assert c_ids["claim_id"].iloc[0] == "CLM100000" and c_ids["claim_id"].iloc[-1] == f"CLM{100000 + len(no_ids) - 1}"
    assert c_ids["patient_id"].iloc[0] == "PAT000001"
    assert any("synthetic patient IDs" in w for w in p_ids["meta"]["warnings"])

    # dimension files: name-only hospital rows and ID-only doctor rows resolve cleanly
    dim_claims = pd.DataFrame({
        "claim_id": [f"DC{i:03d}" for i in range(1, 31)],
        "patient_id": [f"P{i % 8}" for i in range(30)],
        "hospital_name": ["Alpha Hospital" if i % 2 == 0 else "Beta Hospital" for i in range(30)],
        "doctor_id": ["D1" if i % 2 == 0 else "D2" for i in range(30)],
        "doctor_name": ["Dr. A" if i % 2 == 0 else "Dr. B" for i in range(30)],
        "procedure_code": ["PR1"] * 30,
        "admission_date": pd.date_range("2025-01-01", periods=30, freq="3D").strftime("%Y-%m-%d"),
        "claim_amount": [25000 + i * 100 for i in range(30)],
    })
    hdim = pd.DataFrame({"hospital_name": ["Alpha Hospital", "Beta Hospital"], "city": ["Pune", "Mumbai"],
                         "tier": ["Tier-1 Metro", "Tier-2"], "bed_count": [400, 180]})
    ddim = pd.DataFrame({"doctor_id": ["D1", "D2"], "specialization": ["Cardiology", "Orthopedics"],
                         "experience_years": [12, 8]})
    p_dim = ingest.build_payload([
        ("claims.csv", _csv_bytes(dim_claims)),
        ("hospitals.csv", _csv_bytes(hdim)),
        ("doctors.csv", _csv_bytes(ddim)),
    ])
    cd = p_dim["tables"]["claims"]
    hd = p_dim["tables"]["hospitals"].set_index("hospital_id")
    dd = p_dim["tables"]["doctors"].set_index("doctor_id")
    assert set(cd["hospital_id"]) == {"H001", "H002"}
    assert hd.loc["H001", "hospital_name"] == "Alpha Hospital" and hd.loc["H001", "city"] == "Pune"
    assert set(dd.index) == {"D1", "D2"}
    assert dd.loc["D1", "doctor_name"] == "Dr. A" and dd.loc["D2", "doctor_name"] == "Dr. B"
    assert dd.loc["D1", "specialization"] == "Cardiology"

    # labeled split helpers: single-day labeled uploads have no earlier training window
    day = _unlabeled_claims_frame(n=30, seed=3, single_day=True)
    lab = pd.DataFrame({"claim_id": day["Claim Number"],
                        "fraud_flag": [1 if i < 3 else 0 for i in range(30)]})
    p_day = ingest.build_payload([("day_claims.csv", _csv_bytes(day)), ("day_labels.csv", _csv_bytes(lab))])
    assert p_day["meta"]["label_mode"] == "labeled" and p_day["meta"]["period"] == ["2025-02-10", "2025-02-10"]
    cutoff = resolve_oot_start(p_day["tables"]["claims"]["admission_date"], p_day["meta"])
    assert pd.Timestamp(cutoff) == pd.Timestamp("2025-02-10")
    assert not (pd.to_datetime(p_day["tables"]["claims"]["admission_date"]) < cutoff).any()
    multi = ingest.build_payload([("multi_claims.csv", _csv_bytes(df)),
                                  ("multi_labels.csv", _csv_bytes(pd.DataFrame({
                                      "claim_id": df["Claim Number"],
                                      "fraud_flag": [1 if i < 5 else 0 for i in range(40)]})))],)
    cut2 = resolve_oot_start(multi["tables"]["claims"]["admission_date"], multi["meta"])
    multi_claims = multi["tables"]["claims"]
    assert pd.Timestamp("2025-01-01") < pd.Timestamp(cut2) <= pd.Timestamp(multi["meta"]["period"][1])
    n_train = int((pd.to_datetime(multi_claims["admission_date"]) < pd.Timestamp(cut2)).sum())
    assert 0 < n_train < len(multi_claims) and multi["meta"]["label_mode"] == "labeled"


@test
def test_upload_pipeline_unlabeled():
    from io import BytesIO
    df = _unlabeled_claims_frame(n=120, seed=9)
    app = check_session.fresh()
    result = check_session.upload(app, "claims.csv", _csv_bytes(df))
    def artifact(name):
        return BytesIO(result["files"]["data/processed/"+name])
    m = json.load(artifact("model_metrics.json"))
    ev = m["evaluation"]
    assert ev["mode"] == "unlabeled" and ev["label_mode"] == "unlabeled"
    assert ev["availability"] == {"validation": False, "labels": False, "weak_labels": True}
    assert ev["split"] is None and "reason" in ev
    assert 0.0 < float(m["final_model"]["weak_label_rate"]) < 1.0
    assert not any(k.startswith("oot_") for k in m["headline"])
    assert m["topk_risk_score_oot"] == [] and m["topk_lr_only_oot"] == [] and m["backtest_whatif_oot"] == []
    for name in ["roc_curve.csv", "pr_curve.csv", "calibration.csv", "topk_metrics.csv", "whatif_backtest.csv"]:
        assert pd.read_csv(artifact(name)).empty
    assert pd.read_parquet(artifact("oot_predictions.parquet")).empty
    scored = pd.read_parquet(artifact("claims_scored.parquet"))
    assert len(scored) == len(df)
    assert_no_truth_cols(scored.columns, "unlabeled scored book")
    assert sorted(scored["audit_rank"].tolist()) == list(range(1, len(scored) + 1))
    blended = 100.0 * (0.80 * scored["lr_prob"] + 0.20 * scored["if_anomaly_pct"])
    assert np.allclose(scored["risk_score"], blended.round(2), atol=0.011)
    assert set(scored["risk_band"]) == {"Critical", "High", "Medium", "Low"}
    check_session.walk(app)
    check_session.visit(app, "Model Performance")
    rendered = " ".join(str(x.value) for x in app.markdown)
    assert "Validation is not available for this dataset" in rendered
    assert "ROC-AUC" not in rendered and "PR-AUC" not in rendered


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
@test
def test_labeled_upload_through_dashboard():
    df = _unlabeled_claims_frame(n=200).sort_values("Date of Admission")
    df["fraud_flag"] = (np.arange(len(df)) % 5 == 0).astype(int)
    df["leakage_amount"] = df["fraud_flag"] * 1000
    app = check_session.fresh()
    result = check_session.upload(app, "claims.csv", _csv_bytes(df))
    assert json.loads(result["files"]["data/processed/model_metrics.json"])["evaluation"]["availability"]["validation"]
    assert set(PAGE_LABELS) <= {b.label for b in app.sidebar.button}
    check_session.walk(app)


@test
def test_incomplete_uploads():
    from src.ingest import build_payload
    from src.complaints import summarize
    raw = b"""Company,File No.,Opened,Closed,Reason,Recovery,Status
A,001,03/22/2022,04/02/2022,Billing,150.20,Closed
A,001,03/22/2022,04/02/2022,Billing,150.20,Closed
A,001,03/22/2022,04/02/2022,Service,150.20,Closed
B,001,03/22/2022,04/02/2022,Service,10,Closed
B,002,2022-01-15,,null,,Open
B,003,invalid,,Service,,Open"""
    p = build_payload([("cases.csv", raw)])
    d = p["tables"]["complaints"]
    files, pairs = summarize(d)
    assert len(files) == 2 and len(pairs) == 3 and len(d) == 4
    assert pairs.Recovery.sum() == 160.2 and files.iloc[0]["File No."] == "001"
    assert files.iloc[0]["Days to close"] == 11 and pd.isna(files.iloc[1]["Days to close"])
    assert p["meta"]["quality"]["excluded"] == 1
    raw = _unlabeled_claims_frame(n=40)
    raw["Submission Date"] = raw["Discharge Date"]
    raw.loc[0, "Date of Admission"] = "NULL"
    raw.loc[0, "Settlement Amount"] = np.nan
    raw["fraud_flag"] = [None, 1] + [0] * 38
    p = build_payload([("claims.csv", _csv_bytes(raw))])
    assert p["labels"] is None and len(p["tables"]["claims"]) == 40
    assert p["meta"]["quality"]["Missing or invalid payments"] == 1
    assert p["tables"]["claims"].loc[0, "paid_amount"] == 0


def main():
    os.chdir(ROOT)
    print(f"ClaimShield test suite - {len(TESTS)} tests - {ROOT}")
    print("-" * 78)
    passed, failures = 0, []
    t_all = time.perf_counter()
    for fn in TESTS:
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            dt = time.perf_counter() - t0
            failures.append((fn.__name__, traceback.format_exc()))
            print(f"[FAIL] {fn.__name__} ({dt:.1f}s) - {type(exc).__name__}: {exc}", flush=True)
        else:
            dt = time.perf_counter() - t0
            passed += 1
            print(f"[PASS] {fn.__name__} ({dt:.1f}s)", flush=True)
    total = time.perf_counter() - t_all
    print("-" * 78)
    print(f"{passed}/{len(TESTS)} tests passed in {total:.1f}s")
    if failures:
        print("\nFAILURE DETAILS")
        for name, tb in failures:
            print(f"\n=== {name} ===\n{tb}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    with _fixture:
        subprocess.run([sys.executable, "run_pipeline.py"], cwd=ROOT, check=True,
                       env={**os.environ, "CASEBOOK_OUTPUT":str(OUTPUT), "PYTHONUTF8":"1"})
        main()
