"""ClaimShield - shared configuration (paths, constants, business rules)."""
from __future__ import annotations

import json
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = Path(os.environ.get("CASEBOOK_OUTPUT", BASE_DIR))
DATA_DIR = OUTPUT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
POWERBI_DIR = DATA_DIR / "powerbi"
REPORTS_DIR = OUTPUT_ROOT / "reports"
SQL_DIR = BASE_DIR / "sql"
DASHBOARD_DIR = BASE_DIR / "dashboard"
DB_PATH = DATA_DIR / "claimshield.db"
DATASET_META_FILE = RAW_DIR / "dataset_meta.json"
ID_TYPES = dict.fromkeys(("claim_id", "hospital_id", "patient_id", "doctor_id", "procedure_code",
                          "primary_hospital_id", "secondary_hospital_id", "policy_id",
                          "original_claim_id", "duplicate_claim_id"), str)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42

# ----------------------------------------------------------------------------
# Synthetic book of business (Indian health insurance context, INR)
# ----------------------------------------------------------------------------
PERIOD_START = "2024-01-01"
PERIOD_END = "2025-06-30"
N_CLAIMS_BASE = 28_000
N_PATIENTS = 12_000
OOT_START = "2025-01-01"  # out-of-time holdout: admissions from this date onward

# Fraud injection targets (as a share of the base book)
UPCODE_RATE = 0.026
UNNECESSARY_RATE = 0.015
PHANTOM_RATE = 0.012
DUP_RATE = 0.019  # as a share of the final book
RING_CLAIMS_PER_PAIR = 140
RING_PAIRS = [
    # (tier, preferred_cities, category, label)
    ("Tier-1 Metro", ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune"], "Cardiology"),
    ("Tier-1 Metro", ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Pune"], "Orthopedics"),
    ("Tier-1 Metro", ["Bengaluru", "Hyderabad", "Mumbai", "Delhi", "Chennai", "Pune"], "General Surgery"),
    ("Tier-2", ["Jaipur", "Lucknow", "Indore", "Kochi", "Coimbatore", "Surat"], "Oncology"),
]

# Business rules used for leakage exposure & risk bands
ALLOWED_BENCHMARK_MULTIPLE = 1.25  # allowed variance over peer-tier adjusted benchmark
UNNECESSARY_EXPOSURE_RATE = 0.80  # share of an unnecessary procedure's claim treated as exposure
DEFAULT_CONFIRMATION_RATE = 0.70  # share of audited exposure confirmed as leakage
DEFAULT_RECOVERY_RATE = 0.80  # share of confirmed leakage actually recovered
DEFAULT_AUDIT_PCT = 0.05  # "what if we audit the top 5%?"

# Risk-band quantiles (top 2% = Critical, next 6% = High, next 17% = Medium)
RISK_BAND_QUANTILES = {
    "Critical": 0.02,
    "High": 0.08,
    "Medium": 0.25,
}

# Blended risk score weights: supervised probability + unsupervised anomaly signal
LR_WEIGHT = 0.80
IF_WEIGHT = 0.20


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes to."""
    for d in (RAW_DIR, PROCESSED_DIR, POWERBI_DIR, REPORTS_DIR, REPORTS_DIR / "figures"):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Active dataset helpers (shared by pipeline modules and reporting)
# ----------------------------------------------------------------------------
def _synthetic_meta_fallback() -> dict:
    gen_path = RAW_DIR / "generation_summary.json"
    if gen_path.exists():
        try:
            gen = json.loads(gen_path.read_text(encoding="utf-8"))
            return {
                "dataset_id": "synthetic_demo",
                "name": "Synthetic Indian Health Insurance Demo",
                "company": "ClaimShield Demo",
                "source_type": "synthetic_demo",
                "label_mode": "labeled",
                "is_synthetic": True,
                "oot_start": OOT_START,
                "n_claims": int(gen.get("n_claims", 0)),
                "n_patients": int(gen.get("n_patients", 0)),
                "n_hospitals": int(gen.get("n_hospitals", 0)),
                "n_doctors": int(gen.get("n_doctors", 0)),
                "n_procedures": int(gen.get("n_procedures", 0)),
                "period": list(gen.get("period", [PERIOD_START, PERIOD_END])),
            }
        except Exception:
            pass
    return {
        "dataset_id": "active",
        "name": "Active claims dataset",
        "company": "",
        "source_type": "upload",
        "label_mode": "labeled" if (RAW_DIR / "claim_ground_truth.csv").exists() else "unlabeled",
        "is_synthetic": False,
        "oot_start": None,
    }


def read_active_meta() -> dict:
    """Return the metadata of the dataset currently materialised in data/raw."""
    if DATASET_META_FILE.exists():
        try:
            return json.loads(DATASET_META_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return _synthetic_meta_fallback()


def active_label_mode(meta: dict | None = None) -> str:
    meta = meta if meta is not None else read_active_meta()
    mode = str(meta.get("label_mode", "")).lower()
    if mode in ("labeled", "unlabeled"):
        return mode
    return "labeled" if (RAW_DIR / "claim_ground_truth.csv").exists() else "unlabeled"


def is_synthetic_active(meta: dict | None = None) -> bool:
    meta = meta if meta is not None else read_active_meta()
    return bool(meta.get("is_synthetic")) or meta.get("source_type") == "synthetic_demo"


def resolve_oot_start(dates, meta: dict | None = None):
    """Resolve the out-of-time holdout boundary.

    The demo uses its documented 2025-01-01 boundary. Uploaded labeled datasets
    use the latest ~25% of admissions (by date) so the split adapts to any period.
    """
    import pandas as pd

    meta = meta if meta is not None else read_active_meta()
    fixed = meta.get("oot_start")
    if fixed:
        try:
            return pd.Timestamp(str(fixed)[:10])
        except Exception:
            pass
    s = pd.to_datetime(pd.Series(dates), errors="coerce").dropna().sort_values()
    if s.empty:
        return None
    n = len(s)
    idx = min(n - 1, max(0, int(n * 0.75)))
    cutoff = pd.Timestamp(s.iloc[idx]).normalize()
    first = pd.Timestamp(s.iloc[0]).normalize()
    last = pd.Timestamp(s.iloc[-1]).normalize()
    if cutoff <= first and last > first:
        cutoff = first + pd.Timedelta(days=1)
    return cutoff
