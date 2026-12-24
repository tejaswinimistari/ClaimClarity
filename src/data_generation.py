"""ClaimShield - synthetic Indian health-insurance claims book + hidden ground truth.

This module creates a reproducible, fully documented synthetic book of business:

  data/raw/procedures.csv          40 procedures with benchmark rates (INR)
  data/raw/hospitals.csv           60 hospitals across Tier-1/2/3 Indian cities
  data/raw/doctors.csv             ~720 doctors with hospital affiliations
  data/raw/patients.csv            12,000 policyholders
  data/raw/claims.csv              ~29,000 claim-level records (what an analyst sees)
  data/raw/claim_ground_truth.csv  hidden labels: is_fraud, fraud_type, leakage_amount
  data/raw/ground_truth_rings.csv  hidden list of injected collusion rings

Fraud archetypes injected (mutually exclusive labels):
  upcoding               claim amount inflated over the clean bill (30% only mildly)
  unnecessary_procedure  complex procedure on a mild diagnosis, short stay, category mismatch
  phantom_billing        billed under a doctor not affiliated with the hospital, amount inflated
  collusion_ring         doctor-hospital pair repeatedly billing inflated claims
  duplicate              near-duplicate resubmission of a previously paid clean claim

Benign look-alikes are also injected so rules are not perfect oracles:
  * staged / repeat-session claims (e.g. bilateral cataract, dialysis) that mimic duplicates
  * visiting consultants billing above benchmark at non-affiliated hospitals (mimic phantom)
  * complex procedures on mild diagnoses discharged early (mimic unnecessary procedures)

The hidden files are for validation/evaluation ONLY and are never used as model features.
"""
from __future__ import annotations

import calendar
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.config import (
    DUP_RATE,
    N_CLAIMS_BASE,
    N_PATIENTS,
    PERIOD_END,
    PERIOD_START,
    PHANTOM_RATE,
    RAW_DIR,
    RING_CLAIMS_PER_PAIR,
    RING_PAIRS,
    SEED,
    UNNECESSARY_RATE,
    UPCODE_RATE,
    ensure_dirs,
)

# ----------------------------------------------------------------------------
# Reference data
# ----------------------------------------------------------------------------
CATEGORIES = [
    "Cardiology", "Orthopedics", "Oncology", "General Surgery", "Maternity",
    "Neurology", "Urology", "ENT", "Ophthalmology", "Diagnostics",
]

# code, name, category, benchmark_cost (INR), avg_los_days, complexity, weight
PROCEDURES = [
    ("PRC001", "PTCA - Single Stent (Coronary Angioplasty)", "Cardiology", 185000, 4, "Complex", 3.0),
    ("PRC002", "CABG - Coronary Artery Bypass Grafting", "Cardiology", 325000, 8, "Complex", 1.2),
    ("PRC003", "Pacemaker Implantation (Permanent)", "Cardiology", 145000, 3, "Complex", 0.9),
    ("PRC004", "Coronary Angiography (Diagnostic)", "Cardiology", 18000, 1, "Moderate", 4.2),
    ("PRC005", "Echocardiogram + TMT (Cardiac Evaluation)", "Cardiology", 6500, 0, "Routine", 2.5),
    ("PRC006", "Total Knee Replacement (Unilateral)", "Orthopedics", 275000, 6, "Complex", 1.6),
    ("PRC007", "Total Hip Replacement", "Orthopedics", 295000, 7, "Complex", 1.1),
    ("PRC008", "ACL Reconstruction (Arthroscopy)", "Orthopedics", 110000, 3, "Complex", 1.2),
    ("PRC009", "Spine Surgery - Lumbar Discectomy", "Orthopedics", 220000, 5, "Complex", 1.0),
    ("PRC010", "Fracture Fixation - Major (ORIF)", "Orthopedics", 85000, 4, "Moderate", 3.2),
    ("PRC011", "Chemotherapy Cycle (Day Care)", "Oncology", 42000, 0, "Moderate", 5.5),
    ("PRC012", "Laparoscopic Radical Prostatectomy", "Oncology", 260000, 6, "Complex", 0.5),
    ("PRC013", "Radiotherapy - External Beam (IMRT)", "Oncology", 95000, 2, "Moderate", 1.8),
    ("PRC014", "Mastectomy - Modified Radical", "Oncology", 165000, 5, "Complex", 0.9),
    ("PRC015", "Colonoscopy + Biopsy", "Oncology", 22000, 1, "Routine", 3.3),
    ("PRC016", "Laparoscopic Cholecystectomy", "General Surgery", 68000, 2, "Moderate", 5.0),
    ("PRC017", "Laparoscopic Appendectomy", "General Surgery", 52000, 2, "Moderate", 4.5),
    ("PRC018", "Inguinal Hernia Repair (Mesh)", "General Surgery", 48000, 2, "Moderate", 3.6),
    ("PRC019", "Thyroidectomy - Total", "General Surgery", 75000, 3, "Moderate", 1.8),
    ("PRC020", "Piles (Hemorrhoidectomy) - Laser", "General Surgery", 55000, 1, "Routine", 2.2),
    ("PRC021", "Bariatric Surgery (Sleeve Gastrectomy)", "General Surgery", 285000, 4, "Complex", 0.8),
    ("PRC022", "Normal Vaginal Delivery", "Maternity", 38000, 3, "Routine", 7.5),
    ("PRC023", "Caesarean Section (LSCS)", "Maternity", 72000, 4, "Moderate", 5.2),
    ("PRC024", "Laparoscopic Hysterectomy", "Maternity", 98000, 4, "Moderate", 1.6),
    ("PRC025", "IVF Cycle (Infertility Treatment)", "Maternity", 155000, 0, "Moderate", 1.2),
    ("PRC026", "Stroke Thrombolysis + ICU Care", "Neurology", 135000, 6, "Complex", 1.4),
    ("PRC027", "Craniotomy (Tumour / Aneurysm)", "Neurology", 395000, 9, "Complex", 0.6),
    ("PRC028", "Epilepsy Evaluation & Video EEG", "Neurology", 24000, 2, "Routine", 1.8),
    ("PRC029", "Lumbar Puncture + CSF Analysis", "Neurology", 9500, 1, "Routine", 1.4),
    ("PRC030", "TURP - Transurethral Prostate Resection", "Urology", 92000, 4, "Moderate", 1.5),
    ("PRC031", "RIRS / Lithotripsy (Kidney Stone)", "Urology", 64000, 2, "Moderate", 2.6),
    ("PRC032", "Haemodialysis Session (Inpatient)", "Urology", 9500, 0, "Routine", 3.4),
    ("PRC033", "Tonsillectomy", "ENT", 34000, 1, "Routine", 1.5),
    ("PRC034", "Functional Endoscopic Sinus Surgery (FESS)", "ENT", 58000, 2, "Moderate", 1.6),
    ("PRC035", "Cochlear Implant Surgery", "ENT", 620000, 4, "Complex", 0.25),
    ("PRC036", "Cataract Surgery - Phaco with IOL", "Ophthalmology", 46000, 0, "Routine", 8.5),
    ("PRC037", "LASIK Refractive Surgery", "Ophthalmology", 62000, 0, "Routine", 1.0),
    ("PRC038", "Vitrectomy (Retinal Detachment)", "Ophthalmology", 125000, 2, "Complex", 0.7),
    ("PRC039", "Whole Body Health Checkup (Premium Panel)", "Diagnostics", 12500, 0, "Routine", 5.0),
    ("PRC040", "Febrile Illness Workup - Inpatient", "Diagnostics", 14000, 2, "Routine", 4.5),
]

CITY_PLAN = [
    # tier, city, state, n_hospitals
    ("Tier-1 Metro", "Mumbai", "Maharashtra", 5),
    ("Tier-1 Metro", "Delhi", "Delhi", 5),
    ("Tier-1 Metro", "Bengaluru", "Karnataka", 4),
    ("Tier-1 Metro", "Hyderabad", "Telangana", 4),
    ("Tier-1 Metro", "Chennai", "Tamil Nadu", 4),
    ("Tier-1 Metro", "Pune", "Maharashtra", 3),
    ("Tier-1 Metro", "Kolkata", "West Bengal", 3),
    ("Tier-1 Metro", "Ahmedabad", "Gujarat", 2),
    ("Tier-2", "Jaipur", "Rajasthan", 2),
    ("Tier-2", "Lucknow", "Uttar Pradesh", 2),
    ("Tier-2", "Indore", "Madhya Pradesh", 2),
    ("Tier-2", "Chandigarh", "Punjab", 2),
    ("Tier-2", "Kochi", "Kerala", 2),
    ("Tier-2", "Coimbatore", "Tamil Nadu", 2),
    ("Tier-2", "Nagpur", "Maharashtra", 2),
    ("Tier-2", "Surat", "Gujarat", 2),
    ("Tier-2", "Bhubaneswar", "Odisha", 2),
    ("Tier-2", "Visakhapatnam", "Andhra Pradesh", 2),
    ("Tier-3", "Nashik", "Maharashtra", 1),
    ("Tier-3", "Madurai", "Tamil Nadu", 1),
    ("Tier-3", "Raipur", "Chhattisgarh", 1),
    ("Tier-3", "Dehradun", "Uttarakhand", 1),
    ("Tier-3", "Guwahati", "Assam", 1),
    ("Tier-3", "Jodhpur", "Rajasthan", 1),
    ("Tier-3", "Vijayawada", "Andhra Pradesh", 1),
    ("Tier-3", "Ludhiana", "Punjab", 1),
    ("Tier-3", "Ranchi", "Jharkhand", 1),
    ("Tier-3", "Mysuru", "Karnataka", 1),
]

HOSPITAL_PREFIXES = [
    "Arogya Valley", "Sanjeevani", "Nirmal Life", "Vatsalya", "Aastha", "Nirog",
    "Amrit Dhara", "Kaveri", "Godavari", "Narmada", "Vindhya", "Satpura",
    "Aravalli", "Nilgiri", "Shivalik", "Sushruta", "Charak", "Dhanvantari",
    "Jivaka", "Atreya", "Anandi", "Kriti", "Sahana", "MedAura", "CureNest",
    "HealBridge", "VitalArc", "Prana", "Ayush", "Swasthya",
]
HOSPITAL_SUFFIXES = [
    "Multispeciality Hospital", "Super Speciality Centre", "Medical Centre",
    "Hospital & Research Institute", "Health City", "Care Hospital",
]

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Arjun", "Rohan", "Kabir", "Ishaan", "Dev",
    "Rakesh", "Suresh", "Rajesh", "Anil", "Sunil", "Manoj", "Vikram", "Ajay",
    "Sanjay", "Deepak", "Amit", "Rahul", "Priya", "Ananya", "Sneha", "Kavita",
    "Pooja", "Neha", "Meera", "Aarti", "Divya", "Shreya", "Nisha", "Sunita",
    "Ritu", "Swati", "Lakshmi", "Anjali", "Radhika", "Shalini", "Nandini", "Isha",
]
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Agarwal", "Bansal", "Mehta", "Shah", "Patel",
    "Desai", "Joshi", "Kulkarni", "Deshmukh", "Patil", "Iyer", "Krishnan", "Nair",
    "Menon", "Reddy", "Rao", "Naidu", "Singh", "Yadav", "Mishra", "Tiwari",
    "Dubey", "Chatterjee", "Banerjee", "Ghosh", "Sen", "Das", "Mukherjee", "Bhatia",
    "Kapoor", "Malhotra", "Chopra", "Khanna", "Sethi", "Ahuja", "Gill", "Saxena",
]

TIER_COST_INDEX = {
    "Tier-1 Metro": (1.08, 0.07, 0.92, 1.28),
    "Tier-2": (0.93, 0.05, 0.84, 1.05),
    "Tier-3": (0.82, 0.05, 0.74, 0.93),
}
TIER_BEDS = {
    "Tier-1 Metro": (180, 650),
    "Tier-2": (90, 300),
    "Tier-3": (40, 140),
}
SEVERITY_LEVELS = ["Mild", "Moderate", "Severe"]
COMPLEXITY_LEVELS = ["Routine", "Moderate", "Complex"]
# Clean claims occasionally pair a complex procedure with a mild diagnosis (high-risk
# patients, prophylactic surgery) so that clinical mismatch is a signal, not a proof.
SEVERITY_BY_COMPLEXITY = {
    "Routine": [0.70, 0.25, 0.05],
    "Moderate": [0.20, 0.60, 0.20],
    "Complex": [0.09, 0.45, 0.46],
}
HOSPITAL_ALLOWED_SEVERITY = None  # placeholder for readability


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _month_starts(start: str, end: str) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(start).replace(day=1), pd.Timestamp(end).replace(day=1), freq="MS"))


def _month_weights(months: list[pd.Timestamp]) -> np.ndarray:
    w = []
    for i, m in enumerate(months):
        growth = 1.0 + 0.012 * i
        seasonal = 1.0
        if m.month in (7, 8, 9):
            seasonal = 1.08  # monsoon
        elif m.month in (12, 1, 2):
            seasonal = 1.05  # winter
        w.append(growth * seasonal)
    w = np.array(w, dtype=float)
    return w / w.sum()


def _sample_admission_dates(rng: np.random.Generator, n: int, months: list[pd.Timestamp], probs: np.ndarray) -> np.ndarray:
    """Return an array of datetime64[D] admission dates weighted by month."""
    idx = rng.choice(len(months), size=n, p=probs)
    days = np.array([
        int(rng.integers(1, calendar.monthrange(months[i].year, months[i].month)[1] + 1)) for i in idx
    ])
    out = np.empty(n, dtype="datetime64[D]")
    for k, (i, d) in enumerate(zip(idx, days)):
        out[k] = np.datetime64(date(months[i].year, months[i].month, int(d)))
    return out


def _round_to_100(x: np.ndarray | float) -> np.ndarray | int:
    r = np.round(np.asarray(x, dtype=float) / 100.0) * 100.0
    return r.astype(np.int64) if r.ndim else int(r)


# ----------------------------------------------------------------------------
# Dimensions
# ----------------------------------------------------------------------------
def build_procedures() -> pd.DataFrame:
    df = pd.DataFrame(PROCEDURES, columns=[
        "procedure_code", "procedure_name", "category", "benchmark_cost",
        "avg_los_days", "complexity", "selection_weight",
    ])
    return df


def build_hospitals(rng: np.random.Generator) -> pd.DataFrame:
    n_hosp = sum(c[3] for c in CITY_PLAN)
    names = [f"{p} {s}" for p in HOSPITAL_PREFIXES for s in HOSPITAL_SUFFIXES]
    chosen = rng.choice(len(names), size=n_hosp, replace=False)
    chosen_names = [names[i] for i in chosen]
    # light name sanitisation for readability
    rows = []
    hid = 1
    for tier, city, state, count in CITY_PLAN:
        for _ in range(count):
            mu, sigma, lo, hi = TIER_COST_INDEX[tier]
            cost_index = float(np.clip(rng.normal(mu, sigma), lo, hi))
            b_lo, b_hi = TIER_BEDS[tier]
            beds = int(rng.integers(b_lo, b_hi + 1))
            accred = str(rng.choice(["NABH", "NABL", "Not Accredited"], p=[0.34, 0.24, 0.42]))
            network = str(rng.choice(["Network", "Non-Network"], p=[0.72, 0.28]))
            vol = 0.55 + beds / 250.0 + (0.25 if tier == "Tier-1 Metro" else 0.0)
            vol *= float(rng.lognormal(0.0, 0.22))
            rows.append({
                "hospital_id": f"H{hid:03d}",
                "hospital_name": chosen_names[hid - 1],
                "city": city,
                "state": state,
                "tier": tier,
                "bed_count": beds,
                "accreditation": accred,
                "network_status": network,
                "volume_weight": round(vol, 4),
                "cost_index": round(cost_index, 4),  # generator parameter (not used as a feature)
            })
            hid += 1
    return pd.DataFrame(rows)


def build_doctors(rng: np.random.Generator, hospitals: pd.DataFrame) -> pd.DataFrame:
    first = set()
    rows = []
    did = 1
    for _, h in hospitals.iterrows():
        extras = 1 if h["tier"] == "Tier-1 Metro" else 0
        # One doctor per category, plus extra specialists in Tier-1 hospitals
        specs = list(CATEGORIES)
        if extras:
            cat_p = np.array([3.0, 1.6, 1.1, 2.2, 1.8, 1.4, 2.0, 1.5, 2.0, 1.2])
            specs += list(rng.choice(CATEGORIES, size=2, replace=False, p=cat_p / cat_p.sum()))
        secondary_pool = hospitals.loc[hospitals["hospital_id"] != h["hospital_id"], "hospital_id"].tolist()
        for spec in specs:
            while True:
                nm = f"Dr. {rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if nm not in first:
                    first.add(nm)
                    break
            exp = int(np.clip(rng.normal(14, 7), 2, 38))
            secondary = ""
            if rng.random() < 0.25 and secondary_pool:
                secondary = str(rng.choice(secondary_pool))
            vol_factor = float(np.clip(rng.lognormal(0.0, 0.35), 0.45, 2.6))
            rows.append({
                "doctor_id": f"D{did:04d}",
                "doctor_name": nm,
                "specialization": spec,
                "primary_hospital_id": h["hospital_id"],
                "secondary_hospital_id": secondary,
                "experience_years": exp,
                "volume_factor": round(vol_factor, 4),  # generator parameter
            })
            did += 1
    return pd.DataFrame(rows)


def build_patients(rng: np.random.Generator, n: int) -> pd.DataFrame:
    # Age mixture for a health-insurance book
    age_groups = [(0.08, 0, 12), (0.20, 13, 35), (0.32, 36, 55), (0.30, 56, 75), (0.10, 76, 85)]
    ages = np.empty(n, dtype=int)
    bounds = np.cumsum([g[0] for g in age_groups])
    cuts = np.searchsorted(bounds, rng.random(n), side="right")
    for gi, (_, lo, hi) in enumerate(age_groups):
        mask = cuts == gi
        ages[mask] = rng.integers(lo, hi + 1, size=int(mask.sum()))
    gender = rng.choice(["Male", "Female", "Other"], size=n, p=[0.515, 0.47, 0.015])

    city_names, city_states, city_weights = [], [], []
    for tier, city, state, count in CITY_PLAN:
        city_names.append(city)
        city_states.append(state)
        base = {"Tier-1 Metro": 2.6, "Tier-2": 1.2, "Tier-3": 0.55}[tier]
        city_weights.append(base * count)
    city_weights = np.array(city_weights) / np.sum(city_weights)
    c_idx = rng.choice(len(city_names), size=n, p=city_weights)

    policy_type = rng.choice(["Retail", "Group", "Government"], size=n, p=[0.55, 0.35, 0.10])
    si_map = {
        "Retail": ([300000, 500000, 1000000, 2500000, 5000000], [0.25, 0.30, 0.25, 0.15, 0.05]),
        "Group": ([500000, 1000000, 2500000, 5000000], [0.25, 0.35, 0.25, 0.15]),
        "Government": ([500000, 1000000], [0.65, 0.35]),
    }
    sum_insured = np.empty(n, dtype=np.int64)
    for pt, (vals, probs) in si_map.items():
        mask = policy_type == pt
        sum_insured[mask] = rng.choice(vals, size=int(mask.sum()), p=probs)

    start = pd.Timestamp("2022-01-01")
    end = pd.Timestamp("2023-12-31")
    days = rng.integers(0, (end - start).days + 1, size=n)
    policy_start = [start + pd.Timedelta(days=int(d)) for d in days]

    df = pd.DataFrame({
        "patient_id": [f"P{i:06d}" for i in range(1, n + 1)],
        "age": ages,
        "gender": gender,
        "city": [city_names[i] for i in c_idx],
        "state": [city_states[i] for i in c_idx],
        "policy_id": [f"POL{1000000 + i}" for i in range(1, n + 1)],
        "policy_type": policy_type,
        "sum_insured": sum_insured,
        "policy_start_date": [d.strftime("%Y-%m-%d") for d in policy_start],
    })
    return df


# ----------------------------------------------------------------------------
# Ring setup
# ----------------------------------------------------------------------------
def setup_ring_pairs(rng, hospitals: pd.DataFrame, doctors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pick ring hospitals + dedicated ring doctors. Returns (doctors_with_ring, ring_map)."""
    doctor_rows = doctors.to_dict("records")
    ring_rows = []
    ring_map = {}  # (hospital_id, category) -> ring doctor_id
    used_hospitals: set[str] = set()
    next_did = len(doctor_rows) + 1
    used_names = set(d["doctor_name"] for d in doctor_rows)
    for i, (tier, preferred_cities, category) in enumerate(RING_PAIRS, start=1):
        cand = hospitals[(hospitals["tier"] == tier) & (hospitals["city"].isin(preferred_cities)) & (~hospitals["hospital_id"].isin(used_hospitals))]
        if cand.empty:
            cand = hospitals[(hospitals["tier"] == tier) & (~hospitals["hospital_id"].isin(used_hospitals))]
        # prefer a high-volume hospital with a metro location
        pick = cand.sort_values(["volume_weight", "bed_count"], ascending=False).iloc[0]
        hid = pick["hospital_id"]
        used_hospitals.add(hid)
        while True:
            nm = f"Dr. {rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if nm not in used_names:
                used_names.add(nm)
                break
        doc = {
            "doctor_id": f"D{next_did:04d}",
            "doctor_name": nm,
            "specialization": category,
            "primary_hospital_id": hid,
            "secondary_hospital_id": "",
            "experience_years": int(rng.integers(9, 24)),
            "volume_factor": 2.2,  # busy specialist
        }
        next_did += 1
        doctor_rows.append(doc)
        ring_map[(hid, category)] = doc["doctor_id"]
        ring_rows.append({
            "ring_id": f"RING-{i}",
            "hospital_id": hid,
            "hospital_name": pick["hospital_name"],
            "city": pick["city"],
            "doctor_id": doc["doctor_id"],
            "doctor_name": doc["doctor_name"],
            "category": category,
        })
    return pd.DataFrame(doctor_rows), {"pairs": pd.DataFrame(ring_rows), "map": ring_map}


# ----------------------------------------------------------------------------
# Base claims
# ----------------------------------------------------------------------------
def _sample_los(rng, avg_los: np.ndarray) -> np.ndarray:
    out = np.zeros(len(avg_los), dtype=int)
    mask = avg_los > 0
    vals = np.rint(avg_los[mask] * rng.lognormal(0.0, 0.26, size=int(mask.sum())))
    out[mask] = np.maximum(1, vals.astype(int))
    return out


def build_base_claims(rng, hospitals, doctors, procedures, patients, ring_map) -> pd.DataFrame:
    n = N_CLAIMS_BASE
    months = _month_starts(PERIOD_START, PERIOD_END)
    probs_month = _month_weights(months)

    # Hospital sampling weights
    h_weights = hospitals["volume_weight"].to_numpy(dtype=float)
    h_idx = rng.choice(len(hospitals), size=n, p=h_weights / h_weights.sum())
    h_ids = hospitals["hospital_id"].to_numpy()
    h_tiers = hospitals["tier"].to_numpy()
    h_cost = hospitals["cost_index"].to_numpy(dtype=float)

    # Procedure sampling: complex care skews to Tier-1, routine distributed wider
    proc = procedures.reset_index(drop=True)
    cat_to_procs = {c: proc.index[proc["category"] == c].to_numpy() for c in CATEGORIES}
    tier_mult = {
        "Tier-1 Metro": {"Routine": 0.85, "Moderate": 1.0, "Complex": 1.55},
        "Tier-2": {"Routine": 1.0, "Moderate": 1.0, "Complex": 0.75},
        "Tier-3": {"Routine": 1.2, "Moderate": 0.9, "Complex": 0.35},
    }
    p_idx = np.empty(n, dtype=int)
    for tier in TIER_COST_INDEX:
        mask = h_tiers[h_idx] == tier
        w = proc["selection_weight"].to_numpy(dtype=float) * proc["complexity"].map(tier_mult[tier]).to_numpy(dtype=float)
        w = w / w.sum()
        p_idx[mask] = rng.choice(len(proc), size=int(mask.sum()), p=w)

    p_code = proc["procedure_code"].to_numpy()[p_idx]
    p_cat = proc["category"].to_numpy()[p_idx]
    p_bench = proc["benchmark_cost"].to_numpy(dtype=float)[p_idx]
    p_los = proc["avg_los_days"].to_numpy(dtype=float)[p_idx]
    p_comp = proc["complexity"].to_numpy()[p_idx]

    # Patient sampling: some patients are frequent users (chronic care)
    pat_weights = rng.lognormal(0.0, 0.55, size=len(patients))
    pat_weights /= pat_weights.sum()
    pt_idx = rng.choice(len(patients), size=n, p=pat_weights)

    # Diagnosis category: usually matches the procedure category
    d_cat = p_cat.copy()
    mismatch = rng.random(n) < 0.08
    for i in np.where(mismatch)[0]:
        others = [c for c in CATEGORIES if c != p_cat[i]]
        d_cat[i] = str(rng.choice(others))

    # Severity conditioned on procedure complexity
    sev_idx = np.empty(n, dtype=int)
    for comp, probs in SEVERITY_BY_COMPLEXITY.items():
        mask = p_comp == comp
        sev_idx[mask] = rng.choice(3, size=int(mask.sum()), p=probs)
    severity = np.array(SEVERITY_LEVELS)[sev_idx]

    los = _sample_los(rng, p_los)
    admission = _sample_admission_dates(rng, n, months, probs_month)
    discharge = admission + los.astype("timedelta64[D]")

    # Submission lag: mostly 0-7 days, a small tail up to 30
    u = rng.random(n)
    lag = np.where(u < 0.45, rng.integers(0, 4, n), np.where(u < 0.80, rng.integers(4, 8, n), np.where(u < 0.98, rng.integers(8, 16, n), rng.integers(16, 31, n))))
    submitted = discharge + lag.astype("timedelta64[D]")

    # Clean bill: benchmark x hospital cost index x noise
    cost_idx = h_cost[h_idx]
    noise = rng.lognormal(0.0, 0.10, size=n)
    clean_amt = _round_to_100(np.maximum(1000.0, p_bench * cost_idx * noise))

    # ---------------- doctor assignment ----------------
    # Build pool: (hospital, category) -> doctors with weights
    docs_by_h: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for d in doctors.itertuples(index=False):
        w = float(d.volume_factor)
        docs_by_h.setdefault((d.primary_hospital_id, d.specialization), []).append((d.doctor_id, w))
        if d.secondary_hospital_id:
            docs_by_h.setdefault((d.secondary_hospital_id, d.specialization), []).append((d.doctor_id, w * 0.4))
    any_by_h: dict[str, list[tuple[str, float]]] = {}
    for (hid, spec), lst in docs_by_h.items():
        # ring doctors get a large share of their category's natural flow
        boosted = []
        for doc_id, w in lst:
            is_ring = any(v == doc_id for v in ring_map.values())
            boosted.append((doc_id, w * (7.0 if is_ring else 1.0)))
        any_by_h.setdefault(hid, []).extend(boosted)
    doc_ids = np.empty(n, dtype=object)
    # group claims by (hospital, category) and sample vectorised
    works = pd.DataFrame({"hid": h_ids[h_idx], "cat": p_cat, "pos": np.arange(n)})
    for (hid, cat), grp in works.groupby(["hid", "cat"], sort=False):
        pool = docs_by_h.get((hid, cat)) or any_by_h.get(hid)
        ids = [x[0] for x in pool]
        w = np.array([x[1] for x in pool], dtype=float)
        w /= w.sum()
        doc_ids[grp["pos"].to_numpy()] = rng.choice(ids, size=len(grp), p=w)

    lag_series = submitted.astype("datetime64[D]") - discharge
    base = pd.DataFrame({
        "patient_id": patients["patient_id"].to_numpy()[pt_idx],
        "hospital_id": h_ids[h_idx],
        "doctor_id": doc_ids,
        "procedure_code": p_code,
        "diagnosis_category": d_cat,
        "diagnosis_severity": severity,
        "admission_date": pd.to_datetime(admission),
        "discharge_date": pd.to_datetime(discharge),
        "los_days": los.astype(int),
        "claim_submitted_date": pd.to_datetime(submitted),
        "claim_amount": clean_amt.astype(np.int64),
    })
    base["submission_lag_days"] = (base["claim_submitted_date"] - base["discharge_date"]).dt.days.astype(int)
    # internal generation columns
    base["_cost_index"] = cost_idx
    base["_clean_amount"] = clean_amt.astype(np.int64)
    base["_fraud_type"] = "none"
    base["_fraud"] = 0
    base["_ring_id"] = ""
    return base


# ----------------------------------------------------------------------------
# Fraud injection
# ----------------------------------------------------------------------------
def inject_frauds(rng, base: pd.DataFrame, hospitals: pd.DataFrame, procedures: pd.DataFrame, patients: pd.DataFrame,
                  doctors: pd.DataFrame, ring_pairs: pd.DataFrame) -> pd.DataFrame:
    df = base.copy()
    proc = procedures.set_index("procedure_code")
    hosp_cost = hospitals.set_index("hospital_id")["cost_index"]
    hosp_unit_cost = hospitals.set_index("hospital_id")["cost_index"]
    # unit cost factor consistent with base generator: cost_index is a multiplier on benchmark

    # ---- 1) Upcoding on clean base claims ----
    clean_idx = df.index[df["_fraud"] == 0].to_numpy()
    n_up = int(round(UPCODE_RATE * len(clean_idx)))
    up_idx = rng.choice(clean_idx, size=n_up, replace=False)
    for i in up_idx:
        # Two thirds of upcoders inflate brazenly; one third stays close enough to
        # plausible hospital variation that only peer comparison can catch it.
        if rng.random() < 0.30:
            factor = float(rng.uniform(1.15, 1.35))
        else:
            factor = float(rng.uniform(1.30, 1.90))
        old_amt = float(df.at[i, "claim_amount"])
        new_amt = int(round(old_amt * factor / 100.0) * 100)
        df.at[i, "claim_amount"] = new_amt
        # upcoders often pad the length of stay by 1-2 days
        if rng.random() < 0.35:
            extra = int(rng.integers(1, 3))
            df.at[i, "discharge_date"] = df.at[i, "discharge_date"] + pd.Timedelta(days=extra)
            df.at[i, "los_days"] = int(df.at[i, "los_days"]) + extra
            df.at[i, "claim_submitted_date"] = df.at[i, "claim_submitted_date"] + pd.Timedelta(days=extra)
        df.at[i, "submission_lag_days"] = int((df.at[i, "claim_submitted_date"] - df.at[i, "discharge_date"]).days)
        df.at[i, "_fraud"] = 1
        df.at[i, "_fraud_type"] = "upcoding"
        # _clean_amount remains the counterfactual clean bill

    # ---- 2) Unnecessary procedures ----
    clean_idx = df.index[df["_fraud"] == 0].to_numpy()
    n_un = int(round(UNNECESSARY_RATE * len(clean_idx)))
    un_idx = rng.choice(clean_idx, size=n_un, replace=False)
    complex_proc = procedures[procedures["complexity"] == "Complex"].reset_index(drop=True)
    for i in un_idx:
        diag_cat = df.at[i, "diagnosis_category"]
        pool = complex_proc[complex_proc["category"] != diag_cat]
        if pool.empty or rng.random() < 0.2:
            pool = complex_proc
        row = pool.iloc[int(rng.integers(0, len(pool)))]
        cost_factor = float(df.at[i, "_cost_index"])
        new_amt = _round_to_100(max(1000.0, row["benchmark_cost"] * cost_factor * float(rng.uniform(0.92, 1.12))))
        los = int(rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10]))
        adm = df.at[i, "admission_date"]
        new_disch = adm + pd.Timedelta(days=los)
        lag = int(np.clip(df.at[i, "submission_lag_days"], 0, 10))
        df.at[i, "procedure_code"] = row["procedure_code"]
        df.at[i, "diagnosis_severity"] = "Mild"
        df.at[i, "claim_amount"] = int(new_amt)
        df.at[i, "los_days"] = los
        df.at[i, "discharge_date"] = new_disch
        df.at[i, "claim_submitted_date"] = new_disch + pd.Timedelta(days=lag)
        df.at[i, "submission_lag_days"] = lag
        df.at[i, "_fraud"] = 1
        df.at[i, "_fraud_type"] = "unnecessary_procedure"
        df.at[i, "_clean_amount"] = int(round(0.20 * new_amt / 100.0) * 100)

    # ---- 3) Phantom billing (doctor not affiliated with the hospital) ----
    # maps reused for the benign non-affiliated (visiting consultant) overlay below
    aff: dict[str, set[str]] = {}
    for d in doctors.itertuples(index=False):
        s = {d.primary_hospital_id}
        if isinstance(d.secondary_hospital_id, str) and d.secondary_hospital_id:
            s.add(d.secondary_hospital_id)
        aff[d.doctor_id] = s
    doc_by_spec = doctors.groupby("specialization")["doctor_id"].apply(list).to_dict()
    all_docs = doctors["doctor_id"].to_numpy()

    clean_idx = df.index[df["_fraud"] == 0].to_numpy()
    n_ph = int(round(PHANTOM_RATE * len(clean_idx)))
    ph_idx = rng.choice(clean_idx, size=n_ph, replace=False)
    for i in ph_idx:
        hid = df.at[i, "hospital_id"]
        spec = proc.at[df.at[i, "procedure_code"], "category"]
        # pick a doctor (ideally of same specialty) who is NOT affiliated with this hospital
        candidates = [d for d in doc_by_spec.get(spec, list(all_docs)) if hid not in aff[d]]
        if not candidates:
            candidates = [d for d in all_docs if hid not in aff[d]]
        df.at[i, "doctor_id"] = str(rng.choice(candidates))
        old_amt = float(df.at[i, "claim_amount"])
        new_amt = int(round(old_amt * float(rng.uniform(1.45, 2.15)) / 100.0) * 100)
        df.at[i, "claim_amount"] = new_amt
        df.at[i, "_fraud"] = 1
        df.at[i, "_fraud_type"] = "phantom_billing"
        df.at[i, "_clean_amount"] = 0

    # ---- 3b) Benign non-affiliated billing: visiting consultants / empanelment master gaps ----
    # These are legitimate claims (normal amount) where the doctor is not on the hospital's
    # affiliation master. They stop "non-affiliated" from being a perfect fraud rule.
    clean_idx = df.index[df["_fraud"] == 0].to_numpy()
    n_visit = int(round(0.018 * len(clean_idx)))
    visit_idx = rng.choice(clean_idx, size=n_visit, replace=False)
    for i in visit_idx:
        hid = df.at[i, "hospital_id"]
        spec = proc.at[df.at[i, "procedure_code"], "category"]
        candidates = [d for d in doc_by_spec.get(spec, list(all_docs)) if hid not in aff[d]]
        if candidates:
            df.at[i, "doctor_id"] = str(rng.choice(candidates))

    # ---- 3c) Benign staged / repeat-session claims (legitimate near-duplicate look-alikes) ----
    # Staged bilateral cataract/LASIK, bilateral stone procedures and thrice-weekly dialysis
    # legitimately produce two similar claims within 3 days. They are NOT fraud.
    repeat_codes = ["PRC036", "PRC032", "PRC031", "PRC037"]
    repeat_pool = df.index[(df["_fraud"] == 0) & (df["procedure_code"].isin(repeat_codes))].to_numpy()
    rep_src = rng.choice(repeat_pool, size=min(150, len(repeat_pool)), replace=False)
    rep_rows = []
    for i in rep_src:
        src = df.loc[i]
        max_shift = (pd.Timestamp(PERIOD_END) - src["admission_date"]).days
        shift = min(int(rng.choice([1, 2, 2, 3])), max_shift)
        if shift < 1:
            continue  # no room left in the observation window for a repeat session
        adm = src["admission_date"] + pd.Timedelta(days=shift)
        disch = src["discharge_date"] + pd.Timedelta(days=shift)
        sub = src["claim_submitted_date"] + pd.Timedelta(days=int(rng.integers(1, 6)))
        amt = int(round(float(src["claim_amount"]) * float(rng.uniform(0.97, 1.03)) / 100.0) * 100)
        rep_rows.append({
            "patient_id": src["patient_id"], "hospital_id": src["hospital_id"], "doctor_id": src["doctor_id"],
            "procedure_code": src["procedure_code"], "diagnosis_category": src["diagnosis_category"],
            "diagnosis_severity": src["diagnosis_severity"], "admission_date": adm, "discharge_date": disch,
            "los_days": int(src["los_days"]), "claim_submitted_date": sub, "claim_amount": amt,
            "submission_lag_days": int((sub - disch).days), "_cost_index": float(src["_cost_index"]),
            "_clean_amount": amt, "_fraud_type": "none", "_fraud": 0, "_ring_id": "",
        })
    if rep_rows:
        df = pd.concat([df, pd.DataFrame(rep_rows)], ignore_index=True)

    # ---- 3d) Benign high-billing visiting consultants (look-alikes for phantom billing) ----
    clean_idx = df.index[df["_fraud"] == 0].to_numpy()
    n_hv = int(round(0.0045 * len(clean_idx)))
    hv_idx = rng.choice(clean_idx, size=n_hv, replace=False)
    for i in hv_idx:
        hid = df.at[i, "hospital_id"]
        spec = proc.at[df.at[i, "procedure_code"], "category"]
        candidates = [d for d in doc_by_spec.get(spec, list(all_docs)) if hid not in aff[d]]
        if not candidates:
            candidates = [d for d in all_docs if hid not in aff[d]]
        df.at[i, "doctor_id"] = str(rng.choice(candidates))
        df.at[i, "claim_amount"] = int(round(float(df.at[i, "claim_amount"]) * float(rng.uniform(1.25, 1.50)) / 100.0) * 100)

    # ---- 3e) Benign complex procedure on mild diagnosis with early discharge ----
    complex_codes = procedures.loc[procedures["complexity"] == "Complex", "procedure_code"].tolist()
    clean_idx = df.index[(df["_fraud"] == 0) & (df["procedure_code"].isin(complex_codes))].to_numpy()
    ed_idx = rng.choice(clean_idx, size=min(110, len(clean_idx)), replace=False)
    for i in ed_idx:
        los = int(rng.choice([0, 1], p=[0.40, 0.60]))
        adm = df.at[i, "admission_date"]
        disch = adm + pd.Timedelta(days=los)
        lag = int(np.clip(df.at[i, "submission_lag_days"], 0, 8))
        df.at[i, "diagnosis_severity"] = "Mild"
        df.at[i, "los_days"] = los
        df.at[i, "discharge_date"] = disch
        df.at[i, "claim_submitted_date"] = disch + pd.Timedelta(days=lag)
        df.at[i, "submission_lag_days"] = lag

    # ---- 4) Collusion-ring claims (new claims at ring doctor-hospital pairs) ----
    ring_new = []
    pt_ids = patients["patient_id"].to_numpy()
    for r in ring_pairs.itertuples(index=False):
        hid, did, cat, ring_id = r.hospital_id, r.doctor_id, r.category, r.ring_id
        pool = procedures[procedures["category"] == cat].reset_index(drop=True)
        # avoid cheap routine diagnostics: weight by benchmark cost
        w = pool["selection_weight"].to_numpy(dtype=float) * np.sqrt(pool["benchmark_cost"].to_numpy(dtype=float) / pool["benchmark_cost"].min())
        w = w / w.sum()
        n_r = RING_CLAIMS_PER_PAIR
        p_pick = rng.choice(len(pool), size=n_r, p=w)
        adm = _sample_admission_dates(rng, n_r, _month_starts(PERIOD_START, PERIOD_END), _month_weights(_month_starts(PERIOD_START, PERIOD_END)))
        cost_factor = float(hosp_unit_cost.loc[hid])
        for k in range(n_r):
            prow = pool.iloc[int(p_pick[k])]
            avg_los = float(prow["avg_los_days"])
            if avg_los >= 2:
                los = max(1, int(round(avg_los * float(rng.uniform(0.45, 0.85)))))
            else:
                los = int(rng.choice([0, 1], p=[0.6, 0.4]))
            disch = adm[k] + np.timedelta64(los, "D")
            lag = int(rng.choice([0, 1, 2, 3, 4, 5, 7, 10], p=[0.2, 0.2, 0.15, 0.12, 0.1, 0.08, 0.08, 0.07]))
            sub = disch + np.timedelta64(lag, "D")
            sev = str(rng.choice(SEVERITY_LEVELS, p=[0.52, 0.42, 0.06]))
            dcat = cat if rng.random() < 0.72 else str(rng.choice([c for c in CATEGORIES if c != cat]))
            clean_amt = float(prow["benchmark_cost"]) * cost_factor * float(rng.lognormal(0.0, 0.08))
            clean_amt = float(_round_to_100(max(1000.0, clean_amt)))
            ring_factor = float(rng.uniform(1.12, 1.30)) if rng.random() < 0.22 else float(rng.uniform(1.35, 1.85))
            claim_amt = int(round(clean_amt * ring_factor / 100.0) * 100)
            ring_new.append({
                "patient_id": str(rng.choice(pt_ids)),
                "hospital_id": hid,
                "doctor_id": did,
                "procedure_code": prow["procedure_code"],
                "diagnosis_category": dcat,
                "diagnosis_severity": sev,
                "admission_date": pd.Timestamp(adm[k]),
                "discharge_date": pd.Timestamp(disch),
                "los_days": los,
                "claim_submitted_date": pd.Timestamp(sub),
                "claim_amount": claim_amt,
                "submission_lag_days": lag,
                "_cost_index": cost_factor,
                "_clean_amount": int(clean_amt),
                "_fraud_type": "collusion_ring",
                "_fraud": 1,
                "_ring_id": ring_id,
            })
    if ring_new:
        df = pd.concat([df, pd.DataFrame(ring_new)], ignore_index=True)

    # ---- 5) Settlement (status / approved / paid) for everything except duplicates ----
    df = _settle_claims(rng, df)

    # ---- 6) Duplicate / near-duplicate resubmissions of clean, paid claims ----
    pool = df.index[(df["_fraud"] == 0) & (df["paid_amount"] > 0)].to_numpy()
    n_dup_target = int(round(DUP_RATE * (len(df) + DUP_RATE * len(df) / (1 - DUP_RATE))))
    dup_src = rng.choice(pool, size=min(n_dup_target, len(pool)), replace=False)
    dup_rows = []
    period_start = pd.Timestamp(PERIOD_START)
    period_end = pd.Timestamp(PERIOD_END)
    for i in dup_src:
        src = df.loc[i]
        shift_days = int(rng.choice([-3, -2, -1, 0, 0, 0, 1, 2, 3]))
        adm = src["admission_date"] + pd.Timedelta(days=shift_days)
        if adm < period_start or adm > period_end:
            shift_days = 0  # never let a shifted clone spill outside the observation window
            adm = src["admission_date"]
        disch = src["discharge_date"] + pd.Timedelta(days=shift_days)
        sub = src["claim_submitted_date"] + pd.Timedelta(days=int(rng.integers(3, 31)))
        amt = int(round(float(src["claim_amount"]) * float(rng.uniform(0.96, 1.05)) / 100.0) * 100)
        dup_rows.append({
            "patient_id": src["patient_id"],
            "hospital_id": src["hospital_id"],
            "doctor_id": src["doctor_id"],
            "procedure_code": src["procedure_code"],
            "diagnosis_category": src["diagnosis_category"],
            "diagnosis_severity": src["diagnosis_severity"],
            "admission_date": adm,
            "discharge_date": disch,
            "los_days": int(src["los_days"]),
            "claim_submitted_date": sub,
            "claim_amount": amt,
            "submission_lag_days": int((sub - disch).days),
            "_cost_index": float(src["_cost_index"]),
            "_clean_amount": 0,
            "_fraud_type": "duplicate",
            "_fraud": 1,
            "_ring_id": "",
        })
    dup_df = pd.DataFrame(dup_rows)
    dup_df = _settle_claims(rng, dup_df)
    df = pd.concat([df, dup_df], ignore_index=True)

    return df


def _settle_claims(rng, df: pd.DataFrame) -> pd.DataFrame:
    """Assign claim status, approved amount and paid amount.

    Paid: full claim. Partially Paid: 55-90% of claim. Under Review / Rejected: nothing paid yet.
    Fraudulent claims are slightly more likely to have been paid (fraud targets payment).
    """
    n = len(df)
    fraud = df["_fraud"].to_numpy() == 1
    u = rng.random(n)
    p_paid = np.where(fraud, 0.88, 0.83)
    p_part = np.where(fraud, 0.07, 0.08)
    p_review = np.where(fraud, 0.03, 0.06)
    status = np.select(
        [u < p_paid, u < p_paid + p_part, u < p_paid + p_part + p_review],
        ["Paid", "Partially Paid", "Under Review"],
        default="Rejected",
    )
    amt = df["claim_amount"].to_numpy(dtype=np.int64)
    part_ratio = rng.uniform(0.55, 0.90, size=n)
    approved = np.where(status == "Paid", amt, np.where(status == "Partially Paid", np.rint(amt * part_ratio / 100.0) * 100, 0)).astype(np.int64)
    paid = np.where((status == "Paid") | (status == "Partially Paid"), approved, 0).astype(np.int64)
    df = df.copy()
    df["claim_status"] = status
    df["approved_amount"] = approved
    df["paid_amount"] = paid
    return df


# ----------------------------------------------------------------------------
# Finalisation
# ----------------------------------------------------------------------------
def finalize(rng, df: pd.DataFrame, hospitals, doctors, procedures, patients) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Order chronologically by submission for realistic claim IDs (do this BEFORE deriving arrays)
    df = df.sort_values(["claim_submitted_date", "admission_date", "patient_id"], kind="mergesort").reset_index(drop=True)
    df["claim_id"] = [f"CLM{100000 + i}" for i in range(1, len(df) + 1)]

    # Leakage = what was actually paid above what should have been paid
    df["_approval_ratio"] = np.where(df["claim_amount"] > 0, df["paid_amount"] / df["claim_amount"], 0.0)
    clean_payable = np.rint(df["_clean_amount"].to_numpy(dtype=float) * df["_approval_ratio"].to_numpy() * 100.0) / 100.0
    leakage = np.where(df["_fraud"] == 1, np.maximum(0.0, df["paid_amount"].to_numpy(dtype=float) - clean_payable), 0.0)
    leakage = np.where(df["paid_amount"].to_numpy() == 0, 0.0, leakage)
    # round leakage to whole rupees and never exceed paid amount
    leakage = np.minimum(np.rint(leakage), df["paid_amount"].to_numpy(dtype=float)).astype(np.int64)

    out_cols = [
        "claim_id", "patient_id", "hospital_id", "doctor_id", "procedure_code",
        "diagnosis_category", "diagnosis_severity", "admission_date", "discharge_date",
        "los_days", "claim_submitted_date", "submission_lag_days", "claim_amount",
        "approved_amount", "paid_amount", "claim_status",
    ]
    claims = df[out_cols].copy()
    for c in ("admission_date", "discharge_date", "claim_submitted_date"):
        claims[c] = claims[c].dt.strftime("%Y-%m-%d")

    truth = pd.DataFrame({
        "claim_id": df["claim_id"],
        "is_fraud": df["_fraud"].astype(int),
        "fraud_type": df["_fraud_type"],
        "ring_id": df["_ring_id"],
        "claim_amount": df["claim_amount"].astype(np.int64),
        "paid_amount": df["paid_amount"].astype(np.int64),
        "should_have_paid": np.minimum(df["paid_amount"].to_numpy(dtype=float), clean_payable).astype(np.int64),
        "leakage_amount": leakage,
    })

    return claims, truth, df


def generate_all(seed: int = SEED) -> dict:
    ensure_dirs()
    rng = np.random.default_rng(seed)
    procedures = build_procedures()
    hospitals = build_hospitals(rng)
    doctors_raw = build_doctors(rng, hospitals)
    doctors_all, ring_info = setup_ring_pairs(rng, hospitals, doctors_raw)
    ring_pairs = ring_info["pairs"]
    ring_map = ring_info["map"]
    patients = build_patients(rng, N_PATIENTS)

    base = build_base_claims(rng, hospitals, doctors_all, procedures, patients, ring_map)
    df = inject_frauds(rng, base, hospitals, procedures, patients, doctors_all, ring_pairs)
    claims, truth, df_full = finalize(rng, df, hospitals, doctors_all, procedures, patients)

    # ---- write ----
    procedures.drop(columns=["selection_weight"]).to_csv(RAW_DIR / "procedures.csv", index=False)
    hospitals.drop(columns=["volume_weight", "cost_index"]).to_csv(RAW_DIR / "hospitals.csv", index=False)
    doctors_all.drop(columns=["volume_factor"]).to_csv(RAW_DIR / "doctors.csv", index=False)
    patients.to_csv(RAW_DIR / "patients.csv", index=False)
    claims.to_csv(RAW_DIR / "claims.csv", index=False)
    truth.to_csv(RAW_DIR / "claim_ground_truth.csv", index=False)
    ring_pairs.to_csv(RAW_DIR / "ground_truth_rings.csv", index=False)

    # ---- summary ----
    fraud = truth[truth["is_fraud"] == 1]
    type_summary = fraud.groupby("fraud_type").agg(
        claims=("claim_id", "count"), leakage=("leakage_amount", "sum"), paid=("paid_amount", "sum")
    ).reset_index()
    summary = {
        "seed": seed,
        "n_claims": int(len(claims)),
        "n_patients": int(len(patients)),
        "n_hospitals": int(len(hospitals)),
        "n_doctors": int(len(doctors_all)),
        "n_procedures": int(len(procedures)),
        "period": [PERIOD_START, PERIOD_END],
        "total_claim_amount": int(claims["claim_amount"].sum()),
        "total_paid_amount": int(truth["paid_amount"].sum()),
        "total_leakage": int(truth["leakage_amount"].sum()),
        "leakage_pct_of_paid": round(float(truth["leakage_amount"].sum() / truth["paid_amount"].sum() * 100), 2),
        "fraud_claims": int(len(fraud)),
        "fraud_rate_pct": round(float(len(fraud) / len(claims) * 100), 2),
        "by_type": type_summary.to_dict("records"),
        "ring_pairs": ring_pairs.to_dict("records"),
    }
    (RAW_DIR / "generation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = generate_all()
    print(json.dumps({k: v for k, v in s.items() if k not in ("by_type", "ring_pairs")}, indent=2))
    print(pd.DataFrame(s["by_type"]).to_string(index=False))
