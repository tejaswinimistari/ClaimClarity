"""ClaimShield - upload real company claims data, map columns and normalise to the canonical schema.

A company export rarely matches the canonical raw tables one-to-one. This module:

1. Reads CSV / TSV (and XLSX when openpyxl is installed) uploads.
2. Detects whether each file is claims, labels, hospitals, doctors, procedures or patients.
3. Auto-maps source columns to canonical fields (with optional manual overrides).
4. Normalises everything into the five canonical raw tables the rest of the pipeline
   consumes, filling missing dimensions or fields with transparent, documented defaults.
5. Builds optional canonical ground-truth labels for labeled uploads.

No hidden truth columns ever enter the claims or dimension tables.
"""
from __future__ import annotations

import difflib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.config import DEFAULT_CONFIRMATION_RATE, DEFAULT_RECOVERY_RATE, OOT_START


class IngestError(ValueError):
    """User-facing upload/ingestion problem."""


MIN_CLAIMS = 20

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------
CLAIMS_COLS = [
    "claim_id", "patient_id", "hospital_id", "doctor_id", "procedure_code", "diagnosis_category",
    "diagnosis_severity", "admission_date", "discharge_date", "los_days", "claim_submitted_date",
    "submission_lag_days", "claim_amount", "approved_amount", "paid_amount", "claim_status",
]
HOSPITALS_COLS = ["hospital_id", "hospital_name", "city", "state", "tier", "bed_count", "accreditation", "network_status"]
DOCTORS_COLS = ["doctor_id", "doctor_name", "specialization", "primary_hospital_id", "secondary_hospital_id", "experience_years"]
PROCEDURES_COLS = ["procedure_code", "procedure_name", "category", "benchmark_cost", "avg_los_days", "complexity"]
PATIENTS_COLS = ["patient_id", "age", "gender", "city", "state", "policy_id", "policy_type", "sum_insured", "policy_start_date"]
LABEL_COLS = ["claim_id", "is_fraud", "fraud_type", "ring_id", "claim_amount", "paid_amount", "should_have_paid", "leakage_amount"]
ROLES = ["claims", "labels", "hospitals", "doctors", "procedures", "patients"]
DIM_ROLES = ["hospitals", "doctors", "procedures", "patients"]

# Canonical field aliases (normalised: lowercase, alphanumeric only)
ALIASES: dict[str, list[str]] = {
    # ---- claims ----
    "claim_id": ["claim_id", "claimid", "claim_number", "claim_no", "claim_ref", "claim_reference", "claim", "clm_id", "claim_key", "claim_code"],
    "patient_id": ["patient_id", "patientid", "patient_ref", "patient_code", "member_id", "member_no", "uhid", "patient", "insured_id", "beneficiary_id"],
    "policy_id": ["policy_id", "policy_no", "policy_number", "policyno", "policy_ref", "member_policy", "policy"],
    "patient_age": ["patient_age", "age", "age_years", "member_age", "age_in_years", "patientage"],
    "gender": ["gender", "sex", "patient_gender", "member_gender"],
    "patient_city": ["patient_city", "member_city", "residence_city", "city_of_residence"],
    "patient_state": ["patient_state", "member_state", "residence_state"],
    "policy_type": ["policy_type", "plan_type", "plantype", "policy_category", "product_type", "policytype"],
    "sum_insured": ["sum_insured", "suminsured", "coverage_amount", "coverage", "policy_sum_insured", "sum_assured", "siuminsured", "insured_amount", "si", "coverage_limit"],
    "policy_start_date": ["policy_start_date", "policy_start", "cover_start_date", "inception_date", "policy_from_date"],
    "hospital_id": ["hospital_id", "hospitalid", "provider_id", "facility_id", "hosp_id", "hospital_code", "provider_code", "hospcode"],
    "hospital_name": ["hospital_name", "hospitalname", "hospital", "provider_name", "facility_name", "provider", "facility", "hospital_label", "nursing_home"],
    "hospital_city": ["hospital_city", "city", "provider_city", "hospitalcity", "city_name", "town"],
    "hospital_state": ["hospital_state", "state", "provider_state", "state_name", "region"],
    "hospital_tier": ["hospital_tier", "tier", "tier_name", "provider_tier", "city_tier", "hospital_class", "hospital_grade"],
    "hospital_bed_count": ["hospital_bed_count", "bed_count", "beds", "bedcount", "bed_capacity", "beds_count"],
    "accreditation": ["accreditation", "accredited", "accreditation_status", "accreditation_type"],
    "network_status": ["network_status", "network", "network_type", "networkstatus", "empanelment", "empaneled", "empanelled", "network_flag", "in_network"],
    "doctor_id": ["doctor_id", "doctorid", "doc_id", "doctor_code", "treating_doctor_id", "physician_id", "doc_code"],
    "doctor_name": ["doctor_name", "doctorname", "doctor", "treating_doctor", "physician_name", "physician", "doctor_label", "surgeon", "surgeon_name"],
    "doctor_specialization": ["doctor_specialization", "specialization", "speciality", "specialty", "doctor_specialty", "doctor_department"],
    "doctor_experience_years": ["doctor_experience_years", "experience_years", "experience", "doctor_experience", "yrs_experience", "years_of_experience"],
    "doctor_primary_hospital_id": ["doctor_primary_hospital_id", "primary_hospital_id"],
    "doctor_secondary_hospital_id": ["doctor_secondary_hospital_id", "secondary_hospital_id"],
    "procedure_code": ["procedure_code", "procedurecode", "procedure_id", "proc_code", "proc_id", "procedure_cd", "cpt_code", "cpt", "hcpcs"],
    "procedure_name": ["procedure_name", "procedurename", "procedure", "procedure_desc", "procedure_description", "procedure_label", "service_name", "treatment_name", "service", "treatment"],
    "procedure_category": ["procedure_category", "category", "procedure_specialty", "service_category", "procedure_group", "procedure_dept"],
    "procedure_complexity": ["procedure_complexity", "complexity", "complexity_level", "procedure_level"],
    "benchmark_cost": ["benchmark_cost", "benchmark", "benchmark_rate", "benchmark_amount", "schedule_rate", "schedule_cost", "reference_rate", "tariff", "tariff_rate", "standard_cost", "package_rate"],
    "avg_los_days": ["avg_los_days", "avg_los", "average_los", "expected_los", "alos", "avg_length_of_stay", "expected_stay", "average_stay"],
    "diagnosis_category": ["diagnosis_category", "diagnosis", "disease_category", "disease", "disease_group", "diagnosis_group", "primary_diagnosis", "diagnosis_type", "ailment", "diagnosis_code", "icd", "icd_code", "icd10", "illness"],
    "diagnosis_severity": ["diagnosis_severity", "severity", "severity_level", "diagnosis_level", "acuity", "condition_severity", "severity_of_illness"],
    "admission_date": ["admission_date", "admissiondate", "admit_date", "admission", "date_of_admission", "admitted_date", "doa", "adm_date", "date_admitted"],
    "discharge_date": ["discharge_date", "dischargedate", "discharge", "date_of_discharge", "discharged_date", "dod", "date_discharged"],
    "los_days": ["los_days", "los", "length_of_stay", "lengthofstay", "stay_days", "days_admitted", "stay"],
    "claim_submitted_date": ["claim_submitted_date", "submitted_date", "submission_date", "claim_date", "submitted_on", "submission", "submit_date", "bill_date", "claimed_date", "filed_date"],
    "submission_lag_days": ["submission_lag_days", "submission_lag", "lag_days", "submission_delay", "claim_lag"],
    "claim_amount": ["claim_amount", "claimamount", "billed_amount", "bill_amount", "claimed_amount", "total_claim_amount", "gross_amount", "claim_cost", "billed", "billing_amount", "claim_value", "total_billed", "charges", "total_amount", "invoice_amount", "net_billed", "claim_amt", "bill_amt", "amount_billed", "billed_amt"],
    "approved_amount": ["approved_amount", "approvedamount", "admissible_amount", "sanctioned_amount", "approved", "admissible", "approved_amt"],
    "paid_amount": ["paid_amount", "paidamount", "settled_amount", "payment_amount", "amount_paid", "paid", "settled", "reimbursement_amount", "settlement_amount", "paid_amt", "settled_amt"],
    "claim_status": ["claim_status", "status", "claim_state", "settlement_status", "adjudication_status", "claim_stage", "payment_status"],
    # ---- labels ----
    "is_fraud": ["is_fraud", "isfraud", "fraud", "fraud_flag", "label", "target", "is_fraudulent", "fraudulent", "y", "class", "is_leakage", "leakage_flag"],
    "fraud_type": ["fraud_type", "fraudtype", "fraud_category", "leakage_type", "fraud_kind", "typology", "type"],
    "ring_id": ["ring_id", "ring", "gang_id", "network_id", "collusion_id", "ring_code"],
    "should_have_paid": ["should_have_paid", "shouldhavepaid", "expected_paid", "correct_amount", "allowed_paid", "legitimate_amount", "right_paid"],
    "leakage_amount": ["leakage_amount", "leakage", "leak", "loss_amount", "leakage_value", "excess_paid", "overpaid_amount"],
    # ---- dimension files ----
    "dim_hospital_id": ["hospital_id", "hospitalid", "provider_id", "facility_id", "hosp_id", "hospital_code", "provider_code", "id", "code"],
    "dim_hospital_name": ["hospital_name", "hospitalname", "hospital", "provider_name", "facility_name", "provider", "facility", "name"],
    "dim_city": ["city", "city_name", "town", "hospital_city", "location"],
    "dim_state": ["state", "state_name", "region", "province"],
    "dim_tier": ["tier", "hospital_tier", "tier_name", "provider_tier", "city_tier", "hospital_class", "hospital_grade"],
    "dim_bed_count": ["bed_count", "beds", "bedcount", "bed_capacity", "beds_count", "number_of_beds"],
    "dim_accreditation": ["accreditation", "accredited", "accreditation_status", "accreditation_type"],
    "dim_network_status": ["network_status", "network", "network_type", "networkstatus", "empanelment", "empaneled", "empanelled", "network_flag", "in_network"],
    "dim_doctor_id": ["doctor_id", "doctorid", "doc_id", "doctor_code", "id", "code"],
    "dim_doctor_name": ["doctor_name", "doctorname", "doctor", "physician_name", "physician", "doctor_label", "surgeon", "name"],
    "dim_specialization": ["specialization", "speciality", "specialty", "doctor_specialization", "department", "doctor_specialty", "qualification"],
    "dim_primary_hospital_id": ["primary_hospital_id", "primary_hospital", "main_hospital_id", "hospital_id", "hospital"],
    "dim_secondary_hospital_id": ["secondary_hospital_id", "secondary_hospital", "alternate_hospital_id", "second_hospital_id"],
    "dim_experience_years": ["experience_years", "experience", "doctor_experience", "yrs_experience", "years_of_experience", "experience_yrs"],
    "dim_procedure_code": ["procedure_code", "procedurecode", "procedure_id", "proc_code", "proc_id", "procedure_cd", "code", "id", "cpt_code", "cpt"],
    "dim_procedure_name": ["procedure_name", "procedurename", "procedure", "procedure_desc", "procedure_description", "service_name", "treatment_name", "name"],
    "dim_category": ["category", "procedure_category", "procedure_specialty", "service_category", "procedure_group", "specialty", "department"],
    "dim_benchmark_cost": ["benchmark_cost", "benchmark", "benchmark_rate", "benchmark_amount", "schedule_rate", "schedule_cost", "reference_rate", "tariff", "tariff_rate", "standard_cost", "package_rate", "rate"],
    "dim_avg_los_days": ["avg_los_days", "avg_los", "average_los", "expected_los", "alos", "avg_length_of_stay", "expected_stay", "los_days"],
    "dim_complexity": ["complexity", "procedure_complexity", "complexity_level", "level"],
    "dim_patient_id": ["patient_id", "patientid", "member_id", "member_no", "uhid", "patient", "insured_id", "beneficiary_id", "id"],
    "dim_age": ["age", "patient_age", "age_years", "member_age", "age_in_years"],
    "dim_gender": ["gender", "sex", "patient_gender"],
    "dim_policy_id": ["policy_id", "policy_no", "policy_number", "policyno", "policy_ref", "policy"],
    "dim_policy_type": ["policy_type", "plan_type", "plantype", "policy_category", "product_type"],
    "dim_sum_insured": ["sum_insured", "suminsured", "coverage_amount", "coverage", "policy_sum_insured", "sum_assured", "insured_amount", "si", "coverage_limit"],
    "dim_policy_start_date": ["policy_start_date", "policy_start", "cover_start_date", "inception_date", "policy_from_date"],
}

DIM_FIELDS = {
    "hospitals": ["hospital_id", "hospital_name", "city", "state", "tier", "bed_count", "accreditation", "network_status"],
    "doctors": ["doctor_id", "doctor_name", "specialization", "primary_hospital_id", "secondary_hospital_id", "experience_years"],
    "procedures": ["procedure_code", "procedure_name", "category", "benchmark_cost", "avg_los_days", "complexity"],
    "patients": ["patient_id", "age", "gender", "city", "state", "policy_id", "policy_type", "sum_insured", "policy_start_date"],
}

CLAIM_FIELDS_ORDER = [
    "claim_id", "patient_id", "policy_id", "patient_age", "gender", "patient_city", "patient_state",
    "policy_type", "sum_insured", "policy_start_date",
    "hospital_id", "hospital_name", "hospital_city", "hospital_state", "hospital_tier", "hospital_bed_count",
    "accreditation", "network_status",
    "doctor_id", "doctor_name", "doctor_specialization", "doctor_experience_years",
    "doctor_primary_hospital_id", "doctor_secondary_hospital_id",
    "procedure_code", "procedure_name", "procedure_category", "procedure_complexity", "benchmark_cost", "avg_los_days",
    "diagnosis_category", "diagnosis_severity", "admission_date", "discharge_date", "los_days",
    "claim_submitted_date", "submission_lag_days", "claim_amount", "approved_amount", "paid_amount", "claim_status",
]
LABEL_FIELDS_ORDER = ["claim_id", "is_fraud", "fraud_type", "ring_id", "leakage_amount", "should_have_paid", "claim_amount", "paid_amount"]


def _alias_lookup(role: str) -> dict[str, list[str]]:
    """Normalised alias strings per field for a role."""
    fields = CLAIM_FIELDS_ORDER + LABEL_FIELDS_ORDER if role == "claims" else DIM_FIELDS.get(role, LABEL_FIELDS_ORDER)
    out: dict[str, list[str]] = {}
    for f in fields:
        seen: list[str] = []
        for a in [f] + ALIASES.get(("dim_" + f) if role in DIM_FIELDS else f, []):
            n = _norm(a)
            if n and n not in seen:
                seen.append(n)
        out[f] = seen
    return out


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def _clean_str(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    s = s.mask(s.str.casefold().isin(["", "nan", "none", "null", "-", "--", "na", "n/a", "n.a.", "<na>", "nil", "not available", "?"]))
    return s


def _to_num(series: pd.Series) -> pd.Series:
    if is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    s = series.astype("string").str.replace(r"[₹$,\s]", "", regex=True)
    s = s.str.replace(r"(?i)(inr|rs\.?|rupees?)", "", regex=True)
    s = s.str.replace(r"(?i)cr$", "e7", regex=True).str.replace(r"(?i)lakh$", "e5", regex=True).str.replace(r"(?i)lac$", "e5", regex=True)
    return pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def _parse_dates(series: pd.Series) -> pd.Series:
    if is_numeric_dtype(series):
        return pd.to_datetime(series, unit="D", origin="1899-12-30", errors="coerce").dt.normalize()
    txt = series.astype("string").str.strip()
    iso = txt.str.match(r"^\d{4}[-/]", na=False)
    dt = pd.to_datetime(txt.where(iso), errors="coerce", format="mixed")
    dt = dt.fillna(pd.to_datetime(txt.where(~iso), errors="coerce", format="mixed", dayfirst=True))
    serial = pd.to_numeric(txt.where(txt.str.fullmatch(r"\d{5}(?:\.0+)?", na=False)), errors="coerce")
    dt = dt.fillna(pd.to_datetime(serial, unit="D", origin="1899-12-30", errors="coerce"))
    bad = dt.isna() & txt.notna()
    if bool(bad.any()):
        alt = pd.to_datetime(txt[bad], errors="coerce", format="mixed", dayfirst=True)
        dt = dt.copy()
        dt.loc[bad] = alt
    return dt.dt.normalize()


# ---------------------------------------------------------------------------
# File reading and role detection
# ---------------------------------------------------------------------------
def read_table(filename: str, data: bytes) -> pd.DataFrame:
    """Read one uploaded CSV / TSV / XLSX file into a DataFrame with clean headers."""
    name = str(filename or "upload.csv")
    ext = Path(name).suffix.lower()
    if not data:
        raise IngestError(f"File '{name}' is empty.")
    bio = io.BytesIO(data)
    try:
        if ext in (".xlsx", ".xlsm", ".xls"):
            try:
                df = pd.read_excel(bio, dtype="string", keep_default_na=False)
            except ImportError as exc:
                raise IngestError(f"Reading '{name}' requires the optional package 'openpyxl' (pip install openpyxl). "
                                  "Alternatively upload the file as CSV or TSV.") from exc
        elif ext in (".tsv", ".tab"):
            df = _read_delimited(data, "\t")
        else:
            df = _read_delimited(data, None)
    except IngestError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise IngestError(f"Could not read '{name}': {exc}") from exc
    if df is None or df.empty or len(df.columns) == 0:
        raise IngestError(f"File '{name}' has no data rows.")
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(c).replace("\ufeff", "")).strip() for c in df.columns]
    # Drop fully empty rows/columns
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    return df


def _read_delimited(data: bytes, sep: str | None) -> pd.DataFrame:
    last_exc: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            if sep is None:
                first = next((ln for ln in text.splitlines() if ln.strip()), "")
                cand = [d for d in [",", "\t", ";", "|"] if d in first]
                use_sep = max(cand, key=first.count) if cand else ","
            else:
                use_sep = sep
            return pd.read_csv(io.StringIO(text), sep=use_sep, engine="python", skip_blank_lines=True,
                               dtype="string", keep_default_na=False, on_bad_lines="error")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise IngestError(f"Could not parse delimited file: {last_exc}")


_LABEL_HINTS = ("isfraud", "fraudtype", "fraudflag", "fraudulent", "leakageamount", "shouldhavepaid", "groundtruth", "ringid")
_FILENAME_HINTS = {
    "claims": ("claim", "claims", "book", "export", "admission", "billing", "invoice", "data"),
    "labels": ("label", "truth", "target", "fraud", "ground", "outcome"),
    "hospitals": ("hospital", "provider", "facility", "network"),
    "doctors": ("doctor", "doctors", "physician", "treating", "practitioner"),
    "procedures": ("procedure", "procedures", "tariff", "cpt", "schedule", "service_master"),
    "patients": ("patient", "patients", "member", "policyholder", "enrol", "customer"),
}


def detect_role(filename: str, df: pd.DataFrame) -> str:
    """Guess the canonical role of an uploaded file from its name and columns."""
    ncols = {_norm(c) for c in df.columns}
    fn = _norm(Path(str(filename or "")).stem)
    scores = {r: 0.0 for r in ROLES}

    # Column signatures
    if ncols & {"isfraud", "isfraudulent", "fraudtype", "fraudflag", "leakageamount", "shouldhavepaid", "groundtruth", "label", "target"}:
        scores["labels"] += 6
    has_amount = bool(ncols & {_norm(a) for a in ALIASES["claim_amount"]})
    has_date = bool(ncols & {_norm(a) for a in ALIASES["admission_date"] + ALIASES["claim_submitted_date"] + ALIASES["discharge_date"]})
    if has_amount and has_date:
        scores["claims"] += 5
    if ncols & {_norm(a) for a in ("claim_id", "claim_number", "claim_no", "claimid")}:
        scores["claims"] += 1
    if ncols & {_norm(a) for a in ("tier", "hospital_tier", "bed_count", "network_status", "accreditation")}:
        scores["hospitals"] += 3
    if ncols & {_norm(a) for a in ("specialization", "speciality", "experience_years", "primary_hospital_id")}:
        scores["doctors"] += 4
    if ncols & {_norm(a) for a in ("benchmark_cost", "avg_los_days", "complexity", "benchmark_rate", "schedule_rate", "tariff")}:
        scores["procedures"] += 4
    if ncols & {_norm(a) for a in ("age", "gender", "sum_insured", "policy_type", "policy_start_date")}:
        scores["patients"] += 3
    if ncols & {_norm(a) for a in ("hospital_name", "provider_name")} and "claims" in scores and scores["claims"] > 0:
        # claims carrying descriptive columns still belong to claims
        pass

    # Filename hints
    for role, hints in _FILENAME_HINTS.items():
        for h in hints:
            if h in fn:
                scores[role] += 3 if h in ("claim", "claims") and role == "claims" else 2
                break

    # Strong claims signature wins over label-like filenames or extra label columns
    if has_amount and has_date and (ncols & {_norm(a) for a in ALIASES["claim_id"]}):
        return "claims"

    # A label file with only a label/truth filename and claim id should not be classified as patients
    if "label" in fn or "truth" in fn or "target" in fn or "fraud" in fn:
        scores["labels"] += 2
    if scores["labels"] >= 5 and not (has_amount and has_date and scores["claims"] >= 5 and "label" not in fn and "truth" not in fn):
        if scores["labels"] >= scores["claims"] or "label" in fn or "truth" in fn:
            return "labels"
    order = ["claims", "hospitals", "doctors", "procedures", "patients", "labels"]
    best = max(order, key=lambda r: (scores[r], -order.index(r)))
    return best if scores[best] >= 3 else "unknown"


def _file_info(filename: str, df: pd.DataFrame) -> dict:
    return {"name": str(filename), "rows": int(len(df)), "columns": int(len(df.columns))}


@dataclass
class LoadedUpload:
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    labels_frame: pd.DataFrame | None = None
    files_info: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_upload(files: list[tuple[str, bytes]]) -> LoadedUpload:
    """Read and classify uploaded files; merge multiple files of the same table role."""
    if not files:
        raise IngestError("Upload at least one CSV/TSV file with claims data.")
    loaded = LoadedUpload()
    per_role: dict[str, list[pd.DataFrame]] = {}
    label_frames: list[pd.DataFrame] = []
    for filename, data in files:
        df = read_table(filename, data)
        role = detect_role(filename, df)
        from src import complaints
        if complaints.matches(df):
            role = "complaints"
            df = df.rename(columns={v: k for k, v in complaints.columns(df).items()})
        elif len(files) == 1:
            role = "claims"
        loaded.files_info.append({**_file_info(filename, df), "role": role})
        if role == "unknown":
            loaded.warnings.append(f"File '{filename}' was not recognised as claims, labels or a reference table; it was ignored.")
            continue
        if role == "labels":
            df = df.copy()
            df["__source_file"] = str(filename)
            label_frames.append(df)
        else:
            per_role.setdefault(role, []).append(df)
    for role, frames in per_role.items():
        # Align columns across multiple uploads of the same role
        merged = pd.concat(frames, ignore_index=True, sort=False) if len(frames) > 1 else frames[0]
        loaded.frames[role] = merged.reset_index(drop=True)
    if label_frames:
        loaded.labels_frame = pd.concat(label_frames, ignore_index=True, sort=False) if len(label_frames) > 1 else label_frames[0]
    if "complaints" in loaded.frames:
        if any(info["role"] != "complaints" for info in loaded.files_info):
            raise IngestError("Upload complaints and medical claims as separate datasets.")
        return loaded
    if "claims" not in loaded.frames:
        raise IngestError("No claims table found. Upload a claims CSV containing billed amounts and an admission (or claim) date.")
    return loaded


# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------
def _is_truth_like(col: str) -> bool:
    n = _norm(col)
    if any(k in n for k in ("fraud", "leakage", "shouldhavepaid", "truth", "ringid")):
        return True
    return n in ("label", "target", "class", "y", "isfraudulent", "fraudulent")


def auto_mapping(df: pd.DataFrame, role: str, overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    """Map canonical fields to source columns using fuzzy alias matching; returns field -> column name ('' if none)."""
    fields = (
        [f for f in CLAIM_FIELDS_ORDER + LABEL_FIELDS_ORDER if f not in ("claim_amount", "paid_amount") or f in ("claim_amount", "paid_amount")]
        if role == "claims" else DIM_FIELDS.get(role, [f for f in LABEL_FIELDS_ORDER if f in ("claim_id", "is_fraud", "fraud_type", "ring_id", "leakage_amount", "should_have_paid")])
    )
    if role == "claims":
        fields = CLAIM_FIELDS_ORDER + [f for f in LABEL_FIELDS_ORDER if f in ("is_fraud", "fraud_type", "ring_id", "leakage_amount", "should_have_paid")]
    aliases = _alias_lookup("claims" if role == "claims" else ("labels" if role == "labels" else "claims"))
    # For dimension roles, fields use their own canonical names; get aliases for them
    if role in DIM_FIELDS:
        aliases = {f: list(dict.fromkeys([_norm(f)] + [_norm(a) for a in ALIASES.get("dim_" + f, [])])) for f in DIM_FIELDS[role]}
    elif role == "labels":
        aliases = {f: list(dict.fromkeys([_norm(f)] + [_norm(a) for a in ALIASES.get(f, [])])) for f in LABEL_FIELDS_ORDER}
    else:
        aliases = {f: list(dict.fromkeys([_norm(f)] + [_norm(a) for a in ALIASES.get(f, [])])) for f in fields}

    cols = [str(c) for c in df.columns if not str(c).startswith("__")]
    norm_cols = {c: _norm(c) for c in cols}
    used: set[str] = set()
    mapping: dict[str, str] = {}
    over = overrides or {}

    # 1) explicit manual overrides win
    for f in fields:
        ov = over.get(f)
        if ov and ov in df.columns:
            mapping[f] = ov
            used.add(ov)

    # 2) greedy best-score auto assignment
    scored: list[tuple[float, int, int, str, str]] = []
    for fi, f in enumerate(fields):
        if f in mapping:
            continue
        for ci, c in enumerate(cols):
            if c in used:
                continue
            nc = norm_cols[c]
            if nc == "":
                continue
            if role == "claims" and _is_truth_like(c) and f not in ("is_fraud", "fraud_type", "ring_id", "leakage_amount", "should_have_paid"):
                continue
            if role == "labels" and f == "claim_id" and nc in {"isfraud", "label", "target"}:
                continue
            best = 0.0
            for ai, a in enumerate(aliases.get(f, [])):
                if nc == a:
                    best = max(best, 110.0 - ai * 0.5)
                elif len(a) >= 4 and (a in nc or nc in a):
                    ratio = min(len(a), len(nc)) / max(len(a), len(nc))
                    if ratio >= 0.55:
                        best = max(best, 72.0 + 20.0 * ratio - ai * 0.3)
            if best < 80.0:
                sim = difflib.SequenceMatcher(None, nc, _norm(f)).ratio()
                if sim >= 0.86:
                    best = max(best, 78.0 * sim)
            if best >= 74.0:
                scored.append((best, fi, ci, f, c))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    for score, fi, ci, f, c in scored:
        if f in mapping or c in used:
            continue
        mapping[f] = c
        used.add(c)
    return {f: mapping.get(f, "") for f in fields}


def _mapped(raw: pd.DataFrame, role: str, overrides: dict[str, str | None] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    mapping = auto_mapping(raw, role, overrides)
    out = pd.DataFrame(index=raw.index)
    for field, src in mapping.items():
        out[field] = raw[src].reset_index(drop=True) if src else pd.NA
    return out, mapping


# ---------------------------------------------------------------------------
# Value cleaners
# ---------------------------------------------------------------------------
_SEVERITY = {"mild": "Mild", "mildly": "Mild", "low": "Mild", "minor": "Mild", "minimal": "Mild", "grade1": "Mild", "level1": "Mild",
             "moderate": "Moderate", "medium": "Moderate", "intermediate": "Moderate", "grade2": "Moderate", "level2": "Moderate",
             "severe": "Severe", "high": "Severe", "critical": "Severe", "major": "Severe", "extreme": "Severe", "grade3": "Severe", "level3": "Severe"}
_COMPLEXITY = {"routine": "Routine", "low": "Routine", "simple": "Routine", "minor": "Routine", "daycare": "Routine", "basic": "Routine",
               "moderate": "Moderate", "medium": "Moderate", "intermediate": "Moderate", "standard": "Moderate",
               "complex": "Complex", "high": "Complex", "major": "Complex", "advanced": "Complex", "tertiary": "Complex", "critical": "Complex"}
_POLICY = {"retail": "Retail", "individual": "Retail", "indiv": "Retail", "family": "Retail", "floater": "Retail", "personal": "Retail", "standard": "Retail",
           "group": "Group", "corporate": "Group", "employer": "Group", "company": "Group", "employee": "Group",
           "government": "Government", "govt": "Government", "scheme": "Government", "public": "Government", "ayushman": "Government", "social": "Government"}
_NETWORK = {"network": "Network", "innetwork": "Network", "empanelled": "Network", "empaneled": "Network", "empanelment": "Network", "yes": "Network", "y": "Network", "true": "Network", "1": "Network",
            "nonnetwork": "Non-Network", "outofnetwork": "Non-Network", "nonempanelled": "Non-Network", "nonempaneled": "Non-Network", "no": "Non-Network", "n": "Non-Network", "false": "Non-Network", "0": "Non-Network"}
_GENDER = {"m": "Male", "male": "Male", "man": "Male", "boy": "Male", "f": "Female", "female": "Female", "woman": "Female", "girl": "Female",
           "o": "Other", "other": "Other", "trans": "Other", "transgender": "Other", "nonbinary": "Other", "unknown": "Other"}
_STATUS = {"paid": "Paid", "settled": "Paid", "approved": "Paid", "complete": "Paid", "completed": "Paid", "closed": "Paid", "discharged": "Paid",
           "partiallypaid": "Partially Paid", "partial": "Partially Paid", "partpaid": "Partially Paid", "partially": "Partially Paid", "part payment": "Partially Paid",
           "rejected": "Rejected", "denied": "Rejected", "declined": "Rejected", "repudiated": "Rejected", "dishonoured": "Rejected",
           "underreview": "Under Review", "review": "Under Review", "pending": "Under Review", "open": "Under Review", "submitted": "Under Review",
           "processing": "Under Review", "inprocess": "Under Review", "underprocess": "Under Review", "new": "Under Review", "claimed": "Under Review"}


def _canon_choice(series: pd.Series, mapping: dict[str, str], default: str, substring_rules: list[tuple[tuple[str, ...], str]] | None = None) -> pd.Series:
    s = series.astype("object").where(series.notna(), "").astype(str)
    out = []
    for val in s.tolist():
        v = _norm(val)
        picked = None
        if v:
            if v in mapping:
                picked = mapping[v]
            else:
                for keys, mapped in (substring_rules or []):
                    if any(k in v for k in keys):
                        picked = mapped
                        break
        out.append(picked if picked is not None else default)
    return pd.Series(out, index=series.index, dtype="object")


def _canon_tier(series: pd.Series) -> pd.Series:
    s = series.astype("object").where(series.notna(), "").astype(str)
    out = []
    for val in s.tolist():
        v = _norm(val)
        if not v:
            out.append("Tier-2")
        elif "tier1" in v or "metro" in v or "tieri" in v or v in ("1", "t1", "first"):
            out.append("Tier-1 Metro")
        elif "tier3" in v or v in ("3", "t3", "third", "rural", "district"):
            out.append("Tier-3")
        elif "tier2" in v or v in ("2", "t2", "second", "urban"):
            out.append("Tier-2")
        else:
            m = re.search(r"[123]", v)
            out.append({"1": "Tier-1 Metro", "2": "Tier-2", "3": "Tier-3"}.get(m.group(0), "Tier-2") if m else "Tier-2")
    return pd.Series(out, index=series.index, dtype="object")


def _yes_no_truth(series: pd.Series) -> pd.Series:
    n = _clean_str(series).str.lower().fillna("")
    yes = {"1", "true", "yes", "y", "t", "fraud", "fraudulent", "leakage", "bad", "positive", "pos"}
    no = {"0", "false", "no", "n", "f", "clean", "legit", "legitimate", "good", "negative", "neg", "non-fraud", "not fraud"}
    out = []
    for v in n:
        if v in yes:
            out.append(1)
        elif v in no:
            out.append(0)
        else:
            try:
                out.append(float(v) if float(v) in (0, 1) else np.nan)
            except Exception:  # noqa: BLE001
                out.append(np.nan)
    return pd.Series(out, index=series.index, dtype="float")


def _pick_col(df: pd.DataFrame, col: str | None, default=None) -> pd.Series:
    if col and col in df.columns:
        return df[col].reset_index(drop=True)
    return pd.Series([default] * len(df), index=range(len(df)))


# ---------------------------------------------------------------------------
# Normalisation to canonical raw tables
# ---------------------------------------------------------------------------
def _prepare_claims(raw: pd.DataFrame, overrides: dict | None, warnings: list[str]):
    m, mapping = _mapped(raw, "claims", overrides)
    n = len(m)
    c = pd.DataFrame(index=range(n))
    c["claim_id"] = _clean_str(_pick_col(m, "claim_id"))
    c["patient_id"] = _clean_str(_pick_col(m, "patient_id"))
    c["policy_id"] = _clean_str(_pick_col(m, "policy_id"))
    c["patient_age"] = _to_num(_pick_col(m, "patient_age"))
    c["gender"] = _clean_str(_pick_col(m, "gender"))
    c["patient_city"] = _clean_str(_pick_col(m, "patient_city"))
    c["patient_state"] = _clean_str(_pick_col(m, "patient_state"))
    c["policy_type"] = _clean_str(_pick_col(m, "policy_type"))
    c["sum_insured"] = _to_num(_pick_col(m, "sum_insured"))
    c["policy_start_date"] = _pick_col(m, "policy_start_date")
    c["hospital_id"] = _clean_str(_pick_col(m, "hospital_id"))
    c["hospital_name"] = _clean_str(_pick_col(m, "hospital_name"))
    c["hospital_city"] = _clean_str(_pick_col(m, "hospital_city"))
    c["hospital_state"] = _clean_str(_pick_col(m, "hospital_state"))
    c["hospital_tier"] = _clean_str(_pick_col(m, "hospital_tier"))
    c["hospital_bed_count"] = _to_num(_pick_col(m, "hospital_bed_count"))
    c["accreditation"] = _clean_str(_pick_col(m, "accreditation"))
    c["network_status"] = _clean_str(_pick_col(m, "network_status"))
    c["doctor_id"] = _clean_str(_pick_col(m, "doctor_id"))
    c["doctor_name"] = _clean_str(_pick_col(m, "doctor_name"))
    c["doctor_specialization"] = _clean_str(_pick_col(m, "doctor_specialization"))
    c["doctor_experience_years"] = _to_num(_pick_col(m, "doctor_experience_years"))
    c["doctor_primary_hospital_id"] = _clean_str(_pick_col(m, "doctor_primary_hospital_id"))
    c["doctor_secondary_hospital_id"] = _clean_str(_pick_col(m, "doctor_secondary_hospital_id"))
    c["procedure_code"] = _clean_str(_pick_col(m, "procedure_code"))
    c["procedure_name"] = _clean_str(_pick_col(m, "procedure_name"))
    c["procedure_category"] = _clean_str(_pick_col(m, "procedure_category"))
    c["procedure_complexity"] = _clean_str(_pick_col(m, "procedure_complexity"))
    c["benchmark_cost"] = _to_num(_pick_col(m, "benchmark_cost"))
    c["avg_los_days"] = _to_num(_pick_col(m, "avg_los_days"))
    c["diagnosis_category"] = _clean_str(_pick_col(m, "diagnosis_category"))
    c["diagnosis_severity"] = _clean_str(_pick_col(m, "diagnosis_severity"))
    c["admission_raw"] = _pick_col(m, "admission_date")
    c["discharge_raw"] = _pick_col(m, "discharge_date")
    c["los_raw"] = _to_num(_pick_col(m, "los_days"))
    c["submitted_raw"] = _pick_col(m, "claim_submitted_date")
    c["lag_raw"] = _to_num(_pick_col(m, "submission_lag_days"))
    c["claim_amount"] = _to_num(_pick_col(m, "claim_amount"))
    c["approved_amount"] = _to_num(_pick_col(m, "approved_amount"))
    c["paid_amount"] = _to_num(_pick_col(m, "paid_amount"))
    c["claim_status_raw"] = _clean_str(_pick_col(m, "claim_status"))

    # ---- required fields ----
    if not mapping.get("claim_amount"):
        raise IngestError("No claim amount column was found. Map a billed/claim amount column to continue.")
    adm = _parse_dates(c["admission_raw"])
    if not mapping.get("admission_date"):
        # allow a claims file that only has a submission date: use that as admission date
        if mapping.get("claim_submitted_date"):
            adm = _parse_dates(c["submitted_raw"])
            warnings.append("No admission date column found; claim submitted date was used as the admission date.")
        else:
            raise IngestError("No admission date column was found. Map an admission date (or at least a claim date) column to continue.")
    fallback = _parse_dates(c["submitted_raw"])
    repaired = adm.isna() & fallback.notna()
    adm = adm.fillna(fallback)
    c["admission_dt"] = adm
    c["_row"] = np.arange(n) + 2
    invalid_amt = ~c.claim_amount.round().between(1, 10**15)
    valid = adm.notna() & ~invalid_amt
    excluded = pd.DataFrame({"Input row": c.loc[~valid, "_row"],
                             "Reason": np.where(invalid_amt[~valid], "Missing or invalid billed amount", "No usable date")})
    quality = {"input_rows": n, "excluded": len(excluded),
               "missing": {col: int(_clean_str(raw[col]).isna().sum()) for col in raw.columns},
               "Submission date used for admission": int((repaired & valid).sum()) if mapping.get("admission_date") else int(valid.sum())}
    n_bad = int((~valid).sum())
    if n_bad:
        warnings.append(f"{n_bad} row(s) were dropped because the admission date was invalid or the claim amount was missing/non-positive.")
    c = c.loc[valid].reset_index(drop=True)
    if len(c) == 0:
        raise IngestError("No usable claims remain after cleaning dates and amounts.")
    if len(c) < MIN_CLAIMS:
        raise IngestError(f"Only {len(c)} usable claim rows were found; at least {MIN_CLAIMS} are required to train and benchmark the model.")

    # ---- claim_id ----
    cid = c["claim_id"].astype("string")
    missing = cid.isna()
    base = 100000
    used = set(cid.dropna())
    for i in np.where(missing.to_numpy())[0]:
        while f"CLM{base + i:06d}" in used:
            base += 1
        cid.iloc[i] = f"CLM{base + i:06d}"
    dup_mask = cid.duplicated(keep="first")
    if bool(dup_mask.any()):
        excluded = pd.concat([excluded, pd.DataFrame({"Input row": c.loc[dup_mask, "_row"], "Reason": "Repeated claim ID"})], ignore_index=True)
        warnings.append(f"{int(dup_mask.sum())} duplicate claim_id row(s) were removed (kept the first occurrence).")
        keep = ~dup_mask
        c = c.loc[keep].reset_index(drop=True)
        cid = pd.Series(cid[keep].to_numpy(), index=c.index, dtype="string")
        if len(c) < MIN_CLAIMS:
            raise IngestError(f"After removing duplicate claim IDs, at least {MIN_CLAIMS} distinct claims are required.")
    quality.update(clean_rows=len(c), duplicates=int(dup_mask.sum()))
    quality["Generated claim IDs"] = int(missing.sum())
    c["claim_id"] = cid.astype(str)
    c["claim_amount"] = c["claim_amount"].round(0).astype("int64")

    # ---- patient id derivation ----
    pid = c["patient_id"].copy()
    if pid.isna().any():
        fallback = c.loc[pid.isna(), "policy_id"]
        pid.loc[pid.isna()] = fallback
    if pid.isna().any():
        idxs = np.where(pid.isna().to_numpy())[0]
        taken = set(pid.dropna())
        for i in idxs:
            value = f"PAT{i + 1:06d}"
            while value in taken:
                value += "_"
            pid.iloc[i] = value
        warnings.append("No patient identifier was provided for some rows; synthetic patient IDs were assigned per claim.")
    c["patient_id"] = pid.astype(str)

    # ---- dates & length of stay ----
    adm = c["admission_dt"]
    dis = _parse_dates(c["discharge_raw"])
    los_given = c["los_raw"].where(c["los_raw"].between(0, 36500))
    quality["Discharge dates derived or corrected"] = int((dis.isna() | (dis < adm)).sum())
    los_from_dates = (dis - adm).dt.days
    use_los = los_given.where(los_given.notna(), los_from_dates)
    use_los = use_los.where(use_los.notna(), 1.0).clip(lower=0)
    dis = dis.where(dis.notna(), adm + pd.to_timedelta(use_los.round(0), unit="D"))
    bad_dis = dis < adm
    if bool(bad_dis.any()):
        dis = dis.where(~bad_dis, adm)
    c["admission_date"] = adm.dt.strftime("%Y-%m-%d")
    c["discharge_date"] = dis.dt.strftime("%Y-%m-%d")
    c["los_days"] = np.maximum((dis - adm).dt.days.to_numpy(), 0).astype(int)

    sub = _parse_dates(c["submitted_raw"])
    lag_given = c["lag_raw"].where(c["lag_raw"].between(0, 36500))
    if sub.isna().any():
        # Use a provided lag when the submission date is missing, otherwise submit on discharge day
        lag_for_fill = lag_given.where(lag_given.notna(), 0.0).clip(lower=0)
        sub = sub.where(sub.notna(), dis + pd.to_timedelta(lag_for_fill.round(0), unit="D"))
    if (sub < adm).any():
        sub = sub.where(sub >= adm, dis)
    c["claim_submitted_date"] = sub.dt.strftime("%Y-%m-%d")
    c["submission_lag_days"] = np.maximum((sub - dis).dt.days.to_numpy(), 0).astype(int)

    # ---- status & amounts ----
    c["claim_status"] = _canon_choice(c["claim_status_raw"].fillna(""), _STATUS, "Unknown")
    paid = c["paid_amount"].where(c.paid_amount.between(0, 10**15))
    quality["Missing or invalid payments"] = int(paid.isna().sum())
    if paid.isna().any():
        warnings.append(f"{paid.isna().sum()} unknown payments contribute zero to reported paid totals.")
    paid = paid.fillna(0).round().astype("int64")
    approved = c["approved_amount"].where(c.approved_amount.between(0, 10**15)).fillna(paid).round().astype("int64")
    c["approved_amount"] = approved
    c["paid_amount"] = paid

    # ---- diagnosis & procedure fallbacks (IDs / dimensions resolved later) ----
    c["diagnosis_severity"] = _canon_choice(c["diagnosis_severity"].fillna(""), _SEVERITY, "Moderate",
                                             [(("sever", "crit", "extreme", "major"), "Severe"), (("mild", "low", "minor", "minimal"), "Mild")])
    return c, mapping, quality, excluded


def _clean_id(series: pd.Series) -> pd.Series:
    s = _clean_str(series)
    return s.astype("string")


def _resolve_master(
    claims: pd.DataFrame,
    id_col: str,
    name_col: str,
    dim: pd.DataFrame | None,
    dim_id: str,
    dim_name: str,
    prefix: str,
    warnings: list[str],
    label: str,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Resolve entity IDs for claims from IDs / names / dimension lookups; returns master, claim ids, mapping."""
    source_dim = dim
    dim = dim.copy() if dim is not None and len(dim) else pd.DataFrame()
    used: set[str] = set()
    name_to_id: dict[str, str] = {}

    if len(dim):
        did = _clean_id(dim[dim_id]) if dim_id in dim.columns else pd.Series([pd.NA] * len(dim), dtype="string")
        dnm = _clean_str(dim[dim_name]) if dim_name in dim.columns else pd.Series([pd.NA] * len(dim), dtype="string")
        did = did.reset_index(drop=True)
        dnm = dnm.reset_index(drop=True)
        used = {str(x) for x in did.dropna().tolist()}
        # generate ids for dimension rows that only carry a name
        need_dim_id = did.isna() & dnm.notna()
        if bool(need_dim_id.any()):
            assigned: dict[str, str] = {}
            for idx in did.index[need_dim_id]:
                nm = str(dnm.loc[idx])
                key = _norm(nm)
                if key not in assigned:
                    i = 1
                    while f"{prefix}{i:03d}" in used:
                        i += 1
                    gid = f"{prefix}{i:03d}"
                    used.add(gid)
                    assigned[key] = gid
                did.loc[idx] = assigned[key]
            source_dim[dim_id] = did.to_numpy()
        dim = dim.reset_index(drop=True)
        dim["id"] = did.astype(str)
        dim["name"] = dnm
        dim = dim[dim["id"] != "<NA>"].copy()
        # prefer rows that actually carry a name when the same id repeats
        dim["__has_name"] = dim["name"].notna().astype(int)
        dim = (dim.sort_values("__has_name", ascending=False)
                  .drop_duplicates("id", keep="first")
                  .drop(columns=["__has_name"])
                  .reset_index(drop=True))
        for idv, nm in zip(dim["id"].tolist(), dim["name"].tolist()):
            if pd.notna(nm) and _norm(nm):
                name_to_id.setdefault(_norm(nm), str(idv))
    else:
        dim = pd.DataFrame(columns=["id", "name"])

    n = len(claims)
    cid = _clean_id(claims[id_col]) if id_col in claims.columns else pd.Series([pd.NA] * n, dtype="string")
    cname = _clean_str(claims[name_col]) if name_col in claims.columns else pd.Series([pd.NA] * n, dtype="string")
    cid = cid.reset_index(drop=True).astype("string")
    cname = cname.reset_index(drop=True)

    # 1) id missing, name present -> resolve from the dimension or generate a stable id
    need_id = cid.isna() & cname.notna()
    if bool(need_id.any()):
        for idx in cid.index[need_id]:
            nm = str(cname.loc[idx])
            key = _norm(nm)
            gid = name_to_id.get(key)
            if not gid:
                i = 1
                while f"{prefix}{i:03d}" in used:
                    i += 1
                gid = f"{prefix}{i:03d}"
                used.add(gid)
                name_to_id[key] = gid
            cid.loc[idx] = gid

    # 2) name missing, id present -> fill from the dimension when known
    if len(dim):
        id_to_name = {str(idv): nm for idv, nm in zip(dim["id"].tolist(), dim["name"].tolist()) if pd.notna(nm)}
        fill_name = cname.isna() & cid.notna()
        if bool(fill_name.any()):
            cname.loc[fill_name] = cid.loc[fill_name].astype(str).map(id_to_name)

    # 3) both missing -> one explicit "unknown" bucket
    both_missing = cid.isna() & cname.isna()
    if bool(both_missing.any()):
        unk = f"{prefix}000"
        used.add(unk)
        cid.loc[both_missing] = unk
        cname.loc[both_missing] = f"Unknown {label.title()}"
        warnings.append(f"{int(both_missing.sum())} claim(s) had no {label} information; they were grouped under 'Unknown {label.title()}'.")

    cid = cid.astype(str)
    cname = cname.astype("object")
    cname = cname.where(cname.notna(), cid)
    cname = cname.fillna(cid).astype(str)

    claim_names = (pd.DataFrame({"id": cid.to_numpy(), "nm": cname.to_numpy()})
                   .drop_duplicates("id").set_index("id")["nm"].to_dict())

    master = dim.copy()
    if len(master):
        master["id"] = master["id"].astype(str)
        master["name"] = master["name"].astype("object")
    dim_ids = set(master["id"].tolist()) if len(master) else set()
    extra_ids = [i for i in pd.unique(cid.to_numpy()) if i not in dim_ids]
    if extra_ids:
        add = pd.DataFrame({"id": extra_ids, "name": [claim_names.get(i, i) for i in extra_ids]})
        for col in master.columns:
            if col not in add.columns:
                add[col] = np.nan
        add = add[master.columns] if len(master) else add
        master = pd.concat([master, add], ignore_index=True)
    if not len(master):
        master = pd.DataFrame({"id": pd.Series(dtype="object"), "name": pd.Series(dtype="object")})
    if "name" not in master.columns:
        master["name"] = pd.NA
    master["name"] = master["name"].astype("object")
    missing_master_name = master["name"].isna()
    if bool(missing_master_name.any()):
        master.loc[missing_master_name, "name"] = master.loc[missing_master_name, "id"].map(claim_names)
    master["name"] = master["name"].fillna(master["id"].astype(str)).astype(str)
    master["id"] = master["id"].astype(str)
    master = master.drop_duplicates("id", keep="first").reset_index(drop=True)
    return master, cid.reset_index(drop=True), {"name_col": name_col, "dim_name_col": dim_name}


def _merge_attr(claims: pd.DataFrame, master: pd.DataFrame, dim: pd.DataFrame, dim_id_src: str | None, key: str, target: str, fallback):
    """Pick dimension attribute: dim file (>0 when numeric) then claim-level value, then fallback."""
    claim_vals = claims[key] if key in claims.columns else pd.Series([pd.NA] * len(claims))
    dim_map = {}
    src_col = None
    if dim is not None and len(dim):
        names = list(dim.columns)
        if key in names:
            src_col = key
        elif target in names:
            src_col = target
    if dim is not None and len(dim) and src_col and len(dim):
        # match by dim id column
        did = dim_id_src or dim.columns[0]
        if did in dim.columns:
            dim_map = dim.drop_duplicates(did).set_index(did)[src_col].to_dict()
    mapped = claims[target].map(lambda x: None) if target in claims.columns else None
    return claim_vals, dim_map, src_col


def _num_attr_by_id(claims: pd.DataFrame, cid: pd.Series, claim_vals: pd.Series, dim: pd.DataFrame | None, dim_id: str, dim_col: str, default: float, warnings: list[str], label: str, min_val: float | None = None) -> pd.Series:
    vals = _to_num(claim_vals.astype("object")) if len(claim_vals) else pd.Series([], dtype=float)
    vals.index = claims.index
    if dim is not None and len(dim) and dim_col in dim.columns and dim_id in dim.columns:
        did = _clean_id(dim[dim_id])
        dv = _to_num(dim[dim_col])
        if min_val is not None:
            dv = dv.where(dv >= min_val)
        lookup = pd.Series(dv.to_numpy(), index=did.to_numpy()).groupby(level=0).first().to_dict()
        from_dim = cid.map(lookup)
        from_dim = pd.to_numeric(from_dim, errors="coerce")
        if min_val is not None:
            from_dim = from_dim.where(from_dim >= min_val)
        vals = from_dim.where(from_dim.notna(), vals)
    if min_val is not None:
        vals = vals.where(vals >= min_val)
    n_missing = int(vals.isna().sum())
    if n_missing:
        warnings.append(f"{n_missing} claim(s) had no usable {label}; a default of {default:g} was used.")
    return vals.fillna(default)


def _num_attr(series: pd.Series, default: float, warnings: list[str], label: str, min_val: float | None = None) -> pd.Series:
    v = _to_num(series.astype("object")) if len(series) else pd.Series([], dtype=float)
    if min_val is not None:
        v = v.where(v >= min_val)
    if v.isna().any():
        warnings.append(f"{int(v.isna().sum())} claim(s) had no usable {label}; a default of {default:g} was used.")
    return v.fillna(default)


def _dim_numeric(dim: pd.DataFrame | None, dim_id: str, col: str, min_val: float | None = None) -> pd.Series:
    if dim is None or not len(dim) or dim_id not in dim.columns or col not in dim.columns:
        return pd.Series([], dtype=float)
    did = _clean_id(dim[dim_id])
    v = _to_num(dim[col])
    if min_val is not None:
        v = v.where(v >= min_val)
    return pd.Series(v.to_numpy(), index=did.to_numpy(), dtype=float).groupby(level=0).first()


def _dim_str(dim: pd.DataFrame | None, dim_id: str, col: str) -> dict:
    if dim is None or not len(dim) or dim_id not in dim.columns or col not in dim.columns:
        return {}
    did = _clean_id(dim[dim_id])
    val = _clean_str(dim[col])
    return pd.Series(val.to_numpy(), index=did.to_numpy(), dtype="object").dropna().groupby(level=0).first().to_dict()


def normalize_upload(loaded: LoadedUpload, dataset_name: str = "", company: str = "", overrides: dict | None = None) -> dict:
    """Normalise a loaded upload into the canonical raw tables + optional labels."""
    overrides = {k: (v or {}) for k, v in (overrides or {}).items()}
    warnings: list[str] = list(loaded.warnings)
    raw_claims = loaded.frames["claims"]

    dim_maps: dict[str, dict] = {}
    dim_frames: dict[str, pd.DataFrame] = {}
    for role in DIM_ROLES:
        if role in loaded.frames and len(loaded.frames[role]):
            dm, mp = _mapped(loaded.frames[role], role, overrides.get(role))
            dim_frames[role] = dm
            dim_maps[role] = mp
        else:
            dim_frames[role] = None  # type: ignore[assignment]
            dim_maps[role] = {}

    c, claim_map, quality, excluded = _prepare_claims(raw_claims, overrides.get("claims"), warnings)
    dim_map_out: dict[str, dict] = {"claims": claim_map, **dim_maps}

    # ---------------- hospitals ----------------
    hd = dim_frames["hospitals"]
    h_master, h_ids, _ = _resolve_master(c, "hospital_id", "hospital_name", hd, "hospital_id", "hospital_name", "H", warnings, "hospital")
    c["hospital_id"] = h_ids.astype(str)

    def dim_attr(role: str, dim_id: str, names: list[str]) -> dict:
        d = dim_frames.get(role)
        out = {}
        if d is None or not len(d) or dim_id not in d.columns:
            return out
        did = _clean_id(d[dim_id]).astype(str)
        for nm in names:
            if nm in d.columns:
                vals = _clean_str(d[nm])
                out[nm] = pd.Series(vals.to_numpy(), index=did.to_numpy()).dropna().groupby(level=0).first().to_dict()
        return out

    h_attr = dim_attr("hospitals", "hospital_id", ["hospital_name", "city", "state", "tier", "accreditation", "network_status"])
    h_num_attr = dim_attr("hospitals", "hospital_id", [])
    h_beds_dim = _dim_numeric(hd, "hospital_id", "bed_count", min_val=1)
    # claim-level per-id first values
    def first_by_id(series: pd.Series, ids: pd.Series) -> dict:
        ss = _clean_str(series)
        tmp = pd.DataFrame({"id": ids.astype(str).to_numpy(), "v": ss.to_numpy()}).dropna(subset=["v"])
        return tmp.drop_duplicates("id").set_index("id")["v"].to_dict()

    h_final = pd.DataFrame({"hospital_id": h_master["id"].astype(str).to_numpy()})
    # name
    nm_claim = first_by_id(c["hospital_name"], c["hospital_id"])
    h_final["hospital_name"] = h_final["hospital_id"].map(nm_claim)
    for src in (h_attr.get("hospital_name", {}), dict(zip(h_master["id"], h_master["name"]))):
        h_final["hospital_name"] = h_final["hospital_name"].fillna(h_final["hospital_id"].map(src))
    h_final["hospital_name"] = h_final["hospital_name"].fillna(h_final["hospital_id"]).astype(str)

    def fill_str(target_df, col, claim_series, dim_dict, default, normaliser=None):
        vals = target_df["hospital_id"].map(first_by_id(claim_series, c["hospital_id"]))
        vals = vals.where(vals.notna(), target_df["hospital_id"].map(dim_dict))
        vals = vals.fillna(default).astype(str)
        if normaliser is not None:
            vals = normaliser(pd.Series(vals.to_numpy(), index=target_df.index))
            vals = pd.Series(vals.to_numpy(), index=target_df.index).astype(str)
        target_df[col] = vals.to_numpy()

    fill_str(h_final, "city", c["hospital_city"], h_attr.get("city", {}), "Unknown")
    fill_str(h_final, "state", c["hospital_state"], h_attr.get("state", {}), "Unknown")
    # tier from claim attr or dim attr or default
    tier_vals = h_final["hospital_id"].map(first_by_id(c["hospital_tier"], c["hospital_id"]))
    tier_vals = tier_vals.where(tier_vals.notna(), h_final["hospital_id"].map(h_attr.get("tier", {}))).fillna("Tier-2")
    h_final["tier"] = _canon_tier(pd.Series(tier_vals.to_numpy(), index=h_final.index)).to_numpy()
    bed_vals = h_final["hospital_id"].map(first_by_id(c["hospital_bed_count"], c["hospital_id"]))
    bed_vals = _to_num(bed_vals)
    bed_vals = bed_vals.where(bed_vals.notna() & (bed_vals >= 1), h_final["hospital_id"].map(h_beds_dim))
    n_bed = int(bed_vals.isna().sum())
    if n_bed:
        warnings.append(f"{n_bed} hospital(s) had no bed count; default 150 beds was used.")
    h_final["bed_count"] = bed_vals.fillna(150).round(0).astype(int).to_numpy()
    acc_vals = h_final["hospital_id"].map(first_by_id(c["accreditation"], c["hospital_id"]))
    acc_vals = acc_vals.where(acc_vals.notna(), h_final["hospital_id"].map(h_attr.get("accreditation", {}))).fillna("Not Accredited")
    h_final["accreditation"] = acc_vals.astype(str).to_numpy()
    net_vals = h_final["hospital_id"].map(first_by_id(c["network_status"], c["hospital_id"]))
    net_vals = net_vals.where(net_vals.notna(), h_final["hospital_id"].map(h_attr.get("network_status", {}))).fillna("Network")
    net_c = _canon_choice(net_vals.astype(str), _NETWORK, "Network", [(("nonnetwork", "outofnetwork", "nonempanel"), "Non-Network")])
    h_final["network_status"] = net_c.astype(str).to_numpy()
    hospitals_out = h_final[["hospital_id", "hospital_name", "city", "state", "tier", "bed_count", "accreditation", "network_status"]].drop_duplicates("hospital_id").reset_index(drop=True)

    # ---------------- doctors ----------------
    dd = dim_frames["doctors"]
    d_master, d_ids, _ = _resolve_master(c, "doctor_id", "doctor_name", dd, "doctor_id", "doctor_name", "D", warnings, "doctor")
    c["doctor_id"] = d_ids.astype(str)
    d_attr = dim_attr("doctors", "doctor_id", ["doctor_name", "specialization", "primary_hospital_id", "secondary_hospital_id"])
    d_exp_dim = _dim_numeric(dd, "doctor_id", "experience_years", min_val=0)
    docs_out = pd.DataFrame({"doctor_id": d_master["id"].astype(str).to_numpy()})
    nm_claim_d = first_by_id(c["doctor_name"], c["doctor_id"])
    dn = docs_out["doctor_id"].map(nm_claim_d)
    dn = dn.where(dn.notna(), docs_out["doctor_id"].map(d_attr.get("doctor_name", {})))
    dn = dn.where(dn.notna(), docs_out["doctor_id"].map(dict(zip(d_master["id"], d_master["name"]))))
    docs_out["doctor_name"] = dn.fillna(docs_out["doctor_id"]).astype(str).to_numpy()
    spec_claim = first_by_id(c["doctor_specialization"], c["doctor_id"])
    spec = docs_out["doctor_id"].map(spec_claim)
    spec = spec.where(spec.notna(), docs_out["doctor_id"].map(d_attr.get("specialization", {})))
    # fallback: most common procedure category for the doctor
    if spec.isna().any():
        pc = pd.DataFrame({"doctor_id": c["doctor_id"].to_numpy(), "cat": c["procedure_category"].fillna("General").to_numpy()})
        mode_map = pc.groupby("doctor_id")["cat"].agg(lambda s: s.mode().iloc[0]).to_dict()
        spec = spec.fillna(docs_out["doctor_id"].map(mode_map))
    docs_out["specialization"] = spec.fillna("General Medicine").astype(str).to_numpy()
    exp_claim = _to_num(docs_out["doctor_id"].map(first_by_id(c["doctor_experience_years"], c["doctor_id"])))
    exp_claim = exp_claim.where(exp_claim >= 0)
    exp_vals = exp_claim.where(exp_claim.notna(), docs_out["doctor_id"].map(d_exp_dim)).fillna(10).clip(0, 60)
    docs_out["experience_years"] = exp_vals.round(0).astype(int).to_numpy()
    # primary / secondary hospital
    pair_counts = (pd.DataFrame({"doctor_id": c["doctor_id"].to_numpy(), "hospital_id": c["hospital_id"].to_numpy()})
                   .groupby(["doctor_id", "hospital_id"]).size().reset_index(name="n")
                   .sort_values(["doctor_id", "n", "hospital_id"], ascending=[True, False, True]))
    primary = pair_counts.drop_duplicates("doctor_id").set_index("doctor_id")["hospital_id"].to_dict()
    prim_claim = first_by_id(c["doctor_primary_hospital_id"], c["doctor_id"])
    sec_claim = first_by_id(c["doctor_secondary_hospital_id"], c["doctor_id"])
    prim = docs_out["doctor_id"].map(d_attr.get("primary_hospital_id", {}))
    prim = prim.fillna(docs_out["doctor_id"].map(prim_claim))
    unverified = docs_out.loc[prim.isna(), "doctor_id"].tolist()
    prim = prim.fillna(docs_out["doctor_id"].map(primary))
    valid_h = set(hospitals_out["hospital_id"].astype(str))
    prim = prim.where(prim.isin(valid_h), docs_out["doctor_id"].map(primary)).fillna("H000")
    docs_out["primary_hospital_id"] = prim.astype(str).to_numpy()
    sec = docs_out["doctor_id"].map(d_attr.get("secondary_hospital_id", {}))
    sec = sec.fillna(docs_out["doctor_id"].map(sec_claim))
    # Observing a bill at another hospital does not establish an affiliation.
    sec = sec.fillna("")
    docs_out["secondary_hospital_id"] = sec.astype(str).replace({"nan": "", "None": "", "<NA>": ""}).to_numpy()
    doctors_out = docs_out[["doctor_id", "doctor_name", "specialization", "primary_hospital_id", "secondary_hospital_id", "experience_years"]].drop_duplicates("doctor_id").reset_index(drop=True)

    # ---------------- procedures ----------------
    pdim = dim_frames["procedures"]
    p_master, p_codes, _ = _resolve_master(c, "procedure_code", "procedure_name", pdim, "procedure_code", "procedure_name", "PRC", warnings, "procedure")
    c["procedure_code"] = p_codes.astype(str)
    p_attr = dim_attr("procedures", "procedure_code", ["procedure_name", "category", "complexity"])
    p_bench_dim = _dim_numeric(pdim, "procedure_code", "benchmark_cost", min_val=1)
    p_los_dim = _dim_numeric(pdim, "procedure_code", "avg_los_days", min_val=0)
    procs_out = pd.DataFrame({"procedure_code": p_master["id"].astype(str).to_numpy()})
    # benchmark cost: dim > claim-level > median claim amount for procedure > global median
    bench_claim = _to_num(c["benchmark_cost"]).where(_to_num(c["benchmark_cost"]) > 0)
    pc = pd.DataFrame({"procedure_code": c["procedure_code"].to_numpy(), "bench": bench_claim.to_numpy(), "amt": c["claim_amount"].astype(float).to_numpy()})
    bench_by_proc_claim = pc.dropna(subset=["bench"]).groupby("procedure_code")["bench"].median().to_dict()
    amt_by_proc = pc.groupby("procedure_code")["amt"].median().to_dict()
    global_med = float(np.median(c["claim_amount"].astype(float))) if len(c) else 10000.0
    bvals = procs_out["procedure_code"].map(p_bench_dim)
    bvals = bvals.fillna(procs_out["procedure_code"].map(bench_by_proc_claim))
    if bvals.isna().any():
        warnings.append(f"{bvals.isna().sum():,} procedure benchmark(s) estimated from observed bills. Compare these as internal reference values.")
    bvals = bvals.fillna(procs_out["procedure_code"].map(amt_by_proc)).fillna(max(global_med, 1.0)).clip(lower=1)
    procs_out["benchmark_cost"] = bvals.round(0).astype("int64").to_numpy()
    # avg los: dim > claim-level > median LOS for procedure > global median
    los_raw = _to_num(c["avg_los_days"]).where(_to_num(c["avg_los_days"]) >= 0)
    los_by_proc = pd.DataFrame({"procedure_code": c["procedure_code"].to_numpy(), "v": los_raw.to_numpy()}).dropna(subset=["v"]).groupby("procedure_code")["v"].median().to_dict()
    los_actual_proc = pd.DataFrame({"procedure_code": c["procedure_code"].to_numpy(), "v": c["los_days"].astype(float).to_numpy()}).groupby("procedure_code")["v"].median().to_dict()
    lvals = procs_out["procedure_code"].map(p_los_dim)
    lvals = lvals.fillna(procs_out["procedure_code"].map(los_by_proc))
    lvals = lvals.fillna(procs_out["procedure_code"].map(los_actual_proc)).fillna(float(max(np.median(c["los_days"]), 0))).clip(lower=0)
    procs_out["avg_los_days"] = lvals.round(0).astype("int64").to_numpy()
    # names
    pnm_claim = first_by_id(c["procedure_name"], c["procedure_code"])
    pn = procs_out["procedure_code"].map(pnm_claim)
    pn = pn.where(pn.notna(), procs_out["procedure_code"].map(p_attr.get("procedure_name", {})))
    pn = pn.where(pn.notna(), procs_out["procedure_code"].map(dict(zip(p_master["id"], p_master["name"]))))
    procs_out["procedure_name"] = pn.fillna(procs_out["procedure_code"]).astype(str).to_numpy()
    # category: dim > claim-level > diagnosis category mode > General
    cat_claim = first_by_id(c["procedure_category"], c["procedure_code"])
    cat = procs_out["procedure_code"].map(cat_claim)
    cat = cat.where(cat.notna(), procs_out["procedure_code"].map(p_attr.get("category", {})))
    if cat.isna().any():
        dc = pd.DataFrame({"procedure_code": c["procedure_code"].to_numpy(), "cat": c["diagnosis_category"].fillna("General Medicine").to_numpy()})
        cat = cat.fillna(procs_out["procedure_code"].map(dc.groupby("procedure_code")["cat"].agg(lambda s: s.mode().iloc[0]).to_dict()))
    procs_out["category"] = cat.fillna("General Medicine").astype(str).to_numpy()
    # complexity: dim > claim-level > inferred from benchmark
    comp_claim = first_by_id(c["procedure_complexity"], c["procedure_code"])
    comp = procs_out["procedure_code"].map(comp_claim)
    comp = comp.where(comp.notna(), procs_out["procedure_code"].map(p_attr.get("complexity", {})))
    if comp.isna().any():
        warnings.append("Clinical mismatch flags require a recorded procedure complexity. Missing values use a neutral model input.")
        comp = comp.fillna("Moderate")
    comp = _canon_choice(comp.astype(str), _COMPLEXITY, "Moderate")
    procs_out["complexity"] = comp.astype(str).to_numpy()
    procedures_out = procs_out[["procedure_code", "procedure_name", "category", "benchmark_cost", "avg_los_days", "complexity"]].drop_duplicates("procedure_code").reset_index(drop=True)

    # ---------------- patients ----------------
    patd = dim_frames["patients"]
    pt_attr = dim_attr("patients", "patient_id", ["age", "gender", "city", "state", "policy_id", "policy_type", "sum_insured", "policy_start_date"])
    pt_num_dim = {c_: _dim_numeric(patd, "patient_id", c_, min_val=0) for c_ in ("age", "sum_insured")}
    # Build per-claim patient attributes (first per patient) using claims + dim + defaults
    pids = c["patient_id"].astype(str)
    def claim_first(series):
        ss = _clean_str(series)
        tmp = pd.DataFrame({"id": pids.to_numpy(), "v": ss.to_numpy()}).dropna(subset=["v"])
        return tmp.drop_duplicates("id").set_index("id")["v"].to_dict()

    def claim_first_num(series, min_val=0.0):
        vv = _to_num(series).where(_to_num(series) >= min_val)
        tmp = pd.DataFrame({"id": pids.to_numpy(), "v": vv.to_numpy()}).dropna(subset=["v"])
        return tmp.drop_duplicates("id").set_index("id")["v"].to_dict()

    patients_out = pd.DataFrame({"patient_id": pd.unique(pids)})
    # Age
    age_dim = pt_num_dim["age"]
    age = patients_out["patient_id"].map(claim_first_num(c["patient_age"], 0)).fillna(patients_out["patient_id"].map(age_dim))
    if age.isna().any():
        med_age = float(age.median()) if age.notna().any() else 45.0
        n_age = int(age.isna().sum())
        warnings.append(f"{n_age} patient(s) had no age; a default/median of {int(round(med_age))} years was used.")
        age = age.fillna(med_age)
    patients_out["age"] = age.clip(0, 110).round(0).astype(int).to_numpy()
    # Gender
    g = patients_out["patient_id"].map(claim_first(c["gender"])).fillna(patients_out["patient_id"].map(pt_attr.get("gender", {})))
    patients_out["gender"] = _canon_choice(g.fillna("Other"), _GENDER, "Other").astype(str).to_numpy()
    # City / State: patient city > dim > hospital city/state (first per patient) > Unknown
    hosp_city_by_claim = c["hospital_id"].map(hospitals_out.drop_duplicates("hospital_id").set_index("hospital_id")["city"].to_dict())
    hosp_state_by_claim = c["hospital_id"].map(hospitals_out.drop_duplicates("hospital_id").set_index("hospital_id")["state"].to_dict())
    pcity_claim = claim_first(c["patient_city"])
    pstate_claim = claim_first(c["patient_state"])
    p_hcity = claim_first(hosp_city_by_claim)
    p_hstate = claim_first(hosp_state_by_claim)
    city = patients_out["patient_id"].map(pcity_claim).fillna(patients_out["patient_id"].map(pt_attr.get("city", {})))
    city = city.fillna(patients_out["patient_id"].map(p_hcity)).fillna("Unknown")
    state = patients_out["patient_id"].map(pstate_claim).fillna(patients_out["patient_id"].map(pt_attr.get("state", {})))
    state = state.fillna(patients_out["patient_id"].map(p_hstate)).fillna("Unknown")
    patients_out["city"] = city.astype(str).to_numpy()
    patients_out["state"] = state.astype(str).to_numpy()
    # policy id
    pol = patients_out["patient_id"].map(claim_first(c["policy_id"]))
    pol = pol.fillna(patients_out["patient_id"].map(pt_attr.get("policy_id", {})))
    pol = pol.fillna(patients_out["patient_id"].map(lambda x: f"POL-{x}"))
    patients_out["policy_id"] = pol.astype(str).to_numpy()
    # policy type
    ptype = patients_out["patient_id"].map(claim_first(c["policy_type"]))
    ptype = ptype.fillna(patients_out["patient_id"].map(pt_attr.get("policy_type", {})))
    patients_out["policy_type"] = _canon_choice(ptype.fillna("Retail"), _POLICY, "Retail").astype(str).to_numpy()
    # sum insured
    si = patients_out["patient_id"].map(claim_first_num(c["sum_insured"], 1)).fillna(patients_out["patient_id"].map(pt_num_dim["sum_insured"]))
    if si.isna().any():
        claim_max = pd.DataFrame({"id": pids.to_numpy(), "amt": c["claim_amount"].astype(float).to_numpy()}).groupby("id")["amt"].max()
        si = si.fillna(patients_out["patient_id"].map(claim_max) * 2)
        si = si.fillna(max(500000.0, float(c["claim_amount"].quantile(0.9)) * 2))
    patients_out["sum_insured"] = si.clip(lower=1).round(0).astype("int64").to_numpy()
    # policy start date
    adm_by_patient = pd.DataFrame({"id": pids.to_numpy(), "adm": pd.to_datetime(c["admission_date"]).to_numpy()}).groupby("id")["adm"].min()
    psd = patients_out["patient_id"].map(claim_first(c["policy_start_date"]))
    psd = psd.fillna(patients_out["patient_id"].map(pt_attr.get("policy_start_date", {})))
    psd = pd.to_datetime(psd, errors="coerce")
    psd = psd.fillna(patients_out["patient_id"].map(adm_by_patient) - pd.Timedelta(days=180))
    psd = psd.fillna(pd.Timestamp("2023-01-01"))
    patients_out["policy_start_date"] = psd.dt.strftime("%Y-%m-%d").to_numpy()
    patients_out = patients_out[["patient_id", "age", "gender", "city", "state", "policy_id", "policy_type", "sum_insured", "policy_start_date"]].drop_duplicates("patient_id").reset_index(drop=True)

    # ---------------- final claims table ----------------
    out_claims = pd.DataFrame({
        "claim_id": c["claim_id"].astype(str),
        "patient_id": c["patient_id"].astype(str),
        "hospital_id": c["hospital_id"].astype(str),
        "doctor_id": c["doctor_id"].astype(str),
        "procedure_code": c["procedure_code"].astype(str),
        "diagnosis_category": c["diagnosis_category"].fillna("General Medicine").astype(str),
        "diagnosis_severity": c["diagnosis_severity"].astype(str),
        "admission_date": c["admission_date"].astype(str),
        "discharge_date": c["discharge_date"].astype(str),
        "los_days": c["los_days"].astype(int),
        "claim_submitted_date": c["claim_submitted_date"].astype(str),
        "submission_lag_days": c["submission_lag_days"].astype(int),
        "claim_amount": c["claim_amount"].astype("int64"),
        "approved_amount": c["approved_amount"].astype("int64"),
        "paid_amount": c["paid_amount"].astype("int64"),
        "claim_status": c["claim_status"].astype(str),
    })
    # diagnosis_category fallback to procedure category when entirely missing
    cat_map = procedures_out.set_index("procedure_code")["category"].to_dict()
    out_claims["diagnosis_category"] = c["diagnosis_category"].fillna(out_claims["procedure_code"].map(cat_map)).fillna("General Medicine")

    # ---------------- labels ----------------
    labels_out = None
    label_mode = "unlabeled"
    label_src = loaded.labels_frame
    labels_from_claims = False
    label_warnings: list[str] = []
    label_overrides = overrides.get("labels", {})
    if label_src is None:
        claim_norm_cols = {_norm(cn) for cn in raw_claims.columns}
        if label_overrides or claim_norm_cols & {"isfraud", "fraud", "fraudflag", "label", "target", "isfraudulent", "fraudulent", "fraudtype", "fraudcategory"}:
            label_src = raw_claims
            labels_from_claims = True
    labels_raw_map: dict[str, str] = {}
    if label_src is not None:
        lb_raw = label_src.reset_index(drop=True)
        lab, labels_raw_map = _mapped(lb_raw, "labels", label_overrides)
        if not labels_raw_map.get("claim_id"):
            label_warnings.append("A label file was found but no claim identifier column could be mapped; the dataset will use the unlabeled scoring path.")
        else:
            lid = _clean_str(lab["claim_id"])
            valid_rows = lid.notna().to_numpy()
            if not bool(valid_rows.any()):
                label_warnings.append("A label file was found but no claim identifier column could be mapped; the dataset will use the unlabeled scoring path.")
            else:
                lab = lab.loc[valid_rows].reset_index(drop=True)
                lid = lid.loc[valid_rows].reset_index(drop=True).astype(str)
                has_f = bool(labels_raw_map.get("is_fraud"))
                has_t = bool(labels_raw_map.get("fraud_type"))
                if not has_f and not has_t:
                    label_warnings.append("A label file was found but no fraud/label column could be mapped; the dataset will be treated as unlabeled.")
                else:
                    fraud = _yes_no_truth(lab["is_fraud"]) if has_f else pd.Series([np.nan] * len(lab), dtype="float")
                    raw_types = (_clean_str(lab["fraud_type"]).fillna("").astype(str) if has_t
                                 else pd.Series([""] * len(lab), dtype="object"))
                    type_norm = raw_types.str.strip().str.lower()
                    neg_words = {"", "none", "clean", "no", "legit", "legitimate", "na", "nan", "<na>", "0",
                                 "not fraud", "nonfraud", "non-fraud", "benign", "negative", "false", "f", "n"}
                    type_pos = ~type_norm.isin(neg_words)
                    fraud = pd.to_numeric(fraud, errors="coerce")
                    if has_t:
                        fraud = fraud.where(fraud.notna(), type_pos.astype(float).where(type_norm.ne("") | lab["fraud_type"].astype("string").str.lower().eq("none")))
                    tmp = pd.DataFrame({
                        "claim_id": lid.to_numpy(),
                        "is_fraud": fraud.to_numpy(dtype=float),
                        "fraud_type": raw_types.to_numpy(),
                        "ring_id": (_clean_str(lab["ring_id"]).fillna("").astype(str).to_numpy() if labels_raw_map.get("ring_id") else ""),
                        "leakage_in": (_to_num(lab["leakage_amount"]).to_numpy() if labels_raw_map.get("leakage_amount") else np.nan),
                        "should_in": (_to_num(lab["should_have_paid"]).to_numpy() if labels_raw_map.get("should_have_paid") else np.nan),
                    })
                    unknown_mask = tmp["is_fraud"].isna()
                    if bool(unknown_mask.any()):
                        label_warnings.append(f"{int(unknown_mask.sum())} label row(s) had an unrecognised fraud value; they were ignored.")
                        tmp = tmp.loc[~unknown_mask].reset_index(drop=True)
                    tmp["is_fraud"] = tmp["is_fraud"].round().clip(0, 1).astype(int)
                    tmp["claim_id"] = tmp["claim_id"].astype(str)
                    tmp = tmp.drop_duplicates("claim_id", keep="first").reset_index(drop=True)
                    if len(tmp) == 0:
                        label_warnings.append("No usable label rows remained; the dataset will use the unlabeled scoring path.")
                    else:
                        claim_ids_all = set(out_claims["claim_id"].astype(str))
                        tmp = tmp[tmp["claim_id"].isin(claim_ids_all)].reset_index(drop=True)
                        cov = len(tmp) / len(claim_ids_all)
                        n_pos = int(tmp["is_fraud"].sum())
                        n_neg = int(len(tmp) - n_pos)
                        if len(tmp) == 0:
                            label_warnings.append("No label rows matched the uploaded claim IDs; the dataset will use the unlabeled scoring path.")
                        elif len(tmp) != len(claim_ids_all):
                            label_warnings.append(f"Labels cover {cov:.0%} of uploaded claims; full coverage is required for labeled validation, so the dataset will use the unlabeled scoring path.")
                        elif n_pos == 0 or n_neg == 0:
                            label_warnings.append("Labels contain only one class; the dataset will use the unlabeled scoring path.")
                        else:
                            amts = out_claims[["claim_id", "claim_amount", "paid_amount"]].astype({"claim_id": str})
                            tmp = tmp.merge(amts, on="claim_id", how="left")
                            paid = tmp["paid_amount"].astype(float)
                            ft = tmp["fraud_type"].astype(str).str.strip()
                            tmp["fraud_type"] = np.where((ft == "") & (tmp["is_fraud"] == 1), "fraud",
                                                  np.where(ft == "", "none", ft))
                            leak_in = pd.to_numeric(tmp["leakage_in"], errors="coerce")
                            should_in = pd.to_numeric(tmp["should_in"], errors="coerce")
                            derived_leak = (paid - should_in).clip(lower=0).where(should_in.notna())
                            fraud_full = pd.Series(np.where(tmp["is_fraud"] == 1, paid, 0.0), index=tmp.index, dtype=float)
                            if labels_raw_map.get("leakage_amount"):
                                lk = leak_in.where(leak_in.notna(), derived_leak).fillna(fraud_full)
                            elif labels_raw_map.get("should_have_paid"):
                                lk = derived_leak.fillna(fraud_full)
                            else:
                                lk = fraud_full
                            lk = pd.to_numeric(pd.Series(lk), errors="coerce").fillna(0.0).clip(lower=0).round(0).astype("int64")
                            tmp["leakage_amount"] = lk.to_numpy()
                            tmp["should_have_paid"] = (paid - tmp["leakage_amount"].astype(float)).clip(lower=0).round(0).astype("int64").to_numpy()
                            tmp["claim_amount"] = tmp["claim_amount"].astype(float).round(0).astype("int64").to_numpy()
                            tmp["paid_amount"] = paid.round(0).astype("int64").to_numpy()
                            tmp["ring_id"] = tmp["ring_id"].fillna("").astype(str).replace({"nan": "", "None": "", "<NA>": ""})
                            labels_out = tmp[LABEL_COLS].reset_index(drop=True)
                            label_mode = "labeled"
                            if labels_from_claims:
                                label_warnings.append("Labels were taken from label column(s) in the claims file; they are stored separately and never used as model features.")
    warnings.extend(label_warnings)

    # Remove label helper columns from dim mapping info (keep them documented)
    tables = {
        "claims": out_claims.reset_index(drop=True),
        "hospitals": hospitals_out,
        "doctors": doctors_out,
        "procedures": procedures_out,
        "patients": patients_out,
    }
    period = [str(out_claims["admission_date"].min()), str(out_claims["admission_date"].max())]
    meta = {
        "name": dataset_name.strip() or (f"{company.strip()} claims" if company.strip() else "Uploaded claims dataset"),
        "quality": quality,
        "unverified_doctors": unverified,
        "company": company.strip(),
        "label_mode": label_mode,
        "source_type": "upload",
        "is_synthetic": False,
        "period": period,
        "uploaded_files": loaded.files_info,
        "columns_mapped": dim_map_out,
        "label_columns_mapped": labels_raw_map,
        "warnings": warnings,
        "defaults": {
            "confirmation_rate": DEFAULT_CONFIRMATION_RATE,
            "recovery_rate": DEFAULT_RECOVERY_RATE,
        },
    }
    return {"tables": tables, "labels": labels_out, "meta": meta, "excluded": excluded}


# ---------------------------------------------------------------------------
# Public convenience API
# ---------------------------------------------------------------------------
def build_payload(files: list[tuple[str, bytes]], dataset_name: str = "", company: str = "", overrides: dict | None = None) -> dict:
    loaded = load_upload(files)
    if "complaints" in loaded.frames:
        from src.complaints import prepare
        return prepare(loaded, dataset_name, company)
    return normalize_upload(loaded, dataset_name=dataset_name, company=company, overrides=overrides)


def ingest_files(files: list[tuple[str, bytes]], dataset_name: str = "", company: str = "", overrides: dict | None = None, timeout: int = 900) -> dict:
    """Return the current analysis to the caller without registering an upload."""
    from src.analysis import prepare, analyze
    return analyze(prepare(files, dataset_name, company=company, overrides=overrides), timeout)


def mapping_table(loaded: LoadedUpload, overrides: dict | None = None) -> pd.DataFrame:
    """Human-readable mapping preview for the Upload page."""
    overrides = overrides or {}
    rows = []
    for role, df in loaded.frames.items():
        if role == "complaints":
            from src.complaints import columns
            return pd.DataFrame([{"Field": k, "Source": v} for k, v in columns(df).items()])
        mapping = auto_mapping(df, role, overrides.get(role))
        for field, src in mapping.items():
            if role == "claims" and field in ("is_fraud", "fraud_type", "ring_id", "leakage_amount", "should_have_paid"):
                continue
            rows.append({
                "Table": role,
                "Canonical field": field,
                "Source column": src or "(derived / default)",
                "Mapped": "auto" if src and not (overrides.get(role) or {}).get(field) else ("manual" if src else "default"),
            })
    if loaded.labels_frame is not None:
        mapping = auto_mapping(loaded.labels_frame, "labels", overrides.get("labels"))
        for field, src in mapping.items():
            rows.append({"Table": "labels", "Canonical field": field, "Source column": src or "(derived / default)",
                         "Mapped": "auto" if src and not (overrides.get("labels") or {}).get(field) else ("manual" if src else "default")})
    return pd.DataFrame(rows)
