-- ============================================================================
-- ClaimShield - core schema (SQLite)
-- The Python loader runs this file first, then loads the raw master tables and
-- the model-scored / aggregated tables, then applies 02_views_indexes.sql.
-- ============================================================================

DROP TABLE IF EXISTS claims;
DROP TABLE IF EXISTS patients;
DROP TABLE IF EXISTS doctors;
DROP TABLE IF EXISTS hospitals;
DROP TABLE IF EXISTS procedures;

CREATE TABLE procedures (
    procedure_code  TEXT PRIMARY KEY,
    procedure_name  TEXT NOT NULL,
    category        TEXT NOT NULL,
    benchmark_cost  INTEGER NOT NULL,      -- reference rate in INR
    avg_los_days    INTEGER NOT NULL,      -- expected length of stay
    complexity      TEXT NOT NULL          -- Routine / Moderate / Complex
);

CREATE TABLE hospitals (
    hospital_id     TEXT PRIMARY KEY,
    hospital_name   TEXT NOT NULL,
    city            TEXT NOT NULL,
    state           TEXT NOT NULL,
    tier            TEXT NOT NULL,         -- Tier-1 Metro / Tier-2 / Tier-3
    bed_count       INTEGER NOT NULL,
    accreditation   TEXT NOT NULL,         -- NABH / NABL / Not Accredited
    network_status  TEXT NOT NULL          -- Network / Non-Network
);

CREATE TABLE doctors (
    doctor_id              TEXT PRIMARY KEY,
    doctor_name            TEXT NOT NULL,
    specialization         TEXT NOT NULL,
    primary_hospital_id    TEXT NOT NULL REFERENCES hospitals(hospital_id),
    secondary_hospital_id  TEXT,           -- optional second empanelment
    experience_years       INTEGER NOT NULL
);

CREATE TABLE patients (
    patient_id        TEXT PRIMARY KEY,
    age               INTEGER NOT NULL,
    gender            TEXT NOT NULL,
    city              TEXT NOT NULL,
    state             TEXT NOT NULL,
    policy_id         TEXT NOT NULL,
    policy_type       TEXT NOT NULL,       -- Retail / Group / Government
    sum_insured       INTEGER NOT NULL,    -- INR
    policy_start_date TEXT NOT NULL
);

CREATE TABLE claims (
    claim_id             TEXT PRIMARY KEY,
    patient_id           TEXT NOT NULL,
    hospital_id          TEXT NOT NULL,
    doctor_id            TEXT NOT NULL,
    procedure_code       TEXT NOT NULL,
    diagnosis_category   TEXT NOT NULL,
    diagnosis_severity   TEXT NOT NULL,    -- Mild / Moderate / Severe
    admission_date       TEXT NOT NULL,    -- ISO date
    discharge_date       TEXT NOT NULL,
    los_days             INTEGER NOT NULL,
    claim_submitted_date TEXT NOT NULL,
    submission_lag_days  INTEGER NOT NULL,
    claim_amount         INTEGER NOT NULL, -- INR billed
    approved_amount      INTEGER NOT NULL,
    paid_amount          INTEGER NOT NULL,
    claim_status         TEXT NOT NULL     -- Paid / Partially Paid / Under Review / Rejected
);
