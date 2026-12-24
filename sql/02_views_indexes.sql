-- ============================================================================
-- ClaimShield - indexes and analyst views
-- Assumes claims_scored and the *_summary tables have been loaded already.
-- ============================================================================

CREATE INDEX IF NOT EXISTS idx_claims_hospital   ON claims(hospital_id);
CREATE INDEX IF NOT EXISTS idx_claims_doctor     ON claims(doctor_id);
CREATE INDEX IF NOT EXISTS idx_claims_procedure  ON claims(procedure_code);
CREATE INDEX IF NOT EXISTS idx_claims_admission  ON claims(admission_date);
CREATE INDEX IF NOT EXISTS idx_claims_status     ON claims(claim_status);

CREATE INDEX IF NOT EXISTS idx_scored_rank       ON claims_scored(audit_rank);
CREATE INDEX IF NOT EXISTS idx_scored_risk       ON claims_scored(risk_score DESC);
CREATE INDEX IF NOT EXISTS idx_scored_band       ON claims_scored(risk_band);
CREATE INDEX IF NOT EXISTS idx_scored_hospital   ON claims_scored(hospital_id);
CREATE INDEX IF NOT EXISTS idx_scored_doctor     ON claims_scored(doctor_id);
CREATE INDEX IF NOT EXISTS idx_scored_procedure  ON claims_scored(procedure_code);
CREATE INDEX IF NOT EXISTS idx_scored_month      ON claims_scored(admission_month);

DROP VIEW IF EXISTS vw_audit_worklist;
CREATE VIEW vw_audit_worklist AS
SELECT
    audit_rank, claim_id, risk_band, risk_score, lr_prob, if_anomaly_pct,
    claim_amount, paid_amount, exposure_amount, estimated_savings, exposure_reason,
    claim_status, admission_date, admission_month, hospital_id, doctor_id, procedure_code,
    is_dup_suspect, is_non_affiliated_doctor, is_clinical_gap2, category_mismatch,
    top_drivers_text
FROM claims_scored;

DROP VIEW IF EXISTS vw_risk_band_mix;
CREATE VIEW vw_risk_band_mix AS
SELECT
    risk_band,
    CASE risk_band WHEN 'Critical' THEN 1 WHEN 'High' THEN 2 WHEN 'Medium' THEN 3 ELSE 4 END AS band_order,
    COUNT(*) AS claims,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM claims_scored), 2) AS claim_share_pct,
    SUM(claim_amount) AS claim_amount,
    SUM(paid_amount) AS paid_amount,
    SUM(exposure_amount) AS exposure_amount,
    ROUND(AVG(risk_score), 2) AS avg_risk_score,
    ROUND(AVG(lr_prob), 4) AS avg_fraud_probability
FROM claims_scored
GROUP BY risk_band;

DROP VIEW IF EXISTS vw_monthly_leakage;
CREATE VIEW vw_monthly_leakage AS
SELECT
    admission_month AS month,
    COUNT(*) AS claims,
    SUM(claim_amount) AS claim_amount,
    SUM(paid_amount) AS paid_amount,
    SUM(exposure_amount) AS exposure_amount,
    SUM(estimated_savings) AS estimated_savings,
    SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
    SUM(CASE WHEN risk_band = 'Critical' THEN 1 ELSE 0 END) AS critical_claims,
    SUM(CASE WHEN is_dup_suspect = 1 THEN 1 ELSE 0 END) AS duplicate_suspects,
    ROUND(AVG(risk_score), 2) AS avg_risk_score
FROM claims_scored
GROUP BY admission_month;

DROP VIEW IF EXISTS vw_hospital_outliers;
CREATE VIEW vw_hospital_outliers AS
SELECT
    h.hospital_id, h.hospital_name, h.city, h.tier, h.bed_count, h.accreditation, h.network_status,
    COUNT(*) AS claims,
    SUM(s.claim_amount) AS claim_amount,
    SUM(s.paid_amount) AS paid_amount,
    SUM(s.exposure_amount) AS exposure_amount,
    SUM(CASE WHEN s.risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
    ROUND(100.0 * SUM(CASE WHEN s.risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_high_risk,
    ROUND(AVG(s.risk_score), 2) AS avg_risk_score,
    ROUND(AVG(s.claim_to_benchmark), 3) AS avg_billing_vs_benchmark,
    ROUND(SUM(s.exposure_amount) / COUNT(*), 0) AS exposure_per_claim,
    ROUND(100.0 * SUM(CASE WHEN s.claim_to_benchmark > 1.35 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_high_billing
FROM claims_scored s
JOIN hospitals h ON h.hospital_id = s.hospital_id
GROUP BY h.hospital_id;

DROP VIEW IF EXISTS vw_procedure_benchmark;
CREATE VIEW vw_procedure_benchmark AS
SELECT
    p.procedure_code, p.procedure_name, p.category, p.complexity, p.benchmark_cost, p.avg_los_days,
    COUNT(*) AS claims,
    ROUND(AVG(s.claim_amount), 0) AS avg_claim_amount,
    ROUND(AVG(s.claim_to_benchmark), 3) AS avg_vs_benchmark,
    ROUND(100.0 * AVG(CASE WHEN s.claim_to_benchmark > 1.35 THEN 1.0 ELSE 0.0 END), 2) AS pct_above_35,
    SUM(CASE WHEN s.risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
    SUM(s.exposure_amount) AS exposure_amount
FROM claims_scored s
JOIN procedures p ON p.procedure_code = s.procedure_code
GROUP BY p.procedure_code;

DROP VIEW IF EXISTS vw_ring_watchlist;
CREATE VIEW vw_ring_watchlist AS
SELECT
    pair_rank, doctor_id, doctor_name, hospital_id, hospital_name, city, hospital_tier, main_category,
    claims, claim_amount, exposure_amount, high_risk_claims, pct_high_risk, avg_risk_score, avg_ratio,
    excess_share, gap2_share, mismatch_share, pair_share_of_doctor, ring_signal_score, ring_tier
FROM pair_summary
WHERE claims >= 8;

DROP VIEW IF EXISTS vw_duplicate_pairs;
CREATE VIEW vw_duplicate_pairs AS
SELECT
    dup_group_id, primary_claim_id, duplicate_claim_id, duplicate_risk_band, duplicate_risk_score,
    duplicate_status, duplicate_claim_amount, duplicate_paid, duplicate_exposure,
    hospital_name, doctor_name, procedure_name, admission_gap_days, amount_diff_pct, submission_gap_days
FROM duplicate_pairs_enriched;
