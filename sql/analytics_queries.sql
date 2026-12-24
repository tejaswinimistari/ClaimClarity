-- ============================================================================
-- ClaimShield - analyst query library (SQLite dialect)
-- Each block starts with "-- @query: <name>" and is executed by src/sql_runner.py.
-- Amounts are INR; /1e7 converts to crore (1 crore = 10,000,000).
-- ============================================================================

-- @query: book_kpis
-- @description: Headline book KPIs from the scored claims table.
SELECT
    COUNT(*) AS claims,
    ROUND(SUM(claim_amount) / 1e7, 2) AS claimed_cr,
    ROUND(SUM(paid_amount) / 1e7, 2) AS paid_cr,
    ROUND(SUM(exposure_amount) / 1e7, 2) AS exposure_cr,
    ROUND(SUM(estimated_savings) / 1e7, 2) AS est_savings_cr,
    ROUND(100.0 * SUM(exposure_amount) / SUM(claim_amount), 2) AS exposure_pct_of_claimed,
    SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
    ROUND(100.0 * SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) / COUNT(*), 2) AS high_risk_pct,
    ROUND(AVG(risk_score), 2) AS avg_risk_score
FROM claims_scored;

-- @query: risk_band_mix
-- @description: Claim count, value and exposure by risk band.
SELECT risk_band, band_order, claims, claim_share_pct,
       ROUND(claim_amount / 1e7, 2) AS claimed_cr,
       ROUND(exposure_amount / 1e7, 2) AS exposure_cr,
       avg_risk_score, avg_fraud_probability
FROM vw_risk_band_mix
ORDER BY band_order;

-- @query: monthly_leakage_trend
-- @description: Monthly claims, exposure and high-risk mix (18 months).
SELECT month, claims,
       ROUND(claim_amount / 1e7, 2) AS claimed_cr,
       ROUND(paid_amount / 1e7, 2) AS paid_cr,
       ROUND(exposure_amount / 1e7, 2) AS exposure_cr,
       ROUND(estimated_savings / 1e7, 2) AS est_savings_cr,
       high_risk_claims,
       ROUND(100.0 * high_risk_claims / claims, 2) AS high_risk_pct,
       avg_risk_score
FROM vw_monthly_leakage
ORDER BY month;

-- @query: top_audit_worklist
-- @description: The first 25 claims an audit team should pick up (ranked by risk score).
SELECT audit_rank, claim_id, risk_band, risk_score, lr_prob,
       claim_amount, paid_amount, exposure_amount, exposure_reason, claim_status,
       admission_date, hospital_id, doctor_id, procedure_code, top_drivers_text
FROM vw_audit_worklist
ORDER BY audit_rank
LIMIT 25;

-- @query: whatif_top_pct
-- @description: Cumulative exposure & conservative expected savings when auditing the top X% of claims.
WITH ranked AS (
    SELECT
        audit_rank,
        exposure_amount,
        claim_amount,
        COUNT(*) OVER () AS total_n,
        ROW_NUMBER() OVER (ORDER BY audit_rank) AS rn,
        SUM(exposure_amount) OVER (ORDER BY audit_rank ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_exposure,
        SUM(claim_amount) OVER (ORDER BY audit_rank ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_claimed
    FROM claims_scored
),
cuts(audit_pct) AS (
    VALUES (0.01), (0.02), (0.05), (0.10), (0.15), (0.20)
)
SELECT
    cuts.audit_pct,
    r.rn AS claims_audited,
    r.total_n AS total_claims,
    ROUND(100.0 * r.rn / r.total_n, 1) AS pct_of_book,
    ROUND(r.cum_exposure, 0) AS cumulative_exposure,
    ROUND(r.cum_exposure * 0.56, 0) AS expected_savings,
    ROUND(100.0 * r.cum_exposure / (SELECT SUM(exposure_amount) FROM claims_scored), 1) AS pct_of_total_exposure
FROM cuts
    -- Top X% uses ceil(n * pct) to match the dashboard / Power BI measures.
    -- Expected savings use the default assumptions: 70% confirmation x 80% recovery = 56% of exposure.
JOIN ranked r
  ON r.rn = CAST(r.total_n * cuts.audit_pct AS INTEGER)
            + (CASE WHEN r.total_n * cuts.audit_pct > CAST(r.total_n * cuts.audit_pct AS INTEGER) THEN 1 ELSE 0 END)
ORDER BY cuts.audit_pct;

-- @query: hospital_outliers
-- @description: Hospital-wise outlier analysis: exposure, high-risk mix and billing vs benchmark (min 100 claims).
SELECT hospital_name, city, tier, claims,
       ROUND(claim_amount / 1e7, 2) AS claimed_cr,
       ROUND(exposure_amount / 1e7, 2) AS exposure_cr,
       high_risk_claims, pct_high_risk, avg_risk_score,
       avg_billing_vs_benchmark, pct_high_billing, exposure_per_claim
FROM vw_hospital_outliers
WHERE claims >= 100
ORDER BY exposure_amount DESC
LIMIT 15;

-- @query: procedure_cost_benchmarking
-- @description: Procedure-wise billed amount vs benchmark rate and share of claims billed >35% above benchmark.
SELECT procedure_name, category, complexity, benchmark_cost, claims,
       avg_claim_amount, avg_vs_benchmark, pct_above_35, high_risk_claims,
       ROUND(exposure_amount / 1e7, 2) AS exposure_cr
FROM vw_procedure_benchmark
ORDER BY exposure_amount DESC
LIMIT 15;

-- @query: duplicate_clusters
-- @description: Near-duplicate claim pairs ranked by duplicate-claim risk and amount at risk.
SELECT dup_group_id, primary_claim_id, duplicate_claim_id, duplicate_risk_band, duplicate_risk_score,
       duplicate_status, duplicate_claim_amount, duplicate_paid, duplicate_exposure,
       hospital_name, doctor_name, procedure_name, admission_gap_days, amount_diff_pct, submission_gap_days
FROM vw_duplicate_pairs
ORDER BY duplicate_risk_score DESC, duplicate_exposure DESC
LIMIT 20;

-- @query: ring_watchlist
-- @description: Doctor-hospital pairs flagged as fraud-ring suspects (shrunk risk mix, excess billing, volume).
SELECT pair_rank, doctor_name, hospital_name, city, main_category, claims, high_risk_claims,
       ROUND(100.0 * pct_high_risk, 1) AS pct_high_risk,
       ROUND(avg_ratio, 2) AS avg_billing_vs_benchmark,
       ROUND(100.0 * excess_share, 1) AS pct_high_billing_claims,
       ROUND(100.0 * gap2_share, 1) AS pct_complex_on_mild,
       ROUND(100.0 * pair_share_of_doctor, 1) AS pct_of_doctors_claims,
       ring_signal_score, ring_tier
FROM vw_ring_watchlist
WHERE ring_tier <> 'Routine'
ORDER BY ring_signal_score DESC, claims DESC
LIMIT 15;

-- @query: non_empanelled_billing
-- @description: Doctors billing repeatedly at hospitals where they are not on the empanelment master.
SELECT h.hospital_name, h.city, s.doctor_id, d.doctor_name, d.specialization,
       COUNT(*) AS claims,
       SUM(CASE WHEN s.risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
       ROUND(SUM(s.claim_amount), 0) AS claim_amount,
       ROUND(SUM(s.exposure_amount), 0) AS exposure_amount
FROM claims_scored s
JOIN hospitals h ON h.hospital_id = s.hospital_id
JOIN doctors d ON d.doctor_id = s.doctor_id
WHERE s.is_non_affiliated_doctor = 1
GROUP BY h.hospital_id, s.doctor_id
HAVING COUNT(*) >= 2
ORDER BY exposure_amount DESC
LIMIT 15;

-- @query: clinical_mismatch_by_hospital
-- @description: Share of complex procedures billed against a mild diagnosis, by hospital (min 100 claims).
SELECT h.hospital_name, h.city, h.tier, COUNT(*) AS claims,
       SUM(CASE WHEN s.is_clinical_gap2 = 1 THEN 1 ELSE 0 END) AS complex_on_mild_claims,
       ROUND(100.0 * SUM(CASE WHEN s.is_clinical_gap2 = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_complex_on_mild,
       SUM(CASE WHEN s.category_mismatch = 1 THEN 1 ELSE 0 END) AS category_mismatch_claims,
       ROUND(AVG(s.risk_score), 1) AS avg_risk_score,
       ROUND(SUM(s.exposure_amount), 0) AS exposure_amount
FROM claims_scored s
JOIN hospitals h ON h.hospital_id = s.hospital_id
GROUP BY h.hospital_id
HAVING COUNT(*) >= 100
ORDER BY pct_complex_on_mild DESC
LIMIT 12;

-- @query: channel_mix
-- @description: Network vs non-network exposure and billing behaviour.
SELECT network_status,
       COUNT(*) AS claims,
       ROUND(SUM(claim_amount) / 1e7, 2) AS claimed_cr,
       ROUND(SUM(exposure_amount) / 1e7, 2) AS exposure_cr,
       SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
       ROUND(100.0 * SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_high_risk,
       ROUND(AVG(claim_to_benchmark), 3) AS avg_billing_vs_benchmark
FROM claims_scored
GROUP BY network_status
ORDER BY exposure_cr DESC;

-- @query: tier_analysis
-- @description: Hospital tier view of volume, billing vs benchmark and leakage exposure.
SELECT hospital_tier,
       COUNT(*) AS claims,
       ROUND(SUM(claim_amount) / 1e7, 2) AS claimed_cr,
       ROUND(SUM(exposure_amount) / 1e7, 2) AS exposure_cr,
       SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_claims,
       ROUND(100.0 * SUM(CASE WHEN risk_band IN ('Critical', 'High') THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_high_risk,
       ROUND(AVG(claim_to_benchmark), 3) AS avg_billing_vs_benchmark,
       ROUND(AVG(risk_score), 2) AS avg_risk_score
FROM claims_scored
GROUP BY hospital_tier
ORDER BY claimed_cr DESC;

-- @query: doctor_volume_outliers
-- @description: High-volume doctors with the highest share of High/Critical claims.
SELECT doctor_name, specialization, claims AS doctor_claims, exposure_amount, high_risk_claims,
       ROUND(100.0 * pct_high_risk, 1) AS pct_high_risk,
       ROUND(avg_risk_score, 1) AS avg_risk_score,
       hospitals_billed
FROM doctor_summary
WHERE claims >= 60
ORDER BY pct_high_risk DESC, claims DESC
LIMIT 12;

-- @query: data_quality_checks
-- @description: Referential and arithmetic integrity checks; every violation count should be 0.
SELECT 'discharge before admission' AS check_name, COUNT(*) AS violations
FROM claims WHERE discharge_date < admission_date
UNION ALL
SELECT 'paid amount exceeds claim amount', COUNT(*) FROM claims WHERE paid_amount > claim_amount
UNION ALL
SELECT 'negative paid amount', COUNT(*) FROM claims WHERE paid_amount < 0
UNION ALL
SELECT 'duplicate claim_id', COUNT(*) FROM (SELECT claim_id FROM claims GROUP BY claim_id HAVING COUNT(*) > 1)
UNION ALL
SELECT 'claim missing hospital master', COUNT(*) FROM claims c LEFT JOIN hospitals h ON h.hospital_id = c.hospital_id WHERE h.hospital_id IS NULL
UNION ALL
SELECT 'claim missing doctor master', COUNT(*) FROM claims c LEFT JOIN doctors d ON d.doctor_id = c.doctor_id WHERE d.doctor_id IS NULL
UNION ALL
SELECT 'claim missing procedure master', COUNT(*) FROM claims c LEFT JOIN procedures p ON p.procedure_code = c.procedure_code WHERE p.procedure_code IS NULL
UNION ALL
SELECT 'scored rows minus claims rows', (SELECT COUNT(*) FROM claims) - (SELECT COUNT(*) FROM claims_scored);
