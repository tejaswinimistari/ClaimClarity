# ClaimClarity — Data Dictionary

**Company uploads.** The dashboard keeps the analysis in the current session. Use **Downloads** for cleaned data and available exports. The counts below describe the offline demo. `Claim Number`, `Member ID`, `Provider ID`, `CPT Code`, `Billed Amount` and `Settlement Amount` map to `claim_id`, `patient_id`, `hospital_id`, `procedure_code`, `claim_amount` and `paid_amount`. Use `claim_id` to join optional labels. Missing member IDs reduce duplicate detection; missing procedure tariffs can be estimated from the uploaded claims.

Offline tables, files and columns produced or consumed by ClaimClarity. File paths are relative to the project root. Dashboard ZIP files use the `ClaimClarity_` prefix for monthly reports and the Power BI theme.

**Conventions**

- **Amounts** are integer Indian rupees (INR) in raw data and floats in engineered outputs. `1 Cr = 1,00,00,000` (10 million); `1 L = 1,00,000`.
- **Dates** in CSV/Parquet are ISO `YYYY-MM-DD`; SQLite stores them as `TEXT`. `admission_month` / `YearMonth` are `YYYY-MM`.
- **Rates and shares** in CSV/Parquet are 0–1 decimals (e.g. `0.175` = 17.5%) unless the column name ends in `_pct` (then already in percent, e.g. `amount_diff_pct` = 2.1) or is a SQL/display percentage.
- **Hidden ground truth** columns (`is_fraud`, `fraud_type`, `ring_id`, `leakage_amount`, `should_have_paid`) exist only in `data/raw/claim_ground_truth.csv`, `data/raw/ground_truth_rings.csv`, `data/processed/oot_predictions.parquet` and `data/processed/model_metrics.json`. They are never model features and never appear in operational artifacts (`claims_scored.parquet`, Power BI `FactClaims`, SQLite `claims_scored`, audit list, monthly reports).

---

## 1. Raw data (`data/raw/`)

Generated deterministically by `src/data_generation.py` (`SEED = 42`).

### 1.1 `claims.csv` — 29,266 rows × 16 columns

| Column | Type | Description |
| --- | --- | --- |
| `claim_id` | text | Primary key, `CLM100001` … `CLM129266` |
| `patient_id` | text | FK → `patients.csv` (`P000001` … `P012000`) |
| `hospital_id` | text | FK → `hospitals.csv` (`H001` … `H060`) |
| `doctor_id` | text | FK → `doctors.csv` (`D0001` … `D0664`) |
| `procedure_code` | text | FK → `procedures.csv` (`PRC001` … `PRC040`) |
| `diagnosis_category` | text | Cardiology, Orthopedics, Oncology, General Surgery, Maternity, Neurology, Urology, ENT, Ophthalmology, Diagnostics |
| `diagnosis_severity` | text | Mild / Moderate / Severe |
| `admission_date` | date | 2024-01-01 … 2025-06-30 |
| `discharge_date` | date | `>= admission_date` |
| `los_days` | int | Length of stay = discharge − admission (days) |
| `claim_submitted_date` | date | `>= discharge_date` |
| `submission_lag_days` | int | Days from discharge to submission |
| `claim_amount` | int | Billed / claimed amount (INR) |
| `approved_amount` | int | Amount approved by the insurer (≤ claim; 0 for rejected/under review where not adjudicated) |
| `paid_amount` | int | Amount actually paid (≤ approved; 0 if not paid) |
| `claim_status` | text | Paid (83.7%), Partially Paid (7.9%), Under Review (5.6%), Rejected (2.8%) |

### 1.2 `patients.csv` — 12,000 rows

`patient_id`, `age`, `gender`, `city`, `state`, `policy_id`, `policy_type` (Retail / Group / Government), `sum_insured` (INR), `policy_start_date`. The master holds 12,000 policyholders; 10,101 of them have at least one claim in the book.

### 1.3 `hospitals.csv` — 60 rows

`hospital_id`, `hospital_name`, `city`, `state`, `tier` (Tier-1 Metro / Tier-2 / Tier-3), `bed_count`, `accreditation` (NABH / NABL / Not Accredited), `network_status` (Network / Non-Network).

### 1.4 `doctors.csv` — 664 rows

`doctor_id`, `doctor_name`, `specialization`, `primary_hospital_id`, `secondary_hospital_id` (may be blank), `experience_years`.

A doctor is **affiliated** with a hospital when it equals `primary_hospital_id` or `secondary_hospital_id`; otherwise the claim is non-empanelled (`is_non_affiliated_doctor = 1`).

### 1.5 `procedures.csv` — 40 rows

`procedure_code`, `procedure_name`, `category`, `benchmark_cost` (schedule reference rate, INR), `avg_los_days` (benchmark stay), `complexity` (Routine / Moderate / Complex).

### 1.6 `claim_ground_truth.csv` — 29,266 rows — **HIDDEN / VALIDATION ONLY**

| Column | Description |
| --- | --- |
| `claim_id` | Primary key |
| `is_fraud` | 1 if injected leakage claim (2,575 claims = 8.80%) |
| `fraud_type` | `none`, `upcoding` (728), `unnecessary_procedure` (409), `phantom_billing` (322), `duplicate` (556), `collusion_ring` (560) |
| `ring_id` | `RING-1` … `RING-4` for collusion-ring claims, blank otherwise |
| `claim_amount`, `paid_amount` | Copied from claims for convenience |
| `should_have_paid` | Counterfactual clean payment used to define leakage |
| `leakage_amount` | `paid_amount − should_have_paid`; total ₹ 22.46 Cr (10.0% of paid) |

### 1.7 `ground_truth_rings.csv` — 4 rows — **HIDDEN / VALIDATION ONLY**

`ring_id`, `hospital_id`, `hospital_name`, `city`, `doctor_id`, `doctor_name`, `category` — the four injected doctor-hospital collusion rings.

### 1.8 `generation_summary.json`

`seed`, `n_claims`, `n_patients`, `n_hospitals`, `n_doctors`, `n_procedures`, `period` (`["2024-01-01","2025-06-30"]`), `total_claim_amount`, `total_paid_amount`, `total_leakage`, `leakage_pct_of_paid`, `fraud_claims`, `fraud_rate_pct`, `by_type` (claims / leakage / paid per archetype), `ring_pairs` (4 injected rings).

---

## 2. Processed data (`data/processed/`)

### 2.1 `claims_scored.parquet` — 29,266 rows × 91 columns (the main analytical table)

One row per claim, everything known before an audit plus model outputs and top-3 SHAP drivers. No ground-truth columns.

| Group | Columns | Notes |
| --- | --- | --- |
| Identity & dates | `claim_id`, `patient_id`, `hospital_id`, `doctor_id`, `procedure_code`, `admission_date`, `discharge_date`, `claim_submitted_date` | IDs and ISO dates |
| Claim & context | `diagnosis_category`, `diagnosis_severity`, `claim_status`, `claim_amount`, `paid_amount`, `patient_age`, `gender`, `policy_type`, `policy_sum_insured`, `hospital_name`, `city`, `hospital_tier`, `network_status`, `doctor_name`, `procedure_name`, `procedure_category`, `procedure_complexity`, `benchmark_cost`, `avg_los_days`, `tier_median_ratio` | `tier_median_ratio` = median `claim_amount / benchmark_cost` of the hospital tier |
| Duplicate engine | `dup_group_id`, `dup_group_size`, `is_dup_suspect`, `dup_primary_claim_id`, `dup_days_gap`, `dup_amount_diff_pct`, `dup_submission_gap_days` | See §2.2 |
| Exposure engine | `allowed_amount`, `excess_exposure`, `duplicate_exposure`, `unnecessary_exposure`, `phantom_exposure`, `exposure_amount`, `exposure_reason` | See §2.6 for formulas |
| Model features | 44 numeric + 5 categorical names (see §2.7); stored on the same row as in `features.parquet` | 49 untransformed feature columns |
| Model outputs | `lr_prob`, `if_anomaly_pct`, `risk_score`, `risk_band`, `audit_rank` | `lr_prob` ∈ [0,1] (6-dp); `if_anomaly_pct` ∈ [0,1] percentile; `risk_score` = `100 × (0.80 × lr_prob + 0.20 × if_anomaly_pct)` rounded to 2 dp; `audit_rank` 1 = highest risk |
| Explainability | `top_driver_1`, `top_driver_1_shap`, `top_driver_2`, `top_driver_2_shap`, `top_driver_3`, `top_driver_3_shap`, `top_drivers_text` | Top 3 positive SHAP contributors (log-odds), pretty feature names; full matrix in `shap_values.parquet` |

`risk_band` is assigned by rank: **Critical** = top 2% (586 claims), **High** = next 6% (1,756), **Medium** = next 17% (4,975), **Low** = remaining 75% (21,949). Thresholds on the production score: Critical ≥ 98.82, High ≥ 58.57, Medium ≥ 16.09. Seven boundary ties exist (e.g. seven claims scoring exactly 98.82 include both Critical and High), because bands are cut by count, not only by score.

### 2.2 Duplicate engine outputs

- **`duplicate_pairs.csv`** (706 rows × 16): one row per resubmission pair — `dup_group_id`, `dup_group_size`, `primary_claim_id`, `duplicate_claim_id`, `patient_id`, `hospital_id`, `procedure_code`, `primary_admission`, `duplicate_admission`, `admission_gap_days` (vs primary), `primary_claim_amount`, `duplicate_claim_amount`, `amount_diff_pct`, `submission_gap_days`, `primary_submitted`, `duplicate_submitted`.
- **`duplicate_pairs_enriched.csv`** (706 rows × 29): adds `hospital_name`, `city`, `doctor_name` (of the resubmission), `procedure_name`, `duplicate_risk_score`, `duplicate_risk_band`, `duplicate_status`, `duplicate_paid`, `duplicate_exposure` (100% of resubmission `claim_amount`), `primary_status`, `primary_risk_score`, `primary_paid`, `amount_at_risk` (alias of `duplicate_exposure`).
- Cluster structure: 702 clusters = 698 pairs + 4 triples; 706 duplicate suspects in total.

### 2.3 Aggregate tables

**`hospital_summary.csv`** (60 rows): `hospital_id`, `hospital_name`, `city`, `state`, `tier`, `bed_count`, `accreditation`, `network_status`, `claims`, `claim_amount`, `paid_amount`, `exposure_amount`, `estimated_savings`, `high_risk_claims`, `critical_claims`, `pct_high_risk`, `avg_risk_score`, `avg_claim_amount`, `avg_ratio`, `excess_share`, `duplicate_suspects`, `non_affiliated_claims`, `mismatch_share`, `gap2_share`, `exposure_per_claim`, `exposure_pct_of_claimed`, `hospital_rank_by_exposure`.

**`doctor_summary.csv`** (664 rows): `doctor_id`, `doctor_name`, `specialization`, `claims`, `claim_amount`, `paid_amount`, `exposure_amount`, `estimated_savings`, `high_risk_claims`, `critical_claims`, `pct_high_risk`, `avg_risk_score`, `avg_ratio`, `excess_share`, `duplicate_suspects`, `non_affiliated_claims`, `non_affiliated_share`, `hospitals_billed`, `top_hospital_id`, `top_hospital_name`, `top_hospital_share`, `exposure_per_claim`, `doctor_rank_by_exposure`.

**`pair_summary.csv`** (1,741 doctor-hospital pairs): `pair_rank`, `doctor_id`, `doctor_name`, `hospital_id`, `hospital_name`, `city`, `hospital_tier`, `main_category`, `claims`, `claim_amount`, `paid_amount`, `exposure_amount`, `estimated_savings`, `high_risk_claims`, `critical_claims`, `pct_high_risk`, `avg_risk_score`, `avg_ratio`, `excess_share` (share of claims billed > 1.35× benchmark), `gap2_share`, `mismatch_share`, `non_affiliated_claims`, `non_affiliated_share`, `duplicate_suspects`, `doctor_total_claims`, `hospital_total_claims`, `pair_share_of_doctor`, `pair_share_of_hospital`, `volume_score` = `min(log1p(claims)/log1p(300), 1)`, `shrunk_high_share` = empirical-Bayes shrunk toward book average (prior weight m = 8), `ring_signal_score` (0–100), `ring_tier` (Priority investigation / Enhanced monitoring / Routine), `ring_suspect` (1 for the 4 Priority pairs).

**`procedure_summary.csv`** (40 rows): `procedure_code`, `procedure_name`, `category`, `complexity`, `benchmark_cost`, `benchmark_avg_los`, `claims`, `avg_claim_amount`, `median_claim_amount`, `p25_claim_amount`, `p75_claim_amount`, `p90_claim_amount`, `avg_ratio`, `p90_ratio`, `benchmark_gap_pct`, `excess_share`, `total_claim_amount`, `paid_amount`, `exposure_amount`, `estimated_savings`, `exposure_per_claim`, `high_risk_claims`, `critical_claims`, `pct_high_risk`, `avg_risk_score`, `avg_los_days_actual`.

**`monthly_summary.csv`** (18 rows, ordered by `admission_month`): `admission_month`, `claims`, `claim_amount`, `paid_amount`, `exposure_amount`, `estimated_savings`, `high_risk_claims`, `critical_claims`, `duplicate_suspects`, `avg_risk_score`, `avg_claim_amount`, `pct_high_risk`, `exposure_pct_of_claimed`, `exposure_mom_pct`, `claim_amount_mom_pct`, `paid_mom_pct`, `claims_mom_pct`, `month_label` (e.g. `Jan 2024`).

**`risk_band_summary.csv`** (4 rows): `risk_band`, `claims`, `claim_amount`, `exposure`, `avg_risk`, `avg_lr_prob`, `claim_share_pct`.

### 2.4 `book_summary.json`

Whole-book headline metrics used by reports and the dashboard: `total_claims` 29,266, `total_claim_amount` 2,506,292,400, `total_paid_amount` 2,246,599,500, `total_exposure` 393,923,192.87, `exposure_pct_of_claimed` 0.1572, `expected_savings` 220,596,988.01, `high_risk_claims` 2,342, `critical_claims` 586, `high_risk_share` 0.0800, `critical_share` 0.0200, `avg_risk_score` 17.04, `duplicate_suspects` 706, `ring_suspect_pairs` 4, `top5_claims` 1,464, `top5_exposure` 168,308,084.87, `top5_expected_savings` 94,252,527.53, `top250_exposure` 59,311,317.44, `top250_expected_savings` 33,215,345.77, `confirmation_rate` 0.70, `recovery_rate` 0.80, `first_admission` 2024-01-01, `last_admission` 2025-06-30.

### 2.5 Model & validation artifacts

| File | Shape | Contents |
| --- | --- | --- |
| `model_metrics.json` | — | `evaluation` (split, periods, n_train 19,070 / n_test 10,196, fraud rates, ROC-AUC, PR-AUC, Brier, P/R/F1 at 0.50 and best-F1, confusion matrix), `topk_risk_score_oot`, `topk_lr_only_oot`, `backtest_whatif_oot`, `final_model` (blend weights, band thresholds, LR & IF parameters, SHAP additivity error, base value), `assumptions`, `headline` (production top-5%/top-250 and holdout top-5% precision/recall/leakage captured) |
| `oot_predictions.parquet` | 10,196 × 14 | Holdout claims with hidden truth + model outputs: `claim_id`, `admission_date`, `hospital_id`, `procedure_code`, `claim_amount`, `paid_amount`, `exposure_amount`, `is_fraud`, `fraud_type`, `leakage_amount`, `lr_prob`, `if_anomaly_pct`, `risk_score`, `audit_rank_oot` |
| `roc_curve.csv` | 300 × 2 | `fpr`, `tpr` (holdout) |
| `pr_curve.csv` | 400 × 2 | `recall`, `precision` (holdout) |
| `calibration.csv` | 10 × 4 | `bin` (0–9), `mean_predicted`, `fraction_fraud`, `claims` |
| `topk_metrics.csv` | 9 rows | 1/2/5/10/20% coverage for `Risk Score (LR + Isolation Forest)` and 1/2/5/10% for `Logistic Regression only`: `audit_pct`, `claims_audited`, `fraud_claims_found`, `precision`, `recall`, `lift`, `leakage_captured`, `leakage_capture_rate`, `claim_amount_audited`, `exposure_audited`, `model` |
| `whatif_curve.csv` | 15 rows | Production coverage grid 0.5%, 0.75%, 1%, 1.5%, 2%, 3%, 4%, 5%, 6%, 7.5%, 10%, 12.5%, 15%, 20%, 25%: `audit_pct`, `claims_audited`, `claim_amount_audited`, `paid_amount_audited`, `exposure_audited`, `expected_savings`, `critical_claims`, `high_claims`, `avg_risk_score`, `fraud_flags` (queued claims with `lr_prob >= 0.50`) |
| `whatif_backtest.csv` | 15 rows | Holdout coverages 1%–25%: `audit_pct`, `claims_audited`, `fraud_claims_found`, `precision`, `recall`, `leakage_captured`, `leakage_capture_rate`, `exposure_audited`, `rule_estimated_savings`, `actual_vs_rule_estimate`, `total_paid_audited` |
| `shap_importance.csv` | 65 rows | `raw_feature` (pipeline column, e.g. `num__claim_to_benchmark`), `feature` (pretty name), `mean_abs_shap`, `mean_shap`, `direction` (+1 raises risk on average, −1 lowers), `importance_share_pct`; sorted by `mean_abs_shap` descending (no separate rank column — row order is the rank) |
| `shap_values.parquet` | 29,266 × 66 | `claim_id` + 65 raw feature columns in the same order as `shap_meta.json["raw_names"]`; float32 log-odds SHAP contributions from the production Logistic Regression |
| `shap_meta.json` | — | `raw_names`, `pretty_names`, `base_value_log_odds` (−5.7105), `additivity_max_error`, `note` |
| `feature_spec.json` | — | `numeric_features` (44), `categorical_features` (5), `feature_labels`, `category_labels`, `n_claims`, `n_dup_groups`, `n_dup_suspects`, `total_exposure` |
| `features.parquet` | 29,266 × 79 | Pre-scoring design table: IDs, dates, dimensions, duplicate + exposure columns, 44 numeric + 5 categorical features |

> **Share vs percentage convention.** In `data/processed/` CSV/JSON files, rates and shares (`pct_high_risk`, `excess_share`, `gap2_share`, `exposure_pct_of_claimed`, `pct_of_book`, etc.) are 0–1 fractions; display layers (Streamlit, Markdown reports) multiply by 100. `book_summary.json` keeps `exposure_pct_of_claimed`, `high_risk_share`, `critical_share` as fractions too. `reports/sql/*.csv` is written for analysts and uses display units (rupee crores and percentage points, e.g. `claimed_cr` 250.63, `pct_high_risk` 17.49), and SQLite rupee amounts are rounded to whole rupees (`SUM(exposure_amount)` = 393,923,185 vs 393,923,192.87 in parquet).

> `shap_values.parquet` holds float32 values; `base + Σ SHAP` reproduces the model log-odds of `lr_prob` (claims with `lr_prob` strictly between 1e-4 and 0.9999 agree to < 0.005 log-odds, measured 0.0048). The exact float64 additivity error reported in `model_metrics.json` is 1.4e-14.

### 2.6 Exposure engine definitions

For each claim:

```
allowed_amount       = benchmark_cost × tier_median_ratio × 1.25
excess_exposure      = max(claim_amount − allowed_amount, 0)
duplicate_exposure   = claim_amount if is_dup_suspect else 0
unnecessary_exposure = 0.8 × claim_amount if (complexity_idx − severity_idx) ≥ 2 else 0
phantom_exposure     = claim_amount if is_non_affiliated_doctor else 0
exposure_amount      = max(excess_exposure, duplicate_exposure, unnecessary_exposure, phantom_exposure)
exposure_reason      = label of the winning component, or "No rule-based exposure" when all are 0
```

Components are mutually exclusive by construction (only the largest is counted), so `exposure_amount` is never a sum of flags. `estimated_savings` (where present) = `exposure_amount × 0.70 × 0.80 = 0.56 × exposure_amount`.

### 2.7 Model feature columns

**Numeric (44):** `claim_amount`, `log_claim_amount`, `claim_to_benchmark`, `claim_to_tier_benchmark`, `excess_over_benchmark`, `amount_per_day`, `los_days`, `los_to_avg_ratio`, `submission_lag_days`, `is_weekend_admission`, `patient_age`, `policy_sum_insured`, `sum_insured_utilization`, `over_sum_insured`, `doctor_experience_years`, `complexity_idx`, `severity_idx`, `clinical_gap`, `is_clinical_gap2`, `category_mismatch`, `is_non_affiliated_doctor`, `is_dup_suspect`, `dup_group_size`, `dup_days_gap`, `dup_amount_diff_pct`, `patient_claim_count`, `doctor_volume`, `doctor_avg_ratio_loo`, `doctor_excess_share_loo`, `doctor_hospitals_count`, `doctor_hospital_share`, `doctor_nonaffiliated_share_loo`, `pair_volume`, `pair_avg_ratio_loo`, `pair_excess_share_loo`, `pair_gap2_share_loo`, `pair_cat_mismatch_share_loo`, `hospital_volume`, `hospital_avg_ratio_loo`, `hospital_excess_share_loo`, `hospital_gap2_share_loo`, `hospital_cat_mismatch_share_loo`, `hospital_dup_suspect_share_loo`, `hospital_proc_avg_ratio_loo`.

**Categorical (5, one-hot encoded → 21 columns):** `procedure_category`, `procedure_complexity`, `hospital_tier`, `policy_type`, `network_status`. Total transformed columns = 44 + 21 = **65**.

`_loo` suffix = leave-one-out peer mean for that group (the claim being scored is excluded so a claim never sets its own benchmark). Synonyms used in pretty names: `claim_to_benchmark` → "Claim vs benchmark rate", `claim_to_tier_benchmark` → "Claim vs tier-adjusted benchmark", `is_clinical_gap2` → "Complex procedure on mild diagnosis", `is_non_affiliated_doctor` → "Doctor not empanelled at hospital", `is_dup_suspect` → "Near-duplicate resubmission", `pair_volume` → "Doctor-hospital pair claim volume", etc. (`shap_meta.json["pretty_names"]` is the canonical mapping).

---

## 3. SQLite database (`data/claimshield.db`)

Loaded by `src/build_database.py` from the CSVs/Parquet; schema in `sql/01_schema.sql` and views/indexes in `sql/02_views_indexes.sql`.

**Tables:** `procedures`, `hospitals`, `doctors`, `patients`, `claims` (raw claims), `claims_scored` (the 91-column scored table in SQLite types with `estimated_savings` added), `hospital_summary`, `doctor_summary`, `pair_summary`, `procedure_summary`, `monthly_summary`, `risk_band_summary`, `duplicate_pairs_enriched`.

**Views**

| View | Grain | Use |
| --- | --- | --- |
| `vw_audit_worklist` | 1 row per claim (29,266) | Ranked worklist: rank, score, band, claim/exposure amounts, exposure reason, status, dates, hospital/doctor/procedure, top driver |
| `vw_risk_band_mix` | 4 bands | Band counts, claimed, exposure, expected savings, risk/physician probability averages |
| `vw_monthly_leakage` | 18 months | Monthly claims, claimed, paid, exposure, savings, high/critical counts, MoM % |
| `vw_hospital_outliers` | 60 hospitals | Hospital billing vs benchmark, excess share, high-risk share, exposure per claim |
| `vw_procedure_benchmark` | 40 procedures | Benchmark vs avg/median/P90 billed, ratios, excess share, exposure |
| `vw_ring_watchlist` | Pairs with ≥ 8 claims | Ring-signal components, score, tier, priority ordering |
| `vw_duplicate_pairs` | 706 resubmission pairs | Enriched duplicate pairs joined to claim context |

**Indexes:** claims by hospital, doctor, procedure, admission date, status; `claims_scored` by `audit_rank`, `risk_score DESC`, `risk_band`, hospital, doctor, procedure, admission month.

The 15 analyst queries in `sql/analytics_queries.sql` are parsed by `src/sql_runner.py` (`-- @query: <name>` blocks) and executed against this database; results land in `reports/sql/<name>.csv`.

---

## 4. Power BI pack (`data/powerbi/`)

All CSVs are UTF-8 with BOM (`utf-8-sig`) so Power BI Desktop reads `₹`-safe text and accents cleanly.

### 4.1 `FactClaims.csv` — 29,266 rows × 44 columns

`claim_id`, `admission_date`, `discharge_date`, `claim_submitted_date`, `admission_month`, `hospital_id`, `doctor_id`, `procedure_code`, `patient_id`, `patient_age`, `gender`, `policy_type`, `hospital_tier`, `network_status`, `diagnosis_category`, `diagnosis_severity`, `procedure_category`, `procedure_complexity`, `claim_status`, `claim_amount`, `paid_amount`, `benchmark_cost`, `los_days`, `claim_to_benchmark`, `exposure_amount`, `exposure_reason`, `estimated_savings`, `lr_prob`, `if_anomaly_pct`, `risk_score`, `risk_band`, `risk_band_order`, `high_risk_flag`, `audit_rank`, `is_dup_suspect`, `dup_group_id`, `is_non_affiliated_doctor`, `is_clinical_gap2`, `category_mismatch`, `top_driver_1`, `top_driver_1_shap`, `top_driver_2`, `top_driver_3`, `top_drivers_text`.

`estimated_savings` = `exposure_amount × 0.56` at the default assumptions (0.70 × 0.80).

### 4.2 Dimension tables

| File | Rows | Columns |
| --- | --- | --- |
| `DimHospitals.csv` | 60 | `hospital_id`, `hospital_name`, `city`, `state`, `tier`, `bed_count`, `accreditation`, `network_status`, `hospital_claims`, `hospital_exposure`, `hospital_high_risk_claims`, `pct_high_risk`, `hospital_avg_risk`, `hospital_rank_by_exposure` |
| `DimDoctors.csv` | 664 | `doctor_id`, `doctor_name`, `specialization`, `hospitals_billed`, `top_hospital_id`, `top_hospital_name`, `doctor_claims`, `doctor_exposure`, `doctor_high_risk_claims`, `pct_high_risk`, `doctor_avg_risk`, `non_affiliated_share` |
| `DimProcedures.csv` | 40 | `procedure_code`, `procedure_name`, `category`, `complexity`, `benchmark_cost`, `benchmark_avg_los`, `procedure_claims`, `avg_claim_amount`, `median_claim_amount`, `p90_claim_amount`, `avg_ratio`, `excess_share`, `total_claim_amount`, `procedure_exposure`, `pct_high_risk`, `procedure_avg_risk` |
| `DimRiskBand.csv` | 4 | `risk_band`, `band_order` (1 Critical … 4 Low), `definition`, `recommended_action`, `claims`, `exposure_amount` |
| `DimDate.csv` | 578 | `Date` (2024-01-01 … 2025-07-31; covers the 18 admission months plus a buffer month for month-end and trend visuals), `Year`, `Quarter`, `QuarterName`, `MonthNumber`, `MonthName`, `MonthShort`, `MonthYear` (for slicers), `YearMonth` (sort key), `MonthEnd`, `WeekdayName`, `IsWeekend` |

### 4.3 Supporting tables

- **`DuplicatePairs.csv`** (706 rows × 16): `dup_group_id`, `primary_claim_id`, `duplicate_claim_id`, `duplicate_risk_score`, `duplicate_risk_band`, `duplicate_status`, `duplicate_paid`, `duplicate_exposure`, `primary_status`, `primary_paid`, `hospital_name`, `doctor_name`, `procedure_name`, `admission_gap_days`, `amount_diff_pct`, `submission_gap_days`.
- **`MonthlySummary.csv`** (18 rows): same metrics as `monthly_summary.csv` plus `month_label`.
- **`PairWatchlist.csv`** (1,741 rows × 33): all doctor-hospital pairs with ring score components (`claims` … `volume_score`, `shrunk_high_share`, `ring_signal_score`, `ring_tier`, `ring_suspect`). Filter `claims >= 8` on the page to mirror the watchlist.

### 4.4 Measures and theme

- **`measures.dax`** — 30 ready measures grouped as Core (Total Claims, Total Claimed, Total Paid, Exposure Amount, Estimated Savings, Average Claim Amount, Avg Risk Score, Exposure % of Claimed), Risk mix (High Risk Claims/%/Claimed/Exposure, Critical Claims, Critical %, Exposure per High Risk Claim), Leakage typologies (Duplicate Suspects/Exposure, Clinical Mismatch Claims/Exposure, Non-Empanelled Billing Claims/Exposure), What-if (Top 5% Claims/Exposure/Expected Savings plus a dynamic `Audit Coverage` parameter recipe: `Audit List Size`, `Audit List Exposure`, `Audit List Expected Savings`, `Savings Curve`), and MoM (Claims MoM %, Exposure MoM %).
- **`ClaimShield_Theme.json`** — navy/teal report theme (colours, fonts, backgrounds) importable from *View → Themes*.

---

## 5. Reports and dashboard inputs

| File | Rows | Notes |
| --- | --- | --- |
| `reports/audit_list_top250.csv` | 250 | Ranked audit queue: `audit_rank` 1–250 by `risk_score`; 32 columns covering claim/exposure/dup/flag context and top SHAP drivers; no ground-truth columns |
| `reports/monthly/ClaimShield_Monthly_Leakage_Report_YYYY-MM.md` | 18 files | Ten-section monthly narrative and tables; `reports/ClaimShield_Monthly_Leakage_Report_LATEST.md` is a copy of the latest (2025-06) |
| `reports/monthly_leakage_index.csv` | 18 | One row per month: claims, claimed, paid, exposure, expected savings, high-risk claims, Critical claims, duplicate suspects, exposure MoM % |
| `reports/executive_summary.md` | — | Auto-generated from `book_summary.json`, `model_metrics.json`, summaries and monthly table |
| `reports/model_card.md` | — | Auto-generated model card: purpose, data, features, scoring, validation tables, SHAP, fairness/limitations |
| `reports/sql_analysis.md`, `reports/sql/*.csv` | 15 queries | SQL digest with up to 12 preview rows plus full CSV results |

The Streamlit dashboard reads the processed CSVs/Parquet/JSON, `data/raw/generation_summary.json`, `reports/monthly/*,` and formats currency with Indian digit grouping (`dashboard/data.py`).
