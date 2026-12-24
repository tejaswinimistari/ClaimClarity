# ClaimClarity — Methodology

## Company uploads

Complete two-class outcomes support supervised fitting. The latest approximately 25% of admissions form the evaluation window when both time periods support it. A failed split suppresses validation. Absent, partial or single-class outcomes use heuristic training targets for logistic regression alongside unsupervised Isolation Forest. No validation scores are reported in that mode. SHAP explains the logistic component. The demo uses its fixed cutoff and counts below.

Supply `leakage_amount` or `should_have_paid` for monetary evaluation. Otherwise the full payment on a positive claim serves as a proxy for leakage. Peer statistics use the full dataset, so the holdout measures retrospective ranking.

This document explains how the ClaimClarity sample was generated, how claims become model features, how the risk score is validated, how exposure and savings are estimated, and how the doctor-hospital ring signal works. It closes with limitations and a production plan.

All numbers are from the shipped deterministic run (`SEED = 42`). Re-running `python run_pipeline.py` reproduces them.

---

## 1. Design principles

1. **Score before payment.** Every feature and rule uses information an insurer has at claim submission: claim facts, policy context, provider master data and the history of *submitted* claims. No payment outcome, no retrospective investigation result and no hidden label enters the feature matrix or an operational rule.
2. **Hidden ground truth for validation only.** The generator records which claims it corrupted, what type of fraud it injected, and the leakage in rupees. Those columns are never joined into `claims_scored.parquet`, the dashboard, SQLite operational tables, Power BI `FactClaims`, the audit list or monthly reports. Only `Model Performance`, the model card, this document and the test suite read them.
3. **Ground rules are imperfect on purpose.** The book includes benign claims that look like fraud under simple rules (staged procedures, visiting consultants, short-stay complex cases, mild upcoding). That is why the project blends rules (exposure) with a learned ranking (Risk Score) instead of equating "flagged" with "fraudulent".
4. **Every number carries a rupee value and a decision.** Flags are priced (exposure), savings are parameterised (confirmation × recovery), and the queue is ordered by expected value so an audit team knows what to open first.
5. **Reproducible and inspectable.** One seed, one pipeline command, saved intermediate artefacts, a SQL view layer, a model card, an executive summary and a plain-assert test suite.

---

## 2. Synthetic book of business

Generator: `src/data_generation.py`; configuration: `src/config.py`; outputs: `data/raw/`.

### 2.1 Dimensions and period

| Master | Rows | Notes |
| --- | --- | --- |
| `procedures.csv` | 40 | 10 clinical categories; benchmark rate, average length of stay (LOS), complexity (Routine / Moderate / Complex), selection weight. |
| `hospitals.csv` | 60 | 30 Tier-1 Metro, 20 Tier-2, 10 Tier-3 across Indian cities. Each hospital has a latent `cost_index` (Tier-1 ≈ 1.08, Tier-2 ≈ 0.93, Tier-3 ≈ 0.82) and a latent volume weight. Neither latent field is written to the public file. |
| `doctors.csv` | 664 | Indian naming; one primary hospital plus a secondary hospital for roughly 25% of doctors; specialisation aligned to clinical category; experience 2–38 years; latent `volume_factor`. |
| `patients.csv` | 12,000 | Age mixture, gender, city/state consistent with the hospital network, policy type (Retail 55% / Group 35% / Government 10%), sum insured (₹3 L–₹50 L), policy start date (2022–2023). 10,101 policyholders have at least one claim. |
| `claims.csv` | 29,266 | 2024-01-01 to 2025-06-30 (18 admission months). Claim IDs assigned chronologically by submission date. |

Generator parameters not stored in raw files (latent cost/volume indices, affiliation links, fraud flags) are written to `claim_ground_truth.csv`, `ground_truth_rings.csv` and `generation_summary.json` only.

### 2.2 How a clean claim is built

1. **Month** — admission month drawn with a 1.2% monthly growth trend and seasonality (monsoon Jul–Sep ×1.08, winter Dec–Feb ×1.05). Admission day is uniform within the month.
2. **Hospital** — sampled by the latent volume weight (larger hospitals get more claims).
3. **Procedure** — sampled by procedure selection weight × a tier/complexity multiplier (complex care skews to Tier-1 Metro; Tier-3 is mostly routine/moderate).
4. **Patient** — sampled with log-normal patient weights (some policyholders are frequent users), producing 1–19 claims per active patient.
5. **Diagnosis category** — matches the procedure category 92% of the time; 8% random category mismatch (real-world coding noise).
6. **Diagnosis severity** — conditional on complexity: Routine [Mild 70%, Moderate 25%, Severe 5%]; Moderate [20%, 60%, 20%]; Complex [9%, 45%, 46%]. Note that ~9% of genuinely complex procedures carry a mild diagnosis, so "complex on mild" is a signal, not proof.
7. **Length of stay** — `round(avg_los × LogNormal(0, 0.26))`, minimum 1 day when average LOS > 0; day-care procedures stay at 0.
8. **Submission lag** — 45% 0–3 days, 35% 4–7 days, 18% 8–15 days, 2% 16–30 days after discharge. (Two clean day-care claims end up with a submission timestamp one day before their same-day admission after date shifts — a minor synthetic quirk that ingestion should quarantine but the eight SQL data-quality checks do not test.)
9. **Clean bill** — `benchmark_cost × hospital cost_index × LogNormal(0, 0.10)`, rounded to ₹100 (minimum ₹1,000).
10. **Doctor** — sampled among doctors affiliated with that hospital and matching the procedure category; ring doctors (below) get a ×7 volume boost at their hospital.

### 2.3 Settlement (status, approved, paid)

After fraud overlays, every non-duplicate claim is settled (`_settle_claims`):

- Fraudulent claims are slightly more likely to be paid: Paid 88%, Partially Paid 7%, Under Review 3%, Rejected 2%. Clean claims: 83%, 8%, 6%, 3%. Realised mix: Paid 83.7%, Partially Paid 7.9%, Under Review 5.6%, Rejected 2.8%.
- Paid → `approved_amount = paid_amount = claim_amount`.
- Partially Paid → `approved_amount = paid_amount = claim_amount × Uniform(55%, 90%)`, rounded to ₹100.
- Under Review / Rejected → approved and paid are 0.

### 2.4 Injected fraud archetypes (hidden labels)

Fraud is overlaid on clean claims so that the counterfactual clean amount (`_clean_amount`) is known. The five labels are mutually exclusive.

| Archetype | Mechanic | Claims | Paid (₹ Cr) | Injected leakage (₹ Cr) | Leakage as % of paid |
| --- | --- | ---: | ---: | ---: | ---: |
| `upcoding` | 2.6% of clean claims: amount inflated ×1.30–1.90 (70%) or ×1.15–1.35 (30%, mild so it hides inside plausible hospital variation); 35% also pad LOS by 1–2 days. | 728 | 7.71 | 2.53 | 32.8% |
| `unnecessary_procedure` | 1.5% of clean claims: replaced with a complex procedure (usually from a different category), Mild diagnosis, LOS 0–2 days; only 20% of the bill is treated as legitimately payable. | 409 | 9.46 | 7.57 | 80.0% |
| `phantom_billing` | 1.2% of clean claims: doctor swapped to one not affiliated with the hospital; amount inflated ×1.45–2.15; nothing payable. | 322 | 4.72 | 4.72 | 100% |
| `duplicate` | 1.9% target share of the final book: near-duplicate resubmission of a clean *paid* claim — same patient, hospital, doctor, procedure and diagnosis; admission shifted by −3…+3 days (never outside the window), amount ×0.96–1.05, submitted 3–30 days later; settled like a new claim. | 556 | 4.19 | 4.19 | 100% |
| `collusion_ring` | Four injected doctor-hospital rings, 140 new claims each: a dedicated doctor at a chosen hospital repeatedly bills inflated claims (×1.35–1.85, or ×1.12–1.30 for 22% of claims); short LOS, mostly `Moderate`/`Mild` severity, elevated high-risk category. | 560 | 10.22 | 3.45 | 33.8% |
| **Total** | | **2,575 (8.80%)** | | **22.46** | **10.0% of ₹224.66 Cr paid** |

Ring set-up: RING-1 Dr. Aarti Singh @ Swasthya Health City, Chennai (Cardiology); RING-2 Dr. Kavita Khanna @ Sanjeevani Care Hospital, Hyderabad (Orthopedics); RING-3 Dr. Manoj Nair @ Vindhya Medical Centre, Mumbai (General Surgery); RING-4 Dr. Vivaan Yadav @ Prana Care Hospital, Indore (Oncology).

**Leakage definition** (in `claim_ground_truth.csv`): `leakage_amount = max(paid_amount − clean_payable, 0)` where `clean_payable = _clean_amount × (paid_amount / claim_amount)` and zero if nothing was paid. Labels exist for 2,575 claims, but 142 of those were never paid, so realised leakage comes from paid fraudulent claims only. `should_have_paid = min(paid_amount, clean_payable)`.

### 2.5 Benign look-alikes (deliberately injected, label `none`)

These claims are legitimate but trip the simple rules, so the rules alone cannot be the decision:

| Look-alike | Mechanic | What it stresses |
| --- | --- | --- |
| Visiting consultants / credentialing gaps | 1.8% of clean claims: doctor is non-affiliated with the hospital, normal amount. | "Doctor not empanelled" rule produces false positives (595 non-fraud claims, ₹5.0+ Cr exposure). |
| Staged / repeat-session care | Up to 150 clones of repeatable procedures (cataract/LASIK, lithotripsy, dialysis, etc.) 1–3 days after the original, amount within ±3%. | Duplicate detector produces 150 benign false positives. |
| High-billing visiting consultants | 0.45% of clean claims: non-affiliated doctor and amount ×1.25–1.50. | Both the non-affiliated rule and the >1.35× benchmark flag fire. |
| Complex procedure on mild diagnosis, early discharge | 110 clean claims: complex procedure, Mild diagnosis, LOS 0–1 day. | "Complex on mild" rule over-flags. |
| Mild upcoding | The 30% mild-upcoding branch keeps amounts close to plausible variation. | National benchmark alone misses it; peer-relative features are needed. |

Result on the shipped book: **2,339 of 2,575** fraudulent claims (90.8%) attract a rule-based exposure (₹24.14 Cr), while **1,818 non-fraudulent claims** (6.8%) also attract exposure (₹15.26 Cr) — 554 benchmark, 595 non-affiliated, 519 complex-on-mild, 150 duplicate suspects. This is why the worklist ranks claims by a learned Risk Score and why exposure is labelled "amount at risk", not "fraud".

---

## 3. Duplicate / near-duplicate detection

`src/features.py::detect_near_duplicates` runs before feature building because duplicate flags feed peer features.

**Link rule.** Two claims are linked when they share `patient_id`, `hospital_id` and `procedure_code` AND:

- admission dates are within **3 days** (absolute difference), and
- billed amounts differ by no more than **8%** of the larger amount.

**Clustering.** Links are grouped transitively with union-find. Within a cluster the earliest-submitted claim (tie-break: lowest `claim_id`, since claims are sorted by submission) is the **primary**; every other member is a **duplicate suspect** (`is_dup_suspect = 1`, `dup_primary_claim_id`, `dup_days_gap`, `dup_amount_diff_pct`, `dup_submission_gap_days`). Because union-find is transitive, one member of one triple sits 4 days from the primary in the enriched table even though every direct link is within 3 days (it links to the other duplicate, 1 day away); 705 of 706 pairs are within 3 days of the primary.

**Book result.** 706 duplicate suspects in 702 clusters: 698 pairs + 4 triples (1,408 claims in clusters). Against hidden truth: **recall 100%** (556/556 injected duplicate claims found) and **150 false positives** (legitimate staged/repeat sessions). The 150 are intentional; they keep the rule honest, and the Risk Score still separates most of them: injected duplicate claims have mean risk 88.4 with 91.7% in High/Critical vs 56.8 and 49% for the benign look-alikes on the same rule. A production deployment would add procedure-specific repeat-session windows (e.g., bilateral cataract allowed 14 days apart) and a manual override.

---

## 4. Feature engineering (`src/features.py`)

**44 numeric + 5 categorical features → 65 transformed columns** (44 standardised numeric + 21 one-hot categorical). No label-derived columns.

| Group | Features | Purpose |
| --- | --- | --- |
| Billing vs benchmark | `claim_amount`, `log_claim_amount`, `claim_to_benchmark`, `claim_to_tier_benchmark`, `excess_over_benchmark`, `amount_per_day` | Detect upcoding, unbundling and high-value claims. `claim_to_tier_benchmark` divides the claim-to-benchmark ratio by the median ratio of the hospital's tier, so a Tier-1 Metro hospital is not penalised for a costlier cost base. |
| Length of stay / submission | `los_days`, `los_to_avg_ratio`, `submission_lag_days`, `is_weekend_admission` | Anomalously short stay (unnecessary procedures) or padded stay (upcoding); late submission can signal cash-flow pressure or fabrication. |
| Policy / patient | `patient_age`, `policy_sum_insured`, `sum_insured_utilization`, `over_sum_insured`, `doctor_experience_years` | Utilisation and over-limit context. |
| Clinical plausibility | `complexity_idx`, `severity_idx`, `clinical_gap`, `is_clinical_gap2`, `category_mismatch` | `clinical_gap = complexity − severity` (Routine=1, Moderate=2, Complex=3; Mild=1, Moderate=2, Severe=3); `clinical_gap ≥ 2` is the "complex on mild" flag. |
| Duplicate signals | `is_dup_suspect`, `dup_group_size`, `dup_days_gap`, `dup_amount_diff_pct` | Captures both the rule flag and the degree of similarity. |
| Peer network | `patient_claim_count`, `doctor_volume`, `doctor_avg_ratio_loo`, `doctor_excess_share_loo`, `doctor_hospitals_count`, `doctor_hospital_share`, `doctor_nonaffiliated_share_loo`, `pair_volume`, `pair_avg_ratio_loo`, `pair_excess_share_loo`, `pair_gap2_share_loo`, `pair_cat_mismatch_share_loo`, `hospital_volume`, `hospital_avg_ratio_loo`, `hospital_excess_share_loo`, `hospital_gap2_share_loo`, `hospital_cat_mismatch_share_loo`, `hospital_dup_suspect_share_loo`, `hospital_proc_avg_ratio_loo` | Peer context for rings, outliers and upcoding. `excess_flag` = `claim_to_benchmark > 1.35`. |

**Leave-one-out (LOO) aggregates.** Every peer average or share for a doctor, doctor-hospital pair, hospital or hospital-procedure pair excludes the claim being scored: `LOO mean = (group sum − own value) / (group count − 1)`. A claim can never inflate its own group baseline, which matters for small groups. Cold-start fallbacks: doctor ratio → book mean; pair ratio → doctor LOO ratio; hospital-procedure ratio → hospital LOO ratio; shares → 0 or book mean for non-affiliation share.

**Categoricals.** `procedure_category` (10), `procedure_complexity` (3), `hospital_tier` (3), `policy_type` (3), `network_status` (2) — one-hot encoded inside the model pipeline.

---

## 5. Risk model and Risk Score (`src/model.py`)

### 5.1 Two models blended

**Logistic Regression (supervised).**

- Pipeline: `ColumnTransformer` (StandardScaler on the 44 numeric columns, OneHotEncoder on the 5 categoricals) → `LogisticRegression(C=1.0, solver="lbfgs", max_iter=4000, random_state=42)`.
- No class weights: the positive class (8.8%) is rare but not extreme, and keeping the raw prior means predictions are usable as probabilities (Brier 0.0178).
- Chosen for transparency, stable out-of-time behaviour and exact linear SHAP values.

**Isolation Forest (unsupervised).**

- `IsolationForest(n_estimators=300, contamination=0.08, random_state=42)` on the standardised 44 numeric features.
- `score_samples` → anomaly percentile: for the holdout, test scores are mapped through the empirical CDF of training anomaly scores (`searchsorted`); for production, `rankdata(method="average") / n`. Higher = more anomalous.
- Adds a label-free signal for unusual claims and protects the ranking when fraud patterns drift away from historical labels.

**Blend (0–100):**

```text
Risk Score = 100 × (0.80 × P_LR(fraud) + 0.20 × IF_anomaly_pct)
```

The weights are a deliberate design choice, not tuned on the holdout: the supervised probability dominates because it is the better-validated fraud signal, while one-fifth weight lets the unsupervised score lift novel high-value outliers. On the holdout, the blend captures **₹5.08 Cr (63.9%)** of leakage in its top 5% versus **₹4.85 Cr (61.0%)** for LR alone, even though LR alone finds one extra fraud claim (495 vs 494). LR alone is slightly better at 1–2% coverage by claim count; the blend is better by rupees at 5%.

### 5.2 Feature importance (production SHAP)

Top drivers by mean |SHAP| (log-odds), full list in `data/processed/shap_importance.csv`:

| Rank | Feature | Mean \|SHAP\| | Share of total | Direction |
| ---: | --- | ---: | ---: | :---: |
| 1 | Hospital avg billing vs benchmark (peer excl. self) | 2.079 | 14.69% | raises risk |
| 2 | Claim vs benchmark rate | 1.450 | 10.24% | raises risk |
| 3 | Doctor-hospital pair claim volume | 0.746 | 5.27% | raises risk |
| 4 | Claim vs tier-adjusted benchmark | 0.678 | 4.79% | raises risk |
| 5 | Near-duplicate resubmission | 0.511 | 3.61% | lowers on average* |
| 6 | Non-network hospital | 0.460 | 3.25% | raises risk |
| 7 | Doctor claim volume | 0.457 | 3.23% | lowers on average* |
| 8 | Moderate procedure | 0.429 | 3.03% | raises risk |
| 9 | Routine procedure | 0.423 | 2.99% | raises risk |
| 10 | Claim amount | 0.407 | 2.88% | lowers on average* |
| 11 | Network hospital | 0.377 | 2.66% | lowers risk |
| 12 | Retail policy | 0.331 | 2.34% | raises risk |

Top 10 features carry 54.0% of total attribution; the model is not a single-rule detector. \*A negative *mean* SHAP for a binary flag reflects that its positive value is rare and its negative value is the norm; per-claim SHAP can still be strongly positive for a flagged claim (e.g. `Near-duplicate resubmission` is the top positive driver for many duplicate suspects). Direction is context, not a causal sign.

---

## 6. Out-of-time validation

### 6.1 Protocol

- **Train:** admissions 2024-01-01 → 2024-12-31 (19,070 claims, fraud rate 8.73%).
- **Holdout:** admissions 2025-01-01 → 2025-06-30 (10,196 claims, fraud rate 8.93%). Never used for fitting, feature statistics or blend-weight selection.
- **Metrics:** ROC-AUC, PR-AUC (average precision), Brier score, precision/recall/F1 at 0.50 and at the best-F1 threshold, confusion matrix, 10-bin calibration, top-k audit precision/recall/lift/leakage capture for Risk Score and LR-only, and a what-if backtest at 1–25% coverage.
- **Production model:** refit on all 29,266 claims after validation to score the book and assign `audit_rank`. The holdout numbers are therefore a conservative proxy for how a model trained on the full book behaves on future claims. (Features for the holdout were computed on the full book, which is a minor optimistic leak relative to a strict point-in-time deployment; see Limitations.)

### 6.2 Headline holdout results

| Metric | Value |
| --- | ---: |
| ROC-AUC | **0.9896** |
| PR-AUC (average precision) | **0.9319** |
| Brier score | **0.0178** |
| Precision @ 0.50 | 0.8855 |
| Recall @ 0.50 | 0.8321 |
| F1 @ 0.50 | 0.8580 |
| Best-F1 threshold | 0.3226 |
| Best F1 (precision / recall) | 0.8795 (0.8588 / 0.9012) |
| Confusion matrix @ 0.50 | TN 9,187 · FP 98 · FN 153 · TP 758 |

**Top-k audit efficiency (holdout, ranked by Risk Score):**

| Coverage | Claims | Fraud found | Precision | Recall | Lift | Leakage captured | Share of holdout leakage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 102 | 99 | 97.1% | 10.9% | 10.9× | ₹1.45 Cr | 18.2% |
| 2% | 204 | 201 | 98.5% | 22.1% | 11.0× | ₹2.75 Cr | 34.5% |
| **5%** | **510** | **494** | **96.9%** | **54.2%** | **10.8×** | **₹5.08 Cr** | **63.9%** |
| 10% | 1,020 | 838 | 82.2% | 92.0% | 9.2× | ₹7.74 Cr | 97.3% |
| 20% | 2,040 | 882 | 43.2% | 96.8% | 4.8× | ₹7.92 Cr | 99.6% |

**Calibration.** Deciles of predicted probability are stored in `data/processed/calibration.csv` and plotted on the Model Performance page. Because the model is unweighted logistic regression, the mean predicted probability tracks the observed fraud rate closely (Brier 0.0178); the largest deviations are in the extreme deciles where counts are small.

**What-if backtest (holdout):**

| Coverage | Claims | Actual leakage captured | Rule-based exposure audited | Conservative saving estimate (56%) | Actual ÷ estimate | Total paid audited |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 102 | ₹1.45 Cr | ₹1.98 Cr | ₹1.11 Cr | 1.30× | ₹2.90 Cr |
| 2% | 204 | ₹2.75 Cr | ₹3.32 Cr | ₹1.86 Cr | 1.48× | ₹4.80 Cr |
| 5% | 510 | ₹5.08 Cr | ₹5.99 Cr | ₹3.35 Cr | 1.51× | ₹8.44 Cr |
| 10% | 1,020 | ₹7.74 Cr | ₹10.19 Cr | ₹5.71 Cr | 1.36× | ₹14.42 Cr |
| 20% | 2,040 | ₹7.92 Cr | ₹14.04 Cr | ₹7.86 Cr | 1.01× | ₹28.73 Cr |

The rule-based exposure is deliberately conservative: actual realised leakage is 1.0–1.5× the savings estimate across coverage levels. Business cases should quote the rule estimate; the ratio is upside on this synthetic book, not a promise.

---

## 7. Risk bands and audit rank

Bands are cut from the unrounded production score distribution so that the shape is predictable month after month and the audit team has a fixed capacity plan:

| Band | Definition | Claims | Score threshold (rounded) | Claimed | Exposure | Avg Risk Score | Avg LR prob |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Critical | top 2% | 586 | ≥ 98.82 | ₹14.51 Cr | ₹9.80 Cr | 99.52 | 0.9985 |
| High | next 6% (to top 8%) | 1,756 | ≥ 58.57 | ₹22.85 Cr | ₹14.79 Cr | 87.92 | 0.8754 |
| Medium | next 17% (to top 25%) | 4,975 | ≥ 16.09 | ₹71.30 Cr | ₹14.25 Cr | 22.11 | 0.0698 |
| Low | remaining 75% | 21,949 | < 16.09 | ₹141.96 Cr | ₹0.55 Cr | 8.02 | 0.0049 |

`audit_rank` 1…29,266 is the descending order of the unrounded score (deterministic tie-break). A small number of claims sit exactly on a rounded threshold (7 claims at 98.82 or 16.09 in this run), so recomputing bands from the *rounded* displayed score can move a handful of boundary claims by one band — the stored `risk_band` is authoritative. High/Critical: 2,342 claims (8.00%) carrying ₹24.59 Cr of exposure; hidden-truth fraud rate in High/Critical is 90.1% (2,110 of 2,342) with 11.3× lift in Critical and 9.9× in High. All 586 Critical claims lie in ranks 1–586, so 5% audit coverage (1,464 claims) sweeps the entire Critical band plus 878 High claims.

---

## 8. Rule-based exposure and expected savings

Exposure is computed in `src/features.py` from pre-payment facts only. Each basis is evaluated independently; **the largest applicable component is kept**, never their sum, because the same inflated bill should not be double-counted.

```text
allowed_amount       = benchmark_cost × tier_median_ratio × 1.25
                       where tier_median_ratio = median(claim_amount / benchmark_cost) in the hospital's tier
excess_exposure      = max(claim_amount − allowed_amount, 0)
duplicate_exposure   = claim_amount                      if is_dup_suspect
unnecessary_exposure = 0.80 × claim_amount               if is_clinical_gap2 (complexity − severity ≥ 2)
phantom_exposure     = claim_amount                      if is_non_affiliated_doctor
exposure_amount      = max(excess, duplicate, unnecessary, phantom)
exposure_reason      = label of the winning component (tie-break: duplicate → phantom → unnecessary → excess)
```

`tier_median_ratio` is the tier-level median of the claim-to-benchmark ratio (1.069 for Tier-1 Metro, 0.914 for Tier-2, 0.822 for Tier-3 in this book), so the benchmark allowance adapts to cost differences between tiers without being dragged by outliers. The 1.25 factor allows 25% above the tier-adjusted schedule benchmark before any excess is counted.

**Book result (29,266 claims, ₹39.39 Cr exposure):**

| Winning exposure basis | Claims | Exposure | Avg per flagged claim |
| --- | ---: | ---: | ---: |
| Complex procedure on mild diagnosis | 1,085 | ₹21.76 Cr | ₹2.01 L |
| Doctor not empanelled at hospital | 917 | ₹10.03 Cr | ₹1.09 L |
| Near-duplicate resubmission | 706 | ₹5.14 Cr | ₹0.73 L |
| Billed above peer-tier benchmark | 1,449 | ₹2.47 Cr | ₹0.17 L |
| No rule-based exposure | 25,109 | — | — |
| **Total** | **29,266** | **₹39.39 Cr** | |

Exposure equals 15.7% of total claimed (₹250.63 Cr). It is an **amount at risk**, not confirmed leakage; hidden-truth realised leakage is ₹22.46 Cr (10.0% of paid). Against ground truth, rules flag 2,339 of 2,575 fraud claims (90.8%, ₹24.14 Cr of exposure) and 1,818 of 26,691 clean claims (6.8%, ₹15.26 Cr) — the benign look-alikes.

**Expected savings** (a planning assumption, adjustable live in the dashboard sidebar and in the Power BI what-if parameter):

```text
Expected savings = exposure_amount × confirmation_rate × recovery_rate
Default: confirmation 70% × recovery 80% = 56% of exposure
```

- All flags: ₹39.39 Cr × 0.56 = **₹22.06 Cr**.
- Top 5% (1,464 claims): ₹16.83 Cr × 0.56 = **₹9.43 Cr**.
- Top 250 claims: ₹5.93 Cr × 0.56 = **₹3.32 Cr**.

Why two factors? Confirmation is the share of flagged exposure an auditor ultimately substantiates (documentation, medical review, patient contact); recovery is the share of confirmed leakage actually recovered (provider clawback, adjusted future claims, co-pay). Both are uncertain and should be benchmarked against a pilot. The dashboard's what-if simulator adds an illustrative audit cost per claim and reports gross savings, programme cost, net benefit and ROI.

---

## 9. Doctor-hospital ring signal

`src/aggregates.py::build_pair_summary` builds one row per doctor-hospital pair in the book (1,741 pairs). The aim is to surface collusion patterns without flagging every pair that happens to have one high-risk claim.

**Empirical-Bayes shrinkage.** Each pair-level rate is shrunk toward the book average with prior weight **m = 8 claims**:

```text
shrunk_high_share = (high_risk_claims + 8 × base_high) / (claims + 8)

base_high      = 8.00%   (share of book claims in High/Critical)
base_excess    = 5.43%   (share of book claims billed > 1.35× benchmark)
base_gap2      = 3.81%   (share of book claims with clinical gap ≥ 2)
base_mismatch  = 9.37%   (share of book claims with diagnosis category mismatch)
```

A pair with 1 claim and 1 high-risk claim shrinks to (1 + 8×0.08)/9 ≈ 18%, not 100%. The same shrinkage is applied to `excess_share`, `gap2_share` and `mismatch_share`.

**Ring-signal score (0–100):**

```text
volume_score = min( log(1 + claims) / log(1 + 300), 1 )        # saturates at 300 claims
ring_signal_score = 100 × ( 0.40 × shrunk_high_share
                          + 0.20 × shrunk_excess_share
                          + 0.15 × shrunk_gap2_share
                          + 0.10 × shrunk_mismatch_share
                          + 0.15 × volume_score )
```

**Tiers** (both a score and a volume condition must hold):

- **Priority investigation:** score ≥ 45 and claims ≥ 15 → open a provider investigation.
- **Enhanced monitoring:** score ≥ 28 and claims ≥ 8 → watch, sample audit.
- **Routine:** everything else.

The dashboard watchlist shows pairs with at least 8 claims (744 pairs in this book), sorted by score. **Result:** the four injected rings score 56.0, 54.4, 53.9 and 50.2 and are ranks 1–4 — all four are the only **Priority investigation** pairs and exactly match `ground_truth_rings.csv`. The next pair scores 26.4. No pair reaches the Enhanced-monitoring band in this run: the thresholds sit in a clear gap between the injected rings and normal high-volume pairs, which is convenient for demonstration but is a calibration choice that should be revisited on real data (there the score should be treated as a continuous triage signal).

Validation on hidden truth: the 4 ring pairs are RING-1…RING-4 with 560 injected collusion claims; every ring claim is captured by the top-4 pairs' claim pools because ring claims are generated only at those doctor-hospital pairs (plus boosted natural flow). No non-ring pair is labelled Priority. This is a synthetic-data result and mainly proves the detector recovers the planted structure; real-world ring detection needs link analysis, shared beneficiaries/addresses and claims-sequence patterns beyond what this pack includes.

---

## 10. What-if engine and monthly reports

**What-if curve** (`whatif_curve.csv`, 15 coverage steps from 0.5% to 25%): at each coverage `k = ceil(pct × N)`, take the top-k claims by `audit_rank`, sum `exposure_amount`, multiply by the savings factor (default 0.56), and count Critical/High claims in the queue. In the book:

| Coverage | Claims audited | Exposure reached | Share of all exposure | Expected savings (56%) |
| ---: | ---: | ---: | ---: | ---: |
| 1% | 293 | ₹6.48 Cr | 16.4% | ₹3.63 Cr |
| 2% | 586 | ₹9.80 Cr | 24.9% | ₹5.49 Cr |
| **5%** | **1,464** | **₹16.83 Cr** | **42.7%** | **₹9.43 Cr** |
| 10% | 2,927 | ₹28.48 Cr | 72.3% | ₹15.95 Cr |
| 15% | 4,390 | ₹34.46 Cr | 87.5% | ₹19.30 Cr |
| 20% | 5,854 | ₹37.79 Cr | 95.9% | ₹21.16 Cr |
| 25% | 7,317 | ₹38.84 Cr | 98.6% | ₹21.75 Cr |

Diminishing returns are steep: the first 2% of claims (586 Critical claims) carry 24.9% of exposure, and coverage beyond ~10% adds mostly High/Medium claims with much lower exposure per claim. The dashboard simulator uses the same cumulative curve with the live confirmation/recovery sliders and an illustrative audit cost; it also shows the holdout backtest (section 6.2) so a reviewer can see that the ranking generalises in time.

**Monthly leakage report** (`src/monthly_report.py`): one Markdown report per admission month (18) plus a latest copy and a CSV index. Each report has ten sections: (1) executive summary, (2) risk mix, (3) top hospitals by exposure, (4) procedure-wise cost benchmarking, (5) doctor-hospital watchlist with ≥5 claims that month, (6) near-duplicate clusters submitted that month, (7) first 10 claims on the audit worklist, (8) 12-month leakage trend, (9) recommended actions, (10) methodology and caveats. MoM percentages compare with the previous admission month. Latest month Jun 2025: 1,719 claims, ₹15.04 Cr claimed, ₹2.26 Cr exposure (−5.3% MoM), 136 High/Critical (35 Critical), 50 duplicate suspects. Because reports are generated from the operational scored table, they contain no hidden-truth columns.

**SQL layer.** `data/claimshield.db` holds 13 tables (raw dimensions and claims, plus `claims_scored`, summaries and duplicate pairs), 7 views and indexes. `sql/analytics_queries.sql` contains 15 analyst queries covering book KPIs, risk-band mix, monthly leakage trend, top audit worklist, what-if top-X%, hospital outliers, procedure benchmarking, duplicate clusters, ring watchlist, non-empanelled billing, clinical mismatch by hospital, channel mix, tier analysis, doctor volume outliers and 8 data-quality checks. `src/sql_runner.py` executes them and writes `reports/sql/*.csv` plus `reports/sql_analysis.md`. Data-quality checks all return zero violations (discharge before admission, paid > claim, negative paid, duplicate claim_id, missing master records, scored row count mismatch).

---

## 11. Quality gates and tests

`tests/test_pipeline.py` (plain asserts, no pytest dependency) verifies raw data integrity, scored table contract (score formula, bounds, bands, ranks), exposure recomputation, duplicate detection against hidden truth, ring-watchlist membership against injected rings, model metrics and top-k recalculated from holdout predictions, SHAP additivity and top-driver consistency, aggregates, SQLite views and all 15 SQL queries, Power BI exports and DAX/theme files, reports and monthly files, absence of ground-truth columns in operational artefacts, and that all eight Streamlit pages render under `streamlit.testing.v1.AppTest` with zero exceptions.

Run it with:

```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
```

---

## 12. Limitations

1. **Synthetic data and optimistic metrics.** The generator's fraud archetypes leave learnable traces (peer ratios, gaps, non-affiliation), so ROC-AUC 0.99 and precision 96.9% at 5% are an upper bound that proves the pipeline, not a forecast. Real claims are noisier, fraud adapts to controls, and confirmed-fraud labels are scarce and biased toward what was investigated.
2. **Point-in-time purity.** Out-of-time validation respects time in the train/test split and never uses labels, but features for holdout claims were computed with full-book history (e.g., LOO peer averages, duplicate clustering across the whole period, `tier_median_ratio` over all months). A production deployment must compute peer baselines and tier medians using data available at submission time and re-fit them on a schedule.
3. **Exposure rules are heuristics.** The 1.25× allowance, 80% unnecessary-procedure factor and threshold choices are business inputs, not estimated parameters. They over-count benign look-alikes and under-count fraud that hides within the allowance (the mild-upcoding branch). Exposure is an amount at risk, not a loss estimate.
4. **Savings assumptions are not measured.** 70% confirmation × 80% recovery = 56% is a planning default; real recovery depends on provider contracts, grievance processes and regulation. The holdout backtest ratio (actual leakage ÷ rule estimate ≈ 1.0–1.5×) is a property of this synthetic generator.
5. **Fixed benchmark schedule.** Procedure benchmark rates are static and not indexed for medical inflation or city-specific price levels; the tier median adjusts partially. Real benchmarks need periodic re-basing and validation against negotiated tariffs.
6. **Linear model with hand-crafted features.** Logistic regression was chosen for explainability and stability; it may miss non-linear interactions (e.g., doctor × procedure × tier combinations). The Isolation Forest partially compensates. Gradient-boosted trees would likely score higher on synthetic data but complicate calibration and per-claim explanation (TreeSHAP) and risk overfitting the synthetic archetypes.
7. **Rings are small and planted.** Four collusion rings are easy to recover in a controlled generator; the ring score has not been tested against adversarial or partially overlapping rings.
8. **Fairness and use.** No protected-group features are used directly, but age, geography (city/tier) and policy type can correlate with audit selection. The system must remain decision support for qualified auditors, never an automatic denial engine; flags should be monitored for disparate impact and reviewed with clinical governance.

---

## 13. Productionisation roadmap

1. **Pilot on historical confirmed audits** (12–24 months) with a pre-registered sample; recompute precision/recall, calibration, leakage captured at 5%/10% coverage and realised confirmation/recovery rates; replace the synthetic thresholds and exposure factors with estimated ones.
2. **Point-in-time feature store** (daily snapshot of peer benchmarks, tier medians, provider master and duplicate clusters) so training and scoring use only what was known at submission.
3. **Cost-sensitive thresholding.** Choose the Risk Score cut-off that maximises net benefit (`expected leakage avoided × recovery − audit cost`) given team capacity; the top-X% queue already expresses this in coverage terms.
4. **Feedback loop.** Record auditor dispositions (confirmed fraud, coding error, documentation gap, clean) and feed them back monthly; recalibrate or retrain on a rolling window, and monitor PSI/KS drift and score distribution.
5. **Control stack.** Pre-payment duplicate blocking with procedure-specific repeat windows; provider empanelment reconciliation before flagging non-affiliation; tiered review paths (documentation request → medical audit → SIU).
6. **Governance.** Model card refresh on every retrain, bias/disparate-impact monitoring by geography and policy type, audit trail for each flag and override, and IRDAI-aligned grievance handling (no automated denial without human review).
7. **Engineering.** Schedule the pipeline (Airflow/Prefect/cron), move SQLite to a warehouse for concurrency, serve scores via API to the claims system, and publish the Power BI report to a governed workspace replacing CSV refresh.
