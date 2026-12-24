# ClaimClarity — Project Walkthrough & Interview Demo

> In one line: **ClaimClarity is an upload-first insurance analytics website** that cleans any insurance file (medical claims, complaints, or general policies/renewals) and turns it into readable summaries, risk rankings, an audit queue and downloadable reports.
>
> This document explains the whole project in plain English: what was built, how it works, the formulas, the numbers, what it deliberately does not do, and how to present it in an interview.

---

## 1. What problem does this project solve?

An insurance company receives thousands of claims every month. Auditing all of them manually is impossible because auditor capacity is limited. Two questions matter:

1. **Which claim should be reviewed first?** (prioritization)
2. **If we audit the top X% of claims, how much money can we save?** (budget planning)

ClaimClarity answers both:

- It ranks every claim with a **0–100 Risk Score**.
- For each flagged claim it shows **exposure (money at stake)** and **expected savings**.
- The **What-If Simulator** lets an auditor say "I can audit 5% of claims" and immediately see exposure, savings, audit cost and net benefit.
- Every decision is **explainable**: which rule fired, how far the bill is above benchmark, and which features pushed the model score up or down (SHAP).

One line is repeated everywhere:

> **A risk flag is a priority for human review, not proof of fraud.** The final decision belongs to the auditor or investigator.

---

## 2. The upload-first, session-only design

- **The homepage shows nothing pre-loaded.** No synthetic data, previous upload or statistics appear on their own.
- The user provides a file through **Upload Data**. The analysis lives only in that Streamlit session.
- **No history:** there is no database registry and no restoring of old uploads. A refresh or clear ends the session.
- **Privacy:** file-based work runs in a separate temporary directory that is deleted when the job finishes. There is no shared cache.
- The **ClaimClarity brand in the sidebar is clickable**: from any page it returns to the homepage while **preserving the current analysis**. A separate "Homepage" button is no longer needed.
- Navigation adapts to the data: a medical upload unlocks Audit Worklist etc., a complaint file unlocks Complaint Register etc., and a general file offers Records/Breakdown/Review Flags.

Supported formats (flexible mode): **CSV, TSV, delimited TXT, XLSX, JSON (array of records), JSONL/NDJSON, Parquet.**

---

## 3. The three analysis modes

| Mode | When to use it | Pages it unlocks |
| --- | --- | --- |
| **Medical claims · INR** | Inpatient claims with patient, hospital, doctor, procedure, billed amount and admission/submission date. Minimum 20 usable claims. | Audit Worklist, Providers & Ring Signals, Duplicate Detection, Procedure Benchmarking, What-If Simulator, Model Performance, Monthly Report |
| **Complaints** | Fields like `Company`, `File No.`, `Opened`, `Status` (optional: Recovery, Closed, Reason, Disposition…) | Complaint Register, Companies & Recoveries, Reasons & Outcomes, Monthly Report |
| **Flexible table** | Policy, renewal, commission, motor claims or any unfamiliar schema | Records, Breakdown, Review Flags, Monthly Report (when a valid date exists) |

Every mode also gets **Data Quality** (the cleaning report) and **Downloads** (cleaned CSV plus exports).

---

## 4. What the cleaning step does (summary)

- Types are auto-detected: ID, category, date, number, text. The user can override ambiguous fields.
- Missing or invalid dates and numbers become blank; empty rows are removed.
- Exact duplicate rows are **flagged**; removing them is the user's choice.
- **Missing money is not zero loss.** Unknown payments count as zero only with a visible warning.
- Mixed currencies disable the affected monetary comparisons (no exchange-rate assumptions).
- Complaint counts use **unique file numbers**; recovery is counted **once per file-company pair**, in the source currency.
- Medical: identifiers are preserved, a second hospital bill does not by itself establish doctor affiliation, and missing procedure complexity becomes a neutral model input.

---

## 5. Medical pipeline, end to end

```
Upload → normalize (ingest) → features (peer benchmarks, duplicates, clinical gaps)
       → model (LR + Isolation Forest → Risk Score) → exposure rules → savings
       → aggregates (hospital/doctor/pair/procedure/monthly) → dashboard + SQLite + Power BI + reports
```

### 5.1 Features (49 model inputs: 44 numeric + 5 categorical)

Examples:

- **Claim level:** billed amount, payment, payment gap, bill-to-benchmark ratio, length of stay.
- **Peer benchmarks (leave-one-out style):** doctor median bill, hospital median, doctor–hospital pair median, tier-adjusted ratio. This makes "how expensive is this doctor compared with peers" a fair comparison.
- **Clinical signals:** procedure complexity vs diagnosis severity gap, procedure-category mismatch, weekend admission.
- **Duplicates:** near-duplicate link, original claim ID, group size.
- **Affiliation:** whether the doctor is empanelled at the hospital.

### 5.2 Risk Score (0–100)

```
Medical Risk Score = 100 × (0.80 × LR_fraud_probability + 0.20 × IF_anomaly_percentile)
```

- **Logistic Regression** (interpretable, SHAP-friendly) + **Isolation Forest** (anomaly detection, 300 trees, contamination 0.08).
- Bands are quantile-based: **Critical = top 2%**, **High = next 6%**, **Medium = next 17%**, **Low = remaining 75%**.

### 5.3 Rule-based exposure (money at stake)

For each claim, the **largest applicable rule amount** is used (not the sum):

| Rule | Exposure |
| --- | --- |
| Near-duplicate resubmission | 100% of claim amount |
| Doctor not empanelled at hospital | 100% of claim amount |
| Complex procedure on mild diagnosis | 80% of claim amount |
| Billed above peer-tier allowance | Excess above `benchmark × tier_median_ratio × 1.25` |

> Why **max** instead of a sum? Counting the same bill twice would over-estimate. Each claim shows its strongest basis, and the drill-down lists every component separately.

### 5.4 Expected savings

```
Expected savings = Exposure × Confirmation rate × Recovery rate
Default: 70% × 80% = 56%
```

Both sliders (30%–100%) live in the sidebar, because confirmation rates differ per company.

### 5.5 Duplicate matching rule

Same **patient + hospital + procedure**, admission dates **within 3 days**, and billed amounts that **differ by no more than 8%** of the larger amount. Linked claims form transitive groups; the earliest submitted claim is treated as the original and the rest as suspects.

Example from the sample data: `CLM100014` (₹47,400, 3 Jan) and `CLM100164` (₹48,300, 6 Jan) share patient/hospital/procedure, are 3 days apart and differ by ~1.9% → duplicate suspect.

### 5.6 Doctor–hospital ring signal

```
ring_signal_score = 100 × (
    0.40 × shrunk_high_share + 0.20 × shrunk_excess_share +
    0.15 × shrunk_gap2_share  + 0.10 × shrunk_mismatch_share + 0.15 × volume_score
)
Priority investigation: score ≥ 45 and claims ≥ 15
Enhanced monitoring:    score ≥ 28 and claims ≥ 8
```

It catches repeated doctor–hospital combinations where high-risk claims, excess billing and clinical mismatch keep appearing together.

### 5.7 Prolonged stay: the honest position

- `los_days` and `los_to_avg_ratio = (los_days + 0.5) / (avg_los_days + 0.5)` are features and review flags.
- The Audit Worklist offers **"Over 10 days"** and **"Over twice the procedure reference"** filters.
- But there is **no fixed "+20 points if >10 days" rule**. In the sample, 148 claims stayed longer than 10 days and 137 of them had no injected fraud type, meaning long stays often have clinical explanations. A stay is therefore a **review signal**, not automatic rupee exposure.

---

## 6. Actual numbers from the synthetic benchmark

Offline generator (seed 42, fixed cutoff 2025-01-01, 18 months):

| Metric | Value |
| --- | --- |
| Claims | **29,266** (60 hospitals, 664 doctors, 40 procedures, 12,000 policyholders) |
| Period | Jan 2024 – Jun 2025 |
| Claimed / Paid | **₹250.63 Cr / ₹224.66 Cr** |
| Rule-based exposure | **₹39.39 Cr** (~15.7% of claimed) |
| Expected savings (all flags, 56%) | **₹22.06 Cr** |
| High + Critical | **2,342 claims (8.0%)** |
| Top 5% (1,464 claims) | **₹16.83 Cr exposure → ₹9.43 Cr expected savings** |
| Top 250 claims | ₹5.93 Cr → ₹3.32 Cr |
| Duplicate suspects | **706** (702 clusters, ₹5.14 Cr exposure) |
| Ring watchlist | 744 pairs; **4 Priority** (all four injected rings rank 1–4) |
| Holdout ROC-AUC / PR-AUC | **0.9896 / 0.9319** |
| Holdout top-5% audit | Precision **96.9%**, recall **54.2%**, leakage capture **63.9%** |
| Hidden ground truth | 2,575 fraudulent claims (8.8%), leakage **₹22.46 Cr** (10.0% of paid) |

> **Remember:** these are retrospective numbers on synthetic data. They demonstrate the pipeline and methodology, not real-world accuracy. Uploaded files use an adaptive split (latest ~25% of admissions), so figures can differ slightly (e.g. the sample CSV gives holdout ROC-AUC 0.9884 / PR-AUC 0.9259).

---

## 7. "The example project" vs actual ClaimClarity

An illustrative example (20,150 claims, ₹210 Cr, three leakage patterns, additive points, three bands) compared with the implementation:

| Point | The example | ClaimClarity (actual) |
| --- | --- | --- |
| Claims amount | 20,150 claims, ₹210 Cr | 29,266 claims, ₹250.63 Cr (synthetic benchmark) |
| Leakage patterns | Inflated bills, duplicates, prolonged stays | **5 injected archetypes:** upcoding, unnecessary procedures, phantom billing, collusion rings, near-duplicates (+ legitimate look-alikes) |
| Scoring | Additive points (rule sum) | **ML blend:** 80% LR probability + 20% Isolation Forest percentile |
| Risk bands | 3 fixed bands | **4 quantile bands:** Critical 2%, High 6%, Medium 17%, Low 75% |
| Exposure | Sum per rule | **Largest applicable rule** (to avoid double counting) |
| Prolonged stay | Fixed +20 points | Stay features + filters; **no fixed points**, because a long stay alone does not prove fraud |
| Benchmarking | Basic | Tier-adjusted peer benchmarks (doctor/hospital/pair) |
| Explainability | Points breakdown | Per-claim **SHAP waterfall** + rule components |
| Savings | Fixed formula | Editable confirmation/recovery sliders; **What-If Simulator** |
| Hospital comparison | Basic | Hospital scatter, outliers, ring watchlist |
| Audit prioritization | Sorted list | Ranked queue with filters (band, city, hospital, score, stay, search), Top 100/250/500 limit, CSV export |
| Validation | Not shown | Out-of-time holdout metrics + precision/recall/lift (when labels exist) |

Bottom line: the **spirit** of the example (bill inflation, duplicates, stays, savings) is present, but the implementation is **more detailed, explainable and conservative**.

---

## 8. Dashboard tour (6-minute demo)

1. **Homepage** — no data. Brand, workspace intro and 9 cards (Guide, Upload, Data Quality, Overview, Records, Breakdown, Review Flags, Monthly, Downloads).
2. **Upload Data** → select `real dataset/Synthetic_Medical_Claims.csv` → fields are detected → **Analyze data**. The `real dataset/practice/` folder holds 15 small files covering other insurance shapes (see its README).
3. **Data Quality** — rows received, rows excluded, missing fields. Say: "a missing payment is not treated as zero loss".
4. **Executive Overview** — KPIs: claims, billed, exposure, high-risk %. Band donut.
5. **Audit Worklist**:
   - Filter risk band → show "Critical only".
   - Show the **Top 500** limit and the **Over 10 days** filter.
   - Open a critical claim: dossier, signals, exposure build-up, SHAP waterfall.
   - Show the CSV download.
6. **Providers & Ring Signals** — hospital scatter + priority pair watchlist.
7. **Duplicate Detection** — explain one pair (CLM100014/CLM100164).
8. **Procedure Benchmarking** — Appendectomy: median billed vs benchmark.
9. **What-If Simulator** — set coverage 5%, cost ₹1,500/claim, confirmation 70%, recovery 80% → exposure vs savings vs audit cost vs net benefit.
10. **Model Performance** — ROC/PR, calibration, confusion matrix, SHAP importance. "Holdout 0.99 AUC is on the synthetic benchmark; real data needs revalidation."
11. **Downloads** — ZIP: cleaned data, SQLite, Power BI tables/theme, monthly reports.

---

## 9. SQL, Power BI and reports

- **SQLite analytics DB + 15 SQL queries** (`sql/analytics_queries.sql`): book KPIs, band mix, hospital/provider performance, duplicates, monthly leakage, ring pairs, top claims, savings.
- **Power BI pack:** star-schema CSVs (FactClaims, dimensions, CompanyRecoveries), DAX `measures.dax`, theme JSON.
- **Reports:** Executive Summary, Model Card, monthly leakage reports, audit list top 250, SQL digest.
- In the dashboard ZIP, monthly reports and the theme carry the `ClaimClarity_` prefix.

---

## 10. How to present it in an interview

### 60-second pitch

> "ClaimClarity is an end-to-end insurance claims analytics system. I generated a synthetic 29,266-claim book with realistic hospitals, doctors, seasonality and five fraud archetypes, plus legitimate look-alikes so simple rules aren't perfect oracles.
>
> Every claim is ranked before payment by a 0–100 Risk Score: 80% logistic-regression fraud probability plus 20% Isolation Forest anomaly percentile, over 49 leakage-safe features including leave-one-out peer benchmarks for each doctor, hospital and doctor–hospital pair. On an out-of-time holdout it reaches 0.99 ROC-AUC / 0.93 PR-AUC, and auditing the top 5% captures 63.9% of actual leakage at 96.9% precision.
>
> The system ships as a deterministic Python pipeline, 15 SQL queries, a Power BI pack, monthly reports, a Streamlit auditor dashboard with SHAP waterfalls, and a 25-test suite. The honest caveat: the data is synthetic, so the numbers prove the methodology, not real-world accuracy."

### Common questions and short answers

**Q: How is the risk score built?**
A: 80% supervised LR probability + 20% Isolation Forest anomaly percentile. Bands are quantile-based (Critical top 2%, High 6%, Medium 17%).

**Q: How does exposure relate to savings?**
A: Exposure = largest applicable rule (duplicate/phantom 100%, unnecessary 80%, benchmark excess). Savings = exposure × confirmation × recovery (default 70% × 80%).

**Q: How do you avoid double counting?**
A: Per claim we take the max applicable rule, not the sum; components are shown only for explanation.

**Q: How is the model trustworthy?**
A: Out-of-time split (tested on future data), calibration plot, precision/recall/lift, per-claim SHAP, and synthetic ground truth used only for validation (truth columns never enter the scored book).

**Q: What changes on real data?**
A: Labels are needed (confirmed investigation outcomes), hospital/procedure benchmarks must be refreshed, and thresholds tuned per company. Without labels the system shows heuristic priority and never fabricates validation metrics.

**Q: Privacy?**
A: Session-only, per-job temporary workspace, no history, no shared cache. Download before leaving.

---

## 11. Limitations (stated honestly)

- The data is **synthetic**; metrics speak to methodology, not production accuracy.
- Validation of uploaded files is retrospective; peer features are built from the whole book.
- Risk flags **do not prove fraud**; human review is required.
- Leakage detection depends on rule-based exposure; rules are business inputs and should be calibrated with the company.
- Medical mode is for INR inpatient claims; partial/non-INR data is explored in flexible mode without leakage scoring.
- Claims such as "8–12% industry leakage" are not asserted without an external source.

---

## 12. Commands

```powershell
# Dashboard
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py

# Tests
.\.venv\Scripts\python.exe -X utf8 tests\test_pipeline.py

# Offline benchmark pipeline (optional)
.\.venv\Scripts\python.exe run_pipeline.py
```

Latest test run: **25/25 passed**. The dashboard server runs at http://127.0.0.1:8501.
