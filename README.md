# ClaimClarity — Insurance analytics

[Project walkthrough and interview demo](docs/ClaimClarity_Walkthrough.md) · [Technical methodology](docs/methodology.md)

Run `.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py` from the project directory and open http://127.0.0.1:8501. The homepage starts empty. Use **Guide to the Website** or **Upload Data**. No offline generation step is required.

**Flexible table:** use CSV, TSV, delimited TXT, XLSX, JSON arrays of records, JSONL/NDJSON or Parquet. Select an Excel sheet for a single workbook. In a batch, each workbook uses its first sheet. Combine batches only when headers, units and row meanings match. The preview detects identifiers, categories, dates, numbers and text. Check the suggested date order and override ambiguous types. Empty records are removed; invalid dates and numbers become blank. Exact repeats are flagged and retained unless you opt to remove them.

**Executive Overview** profiles the fields. Recognized columns enable distinct policy, claim or member counts, median amounts, invalid coverage periods and payments above billed amounts. Loss ratio uses complete incurred losses and earned premium on the same basis, assuming additive rows in one currency. Check the accounting basis before using it. **Records**, **Breakdown** and **Review Flags** support searches, group comparisons and outlier review. A valid date enables **Monthly Report**. Unfamiliar fields remain available for exploration. Mixed currency markers disable affected monetary comparisons; no exchange rates are applied.

**Complaints:** include `Company`, `File No.`, `Opened` and `Status` or recognized equivalents. Optional fields include `Recovery`, `Closed`, `Reason`, `SubReason`, `Coverage`, `SubCoverage`, `Disposition`, `Conclusion`. Prefer ISO dates. Ambiguous dates default to the supplied file's month/day/year format. Closed and resolved statuses count as closed. Choose the flexible mode for event histories with multiple statuses per file.

- Detail rows preserve separate issues and outcomes. Exact repeats are removed after normalization. Rows without file numbers or usable opening dates are excluded.
- Counts use unique file numbers. Recovery uses one value per file and company, in the source currency. Missing or conflicting amounts are excluded from monetary totals. Use `CompanyRecoveries.csv` for sums in Power BI.
- Monthly figures group files by opening month. Closure rates reflect their current status. Resolution time uses closed files with valid dates. Missing categories appear as Unspecified.
- The **Downloads** ZIP includes four Power BI tables, SQLite and `reports/monthly_complaints.csv`. The original complaint source remains in `real dataset/` for manual selection.

**Medical claims:** Cleaning results appear on the overview and upload pages. Missing billed amounts and unusable dates are excluded, with submission dates used when available. Unknown payments contribute zero to paid totals. Use the cleaning report to review missing fields before interpreting results.

**Session privacy:** use de-identified exports. Results live in the current Streamlit session. File-based calculations use a separate temporary directory per job, cleaned up when it finishes or raises an exception. A forced process termination can interrupt cleanup. There is no upload registry, shared dashboard data cache or automatic restore. Click **ClaimClarity** above the sidebar menu to return home and retain the current analysis. Download needed files before **Upload Data**, **Clear session** or refreshing the page. Local source files, downloads, backups and any cloud-synced copies are managed separately.

## Medical audit workflow

ClaimClarity ranks medical claims by risk score for human review. It estimates potential leakage and answers:

> *"If we audit the top 5% of claims, how much can we save?"*

Select `real dataset/Synthetic_Medical_Claims.csv` for practice. It contains 29,266 generated claims, joined reference data and labeled outcomes. More practice files covering travel, life, property, liability, renewals, settlements, complaints, mixed currencies and messy exports are listed in [`real dataset/practice/README.md`](real%20dataset/practice/README.md). Outcomes are separated during medical ingestion. As with other uploaded files, validation uses the latest approximately 25% of admissions if both periods support evaluation. The standalone offline generator uses a fixed January 2025 cutoff. Validation results can therefore differ. Internal ClaimShield paths and export names remain for compatibility.

---

## Offline synthetic benchmark (seed 42, fixed cutoff)

| Metric | Value |
| --- | --- |
| Claims in book | **29,266** claims · 12,000 policyholders in the master (10,101 with claims) · 60 hospitals · 664 doctors · 40 procedures |
| Period | Jan 2024 – Jun 2025 (18 admission months) |
| Total claimed / paid | **₹ 250.63 Cr** claimed · **₹ 224.66 Cr** paid |
| Rule-based leakage exposure | **₹ 39.39 Cr** (15.7% of claimed value) |
| Expected savings on all flags | **₹ 22.06 Cr** (exposure × 70% confirmation × 80% recovery = 56%) |
| High / Critical claims | **2,342** (8.0%) — 1,756 High + 586 Critical (top 2%) |
| **Audit top 5%: 1,464 claims** | **₹ 16.83 Cr exposure → ₹ 9.43 Cr expected savings** |
| Audit top 250 claims | ₹ 5.93 Cr exposure → ₹ 3.32 Cr expected savings |
| Near-duplicate resubmissions | **706** suspects in 702 clusters (698 pairs + 4 triples), ₹ 5.14 Cr exposure |
| Doctor-hospital ring watchlist | 744 pairs with 8+ claims; **4 Priority investigation** (all four injected rings rank 1–4) |
| Out-of-time holdout (ROC-AUC / PR-AUC) | **0.9896** / **0.9319** (Brier 0.0178) |
| Holdout top-5% audit (510 claims) | Precision **96.9%**, recall **54.2%**, leakage captured **₹ 5.08 Cr = 63.9%** of holdout leakage |
| Hidden ground truth (validation only) | 2,575 fraudulent claims (8.8%), leakage ₹ 22.46 Cr = 10.0% of paid |

## Analyze a company export

1. Open **Upload Data**. Confirm **Medical claims · INR** only for inpatient data with at least 20 usable claims, positive INR billed amounts and admission or submission dates. Use ISO dates; ambiguous medical dates are day-first. Medical amounts round to whole rupees.
2. Include member identifiers, hospitals, doctors and procedures. Provide stable claim IDs and one row per claim; the first usable occurrence wins for repeated IDs. You can attach separate reference tables and completed investigation outcomes in the same upload.
3. Check **Detected fields**. For unusual headers enter e.g. `{"claims":{"claim_amount":"Invoice INR","admission_date":"Service Start"}}` under **Medical column mapping**. For partial or non-INR datasets, use **Flexible table**.
4. Choose **Analyze data**, then review **Data Quality** and **Executive Overview**. The sidebar shows the tools for the selected file. Missing or incomplete labels suppress validation; unlabeled scores are heuristic review priorities.

---

## Quick start (Windows PowerShell)

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch ClaimClarity (http://127.0.0.1:8501)
streamlit run dashboard/app.py

# 4. Run the self-contained test suite in a separate terminal
python tests/test_pipeline.py
```

Optional offline workflow: `python run_pipeline.py` writes synthetic results to `data/` and `reports/`. `python -m src.export_sample data/raw` rebuilds the standalone synthetic CSV. The CLI also accepts `--skip-generate` (reuse offline `data/raw/`) and `--steps <comma list>` for partial reruns, e.g.:

```powershell
python run_pipeline.py --skip-generate --steps aggregates,powerbi,database,sql,monthly,reports
```

The website always requires an explicit upload, including after offline runs.

---

## Repository map

```text
ClaimShield/
├── run_pipeline.py                 # One-command, 9-stage orchestrator
├── requirements.txt
├── src/
│   ├── config.py                   # Paths, seed, rules, band quantiles, blend weights
│   ├── analysis.py                 # Schema detection, flexible tables, isolated analysis
│   ├── complaints.py               # Complaint files, outcomes and recoveries
│   ├── ingest.py                   # Medical aliases, normalization and labels
│   ├── data_generation.py          # Synthetic book + hidden ground truth + look-alikes
│   ├── features.py                 # Duplicate detector, leave-one-out peer features, exposure rules
│   ├── model.py                    # OOT validation, LR + Isolation Forest, SHAP, audit ranks, what-if
│   ├── aggregates.py               # Hospital/doctor/pair/procedure/monthly summaries, ring score
│   ├── powerbi_export.py           # Star-schema CSVs, DAX measures, theme
│   ├── build_database.py           # SQLite loader
│   ├── sql_runner.py               # SQL analyst query library → CSV + Markdown digest
│   ├── monthly_report.py           # 18 monthly Markdown leakage reports
│   └── reporting.py                # Model card + executive summary
├── dashboard/
│   ├── app.py                      # Streamlit shell, sidebar nav, savings assumptions
│   ├── components.py               # CSS, hero header, KPI cards, callouts, chart styling
│   ├── data.py                     # Session loaders + Indian-format helpers
│   ├── views/                      # Upload, quality, analysis and download pages
│   └── assets/                     # Logo SVGs
├── data/
│   ├── raw/                        # Generated claims + dimension tables + hidden truth
│   ├── processed/                  # Scored claims (Parquet), SHAP, aggregates, metrics, curves
│   ├── powerbi/                    # FactClaims + dimensions + measures.dax + theme JSON
│   └── claimshield.db              # SQLite analytics database (tables + views + indexes)
├── sql/
│   ├── 01_schema.sql               # Claims / dimension / summary tables
│   ├── 02_views_indexes.sql        # 7 analyst views + indexes
│   └── analytics_queries.sql       # 15 documented analyst queries
├── reports/
│   ├── executive_summary.md        # One-page business readout
│   ├── model_card.md               # Purpose, validation, explainability, limitations
│   ├── audit_list_top250.csv       # Ranked audit queue (250 claims)
│   ├── sql_analysis.md             # Digest of SQL query results
│   ├── sql/*.csv                   # Full SQL result sets (15 files)
│   ├── monthly/                    # 18 monthly reports + LATEST copy
│   └── monthly_leakage_index.csv   # Month-by-month KPI index
├── docs/
│   ├── data_dictionary.md          # Every raw, processed and export column
│   ├── methodology.md              # Data design, features, model, validation, exposure rules
│   ├── powerbi_build_guide.md      # Load CSVs, relationships, measures, theme, page recipes
│   └── interview_guide.md          # Walkthrough script, Q&A, metrics cheat sheet
└── tests/
    └── test_pipeline.py            # Plain-assert test suite (no pytest needed)
```

---

## Pipeline stages

| # | Stage | Module | What it does |
| --- | --- | --- | --- |
| 1 | `generate` | `src/data_generation.py` | Builds the 29,266-claim book, dimensions, injected fraud (5 archetypes + 4 rings) and benign look-alikes; writes hidden `claim_ground_truth.csv`. |
| 2 | `features` | `src/features.py` | Near-duplicate clustering (union-find), 44 numeric + 5 categorical features, leave-one-out peer aggregates, four-rule exposure engine. |
| 3 | `model` | `src/model.py` | Out-of-time split (train 2024 / test Jan–Jun 2025): Logistic Regression + Isolation Forest → Risk Score; SHAP; top-k and what-if backtest; refits on the full book to score every claim and rank the audit list. |
| 4 | `aggregates` | `src/aggregates.py` | Hospital, doctor, doctor-hospital pair, procedure and monthly summaries; ring-signal score; enriched duplicate pairs; book summary. |
| 5 | `powerbi` | `src/powerbi_export.py` | Star-schema CSVs (`FactClaims`, 5 dimensions + `DuplicatePairs`, `PairWatchlist`), `measures.dax`, `ClaimShield_Theme.json`. |
| 6 | `database` | `src/build_database.py` | Loads SQLite database (`data/claimshield.db`) with tables, indexes and 7 views. |
| 7 | `sql` | `src/sql_runner.py` | Executes 15 analyst queries → `reports/sql/*.csv` + `reports/sql_analysis.md` (includes 8 data-quality checks). |
| 8 | `monthly` | `src/monthly_report.py` | Generates 18 monthly leakage reports, a `LATEST` copy and the monthly index. |
| 9 | `reports` | `src/reporting.py` | Generates the model card and executive summary from the latest artifacts. |

The pipeline is deterministic (seed 42) and prints a headline summary at the end.

---

## The Streamlit auditor command centre

After analyzing a medical upload, use the homepage or left sidebar:

| Page | What an auditor can do |
| --- | --- |
| **Executive Overview** | Whole-book KPIs, risk-band mix, monthly exposure and high-risk trend, top hospitals/procedures, audit triggers, SHAP drivers, ring-watchlist preview. |
| **Audit Worklist** | Filter by band, status, city, hospital, category, score, stay length, search and exposure. Limit the filtered CSV to 100, 250 or 500 highest-ranked matches. Click a row or use the picker to open a claim dossier with risk score, rule exposure, flags and a SHAP waterfall for the logistic component. |
| **What-If Simulator** | Choose audit coverage (1–25%), audit cost per claim and the sidebar savings assumptions. See exposure reached, gross savings, programme cost, net benefit, the full coverage curve, marginal return table, and an out-of-time holdout backtest. |
| **Providers & Ring Signals** | Hospital outlier scatter (billing vs benchmark × high-risk share × exposure), sortable outlier table, doctor-hospital ring watchlist (top 15 / all 8+ claim pairs) with pair drill-down (trend, procedure mix, riskiest claims), and doctor leaderboard. |
| **Duplicate Detection** | Resubmission clusters and pairs ranked by exposure and risk, monthly and admission-gap charts, filters by band/status/hospital, CSV download. |
| **Procedure Benchmarking** | Procedure averages against benchmark rates, billed ÷ benchmark histogram and hospital comparison. |
| **Model Performance** | Model facts and global SHAP importance. Eligible labeled datasets also show ROC, PR, calibration, confusion matrix, top-k efficiency and a holdout backtest. |
| **Upload Data** | Start fresh, select files, verify the mapping and review cleaning. |
| **Monthly Report** | Month selector with KPIs, concentration tables, resubmissions, trend highlight and the full generated Markdown report (downloadable). |

Global sidebar controls: **confirmation rate** (default 70%) and **recovery rate** (default 80%) drive every `expected savings` figure on every page. `Expected savings = exposure × confirmation × recovery`.

---

## Scoring, exposure and savings in one screen

**Risk Score (0–100)** = `0.80 × 100·P_LR(fraud) + 0.20 × percentile(IsolationForest)`

- **Logistic Regression:** C = 1.0, lbfgs, 65 transformed features (44 numeric standardised + 5 categorical one-hot), no class re-weighting so probabilities stay usable.
- **Isolation Forest:** 300 trees, contamination 0.08, unsupervised anomaly percentile.
- **Risk bands:** Critical = top 2% (586 claims, scores ≥ 98.82), High = next 6% (1,756), Medium = next 17% (4,975), Low = remaining 75% (21,949). `audit_rank` 1..29,266 is the risk-score order.

**Rule-based exposure** (pre-payment, per claim) = the **largest** applicable component:

| Basis | Exposure amount | Claims | Exposure |
| --- | --- | --- | --- |
| Complex procedure on mild diagnosis (clinical gap ≥ 2) | 80% of claim | 1,085 | ₹ 21.76 Cr |
| Doctor not empanelled at hospital | 100% of claim | 917 | ₹ 10.03 Cr |
| Near-duplicate resubmission | 100% of claim | 706 | ₹ 5.14 Cr |
| Billed above 1.25 × tier-adjusted benchmark | excess over allowed | 1,449 | ₹ 2.47 Cr |
| No rule-based exposure | 0 | 25,109 | — |

Components are not additive: the single largest applicable basis is kept (`exposure_reason` records it). **Expected savings** = exposure × confirmation (70%) × recovery (80%) = **56%**. Example: top 5% = ₹ 16.83 Cr × 0.56 = ₹ 9.43 Cr.

**What-if / holdout proof.** On the out-of-time holdout, auditing the top 5% by Risk Score (510 claims) would have carried a ₹ 3.35 Cr conservative estimate but actually contained **₹ 5.08 Cr** of leakage (1.51× the estimate) at 96.9% precision. The model under-promises on this synthetic book; real books should not assume that upside.

---

## SQL analytics library

`data/claimshield.db` (SQLite) contains the claims, dimensions, scored claims, summary tables, indexes and 7 views: `vw_audit_worklist`, `vw_risk_band_mix`, `vw_monthly_leakage`, `vw_hospital_outliers`, `vw_procedure_benchmark`, `vw_ring_watchlist`, `vw_duplicate_pairs`.

`sql/analytics_queries.sql` holds 15 documented queries (book KPIs, risk mix, monthly trend, top audit worklist, what-if top-X%, hospital outliers, procedure benchmarking, duplicate clusters, ring watchlist, non-empanelled billing, clinical mismatch by hospital, channel mix, tier analysis, doctor volume outliers, and 8 data-quality checks that all return zero violations). Results are written to `reports/sql/` and summarised in `reports/sql_analysis.md`.

```powershell
# Re-run only the SQL library
python run_pipeline.py --skip-generate --steps sql
```

---

## Power BI pack

`data/powerbi/` is ready for Power BI Desktop (all CSVs are UTF-8 with BOM for straightforward import):

- `FactClaims.csv` (29,266 rows × 44 columns), `DimHospitals`, `DimDoctors`, `DimProcedures`, `DimRiskBand`, `DimDate` (578 dates, includes `YearMonth` — sort `MonthYear` by it), `DuplicatePairs` (706 rows), `MonthlySummary` (18 rows), `PairWatchlist` (1,741 rows).
- `measures.dax` — core volume/value, risk-mix, leakage-typology, top-5% and dynamic what-if measures.
- `ClaimShield_Theme.json` — navy/teal theme to import via *View → Themes → Browse for themes*.

Step-by-step relationship setup, measure definitions, page recipes and refresh workflow are in [docs/powerbi_build_guide.md](docs/powerbi_build_guide.md).

---

## Reports and artifacts

| Artifact | Location |
| --- | --- |
| Executive summary (one page) | `reports/executive_summary.md` |
| Model card | `reports/model_card.md` |
| Ranked audit queue (250 claims) | `reports/audit_list_top250.csv` |
| Monthly leakage report, latest | `reports/ClaimShield_Monthly_Leakage_Report_LATEST.md` |
| All 18 monthly reports | `reports/monthly/ClaimShield_Monthly_Leakage_Report_YYYY-MM.md` |
| Monthly leakage index | `reports/monthly_leakage_index.csv` |
| SQL digest + result sets | `reports/sql_analysis.md`, `reports/sql/*.csv` |
| Scored claim book (91 columns) | `data/processed/claims_scored.parquet` |
| SHAP values / importance | `data/processed/shap_values.parquet`, `shap_importance.csv` |
| Model metrics (validation + headline) | `data/processed/model_metrics.json` |
| Book summary | `data/processed/book_summary.json` |
| Power BI pack | `data/powerbi/` |
| SQLite database | `data/claimshield.db` |

The table lists offline outputs. Dashboard users can download the reports, SQLite, SHAP and Power BI files for their current medical upload under **Downloads**. In the ZIP, monthly reports and the Power BI theme use the `ClaimClarity_` prefix. The website uses a locally bundled [Space Grotesk font](dashboard/assets/SpaceGrotesk-OFL.txt).

---

## Tests and quality gates

```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
```

`tests/test_pipeline.py` is a plain-assert suite (no pytest dependency) that checks dataset integrity, duplicate-detector recall, Risk Score bounds and formula, risk-band counts and ordering, exposure-rule recomputation, SHAP additivity, validation metrics and monotonic top-k tables, aggregate/ring-watchlist consistency, SQL views and data-quality checks, Power BI exports, report presence, **no ground-truth leakage into operational artifacts**, and that every Streamlit page renders without exceptions via `streamlit.testing.v1.AppTest`.

---

## Reproducibility notes

- Everything is deterministic from `src/config.py` (`SEED = 42`); reruns rewrite the raw CSVs, scored Parquet, database, exports and reports.
- Python 3.14.2 with pinned versions in `requirements.txt`. The test suite builds its own temporary benchmark and exercises separate dashboard sessions.
- `sql` and `reports` numbers are computed from the artifacts; `expected savings` defaults are 70% × 80%, adjustable live in the Streamlit sidebar. The Power BI pack carries both the 0.56 default and an optional dynamic `Audit Coverage` parameter recipe.

---

## Documentation

- [docs/methodology.md](docs/methodology.md) — data design, features, models, validation protocol, exposure rules, ring score, limitations and production plan.
- [docs/data_dictionary.md](docs/data_dictionary.md) — every raw, processed, aggregate, SQL and Power BI column.
- [docs/powerbi_build_guide.md](docs/powerbi_build_guide.md) — build the Power BI report from the shipped pack.
- [docs/interview_guide.md](docs/interview_guide.md) — demo script, likely questions and crisp answers, numbers to remember.
