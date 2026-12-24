# ClaimClarity — Power BI Build Guide

Analyze the selected file in ClaimClarity, then use **Downloads** to save the ZIP. Extract it to an approved location and point Power BI Desktop at the extracted `data/powerbi/` folder. Use `CompanyRecoveries` for complaint recovery sums. The examples below use the offline medical demo. The theme file in the dashboard ZIP is `ClaimClarity_Theme.json`.

The pipeline exports a ready-to-import Power BI pack into `data/powerbi/`:

| File | Grain | Rows | Role |
| --- | --- | ---: | --- |
| `FactClaims.csv` | 1 claim | 29,266 | Main fact table (44 columns: claim facts, exposure, Risk Score, band, rank, top-3 SHAP drivers). |
| `DimHospitals.csv` | 1 hospital | 60 | Hospital slicer attributes + pre-computed hospital summary columns. |
| `DimDoctors.csv` | 1 doctor | 664 | Doctor slicer attributes + pre-computed doctor summary columns. |
| `DimProcedures.csv` | 1 procedure | 40 | Procedure attributes, benchmark cost and schedule rate. |
| `DimRiskBand.csv` | 1 band | 4 | Band definition, recommended action and display order. |
| `DimDate.csv` | 1 date | 578 | Calendar 2024-01-01 → 2025-07-31 (18 admission months + buffer). |
| `DuplicatePairs.csv` | 1 resubmission pair | 706 | Near-duplicate suspects with exposure and risk band. |
| `MonthlySummary.csv` | 1 admission month | 18 | Pre-aggregated monthly leakage KPIs. |
| `PairWatchlist.csv` | 1 doctor-hospital pair | 1,741 | Ring-signal score components and tiers (filter `claims >= 8` for the watchlist). |
| `measures.dax` | — | 30 measures | Copy/paste DAX: core, risk mix, typologies, static + dynamic what-if, MoM. |
| `ClaimShield_Theme.json` | — | — | Navy/teal report theme. |

> **No `.pbix` is shipped.** A Power BI report file can only be authored in Power BI Desktop; this guide is the reproducible build recipe. All CSVs are UTF-8 with BOM so rupee-safe text and names import cleanly into Power BI Desktop (Windows).

---

## 1. Import the CSVs

1. Open Power BI Desktop → **Home → Get data → Text/CSV**.
2. Multi-select these nine files from `data/powerbi/`: `FactClaims.csv`, `DimHospitals.csv`, `DimDoctors.csv`, `DimProcedures.csv`, `DimRiskBand.csv`, `DimDate.csv`, `DuplicatePairs.csv`, `MonthlySummary.csv`, `PairWatchlist.csv`.
3. For each file click **Transform Data** (do not load straight away) and confirm:
   - **FactClaims**: `admission_date`, `discharge_date`, `claim_submitted_date` → *Date*; `claim_amount`, `paid_amount`, `benchmark_cost`, `exposure_amount`, `estimated_savings` → *Fixed decimal number* or *Decimal number*; `risk_score`, `lr_prob`, `if_anomaly_pct`, `claim_to_benchmark` → *Decimal number*; `audit_rank`, `los_days`, `risk_band_order`, `high_risk_flag`, `is_dup_suspect`, `is_non_affiliated_doctor`, `is_clinical_gap2`, `category_mismatch`, `patient_age` → *Whole number*. Leave `claim_id`, `hospital_id`, `doctor_id`, `procedure_code`, `patient_id`, `risk_band`, `exposure_reason` as *Text*.
   - **DimDate**: `Date` and `MonthEnd` → *Date*; `Year`, `Quarter`, `MonthNumber` → *Whole number*.
   - **DimRiskBand**: `band_order` → *Whole number*; `exposure_amount` → *Decimal number*.
   - **DimHospitals / DimDoctors / DimProcedures**: numeric summary columns → *Whole/Decimal number*; `*_id` and names → *Text*.
   - **DuplicatePairs / PairWatchlist / MonthlySummary**: numeric columns as numbers, names/IDs as text.
4. Click **Close & Apply**. Rename the queries (optional but recommended) exactly as the files: `FactClaims`, `DimHospitals`, `DimDoctors`, `DimProcedures`, `DimRiskBand`, `DimDate`, `DuplicatePairs`, `MonthlySummary`, `PairWatchlist`. The DAX in `measures.dax` assumes these table names.

---

## 2. Build the data model

Open **Model view**.

### 2.1 Relationships (all single-direction, dimension → fact)

| From (one side) | To (many side) | Cardinality | Cross-filter |
| --- | --- | --- | --- |
| `DimDate[Date]` | `FactClaims[admission_date]` | One to many | Single |
| `DimHospitals[hospital_id]` | `FactClaims[hospital_id]` | One to many | Single |
| `DimDoctors[doctor_id]` | `FactClaims[doctor_id]` | One to many | Single |
| `DimProcedures[procedure_code]` | `FactClaims[procedure_code]` | One to many | Single |
| `DimRiskBand[risk_band]` | `FactClaims[risk_band]` | One to many | Single |
| `DuplicatePairs[duplicate_claim_id]` | `FactClaims[claim_id]` | Many to one | Single |

Notes:

- **Mark `DimDate` as the date table:** right-click `DimDate` → *Mark as date table* → `Date`. The MoM measures (`DATEADD(DimDate[Date], -1, MONTH)`) require it. The calendar has contiguous dates with no gaps.
- `DuplicatePairs[duplicate_claim_id]` is unique (706 rows), so the relationship to `FactClaims[claim_id]` is many-to-one. Use it for a duplicate page where a `FactClaims` measure can be sliced by `DuplicatePairs[hospital_name]` or `duplicate_risk_band`. Do **not** relate `primary_claim_id` as well.
- `PairWatchlist` and `MonthlySummary` are **disconnected** helper tables. Their metrics are row-level numbers (ring score, claims, exposure) that are correct only at their own grain; connecting them to `FactClaims` would double-count. Keep them disconnected and use their own columns in visuals (`SUM(PairWatchlist[exposure_amount])`, `AVERAGE(PairWatchlist[ring_signal_score])`, etc.). `MonthlySummary` is optional — the same numbers are available from `FactClaims` sliced by `DimDate`.
- The summary columns on `DimHospitals` / `DimDoctors` / `DimProcedures` (e.g. `hospital_exposure`, `procedure_exposure`) are convenience snapshots for tables on those dimensions. If you use them, hide them from report view on the FactClaims-based pages or label them clearly, because they do not respond to a `DimDate` slicer. Prefer DAX measures in visuals that sit on `FactClaims`.
- In **FactClaims**, select the `risk_band` column → *Column tools → Sort by column → `risk_band_order`* so Critical, High, Medium, Low sort correctly. In **DimRiskBand**, sort `risk_band` by `band_order`; in **DimDate**, sort `MonthYear` by `YearMonth` and `MonthShort` by `MonthNumber`.
- Hide technical columns from report view (right-click → *Hide in report view*): `DimDate[YearMonth]`, `FactClaims[risk_band_order]`, `FactClaims[high_risk_flag]`, the three `*_shap` value columns (keep them available as tooltips), `DimHospitals[hospital_claims]`, `DimDoctors[doctor_claims]`, etc. Keep `audit_rank`, `risk_score`, `exposure_amount`, `exposure_reason`, `top_drivers_text`, and the flags visible.
- Set data categories: `DimHospitals[city]` → *City*, `DimHospitals[state]` → *State or Province*.

---

## 3. Add the DAX measures

Open `data/powerbi/measures.dax`. Every measure name is followed by `=` and usually a multi-line expression. Add them in **Report view → Home → New measure** (or use *Enter data / TMDL* if you prefer) one block at a time. If the pasted text has a leading `//` comment block at the top, skip those comment lines.

**Core (8)**

```dax
Total Claims = COUNTROWS(FactClaims)
Total Claimed = SUM(FactClaims[claim_amount])
Total Paid = SUM(FactClaims[paid_amount])
Exposure Amount = SUM(FactClaims[exposure_amount])
Estimated Savings = SUM(FactClaims[estimated_savings])
Average Claim Amount = DIVIDE([Total Claimed], [Total Claims])
Avg Risk Score = AVERAGE(FactClaims[risk_score])
Exposure % of Claimed = DIVIDE([Exposure Amount], [Total Claimed])
```

**Risk mix (7)**: `High Risk Claims`, `Critical Claims`, `High Risk %`, `Critical %`, `High Risk Claimed`, `High Risk Exposure`, `Exposure per High Risk Claim`. They use `CALCULATE(..., KEEPFILTERS(FactClaims[risk_band] IN {"Critical", "High"}))` so they respect slicers.

**Leakage typologies (6)**: `Duplicate Suspects`, `Duplicate Exposure`, `Clinical Mismatch Claims`, `Clinical Mismatch Exposure`, `Non-Empanelled Billing Claims`, `Non-Empanelled Exposure`.

**Static what-if (3)**: `Top 5% Claims` (`ROUNDUP(COUNTROWS(ALL(FactClaims)) * 0.05, 0)` = 1,464), `Top 5% Exposure` (₹16.83 Cr), `Top 5% Expected Savings` (₹9.43 Cr at 0.70 × 0.80). These ignore slicers by design (they describe the whole book).

**MoM trend (2)**: `Claims MoM %`, `Exposure MoM %` — require `DimDate` to be marked as the date table.

**Dynamic what-if (4)** — set up the parameter first:

1. **Modeling → New parameter → Numeric range**: Name `Audit Coverage %`; Min `0.01`, Max `0.25`, Increment `0.005`, Default `0.05`. Power BI creates the parameter table `'Audit Coverage'` with column `[Audit Coverage]` and a slicer on the report canvas. Rename the canvas slicer title to **Audit coverage (% of book)** and format the value as a percentage.
2. **Modeling → New table** (DAX):

```dax
AuditScenario = SELECTCOLUMNS(GENERATESERIES(0.005, 0.25, 0.005), "Audit %", [Value])
```

This disconnected table drives the curve; format `AuditScenario[Audit %]` as a percentage.
3. Add the four dynamic measures from `measures.dax`: `Audit List Size`, `Audit List Exposure`, `Audit List Expected Savings`, `Savings Curve`.
4. Plot `Savings Curve` (Y) against `AuditScenario[Audit %]` (X) as a line chart. Check that at 5% it reads ≈ ₹9.43 Cr and the cards read 1,464 claims / ₹16.83 Cr / ₹9.43 Cr (at the default 0.05 parameter).

> The measures use fixed assumptions **confirmation 70% × recovery 80% = 0.56**. If you want the assumptions adjustable in Power BI too, create two more numeric parameters and replace `0.70 * 0.80` in `Top 5% Expected Savings`, `Audit List Expected Savings` and `Savings Curve` (and the `0.56`-style logic) with `[Confirmation Rate Value] * [Recovery Rate Value]`. The Streamlit dashboard already exposes both sliders live.

Formatting: select each measure → *Measure tools* → set format to *Whole number* (counts) or *Fixed decimal / Decimal number* (currency, scores); use `₹` custom format or `Rs` if the locale lacks the rupee symbol. A simple currency format string for Indian grouping is `"₹" #,##0` (Power BI uses the locale's digit grouping; for exact lakh/crore grouping set the file locale to English (India)).

---

## 4. Apply the theme

**View → Themes → Browse for themes → `data/powerbi/ClaimShield_Theme.json`**. Theme name: *ClaimClarity Executive*; palette navy `#0B1F3A`, teal `#0E7C7B`, red `#C0392B`, orange `#E67E22`, yellow `#F1C40F`, green `#27AE60`. Recommended band colours: Critical `#B83227`, High `#E67E22`, Medium `#E0B417`, Low `#2E8B57`.

---

## 5. Report pages (recipes)

Create these report pages (right-click page tab → Rename). A consistent filter pane on each: `DimDate[Year]` or `[MonthYear]`, `DimHospitals[tier]`, `FactClaims[network_status]`, `FactClaims[claim_status]`.

### Page 1 — Executive Overview

- **KPI cards** (top row): `[Total Claims]`, `[Total Claimed]`, `[Exposure Amount]`, `[Estimated Savings]`, `[High Risk %]`, `[Exposure % of Claimed]`.
- **Column + line chart:** X `DimDate[MonthYear]`, Columns `[Exposure Amount]`, Line `[Estimated Savings]`; sort by `YearMonth`.
- **Donut:** Legend `FactClaims[risk_band]`, Values `[Total Claims]`; use band colours; add `[Exposure Amount]` in tooltips.
- **Bar chart:** Top 10 hospitals by `[Exposure Amount]`; Axis `DimHospitals[hospital_name]`; also show `[High Risk Claims]` in the tooltip.
- **Bar chart:** Top 10 procedures by `[Total Claims]` or `[Exposure Amount]`; Axis `DimProcedures[procedure_name]`.
- **Clustered bar:** Leakage typologies — `[Duplicate Exposure]`, `[Clinical Mismatch Exposure]`, `[Non-Empanelled Exposure]`, plus `[High Risk Exposure]` for context.
- **Text box:** one-line definition — *Exposure = amount at risk flagged by pre-payment rules; Expected savings = exposure × 70% × 80%. Synthetic demonstration book.*

### Page 2 — Audit Worklist

- **Table visual** (main): `FactClaims[audit_rank]`, `claim_id`, `risk_band`, `risk_score`, `claim_amount`, `paid_amount`, `exposure_amount`, `exposure_reason`, `claim_status`, `DimHospitals[hospital_name]`, `DimDoctors[doctor_name]`, `DimProcedures[procedure_name]`, `top_driver_1`, `top_drivers_text`.
- Set the visual-level filter `audit_rank is less than or equal to 250` (or add a *Top N* filter by `risk_score`). Sort ascending by `audit_rank`.
- Apply conditional formatting → background colour to `risk_score` or `risk_band` using the band palette so Critical rows stand out.
- Add slicers: `risk_band`, `claim_status`, `DimHospitals[tier]`, `DimHospitals[city]`, `exposure_reason`.
- **Drill-through page "Claim Dossier":** In the Fields well of the drill-through page, add `FactClaims[claim_id]`; then build cards for `risk_score`, `risk_band`, `audit_rank`, `exposure_amount`, `claim_amount`, `paid_amount`; a table of claim context (patient age, gender, policy type, hospital, doctor, procedure, diagnosis, LOS, submission lag, status); a table of `exposure_reason` and the top drivers (`top_driver_1_shap`, `top_driver_2`, `top_driver_2_shap`, `top_driver_3`, `top_driver_3_shap`); and a Back button. Right-click a worklist row → Drill through → Claim Dossier.
- Per-feature SHAP waterfall: the Power BI pack stores the top-3 positive drivers only. For the exact 65-feature waterfall use the Streamlit **Audit Worklist → claim dossier**.

### Page 3 — Leakage Map

- **Scatter:** X `AVERAGE(FactClaims[claim_to_benchmark])`, Y `[High Risk %]`, Size `[Exposure Amount]`, Details `DimHospitals[hospital_name]` (or `DimDoctors[doctor_name]` for doctors). Add an X constant line at 1.25 and an X constant line at 1.35 (benchmark allowance / excess flag threshold) via the Analytics pane.
- **Table:** hospital outliers — `hospital_name`, `[Total Claims]`, `[Total Claimed]`, `[Exposure Amount]`, `[High Risk Claims]`, `[High Risk %]`, `[Avg Risk Score]`, `AVERAGE(FactClaims[claim_to_benchmark])`. Sort by `[Exposure Amount]` descending.
- **Bar chart:** exposure by `exposure_reason` and by `DimProcedures[category]`.
- Slicers: tier, hospital, risk band.

### Page 4 — What-If Simulator

- Canvas: the **Audit coverage** parameter slicer; cards for `[Audit List Size]`, `[Audit List Exposure]`, `[Audit List Expected Savings]`; and the line chart `Savings Curve` by `AuditScenario[Audit %]`.
- Add static comparison cards for the whole-book Top 5%: `[Top 5% Claims]`, `[Top 5% Exposure]`, `[Top 5% Expected Savings]`.
- Add a text box with the formula and the caveat that the estimate is conservative (the synthetic holdout shows actual leakage ≈ 1.0–1.5× the rule estimate; on real data validate before use).
- Note: `Audit List Size` uses `SELECTEDVALUE('Audit Coverage'[Audit Coverage], 0.05)`. Because the calculated `AuditScenario` table is separate, make sure the parameter slicer is on the canvas and its table is named `'Audit Coverage'`; rename the generated column to `Audit Coverage` if Power BI names it differently (check *Modeling → New parameter* output).

### Page 5 — Duplicates & Ring Watchlist

- **Duplicates (from `DuplicatePairs` / its relationship to `FactClaims`):** cards `COUNTROWS(DuplicatePairs)` = 706, `SUM(DuplicatePairs[duplicate_exposure])` = ₹5.14 Cr; table of `dup_group_id`, `primary_claim_id`, `duplicate_claim_id`, `duplicate_risk_band`, `duplicate_risk_score`, `duplicate_exposure`, `hospital_name`, `doctor_name`, `procedure_name`, `admission_gap_days`, `amount_diff_pct`, `submission_gap_days`; slicers `duplicate_risk_band`, `duplicate_status`, `hospital_name`. Add a bar of duplicate exposure by hospital and a column of pairs by `admission_gap_days`.
- **Ring watchlist (disconnected `PairWatchlist`):** table visual filtered to `claims >= 8` (744 rows) sorted by `ring_signal_score` desc: `pair_rank`, `doctor_name`, `hospital_name`, `city`, `main_category`, `claims`, `pct_high_risk`, `excess_share`, `gap2_share`, `ring_signal_score`, `ring_tier`. Add a Top-15 filter (`pair_rank <= 15`). Cards: `COUNTROWS(FILTER(PairWatchlist, PairWatchlist[claims] >= 8))` = 744; count of `ring_tier = "Priority investigation"` = 4. Bar chart: `AVERAGE(PairWatchlist[ring_signal_score])` by `doctor_name` for the watchlist rows.
- Remember these two tables are independent of the `FactClaims` measures by design; do not mix `[Exposure Amount]` from FactClaims with PairWatchlist rows.

### Page 6 — Monthly Leakage (optional; alternative to opening the Markdown reports)

- **Matrix:** Rows `DimDate[MonthYear]` (sorted by `YearMonth`), Values `[Total Claims]`, `[Total Claimed]`, `[Total Paid]`, `[Exposure Amount]`, `[Estimated Savings]`, `[High Risk Claims]`, `[High Risk %]`, `[Exposure MoM %]`, `[Claims MoM %]`.
- **Line chart:** `[Exposure Amount]` and `[Estimated Savings]` by `MonthYear`; **column chart:** `[High Risk Claims]` by `MonthYear`.
- Text box with the latest-month callout (e.g. *Jun 2025: 1,719 claims · ₹2.26 Cr exposure · −5.3% MoM · 136 High/Critical*) or, simpler, a card filtered to the latest month.
- Optionally add a table from `MonthlySummary` (disconnected) for a quick static view.

---

## 6. Refresh workflow

1. Re-run the pipeline after changing data or code:
   ```powershell
   .\.venv\Scripts\python.exe run_pipeline.py
   ```
   This rewrites every CSV in `data/powerbi/` (plus `measures.dax` and the theme; measure changes are code changes in `src/powerbi_export.py`).
2. In Power BI Desktop: **Home → Refresh**. If the folder was moved, update **File → Options and settings → Data source settings → Change Source**.
3. If the period length changes, `DimDate.csv` is regenerated by `src/powerbi_export.py` (currently hard-coded from 2024-01-01 to 2025-07-31 — update the range there if you extend the book), and `DimDate` will refresh with it.
4. Save the built report as `dashboard/ClaimClarity.pbix` once you are happy with the layout. Keep it out of the automated pipeline; it is an authoring artefact.

---

## 7. Verification checklist (shipped run, default save factor 0.56)

| Check | Expected |
| --- | --- |
| Total Claims | 29,266 |
| Total Claimed | ₹250.63 Cr |
| Total Paid | ₹224.66 Cr |
| Exposure Amount | ₹39.39 Cr |
| Estimated Savings | ₹22.06 Cr |
| High Risk Claims / High Risk % | 2,342 / 8.00% |
| Critical Claims | 586 (2.00%) |
| Duplicate Suspects / Duplicate Exposure | 706 / ₹5.14 Cr |
| Top 5% Claims / Top 5% Exposure / Top 5% Expected Savings | 1,464 / ₹16.83 Cr / ₹9.43 Cr |
| Audit List cards at default Audit Coverage 0.05 | 1,464 / ₹16.83 Cr / ₹9.43 Cr |
| Savings Curve at Audit % = 0.05 | ≈ ₹9.43 Cr |
| PairWatchlist rows with claims ≥ 8 | 744 |
| Priority investigation pairs | 4 |

If a card is blank, the usual causes are a missing relationship (slicers not propagating), a table-name mismatch when adding a measure, or a numeric column imported as text. Check **Model view** for relationship lines and **Data view** for column data types.

---

## 8. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `DATEADD` / time-intelligence error | Mark `DimDate` as the date table and confirm the relationship `DimDate[Date] → FactClaims[admission_date]`. |
| `Audit List Size` always returns the default | The parameter table or column has a different name. Open the *Numeric range* parameter dialog and check the generated table/column names; rename to `'Audit Coverage'[Audit Coverage]` or edit the `SELECTEDVALUE` reference. |
| `Savings Curve` is flat | The X axis must be `AuditScenario[Audit %]` (from the disconnected calculated table), not the parameter slicer column. |
| Totals are double-counted on a duplicate visual | You related both `DuplicatePairs[duplicate_claim_id]` and another key to `FactClaims`, or added `DuplicatePairs[duplicate_exposure]` into a visual that also sums `FactClaims[exposure_amount]`. Keep duplicate exposure on its own page. |
| Hospital/procedure summary numbers do not change with the date slicer | Those are pre-computed snapshot columns on the dimension. Use `[Exposure Amount]`, `[High Risk %]` etc. on `FactClaims` with the dimension on the axis. |
| Indian digit grouping differs | Set **File → Options and settings → Options → Regional settings** to English (India) or use the `₹` custom format string. |

---

## 9. What the Power BI pack deliberately does not contain

- Ground-truth labels (`is_fraud`, `fraud_type`, `leakage_amount`, `should_have_paid`) — never exported to Power BI.
- A 29,266 × 65 SHAP matrix — the fact table carries the top-3 positive drivers per claim; the full per-feature waterfall is in the Streamlit dashboard (`data/processed/shap_values.parquet`).
- A `.pbix` file — build it once following this guide and save it locally or publish to a workspace.
- Live database connection — the pack is CSV-based for portability; the SQLite database (`data/claimshield.db`) and seven views mirror the same data for SQL analysts.
