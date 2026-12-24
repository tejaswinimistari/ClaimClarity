# ClaimClarity — Interview & Demo Guide

For a live dashboard demo, use the [project walkthrough](ClaimClarity_Walkthrough.md) with `real dataset/Synthetic_Medical_Claims.csv`. The figures below refer to the offline generator's fixed validation window. Uploaded files use an adaptive split.

How to present this project in 60 seconds, demo it in 3 minutes, and answer the questions an analytics, actuarial or data-science interviewer will actually ask.

---

## 1. The 60-second pitch

> "ClaimClarity helps prioritize health-insurance claims for audit. I built a synthetic 29,266-claim book with provider networks, seasonality and five fraud archetypes, plus legitimate cases that resemble them.
>
> The score blends an 80% logistic-regression component and a 20% Isolation Forest anomaly percentile. In the offline synthetic benchmark, the top 5% of the later six months contain **63.9% of simulated leakage at 96.9% precision**. Peer features use the full book, so this is a retrospective evaluation.
>
> The business layer prices each flagged claim with four pre-payment exposure rules, values expected savings at 56% of exposure (70% confirmation × 80% recovery, adjustable live), and answers the audit head's question — *if we audit the top 5%, how much can we save?* — with a ranked worklist: **1,464 claims, ₹16.83 Cr exposure, ₹9.43 Cr expected savings**.
>
> The Python pipeline includes 15 SQL queries on SQLite, Power BI tables with DAX measures, monthly reports and a Streamlit dashboard with per-claim SHAP waterfalls. Real-world performance requires separate validation."

---

## 2. Three-minute demo script

| Time | Page / artefact | Say this | Point at this |
| --- | --- | --- | --- |
| 0:00–0:20 | `reports/executive_summary.md` | "One page, auto-generated from pipeline artefacts — not hand-typed." | Headline: top 1,464 claims → ₹16.83 Cr exposure, ₹9.43 Cr savings. |
| 0:20–0:50 | **Executive Overview** | "Whole book: ₹250.63 Cr claimed, ₹39.39 Cr rule-based exposure, 2,342 High/Critical claims. Exposure is concentrated: the top 5% carry 42.7% of it." | KPI row, risk-band donut, monthly exposure line, top hospitals and procedures. |
| 0:50–1:30 | **Audit Worklist** | "This is what an auditor opens on Monday morning. Ranked by risk score; filters for band, status, city, hospital, category. Click a claim…" | Claim dossier: risk score, exposure build-up and reason, claim facts, SHAP waterfall and top drivers. | 
| 1:30–2:05 | **What-If Simulator** | "Move coverage from 1% to 25% — this is the savings curve. At 5%: 1,464 claims, ₹16.83 Cr exposure, ₹9.43 Cr expected savings; net benefit after illustrative audit cost. Sidebar sliders re-price every page if confirmation or recovery changes. Below: holdout backtest — actual leakage captured was ₹5.08 Cr vs a ₹3.35 Cr conservative estimate at 5%, a 1.51× ratio; I quote the conservative number." | Curve, coverage slider, net-benefit card, holdout bar chart. |
| 2:05–2:30 | **Providers & Ring Signals** | "Hospital outlier scatter — billing vs benchmark against high-risk share, bubble = exposure. Ring watchlist uses empirical-Bayes shrinkage so one high-risk claim can't make a pair look like a ring: the four Priority pairs are the four injected rings, next pair scores 26 vs 50+." | Scatter, ring table, pair drill-down. |
| 2:30–2:50 | **Model Performance** (validation only) | "This is the only operational page that touches hidden labels. ROC 0.99, PR 0.93, Brier 0.018, calibration deciles; 96.9% precision and 63.9% leakage capture at top 5%. I also compare against LR-only to justify the blend." | ROC/PR, confusion, calibration, top-k table. |
| 2:50–3:00 | **Monthly Report** or Power BI / SQL | "Everything refreshes together: 18 monthly reports, 15 SQL queries on SQLite with seven views, and a Power BI pack with 30 DAX measures. One command, ~55 seconds, deterministic seed 42." | Latest monthly report or Power BI checklist. |

**Backup artefacts to show if asked:** `docs/methodology.md` (protocol), `tests/test_pipeline.py` (quality gates), `data/powerbi/measures.dax`, `sql/analytics_queries.sql`.

---

## 3. Architecture in one breath

```text
data_generation.py  →  features.py  →  model.py  →  aggregates.py  →  powerbi_export.py  →  claimshield.db  →  sql_runner.py  →  monthly_report.py  →  reporting.py
  synthetic book       dup detect      LR + IF        summaries        star schema         SQLite + views     15 SQL queries     18 monthly reports     model card +
  + hidden truth       LOO peer        OOT validation  ring score       DAX + theme         + indexes          + DQ checks       + index + LATEST       exec summary
                       exposure rules  production refit  month rollup
                                       SHAP + ranks
                                       what-if curves
```

Orchestrated by `run_pipeline.py`; all numbers flow from saved artefacts (`data/processed/`), so nothing is hard-coded in the dashboard.

---

## 4. Numbers cheat sheet

| Item | Value |
| --- | --- |
| Book | 29,266 claims · 12,000 policyholders (10,101 with claims) · 60 hospitals · 664 doctors · 40 procedures |
| Period | 2024-01-01 → 2025-06-30 (18 months) |
| Claimed / paid | ₹250.63 Cr / ₹224.66 Cr |
| Claim status mix | Paid 83.7% · Partially Paid 7.9% · Under Review 5.6% · Rejected 2.8% |
| Rule-based exposure | ₹39.39 Cr = 15.7% of claimed |
| Expected savings (all flags) | ₹22.06 Cr = exposure × 70% × 80% |
| High / Critical | 2,342 (8.00%) / 586 (2.00%) |
| Band thresholds (rounded score) | Critical ≥ 98.82 · High ≥ 58.57 · Medium ≥ 16.09 |
| **Top 5% audit** | 1,464 claims · ₹16.83 Cr exposure · ₹9.43 Cr savings · 42.7% of exposure |
| Top 250 audit | 250 claims · ₹5.93 Cr exposure · ₹3.32 Cr savings |
| Top 1% / 2% | 293 claims / ₹6.48 Cr / ₹3.63 Cr · 586 claims / ₹9.80 Cr / ₹5.49 Cr |
| Near-duplicate suspects | 706 in 702 clusters (698 pairs + 4 triples) · ₹5.14 Cr exposure · 100% recall on injected duplicates, 150 benign look-alikes |
| Ring watchlist | 4 Priority investigation (the 4 injected rings) · 744 pairs with ≥8 claims · 0 Enhanced (next score 26.4) |
| Out-of-time holdout | 19,070 train (2024, 8.73% fraud) / 10,196 test (Jan–Jun 2025, 8.93% fraud) |
| ROC-AUC / PR-AUC / Brier | 0.9896 / 0.9319 / 0.0178 |
| @0.50 threshold | Precision 0.8855 · Recall 0.8321 · F1 0.8580 · TN 9,187 / FP 98 / FN 153 / TP 758 |
| Best F1 | 0.8795 @ 0.3226 (precision 0.8588, recall 0.9012) |
| Holdout top 5% (510 claims) | 494 fraud found · precision 96.9% · recall 54.2% · lift 10.8× · leakage ₹5.08 Cr = 63.9% |
| Holdout backtest @5% | Exposure audited ₹5.99 Cr · conservative savings ₹3.35 Cr · actual ÷ estimate 1.51× |
| Hidden truth (validation only) | 2,575 fraud claims (8.80%) · leakage ₹22.46 Cr = 10.0% of paid |
| Fraud mix | upcoding 728 · unnecessary 409 · phantom 322 · duplicate 556 · collusion ring 560 (4 rings × 140) |
| Model | LR (C=1.0, lbfgs, 65 transformed features) + Isolation Forest (300 trees, contamination 0.08) · blend 0.80/0.20 · 29,266 × 91 scored table |
| SHAP | exact LinearExplainer, base log-odds −5.7105, float64 additivity error 1.4e-14 |
| Stack | Python 3.14 · pandas 3.1 · scikit-learn 1.10 · SHAP 0.54 · Streamlit 1.69 · Plotly 7.2 · SQLite 3.50 · Power BI DAX/theme |

---

## 5. Metrics — what they mean and how to defend them

| Metric | What it measures | Value | How to talk about it |
| --- | --- | --- | --- |
| **ROC-AUC** | Probability a random fraud claim ranks above a random clean claim across all thresholds. | 0.9896 | Good for overall ranking; optimistic on imbalanced data, so pair it with PR-AUC. |
| **PR-AUC (average precision)** | Precision–recall trade-off focused on the fraud class; baseline = prevalence 8.9%. | 0.9319 | Much more informative when positives are rare. |
| **Brier score** | Mean squared error of predicted probabilities (lower is better). | 0.0178 | Shows probabilities are usable, not just rankings; unweighted LR keeps calibration. |
| **Precision / Recall @ 0.50** | Of claims flagged, share fraudulent; of fraudulent claims, share flagged. | 88.6% / 83.2% | Operational default if you had to pick a yes/no cut-off. |
| **Best-F1 threshold** | Threshold maximising F1. | 0.3226 → F1 0.8795 | Shows the trade-off; the business should choose threshold by audit capacity and cost, not F1 alone. |
| **Top-k precision / lift** | Fraud found in the top k% by score ÷ claims audited; lift vs random. | 5%: 96.9% precision, 10.8× lift | This is how the queue is actually used: fixed audit capacity. |
| **Leakage capture rate** | Share of realised leakage (rupees) caught by the top k%. | 5%: 63.9% | Connects model ranking to money. The blend captures ₹5.08 Cr vs ₹4.85 Cr for LR-only. |
| **Rule-based exposure** | Amount at risk per pre-payment rules. | ₹39.39 Cr | Not confirmed loss. It is conservative and over-covers benign look-alikes. |
| **Expected savings** | Exposure × confirmation × recovery. | 56% default | Transparent planning assumption, adjustable in the UI; validate in a pilot. |

**Holdout construction:** train on 2024 admissions (19,070), test on Jan–Jun 2025 (10,196) — no random shuffle, no future leakage of label information. The production model is refit on all claims *after* validation.

---

## 6. Design decisions and trade-offs (the "why" questions)

1. **Why logistic regression plus Isolation Forest instead of XGBoost?**
   - Interpretability and governance: linear coefficients and exact Linear SHAP are easy to explain to auditors and regulators; unweighted LR stays calibrated.
   - The Isolation Forest adds a label-free anomaly signal (20%) for novel patterns; on the holdout the blend captures more leakage rupees at 5% than LR alone (63.9% vs 61.0%).
   - Trade-off: a GBM would likely fit the synthetic archetypes even better, but could overfit planted patterns and needs TreeSHAP for per-claim explanations. On real data I would benchmark GBM + monotonic constraints against the LR/IF blend, then keep the simplest model that wins.
2. **Why 80/20 weights?** A deliberate, defensible prior — supervised probability dominates; the unsupervised component diversifies. Not tuned on the holdout. I would tune it inside training folds / a validation split if there were more labelled history.
3. **Why leave-one-out peer features?** A claim must not influence its own benchmark, especially for doctors or pairs with few claims. LOO ratios and shares stop a single large claim from hiding itself in the average.
4. **Why duplicate detection before modelling?** It creates the `is_dup_suspect` feature used by the model and by the peer features (`hospital_dup_suspect_share_loo`), and the exposure rule. Doing it first keeps everything consistent.
5. **Why exposure = max(components) instead of sum?** The same inflated bill could satisfy more than one rule (e.g., non-affiliated doctor and above benchmark). Summing would double-count the leakage and inflate the business case. The winning basis is recorded in `exposure_reason` so an auditor sees why.
6. **Why 1.25× tier benchmark and 80% for unnecessary procedures?** Business heuristics: 25% corridor above the tier-adjusted schedule rate, and 20% of an unnecessary procedure's bill treated as legitimate (facility/anesthesia/coding components). They are constants in `src/config.py`, easy to change and stress-test.
7. **Why two savings factors?** Confirmation (audit substantiates exposure) and recovery (money actually recovered) are distinct risks. Exposing both in the sidebar lets the audit head see sensitivity — e.g., dropping confirmation from 70% to 50% cuts expected savings from ₹9.43 Cr to ₹6.73 Cr at 5% coverage.
8. **Why empirical-Bayes shrinkage in the ring score?** Pairs with one claim would otherwise score 100% high-risk share. Shrinking rates toward book averages with a prior of 8 claims plus a volume term and minimum claim counts prevents false ring alerts. On the book, the four injected rings are the only pairs above 45; the next pair is 26.4.
9. **Why count-based bands (top 2% / 8% / 25%)?** Audit teams plan capacity in counts. Quantile bands keep Critical = a fixed share of the book each period and are robust to score drift; the trade-off is that absolute score thresholds shift when the book changes.
10. **Why Streamlit *and* Power BI?** Streamlit is the interactive analyst workbench (what-if sliders, SHAP waterfall, filters, monthly report viewer); Power BI is the governed BI pack for executives (star schema, DAX measures, theme). Both read the same artefacts, so numbers never diverge.

---

## 7. Leakage-safe design — a guaranteed question

**Answer structure:**

- **Label isolation:** Ground truth (`is_fraud`, `fraud_type`, `leakage_amount`, `should_have_paid`, `ring_id`) lives only in `data/raw/claim_ground_truth.csv`, `ground_truth_rings.csv`, holdout `oot_predictions.parquet` and metrics JSON. It is never joined into `claims_scored.parquet`, the aggregates, SQLite operational tables, Power BI exports, the audit list or monthly reports. The test suite asserts this.
- **Feature isolation:** The 44 numeric + 5 categorical model features use only claim facts available at submission (billed amount, LOS, submission lag, benchmark, policy context), provider master data and the history of submitted claims. `paid_amount`, `approved_amount` and `claim_status` appear in the scored table only for display and filtering; they are **not** model inputs, and exposure rules use billed amounts plus pre-payment flags only.
- **Out-of-time validation:** train on 2024, validate on 2025 H1; no random split.
- **Production refit:** after validation, refit on all claims.
- **Honest limitation:** peer features for holdout claims were computed with full-book history (LOO, tile medians, duplicate clustering). In production these must be point-in-time snapshots. Mention this before the interviewer catches it — it shows maturity.

**Numbers to quote:** fraud truth 2,575 claims (8.8%), leakage ₹22.46 Cr (10.0% of paid); hidden labels never on operational pages.

---

## 8. Likely questions & suggested answers

**Q: ROC-AUC 0.99 feels too good. Isn't that suspicious?**
A: Yes, for real data. It's a synthetic book where I injected archetypes that leave clear traces — e.g., non-empanelled doctors, complex-on-mild gaps, peer-relative overbilling. The synthetic ground truth is for validating that the pipeline, feature engineering, leakage-safety and reporting all work end-to-end. The number is an optimistic ceiling; on real claims I'd expect materially lower AUC and would run a pilot with confirmed audit outcomes before quoting any savings.

**Q: How do you know the model isn't just memorising the generator's rules?**
A: The model never sees labels or generator parameters. It sees the same features an insurer would have at submission. I deliberately added benign look-alikes that satisfy the rules (visiting consultants, staged procedures, short-stay complex cases, mild upcoding). Out-of-time validation on a future six-month period checks that the ranking generalises forward. Still, a synthetic-data model can learn generator regularities; that's why validation on real confirmed cases is the first production step.

**Q: Why not just use the rules? They're transparent.**
A: Rules alone flag 2,339 of 2,575 fraud claims (90.8%) but also 1,818 benign claims (6.8%) carrying ₹15.26 Cr exposure, and they miss subtle upcoding that sits inside the corridor. Rules produce the *exposure* (an amount), the model produces the *ranking* (who to look at first). Together: 96.9% precision at 5% coverage. Also the rules cannot see peer context or network patterns; the model uses doctor/hospital/pair LOO benchmarks and ring-like concentration.

**Q: Why is exposure different from leakage?**
A: Exposure is a pre-payment "amount at risk" calculated by simple conservative rules: full claim for duplicate suspects, non-affiliated doctors and up to 80% for complex-on-mild, or the excess above 1.25× tier-adjusted benchmark. Realised leakage is what was actually paid above the clean counterfactual, available only from hidden truth for validation: ₹22.46 Cr (10% of paid) vs ₹39.39 Cr exposure. Exposure is not confirmed loss.

**Q: What is "confirmation × recovery = 56%"? Is that made up?**
A: It's a transparent planning assumption — 70% of audited exposure is expected to be substantiated, and 80% of substantiated leakage is recovered. Both are editable sliders in the dashboard (and the Power BI pack carries the formula plus a dynamic parameter recipe). The right way to calibrate them is a pilot: audit the top 5%, record dispositions and recoveries, then reprice. I show gross savings, illustrative audit cost and net benefit separately so nobody confuses assumptions with results.

**Q: What's the "1.51× actual vs rule estimate" in the backtest?**
A: On the holdout, actual leakage captured in the top 5% was ₹5.08 Cr while the conservative rule-based savings estimate was ₹3.35 Cr, so actual was 1.51× the estimate. I quote the conservative estimate for business cases and treat the ratio as upside on this synthetic book — not a promise.

**Q: Is 5% coverage the right answer?**
A: It's a capacity decision, not a model decision. The what-if simulator shows the marginal return of each extra point: 2% covers 24.9% of exposure (all Critical claims), 5% covers 42.7%, 10% covers 72.3%, and beyond 10% marginal exposure per claim falls sharply. In Power BI the coverage is a live parameter. In production I'd set coverage where marginal expected savings equals marginal audit cost, given team capacity.

**Q: How would you productionize this?**
A: Point-in-time feature store; scheduled batch scoring at claim submission; pre-payment duplicate blocking with procedure-specific repeat-session windows (to stop the 150 benign staged claims); empanelment master reconciliation before flagging non-affiliation; a workflow that returns auditor dispositions; monthly recalibration/retraining with drift and disparate-impact monitoring; role-based access and audit logging; governance sign-off. Keep the model as decision support — no automated denial.

**Q: What would you do with more time / data?**
A: Real confirmed audit labels for pilot validation; gradient-boosted baseline with probability calibration (isotonic/Platt) compared against LR+IF; cost-sensitive threshold optimisation (expected leakage prevented vs audit cost); provider-level link analysis for rings (shared addresses, patient overlap, claim sequences); drift monitoring across hospitals/tiers; fairness analysis (age, gender, city/tier, policy type); and a proper case-management integration instead of CSV downloads.

**Q: How did you handle duplicates? What about legitimate repeat procedures?**
A: Link rule: same patient + hospital + procedure, admissions within 3 days, amounts within 8%; union-find transitive clusters; earliest submitted is primary, others are suspects. I intentionally included 150 benign staged/repeat-session claims to test the rule. It catches all 556 injected duplicates and also flags the 150 benign ones; the Risk Score partially separates them (mean 88.4 vs 56.8; 91.7% vs 49% High/Critical). Production would add procedure-specific windows and an override flag.

**Q: How is the doctor-hospital ring signal built?**
A: Pair-level empirical-Bayes shrinkage (prior m=8 toward book rates) on high-risk share (40%), excess-billing share (20%), complex-on-mild share (15%), category-mismatch share (10%), plus a volume score (15%, `min(log1p(claims)/log1p(300),1)`). Priority = score ≥ 45 and ≥ 15 claims; Enhanced ≥ 28 and ≥ 8. On the book: 744 pairs with ≥ 8 claims; four Priority pairs — exactly the four injected rings, scores 50–56; next pair 26.4. No Enhanced in this run; thresholds should be recalibrated with real data.

**Q: What about duplicate detection and peer features across the train/test split?**
A: Duplicate clustering was computed over the full book, so a holdout claim could link to a 2024 claim. That's actually realistic for a production detector (you compare against history), but the link's transitive structure is full-book. In a strict point-in-time deployment I'd cluster only against claims submitted before the claim date. `tier_median_ratio` and peer features for holdout claims likewise need submission-time snapshots. I flag this in the methodology as a limitation.

**Q: How do you explain a single claim to an auditor?**
A: Each claim has lr_prob, Isolation Forest percentile, risk score, band and rank; top-3 positive SHAP drivers with values; the exact 65-feature SHAP waterfall in the Streamlit dossier; exposure build-up with winning reason (`complex-on-mild`, `non-empanelled`, `duplicate`, `above benchmark`); duplicate links and exposure; claim facts (LOS, benchmark, ratio, submission lag, status) and the matched hospital/doctor/procedure. SHAP is exact for linear models: base log-odds −5.7105 plus contributions reproduces the model logit (float64 error 1.4e-14; stored float32 values agree within 0.005 log-odds).

**Q: What about an Isolation Forest score — how does it combine with probability?**
A: Isolation Forest outputs a raw anomaly score; I convert it to a percentile using the training distribution (holdout) or average-rank percentile (production), so it is uniformly scaled 0–1. Risk Score = 100 × (0.8 × LR probability + 0.2 × IF percentile). It's a ranking blend; the LR probability alone is the calibrated probability.

**Q: Why bands by score quantiles if the book changes?**
A: Quantiles keep capacity fixed: Critical is always the top 2% (586 claims) — the "hold payment" queue. The cost is thresholds move with the book; those thresholds are published in the model card and refreshed each run. An alternative is fixed dollar/score thresholds aligned to audit capacity; we'd revisit after a pilot.

**Q: Explain the SQL / Power BI layer.**
A: SQLite holds 13 tables (raw dimensions + claims, scored claims, summaries, duplicate pairs), 7 views (worklist, risk-band mix, monthly leakage, hospital outliers, procedure benchmarks, ring watchlist, duplicate pairs) with indexes on rank/score/band/hospital/doctor/procedure/month. 15 analyst queries (`sql/analytics_queries.sql`) run automatically and output CSVs plus a digest; data-quality checks return zero violations. Power BI: star schema (`FactClaims` × `DimDate`, `DimHospitals`, `DimDoctors`, `DimProcedures`, `DimRiskBand`, plus `DuplicatePairs`), 30 DAX measures in `measures.dax` (core, risk mix, typologies, static and dynamic what-if, MoM), and a theme. No `.pbix` is shipped; the build guide is a step-by-step recipe. Why both? SQL for analysts and scheduling, Streamlit for interactive audit work, Power BI for executive reporting.

**Q: What's the biggest weakness of the project?**
A: Synthetic data and the gap between exposure and loss. Also the point-in-time feature caveat and the fact that confirmation/recovery are assumptions. I'd address all three with a real-data pilot and point-in-time feature store.

**Q: What did you learn / what was hard?**
A: Keeping labels out of operations while still validating honestly; designing benign look-alikes so rules aren't perfect; making everything reproducible from one seed; getting per-claim explanations to align with the model after sorting; and keeping the dashboard fast with cached artefacts. A subtle bug worth mentioning: parallel NumPy arrays in scoring had to stay aligned through a sort, and duplicate pair enrichment initially had NaN hospital/city metadata, caught by inspecting artefacts and fixed in aggregates.

**Q: If I gave you 10,000 real claims tomorrow, what would you check first?**
A: Label quality and definition of confirmed fraud/leakage; whether features are truly point-in-time; prevalence and segment mix; missing/incorrect provider master data; then run the out-of-time validation, recalibrate, and compare top-5% precision and leakage capture on confirmed audits. I'd also check fairness across regions and policy types before deployment.

**Q: How would you measure success in production?**
A: Business outcomes: leakage recovered per audit hour, audit precision (confirmed flag rate), time-to-payment for clean claims (guard against over-holding), recovery rate vs assumption, and drift in score distribution. Model: PR-AUC/top-k precision on confirmed dispositions, calibration (Brier), PSI. Operational: override rates, false-positive reasons, provider grievance outcomes.

---

## 9. Things NOT to say (credibility traps)

- ❌ "The model is 99% accurate on real claims." → ✅ "0.99 ROC-AUC on a synthetic holdout proves the pipeline; real-data performance must be validated in a pilot."
- ❌ "Exposure is the fraud we found." → ✅ "Exposure is a conservative amount at risk from pre-payment rules; realised leakage in the hidden truth is ₹22.46 Cr vs ₹39.39 Cr exposure."
- ❌ "The model denies claims." → ✅ "Decision support only — all flags are for human auditors; no automated denial."
- ❌ "Expected savings are guaranteed." → ✅ "Planning estimate = exposure × 70% confirmation × 80% recovery, adjustable; gross, cost and net shown separately."
- ❌ "Rules are perfect." → ✅ "Rules flag 90.8% of fraud claims but also 1,818 benign claims (₹15.26 Cr exposure); the model ranks and separates."

---

## 10. Glossary

| Term | Meaning |
| --- | --- |
| **Leakage** | Money paid that should not have been paid (paid amount − clean payable). |
| **Exposure** | Pre-payment rule-based amount at risk per claim (max of four bases). |
| **Upcoding** | Inflating a claim above the legitimate bill for the service. |
| **Phantom billing** | Billing under a doctor not empanelled at the hospital, often with an inflated amount. |
| **Unnecessary procedure** | Complex procedure inconsistent with the mild diagnosis and short stay. |
| **Near-duplicate / resubmission** | A claim cloned from a prior claim with small date/amount shifts. |
| **Collusion ring** | Doctor-hospital pair systematically billing inflated claims. |
| **Benign look-alike** | Legitimate claim that trips a simple rule (visiting consultant, staged procedure, early discharge). |
| **LOO (leave-one-out)** | Peer aggregate that excludes the claim being scored. |
| **Risk band / audit rank** | Capacity buckets (top 2% / next 6% / next 17% / rest) and the 1..N queue order. |
| **SHAP** | Per-feature additive contribution to the model's log-odds prediction. |
| **Isolation Forest** | Unsupervised anomaly detector used for a 20% blend component. |
| **Confirmation / recovery** | Share of audited exposure substantiated, and share of confirmed leakage recovered. |
| **ROC-AUC / PR-AUC** | Ranking quality across all thresholds / precision-focused quality for rare positives. |
| **Brier score** | Mean squared error of predicted probabilities (calibration + sharpness). |
| **Lift** | How many times more fraud-rich the selected queue is versus random selection. |

---

## 11. One-minute whiteboard

```text
Raw claims + masters
      │  (labels removed)
      ▼
Duplicates (union-find: same patient+hospital+procedure, ≤3d, ≤8% amount)
      │
      ▼
Features (44 num + 5 cat): billing vs benchmark/tier, clinical gap, LOO peer benchmarks
      │                         │
      │                         └── Exposure = max(dup, phantom, 0.8×gap2, excess over 1.25×tier benchmark)
      ▼
LR prob (supervised)   IF percentile (unsupervised)
      └────── 0.80 / 0.20 ──────► Risk Score 0–100 → bands by top 2/8/25%
                                     │
                                     ├── audit_rank 1..N
                                     ├── SHAP top drivers + exact waterfall
                                     └── expected savings = exposure × confirmation × recovery
Out-of-time check: train 2024 → test 2025 H1 (ROC 0.99, PR 0.93, top 5%: 96.9% precision, 63.9% leakage)
Then: dashboard / Power BI / SQL / monthly reports / tests — all one command.
```
