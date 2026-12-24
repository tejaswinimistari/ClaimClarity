"""ClaimShield - auto-generated model card and executive summary (Markdown)."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    ensure_dirs,
    is_synthetic_active,
    read_active_meta,
)


def _cr(x: float) -> str:
    return f"Rs {x / 1e7:,.2f} Cr"


def _inr(x: float) -> str:
    return f"Rs {x:,.0f}"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def _raw_count(name: str) -> int:
    p = RAW_DIR / f"{name}.csv"
    if not p.exists():
        return 0
    try:
        return int(len(pd.read_csv(p, usecols=[0])))
    except Exception:
        return 0


def _load_gen() -> dict | None:
    p = RAW_DIR / "generation_summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _validation_available(ev: dict) -> bool:
    avail = ev.get("availability")
    if isinstance(avail, dict) and "validation" in avail:
        return bool(avail["validation"])
    return "roc_auc" in ev


def _labels_supplied(ev: dict) -> bool:
    avail = ev.get("availability")
    if isinstance(avail, dict) and "labels" in avail:
        return bool(avail["labels"])
    return ev.get("mode", "labeled_oot") in ("labeled_oot", "labeled")


def build_model_card() -> str:
    meta = read_active_meta()
    synthetic = is_synthetic_active(meta)
    gen = _load_gen() if synthetic else None

    metrics = json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    book = json.loads((PROCESSED_DIR / "book_summary.json").read_text(encoding="utf-8"))
    imp = pd.read_csv(PROCESSED_DIR / "shap_importance.csv")
    ev = metrics["evaluation"]
    fm = metrics["final_model"]
    hl = metrics["headline"]
    has_val = _validation_available(ev)
    labeled = _labels_supplied(ev)
    n_features = int(fm["logistic_regression"]["n_features_transformed"])

    claims = pd.read_csv(RAW_DIR / "claims.csv", usecols=["claim_status", "admission_date"])
    raw_status = claims["claim_status"]
    status_counts = raw_status.value_counts()
    status_order = [s for s in ["Paid", "Partially Paid", "Under Review", "Rejected"] if s in status_counts.index]
    status_order += [s for s in status_counts.index if s not in status_order]
    status_mix_txt = ", ".join(f"{s} {status_counts[s] / len(raw_status) * 100:.1f}%" for s in status_order)
    adm = pd.to_datetime(claims["admission_date"], errors="coerce").dropna()
    n_months = int(adm.dt.to_period("M").nunique()) if len(adm) else 0
    period_start = book["first_admission"]
    period_end = book["last_admission"]
    n_clm = _raw_count("claims")
    n_pat = _raw_count("patients")
    n_hosp = _raw_count("hospitals")
    n_doc = _raw_count("doctors")
    n_proc = _raw_count("procedures")

    imp_tbl = pd.DataFrame({
        "Rank": range(1, 13),
        "Feature": imp["feature"].head(12),
        "Mean |SHAP| (log-odds)": imp["mean_abs_shap"].head(12).round(3),
        "Share of total importance": [f"{v:.1f}%" for v in imp["importance_share_pct"].head(12)],
    })

    lines = [
        "# ClaimClarity Model Card",
        "",
        f"*Generated: {date.today().isoformat()} &nbsp;|&nbsp; Version 1.0 &nbsp;|&nbsp; Owner: Claims Analytics / Special Investigations Unit*",
        "",
        "## 1. Model overview",
        "",
        "| Item | Detail |",
        "| --- | --- |",
        "| Purpose | Rank health-insurance claims by leakage/fraud risk before payment and size the savings from auditing the riskiest claims. |",
        "| Models | Logistic Regression (supervised, explainable) + Isolation Forest (unsupervised anomaly detector) blended into a 0-100 Risk Score. |",
        "| Explainability | Exact Linear SHAP values for every claim (log-odds contributions), top-3 positive drivers stored per claim. |",
        "| Decision support outputs | Risk band (Critical / High / Medium / Low), audit rank, rule-based exposure amount and basis, duplicate clusters, doctor-hospital ring signals. |",
        "| Out of scope | Automatic claim denial, medical-necessity judgements without clinical review, pricing, or any use against patients. All flags are decision support for human auditors. |",
        "",
        "## 2. Data",
        "",
    ]

    if synthetic and gen is not None:
        lines += [
            f"- **Book:** {gen['n_claims']:,} claims, {gen['n_patients']:,} policyholders, {gen['n_hospitals']} hospitals, {gen['n_doctors']} doctors and {gen['n_procedures']} procedures across {n_months} months ({gen['period'][0]} to {gen['period'][1]}), Indian rupee amounts.",
            f"- **Claim status mix:** {status_mix_txt}.",
            f"- **Hidden ground truth (never a model feature):** {gen['fraud_claims']:,} fraudulent claims ({gen['fraud_rate_pct']}% of claims) with injected leakage of {_cr(gen['total_leakage'])} ({gen['leakage_pct_of_paid']}% of paid amount).",
            "- **Injected fraud archetypes:** upcoding, unnecessary complex procedures on mild diagnoses, phantom billing by non-empanelled doctors, doctor-hospital collusion rings, and near-duplicate resubmissions.",
            "- **Benign look-alikes (deliberately injected):** staged/repeat-session claims (bilateral cataract/LASIK, dialysis, lithotripsy) that resemble duplicates, visiting consultants billing above benchmark at non-affiliated hospitals, and complex procedures on mild diagnoses with early discharge. These make rules imperfect and force the model to combine evidence.",
            "- **Leakage definition for labels:** paid amount minus what should have been paid for that claim (full paid amount for duplicates and phantom billing; 80% for unnecessary procedures; overpayment for upcoding and ring claims).",
        ]
    else:
        dataset_name = meta.get("name") or "Uploaded claims dataset"
        company = meta.get("company") or ""
        src = f"{dataset_name}" + (f" ({company})" if company else "")
        lines += [
            f"- **Book:** {n_clm:,} claims, {n_pat:,} policyholders, {n_hosp} hospitals, {n_doc} doctors and {n_proc} procedures across {n_months} months ({period_start} to {period_end}), Indian rupee amounts.",
            f"- **Source:** {src} - uploaded company dataset normalised to the ClaimClarity schema.",
            f"- **Claim status mix:** {status_mix_txt}.",
        ]
        if labeled:
            lines.append("- **Labels:** supplied with the upload and stored separately from model features; used only for model fitting and out-of-time evaluation.")
        else:
            lines.append("- **Labels:** no fraud labels were supplied. The supervised component is fitted on transparent weak pseudo-labels derived from rule-based exposure signals; the Isolation Forest component is fully unsupervised and no validation scores are reported.")
        lines.append("- **Leakage signals evaluated:** duplicate resubmissions, non-empanelled doctor billing, complex-on-mild clinical mismatch, category mismatch and billing above the tier-adjusted procedure benchmark.")

    lines += [
        "",
        f"## 3. Features ({n_features} transformed features)",
        "",
        "| Group | Examples | Why it matters |",
        "| --- | --- | --- |",
        "| Billing vs benchmark | claim-to-benchmark ratio, tier-adjusted ratio, excess over benchmark, amount per hospital day, sum-insured utilisation | Upcoding and unbundling inflate billed value relative to schedule rates and the policy limit. |",
        "| Clinical plausibility | complexity minus diagnosis severity, complex-on-mild flag, procedure-diagnosis category mismatch, LOS vs procedure average | Unnecessary procedures show complex interventions against mild diagnoses and implausibly short stays. |",
        "| Duplicate signals | near-duplicate suspect flag, cluster size, admission gap, amount difference | Resubmitted claims share patient, procedure, hospital, dates within 3 days and amounts within 8%. |",
        "| Peer comparisons | doctor, hospital, doctor-hospital pair and hospital-procedure average ratios excluding the claim itself (leave-one-out) | Catches outliers that sit below a national benchmark but far above the same peer group. |",
        "| Provider network | doctor volume, hospitals billed, doctor-hospital share, non-empanelment, pair high-billing share, pair clinical-mismatch share | Collusion rings show concentrated volume and repeated anomalous billing between one doctor and one hospital. |",
        "| Policy / patient context | patient age, policy type, sum insured, network status, hospital tier, weekend admission, submission lag | Contextual risk factors and controls. |",
        "",
        f"**Leakage-safe design:** all peer aggregates are leave-one-out; no labels, no leakage amounts and no truth columns are used as features. Categorical one-hot columns bring the design matrix to {n_features} columns.",
        "",
        "## 4. Model and scoring",
        "",
        f"- **Risk Score (0-100):** `{fm['risk_weights']['logistic_regression_prob']:.2f} x LR fraud probability + {fm['risk_weights']['isolation_forest_percentile']:.2f} x Isolation Forest anomaly percentile`, scaled to 0-100.",
        f"- **Isolation Forest:** {fm['isolation_forest']['n_estimators']} trees, contamination {fm['isolation_forest']['contamination']}, trained on standardised numeric features without labels.",
        f"- **Logistic Regression:** C = {fm['logistic_regression']['C']}, lbfgs solver, standardised numeric features, one-hot categorical features; no class re-weighting so probabilities stay calibrated.",
        f"- **Risk bands:** {fm['band_definitions']}. Thresholds on the production score: Critical >= {fm['risk_band_thresholds']['Critical']}, High >= {fm['risk_band_thresholds']['High']}, Medium >= {fm['risk_band_thresholds']['Medium']}.",
        "- **Rule-based exposure (pre-payment):** the largest of (a) claim amount for duplicate suspects, (b) claim amount for non-empanelled doctors, (c) 80% of claim for complex-on-mild clinical mismatch, (d) amount above 1.25x the tier-adjusted benchmark. This is an amount at risk, not a confirmed loss.",
        f"- **Savings assumption:** {int(metrics['assumptions']['confirmation_rate'] * 100)}% of audited exposure is confirmed and {int(metrics['assumptions']['recovery_rate'] * 100)}% of confirmed leakage is recovered (defaults can be changed in the dashboard and Power BI).",
        "",
        "## 5. Validation",
        "",
    ]

    if has_val:
        topk = pd.DataFrame(metrics["topk_risk_score_oot"])
        topk_tbl = pd.DataFrame({
            "Audit share of claims": [f"{v * 100:.1f}%" for v in topk["audit_pct"]],
            "Claims audited": topk["claims_audited"],
            "Fraud found": topk["fraud_claims_found"],
            "Precision": [f"{v * 100:.1f}%" for v in topk["precision"]],
            "Recall of fraud": [f"{v * 100:.1f}%" for v in topk["recall"]],
            "Leakage captured": [_cr(v) for v in topk["leakage_captured"]],
            "Leakage capture rate": [f"{v * 100:.1f}%" for v in topk["leakage_capture_rate"]],
        })
        bt = pd.DataFrame(metrics["backtest_whatif_oot"])
        keep = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
        bts = bt[bt["audit_pct"].isin(keep)]
        bt_tbl = pd.DataFrame({
            "Audit share": [f"{v * 100:.0f}%" for v in bts["audit_pct"]],
            "Claims audited (OOT)": bts["claims_audited"],
            "Actual leakage captured": [_cr(v) for v in bts["leakage_captured"]],
            "Share of total leakage": [f"{v * 100:.1f}%" for v in bts["leakage_capture_rate"]],
            "Precision": [f"{v * 100:.1f}%" for v in bts["precision"]],
            "Rule-based savings estimate": [_cr(v) for v in bts["rule_estimated_savings"]],
            "Actual / estimate": [f"{v:.2f}x" for v in bts["actual_vs_rule_estimate"]],
        })
        calib = pd.read_csv(PROCESSED_DIR / "calibration.csv")
        calib_tbl = pd.DataFrame({
            "Risk decile": range(1, len(calib) + 1),
            "Mean predicted probability": [f"{v * 100:.1f}%" for v in calib["mean_predicted"]],
            "Observed fraud rate": [f"{v * 100:.1f}%" for v in calib["fraction_fraud"]],
            "Claims": calib["claims"],
        })
        cm = ev["confusion_matrix_at_0_5"]
        lines += [
            "### Out-of-time holdout",
            "",
            f"- **Train:** {ev['train_period'][0]} to {ev['train_period'][1]} ({ev['n_train']:,} claims, fraud rate {ev['fraud_rate_train'] * 100:.2f}%).",
            f"- **Holdout:** {ev['test_period'][0]} to {ev['test_period'][1]} ({ev['n_test']:,} claims, fraud rate {ev['fraud_rate_test'] * 100:.2f}%). The holdout was never seen when fitting the evaluated model.",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| ROC-AUC | {ev['roc_auc']:.4f} |",
            f"| PR-AUC (average precision) | {ev['pr_auc']:.4f} |",
            f"| Brier score (lower is better) | {ev['brier']:.4f} |",
            f"| Precision at threshold 0.50 | {ev['precision_at_0_5'] * 100:.2f}% |",
            f"| Recall at threshold 0.50 | {ev['recall_at_0_5'] * 100:.2f}% |",
            f"| F1 at threshold 0.50 | {ev['f1_at_0_5'] * 100:.2f}% |",
            f"| Best F1 (threshold {ev['best_f1_threshold']:.3f}) | {ev['best_f1'] * 100:.2f}% (precision {ev['best_f1_precision'] * 100:.1f}%, recall {ev['best_f1_recall'] * 100:.1f}%) |",
            f"| Confusion matrix at 0.50 (TN, FP / FN, TP) | {cm[0][0]:,}, {cm[0][1]:,} / {cm[1][0]:,}, {cm[1][1]:,} |",
            "",
            "### Ranking quality (holdout, ranked by Risk Score)",
            "",
            _md(topk_tbl),
            "",
            "### What-if backtest (holdout, ranked by Risk Score)",
            "",
            _md(bt_tbl),
            "",
            "*Actual leakage captured uses holdout labels; the rule-based estimate is what the business can compute before an audit. The ratio above 1 means the conservative rule-based estimate under-promises versus realized leakage, which is the safer direction for planning.*",
            "",
            "### Probability calibration (holdout, deciles of predicted probability)",
            "",
            _md(calib_tbl),
            "",
        ]
    else:
        reason = ev.get("reason") or "The uploaded data did not provide a valid two-class holdout."
        lines += [
            "- **No out-of-time validation metrics are reported for this dataset.** " + str(reason),
        ]
        if labeled:
            lines.append("- The Logistic Regression is fitted on the supplied labels across the full book and the Isolation Forest on unlabeled numeric features; ranking quality should be validated once a complete labelled holdout is available.")
        else:
            lines.append("- The Logistic Regression uses transparent weak pseudo-labels derived from the rule-based exposure signals and the Isolation Forest is fully unsupervised; the blended Risk Score ranks claims for audit without claiming measured fraud accuracy.")
        lines.append("- Scores, risk bands, audit ranks, duplicate clusters and doctor-hospital ring signals are still produced for every claim.")
        lines.append("")

    lines += [
        "## 6. Explainability - top 12 global SHAP drivers",
        "",
        _md(imp_tbl),
        "",
        f"SHAP values are exact for the linear model (additivity maximum absolute error {fm['shap_additivity_max_error']:.2e} log-odds). Per-claim values are stored in `data/processed/shap_values.parquet`; the dashboard shows the top positive and negative drivers for any claim.",
        "",
        "## 7. Fairness, operational and ethical considerations",
        "",
        "- **Human in the loop:** a high risk score triggers review, never automatic denial. Clinical judgement remains with medical auditors.",
        "- **Benign look-alikes can cause false positives:** staged bilateral procedures, genuine repeat sessions and visiting consultants are common sources of duplicate-type and non-empanelment flags. Auditors should verify medical necessity before acting.",
        "- **Feedback loop risk:** if providers learn the rules, fraud may migrate to new patterns. Monitor audit outcomes and retrain regularly; the unsupervised Isolation Forest component helps flag novel anomalies.",
        "- **Subgroup monitoring:** track precision, audit volumes and confirmation rates by hospital tier, network status, policy type and patient demographics before scaling the programme.",
        "- **Data protection:** the dashboard exposes claim-level identifiers only to authorised audit staff; patient identifiers in production should be tokenised.",
        "",
        "## 8. Limitations",
        "",
    ]
    if synthetic:
        lines += [
            "- **Synthetic benchmark:** the book is generated with documented fraud archetypes. It validates the end-to-end pipeline and makes every decision auditable, but out-of-time metrics here are an optimistic upper bound; real claims are noisier and fraud rings adapt.",
            "- **Archetype separability:** injected fraud leaves systematic traces (e.g., amount inflation, short stays, non-empanelment). Expect lower precision at the same audit capacity in production.",
            "- **Rule exposure is not a loss estimate:** it deliberately uses simple, auditable rules and over-flagging of look-alikes; the model is what separates genuine leakage from those look-alikes, and the savings assumptions are planning parameters, not causal estimates.",
            "- **Static benchmark rates:** procedure benchmarks are not updated for inflation or regional price changes; production requires periodic recalibration.",
        ]
    else:
        lines += [
            "- **Uploaded data quality:** column mappings, unit assumptions and default values applied during ingestion determine the reliability of benchmarks and peer features.",
            "- **Labels (when present) reflect the company's own adjudication outcomes:** false positives and false negatives in those labels carry through to the supervised component.",
            "- **Rule exposure is not a loss estimate:** it deliberately uses simple, auditable rules; savings assumptions are planning parameters, not causal estimates.",
            "- **Benchmarks need periodic recalibration:** procedure benchmarks and peer aggregates should be refreshed as tariffs and provider networks change.",
        ]
    lines += [
        "",
        "## 9. Reproduction",
        "",
        "```bash",
        "python -m venv .venv",
        ".venv\\Scripts\\activate          # Windows  (source .venv/bin/activate on macOS/Linux)",
        "pip install -r requirements.txt",
        "python run_pipeline.py            # offline synthetic benchmark" if synthetic else "# Select the same source files and mappings in Upload Data.",
        "streamlit run dashboard/app.py",
        "```",
        "",
        f"Headline on the full book: **audit the top {hl['top5_claims']:,} claims (5%) first - exposure {_cr(hl['top5_exposure'])}, expected savings {_cr(hl['top5_expected_savings'])}**; the top {hl['top250_claims']} claims alone carry {_cr(hl['top250_exposure'])} of exposure ({_cr(hl['top250_expected_savings'])} expected savings).",
        "",
    ]
    return "\n".join(lines)


def build_executive_summary() -> str:
    meta = read_active_meta()
    synthetic = is_synthetic_active(meta)
    gen = _load_gen() if synthetic else None

    book = json.loads((PROCESSED_DIR / "book_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    hs = pd.read_csv(PROCESSED_DIR / "hospital_summary.csv")
    ps = pd.read_csv(PROCESSED_DIR / "procedure_summary.csv")
    pairs = pd.read_csv(PROCESSED_DIR / "pair_summary.csv")
    monthly = pd.read_csv(PROCESSED_DIR / "monthly_summary.csv")
    dup_enr = pd.read_csv(PROCESSED_DIR / "duplicate_pairs_enriched.csv")
    hl = metrics["headline"]
    ev = metrics["evaluation"]
    has_val = _validation_available(ev)

    if len(dup_enr) and "dup_group_id" in dup_enr.columns:
        dup_clusters = int(dup_enr["dup_group_id"].nunique())
        dup_triples = int((dup_enr.groupby("dup_group_id").size() == 2).sum())
        dup_pairs_n = dup_clusters - dup_triples
    else:
        dup_clusters = dup_pairs_n = dup_triples = 0

    top_h = pd.DataFrame({
        "Hospital": hs["hospital_name"].head(6), "City": hs["city"].head(6), "Claims": hs["claims"].head(6),
        "Exposure": [_cr(v) for v in hs["exposure_amount"].head(6)],
        "High/Critical claims": hs["high_risk_claims"].head(6),
        "High-risk share": [f"{v * 100:.1f}%" for v in hs["pct_high_risk"].head(6)],
        "Avg billed vs benchmark": [f"{v:.2f}x" for v in hs["avg_ratio"].head(6)],
    })
    top_p = pd.DataFrame({
        "Procedure": ps["procedure_name"].head(6), "Claims": ps["claims"].head(6),
        "Benchmark": [_inr(v) for v in ps["benchmark_cost"].head(6)],
        "Avg billed": [_inr(v) for v in ps["avg_claim_amount"].head(6)],
        "Billed vs benchmark": [f"{v:.2f}x" for v in ps["avg_ratio"].head(6)],
        "Exposure": [_cr(v) for v in ps["exposure_amount"].head(6)],
    })
    rp = pairs[pairs["claims"] >= 8].head(6)
    top_ring = pd.DataFrame({
        "Doctor": rp["doctor_name"], "Hospital": rp["hospital_name"], "City": rp["city"], "Claims": rp["claims"],
        "High/Critical": rp["high_risk_claims"], "High-risk share": [f"{v * 100:.0f}%" for v in rp["pct_high_risk"]],
        "Billed vs benchmark": [f"{v:.2f}x" for v in rp["avg_ratio"]],
        "Ring signal": rp["ring_signal_score"], "Tier": rp["ring_tier"],
    })
    m_tail = monthly.tail(6)
    trend = pd.DataFrame({
        "Month": m_tail["month_label"], "Claims": m_tail["claims"],
        "Claimed": [_cr(v) for v in m_tail["claim_amount"]],
        "Exposure": [_cr(v) for v in m_tail["exposure_amount"]],
        "High/Critical claims": m_tail["high_risk_claims"],
        "Exposure MoM": [("" if pd.isna(v) else f"{v:+.1f}%") for v in m_tail["exposure_mom_pct"]],
    })

    if synthetic:
        book_desc = f"{book['total_claims']:,} health-insurance claims, {book['first_admission']} to {book['last_admission']} (synthetic Indian book of business)  "
    else:
        name = meta.get("name") or "uploaded claims dataset"
        company = meta.get("company") or ""
        book_desc = f"{book['total_claims']:,} health-insurance claims, {book['first_admission']} to {book['last_admission']} ({name}{', ' + company if company else ''})  "

    kpi_rows = [
        f"| Claims in the book | {book['total_claims']:,} |",
        f"| Total claimed | {_cr(book['total_claim_amount'])} |",
        f"| Total paid / settled | {_cr(book['total_paid_amount'])} |",
        f"| Rule-based leakage exposure identified | {_cr(book['total_exposure'])} ({book['exposure_pct_of_claimed'] * 100:.1f}% of claimed) |",
        f"| Expected savings @ 5% audit coverage | {_cr(book['top5_expected_savings'])} |",
        f"| High/Critical claims | {book['high_risk_claims']:,} ({book['high_risk_share'] * 100:.1f}%); Critical top 2% = {book['critical_claims']:,} claims |",
        f"| Near-duplicate suspects | {book['duplicate_suspects']:,} in {dup_clusters:,} clusters ({dup_pairs_n:,} pairs, {dup_triples} triples) |",
        f"| Doctor-hospital pairs flagged for investigation | {book['ring_suspect_pairs'] or 0} |",
    ]
    if synthetic and gen is not None:
        kpi_rows.append(
            f"| *Hidden ground truth (validation only)* | *{gen['fraud_claims']:,} fraudulent claims ({gen['fraud_rate_pct']}%), leakage {_cr(gen['total_leakage'])} = {gen['leakage_pct_of_paid']}% of paid* |"
        )

    model_findings = [
        f"- **Concentrated risk:** the top 5% of claims by Risk Score carry **{_cr(hl['top5_exposure'])}** of exposure at an average risk score of {hl['top5_avg_risk']:.1f}; {hl['top5_critical']} of them are Critical.",
    ]
    if has_val:
        model_findings.append(
            f"- **Out-of-time proof:** on a holdout the model achieved **ROC-AUC {ev['roc_auc']:.3f}**, **PR-AUC {ev['pr_auc']:.3f}**; auditing the top 5% captured **{hl['oot_top5_leakage_capture_rate'] * 100:.1f}% of actual leakage** at **{hl['oot_top5_precision'] * 100:.1f}% precision**."
        )
    elif _labels_supplied(ev):
        rsn = ev.get("reason") or "the supplied labels did not provide a valid two-class holdout."
        model_findings.append(
            f"- **Scoring mode:** {rsn} The Logistic Regression is fitted on the supplied labels and the Isolation Forest on unlabeled numeric features; rankings, bands and exposure estimates are produced for every claim, but no holdout accuracy metrics are reported."
        )
    else:
        model_findings.append(
            "- **Scoring mode:** labels were not supplied for validation, so no holdout accuracy metrics are reported. The Risk Score blends a weakly supervised logistic model with an unsupervised Isolation Forest anomaly percentile, and all ranks, bands and exposure estimates remain available for audit planning."
        )
    model_findings += [
        "- **Four leakage engines:** (1) complex procedures billed against mild diagnoses, (2) near-duplicate resubmissions, (3) billing under non-empanelled doctors, and (4) upcoding detected by peer-relative benchmarks rather than national rates.",
        "- **Provider network signals:** doctor-hospital pairs are ranked by a shrunk ring-signal score combining high-risk share, excess-billing share, clinical-gap share, category-mismatch share and volume.",
    ]

    lines = [
        "# ClaimClarity - Executive Summary",
        "",
        f"**Book:** {book_desc}",
        f"**Headline:** audit the **top {hl['top5_claims']:,} claims (5%)** first - **{_cr(hl['top5_exposure'])} exposure**, **{_cr(hl['top5_expected_savings'])} expected savings**  ",
        f"**Top {hl['top250_claims']} claims alone:** {_cr(hl['top250_exposure'])} exposure, {_cr(hl['top250_expected_savings'])} expected savings",
        "",
        "## 1. The business problem in numbers",
        "",
        "| KPI | Value |",
        "| --- | --- |",
        *kpi_rows,
        "",
        "## 2. What the model finds",
        "",
        *model_findings,
        "",
        "## 3. Top hospitals by exposure",
        "",
        _md(top_h),
        "",
        "## 4. Top procedures by exposure",
        "",
        _md(top_p),
        "",
        "## 5. Doctor-hospital ring watchlist (ranked by ring-signal score)",
        "",
        _md(top_ring),
        "",
        "Ring-signal score (0-100) = 40% shrunk high-risk share + 20% shrunk excess-billing share + 15% shrunk complex-on-mild share + 10% shrunk category-mismatch share + 15% volume score; rates are shrunk toward the book average so one-claim pairs cannot dominate. Flags require at least 15 claims.",
        "",
        "## 6. Leakage trend (last 6 months)",
        "",
        _md(trend),
        "",
        "## 7. Recommended actions",
        "",
        "1. **Start with the Critical band (top 2%)**: hold settlement, request medical records and verify the top SHAP driver for each claim.",
        "2. **Run a 5% audit sprint** using the ranked worklist in `reports/audit_list_top250.csv` and the Streamlit worklist; track confirmed leakage against the estimated recovery.",
        "3. **Open provider investigations** on the top doctor-hospital pairs and reconcile non-empanelled billing with the credentialing master.",
        "4. **Automate duplicate blocking** at submission using the near-duplicate rules (same patient, procedure, hospital, admission within 3 days, amount within 8%) with a manual override for staged procedures.",
        "5. **Recalibrate procedure benchmarks** where billed amounts persistently exceed benchmark rates, and refresh the model monthly on audit outcomes.",
        "",
    ]
    return "\n".join(lines)


def build_reports() -> dict:
    ensure_dirs()
    (REPORTS_DIR / "model_card.md").write_text(build_model_card(), encoding="utf-8")
    (REPORTS_DIR / "executive_summary.md").write_text(build_executive_summary(), encoding="utf-8")
    return {"model_card": str(REPORTS_DIR / "model_card.md"), "executive_summary": str(REPORTS_DIR / "executive_summary.md")}


if __name__ == "__main__":
    res = build_reports()
    print(res)
