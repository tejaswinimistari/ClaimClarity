"""Model Performance - out-of-time validation, calibration, top-k efficiency, backtest and global SHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard import components as C
from dashboard import data as D

KEEP_BT = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]


def _roc(roc: pd.DataFrame, auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#9AA8BA", width=1.3, dash="dash"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color="#0E7C7B", width=2.8), fill="tozeroy",
        fillcolor="rgba(14,124,123,0.10)", name="Risk Score (LR + IF)",
        customdata=1 - roc["fpr"], hovertemplate="False-positive rate: %{x:.3f}<br>True-positive rate: %{y:.3f}<extra></extra>",
    ))
    fig.add_annotation(x=0.58, y=0.36, text=f"ROC-AUC = <b>{auc:.3f}</b>", showarrow=False, font=dict(size=13, color="#0B1F3A", family=C.FONT_STACK))
    C.style_fig(fig, height=340, title="ROC curve - holdout claims", top=38)
    fig.update_xaxes(title_text="False-positive rate", range=[0, 1], tickformat=".1f")
    fig.update_yaxes(title_text="True-positive rate", range=[0, 1.02], tickformat=".1f")
    return fig


def _pr(pr: pd.DataFrame, ap: float, prevalence: float) -> go.Figure:
    fig = go.Figure()
    fig.add_hline(y=prevalence, line=dict(color="#9AA8BA", width=1.3, dash="dash"))
    fig.add_annotation(x=0.02, y=prevalence, text=f"  Fraud prevalence {prevalence * 100:.1f}%", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(size=10.5, color="#6B7B92", family=C.FONT_STACK))
    fig.add_trace(go.Scatter(
        x=pr["recall"], y=pr["precision"], mode="lines", line=dict(color="#B83227", width=2.8), fill="tozeroy",
        fillcolor="rgba(184,50,39,0.08)", name="Precision-Recall",
        hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
    ))
    fig.add_annotation(x=0.40, y=0.42, text=f"PR-AUC = <b>{ap:.3f}</b>", showarrow=False, font=dict(size=13, color="#0B1F3A", family=C.FONT_STACK))
    C.style_fig(fig, height=340, title="Precision-Recall curve - holdout claims", top=38)
    fig.update_xaxes(title_text="Recall (share of fraud found)", range=[0, 1], tickformat=".1f")
    fig.update_yaxes(title_text="Precision (share of flags that are fraud)", range=[0, 1.03], tickformat=".1f")
    return fig


def _calibration(calib: pd.DataFrame) -> go.Figure:
    x = calib["mean_predicted"] * 100
    y = calib["fraction_fraud"] * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="#9AA8BA", width=1.4, dash="dash"),
                             hoverinfo="skip", name="Perfect calibration"))
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines+markers", name="Observed fraud rate",
        line=dict(color="#0B1F3A", width=2.2), marker=dict(size=np.sqrt(calib["claims"]) / 1.6, color="#0E7C7B",
                                                              line=dict(color="#FFFFFF", width=1.2)),
        customdata=np.stack([calib["claims"], calib["bin"] + 1], axis=-1),
        hovertemplate="<b>Decile %{customdata[1]}</b><br>Mean predicted probability: %{x:.2f}%<br>Observed fraud rate: %{y:.2f}%"
                      "<br>Claims: %{customdata[0]:,}<extra></extra>",
    ))
    C.style_fig(fig, height=335, title="Calibration - predicted vs observed fraud rate (deciles)", legend=True, top=44)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(size=11)))
    fig.update_xaxes(title_text="Mean predicted fraud probability (%)", range=[-2, 95], ticksuffix="%")
    fig.update_yaxes(title_text="Observed fraud rate (%)", range=[-2, 95], ticksuffix="%")
    return fig


def _confusion(ev: dict) -> go.Figure:
    cm = np.array(ev["confusion_matrix_at_0_5"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = cm / row_sums * 100
    z = cm
    text = [[f"<b>{int(cm[i, j]):,}</b><br>{pct[i, j]:.1f}% of actual" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Predicted clean", "Flagged as fraud"], y=["Actually clean", "Actually fraud"], text=text, texttemplate="%{text}",
        textfont=dict(size=13, family=C.FONT_STACK), colorscale=[[0, "#F2F6FA"], [0.45, "#9CC9C7"], [1, "#0B1F3A"]],
        showscale=False, xgap=4, ygap=4, hoverinfo="skip",
    ))
    C.style_fig(fig, height=335, title="Confusion matrix at probability threshold 0.50 (holdout)", top=38)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11.5))
    fig.update_xaxes(tickfont=dict(size=11.5), side="bottom")
    fig.update_layout(margin=dict(l=10, r=10, t=42, b=10))
    return fig


def _topk_chart(risk: pd.DataFrame, lr: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    r = risk.sort_values("audit_pct")
    l = lr.sort_values("audit_pct")
    fig.add_trace(go.Scatter(
        x=r["audit_pct"] * 100, y=r["recall"] * 100, mode="lines+markers", name="Risk Score - fraud recall",
        line=dict(color="#0E7C7B", width=2.6), marker=dict(size=7, color="#0E7C7B", line=dict(color="#fff", width=1.2)),
        customdata=np.stack([r["precision"] * 100, r["claims_audited"], r["fraud_claims_found"]], axis=-1),
        hovertemplate="<b>Top %{x:.1f}%% audited</b><br>Fraud recall: %{y:.1f}%<br>Precision: %{customdata[0]:.1f}%"
                      "<br>Claims: %{customdata[1]:,} · fraud found: %{customdata[2]:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=r["audit_pct"] * 100, y=r["leakage_capture_rate"] * 100, mode="lines+markers", name="Risk Score - leakage captured",
        line=dict(color="#0B1F3A", width=2.6, dash="dash"), marker=dict(size=7, color="#0B1F3A", line=dict(color="#fff", width=1.2)),
        customdata=r["leakage_captured"] / 1e7,
        hovertemplate="<b>Top %{x:.1f}%% audited</b><br>Share of holdout leakage captured: %{y:.1f}%<br>Leakage captured: ₹ %{customdata:.2f} Cr<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=l["audit_pct"] * 100, y=l["recall"] * 100, mode="lines+markers", name="Logistic Regression alone - fraud recall",
        line=dict(color="#E67E22", width=2.0, dash="dot"), marker=dict(size=6, color="#E67E22"),
        hovertemplate="<b>Top %{x:.1f}%% audited</b><br>LR-only fraud recall: %{y:.1f}%<extra></extra>",
    ))
    C.style_fig(fig, height=340, title="Top-k audit efficiency - fraud and leakage captured by audit coverage", legend=True, top=52)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=10.8)),
                      margin=dict(l=8, r=12, t=58, b=10))
    fig.update_xaxes(title_text="Share of holdout claims audited, highest risk first (%)", ticksuffix="%", dtick=2 if len(r) <= 6 else 1)
    fig.update_yaxes(title_text="Share captured (%)", ticksuffix="%", range=[0, 105])
    return fig


def _backtest_chart(bt: pd.DataFrame, factor: float) -> go.Figure:
    d = bt[bt["audit_pct"].isin(KEEP_BT)].copy()
    d["cov"] = d["audit_pct"] * 100
    d["rule"] = d["exposure_audited"] * factor
    d["ratio"] = d["leakage_captured"] / d["rule"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=d["cov"], y=d["leakage_captured"] / 1e7, name="Actual leakage captured (holdout labels)", marker_color="#0B1F3A", width=2.7,
        customdata=np.stack([d["claims_audited"], d["fraud_claims_found"], d["precision"] * 100, d["recall"] * 100,
                             d["leakage_capture_rate"] * 100], axis=-1),
        hovertemplate="<b>Top %{x:.0f}%% audited</b><br>Actual leakage captured: ₹ %{y:,.2f} Cr<br>Claims: %{customdata[0]:,}"
                      "<br>Fraud found: %{customdata[1]:,} · precision %{customdata[2]:.1f}%<br>Recall: %{customdata[3]:.1f}%"
                      "<br>Share of total holdout leakage: %{customdata[4]:.1f}%<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Bar(
        x=d["cov"], y=d["rule"] / 1e7, name=f"Rule-based savings estimate @ {factor:.0%}", marker_color="#19A7A0", width=2.7,
        hovertemplate="<b>Top %{x:.0f}%% audited</b><br>Rule-based savings estimate: ₹ %{y:,.2f} Cr<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=d["cov"], y=d["ratio"], mode="lines+markers", name="Actual ÷ estimate (×)", line=dict(color="#E67E22", width=2.2),
        marker=dict(size=6.5, color="#E67E22", line=dict(color="#fff", width=1)),
        hovertemplate="<b>Top %{x:.0f}%% audited</b><br>Actual ÷ rule estimate: %{y:.2f}x<extra></extra>",
    ), secondary_y=True)
    C.style_fig(fig, height=340, title="Holdout backtest - actual leakage captured vs pre-audit rule estimate", legend=True, top=52)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=10.8)),
                      margin=dict(l=8, r=10, t=58, b=10), barmode="group", bargap=0.30, bargroupgap=0.06)
    fig.update_xaxes(title_text="Share of holdout claims audited (%)", ticksuffix="%", dtick=1 if len(d) <= 6 else 2, type="category")
    fig.update_yaxes(title_text="₹ Crore", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="Actual ÷ estimate (×)", secondary_y=True, showgrid=False, rangemode="tozero")
    return fig


def _shap_global(imp: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = imp.head(top_n).iloc[::-1].copy()
    top["short"] = [D.short_feature(n, 42) for n in top["feature"]]
    colors = ["#C0392B" if d > 0 else "#0E7C7B" for d in top["direction"]]
    fig = go.Figure(go.Bar(
        x=top["mean_abs_shap"], y=top["short"], orientation="h", marker=dict(color=colors),
        text=[f"{v:.2f}" for v in top["mean_abs_shap"]], textposition="outside", textfont=dict(size=10.5, color="#2A3A52"), cliponaxis=False,
        customdata=np.stack([top["importance_share_pct"], top["mean_shap"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.3f} log-odds<br>Share of total importance: %{customdata[0]:.1f}%"
                      "<br>Mean signed SHAP: %{customdata[1]:+.3f}<extra></extra>",
    ))
    C.style_fig(fig, height=440, title="Global feature importance - mean |SHAP| (log-odds), top 15", top=38)
    fig.update_xaxes(title_text="Mean |SHAP| (log-odds)", range=[0, top["mean_abs_shap"].max() * 1.22])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11.2))
    fig.update_layout(margin=dict(l=6, r=22, t=38, b=10))
    return fig


def _model_facts_panel(fm: dict, hl: dict, ev: dict, validation: bool) -> None:
    ifm = fm["isolation_forest"]
    lrm = fm["logistic_regression"]
    th = fm["risk_band_thresholds"]
    facts = []
    if validation:
        facts.append(("Training rows", f"{ev['n_train']:,}",
                      f"admissions {ev['train_period'][0]} to {ev['train_period'][1]} · fraud rate {D.pct(ev['fraud_rate_train'])}"))
        facts.append(("Holdout rows", f"{ev['n_test']:,}",
                      f"admissions {ev['test_period'][0]} to {ev['test_period'][1]} · fraud rate {D.pct(ev['fraud_rate_test'])}"))
    else:
        facts.append(("Production fit rows", f"{int(hl['total_claims']):,}",
                      "all claims in the active book are used to fit the scoring model"))
        if "weak_label_rate" in fm:
            facts.append(("Supervised signal", "Rule-based pseudo-labels",
                          f"{D.pct(fm['weak_label_rate'])} of claims marked positive for LR fitting only · not written to the scored book"))
        elif ev.get("availability", {}).get("labels"):
            facts.append(("Supervised signal", "Supplied labels",
                          "production model fitted on the supplied labels · holdout validation unavailable for this split"))
    facts.extend([
        ("Logistic Regression", f"C = {lrm['C']}, {lrm['solver']}",
         f"{lrm['n_features_transformed']} transformed features · standard-scaled numeric, one-hot categorical · no class re-weighting"),
        ("Isolation Forest", f"{ifm['n_estimators']} trees",
         f"contamination {ifm['contamination']} · {len(ifm['features'])} numeric features · unsupervised"),
        ("Risk score blend", f"{fm['risk_weights']['logistic_regression_prob']:.2f} × LR + {fm['risk_weights']['isolation_forest_percentile']:.2f} × IF",
         "LR probability and IF anomaly percentile, scaled 0-100"),
        ("Risk band cut-offs", f"{th['Critical']:.1f} / {th['High']:.1f} / {th['Medium']:.1f}",
         "Critical top 2% · High next 6% · Medium next 17% · Low remaining 75%"),
        ("SHAP coverage", "100% of claims",
         f"exact Linear SHAP · max additivity error {fm['shap_additivity_max_error']:.2e} log-odds · base value {fm['shap_base_value_log_odds']:.3f}"),
    ])
    cells = "".join(
        f'<div class="kv"><div class="k">{k}</div><div class="v">{v}<small>{s}</small></div></div>' for k, v, s in facts
    )
    st.markdown(
        f'<div class="cs-panel"><div class="p-title">Production model facts</div>'
        f'<div class="cs-kv" style="grid-template-columns:1fr;">{cells}</div></div>',
        unsafe_allow_html=True,
    )


def render(ctx: dict) -> None:
    metrics = D.load_metrics()
    ev = metrics["evaluation"]
    fm = metrics["final_model"]
    hl = metrics["headline"]
    meta = D.active_meta()
    factor = ctx["confirm"] * ctx["recovery"]
    imp = D.load_shap_importance()
    validation = D.validation_available(metrics)

    n = int(hl["total_claims"])
    label_mode = "Labeled" if meta.get("label_mode") == "labeled" else "Unlabeled"

    # ------------------------------------------------------------------ header
    if validation:
        C.page_header(
            "Model performance and validation",
            "Does the ranking actually find leakage on claims the model has never seen? This page reports the out-of-time "
            "holdout results, calibration, audit-capacity curves, the what-if backtest and global SHAP importance.",
            chips=[f"Train: {ev['train_period'][0]} to {ev['train_period'][1]} · {ev['n_train']:,} claims",
                   f"Holdout: {ev['test_period'][0]} to {ev['test_period'][1]} · {ev['n_test']:,} claims",
                   "Out-of-time by admission date"],
        )
    else:
        C.page_header(
            "Model performance and explainability",
            "How the scoring model is built, which signals drive every claim's rank, and how the Risk Score combines supervised "
            "and anomaly signals across the active book.",
            chips=[f"{n:,} claims scored", f"{label_mode} dataset", "Production model fitted on all claims"],
        )
        reason = str(ev.get("reason") or "No labelled out-of-time holdout is available for this dataset.").strip()
        C.callout(
            f"<b>Validation is not available for this dataset.</b> {reason} The production model is still fitted on the full active "
            "book and every operational page works normally. ROC, precision-recall, calibration, top-k and holdout backtest panels "
            "appear automatically once the active dataset supplies complete two-class labels across both a training and a later "
            "holdout window.",
            kind="navy", title="Validation status",
        )

    # ------------------------------------------------------- validation panels
    if validation:
        roc = D.load_csv("roc_curve.csv")
        pr = D.load_csv("pr_curve.csv")
        calib = D.load_csv("calibration.csv")
        risk_k = pd.DataFrame(metrics["topk_risk_score_oot"])
        lr_k = pd.DataFrame(metrics["topk_lr_only_oot"])
        bt = pd.DataFrame(metrics["backtest_whatif_oot"])

        C.kpi_row([
            {"label": "ROC-AUC", "value": f"{ev['roc_auc']:.3f}", "tone": "teal",
             "sub": "Out-of-time holdout · ranking quality across all thresholds"},
            {"label": "PR-AUC (average precision)", "value": f"{ev['pr_auc']:.3f}", "tone": "teal",
             "sub": f"Fraud prevalence {ev['fraud_rate_test']:.1%} · {ev['pr_auc'] / max(ev['fraud_rate_test'], 1e-9):.1f}× the random baseline"},
            {"label": "Brier score", "value": f"{ev['brier']:.4f}", "tone": "navy",
             "sub": "Mean squared probability error · lower is better (0.25 = coin flip at 50%)"},
            {"label": "Precision @ threshold 0.50", "value": D.pct(ev["precision_at_0_5"]), "tone": "orange",
             "sub": f"Recall {D.pct(ev['recall_at_0_5'])} · F1 {D.pct(ev['f1_at_0_5'])} · flags are reliable enough for triage"},
            {"label": "Top 5% audit precision", "value": D.pct(hl["oot_top5_precision"]), "tone": "red",
             "sub": f"Captured {D.pct(hl['oot_top5_leakage_capture_rate'])} of holdout leakage ({D.cr(hl['oot_top5_leakage_captured'])})"},
        ])

        row1 = st.columns(2, gap="medium")
        with row1[0]:
            C.show_fig(_roc(roc, ev["roc_auc"]), key="mp_roc")
        with row1[1]:
            C.show_fig(_pr(pr, ev["pr_auc"], ev["fraud_rate_test"]), key="mp_pr")

        row2 = st.columns(2, gap="medium")
        with row2[0]:
            C.show_fig(_calibration(calib), key="mp_calib")
        with row2[1]:
            C.show_fig(_confusion(ev), key="mp_cm")

        cm = ev["confusion_matrix_at_0_5"]
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        st.caption(
            f"At the default 0.50 probability cut-off the model catches **{tp:,} of {tp + fn:,} fraudulent holdout claims** "
            f"({tp / max(tp + fn, 1):.1%} recall) while flagging **{fp:,} of {tn + fp:,} clean claims** ({fp / max(tn + fp, 1):.1%} false-positive rate). "
            f"Lowering the cut-off to **{ev['best_f1_threshold']:.3f}** balances the two errors at F1 **{ev['best_f1']:.1%}** "
            f"(precision {ev['best_f1_precision']:.1%}, recall {ev['best_f1_recall']:.1%}). In practice the audit team works down the ranked list "
            "rather than a single cut-off, which is why the top-k view below matters more than any one threshold."
        )

        C.section("Top-k audit efficiency", "If auditors can only review the highest-risk k% of claims, how much fraud and leakage do they catch? "
                  "The Risk Score blends Logistic Regression with Isolation Forest; the dotted line isolates how much the blend adds over the supervised model alone.")
        rk = st.columns([1.15, 1.0], gap="medium")
        with rk[0]:
            C.show_fig(_topk_chart(risk_k, lr_k), key="mp_topk")
        with rk[1]:
            r = risk_k.copy().set_index("audit_pct")
            l = lr_k.copy().set_index("audit_pct")
            covs = [0.01, 0.02, 0.05, 0.10, 0.20]
            tk = pd.DataFrame({
                "Audit coverage": [f"{c * 100:.0f}%" for c in covs],
                "Claims": [int(r.loc[c, "claims_audited"]) if c in r.index else np.nan for c in covs],
                "Fraud found": [int(r.loc[c, "fraud_claims_found"]) if c in r.index else np.nan for c in covs],
                "Precision": [r.loc[c, "precision"] if c in r.index else np.nan for c in covs],
                "Recall": [r.loc[c, "recall"] if c in r.index else np.nan for c in covs],
                "Leakage captured (₹ Cr)": [r.loc[c, "leakage_captured"] / 1e7 if c in r.index else np.nan for c in covs],
                "Share of leakage": [r.loc[c, "leakage_capture_rate"] if c in r.index else np.nan for c in covs],
                "LR-only recall": [l.loc[c, "recall"] if c in l.index else np.nan for c in covs],
            })
            st.dataframe(
                tk, hide_index=True, width="stretch", height=300,
                column_config={
                    "Claims": st.column_config.NumberColumn(format="localized"),
                    "Fraud found": st.column_config.NumberColumn(format="localized"),
                    "Precision": st.column_config.NumberColumn(format="percent"),
                    "Recall": st.column_config.NumberColumn(format="percent"),
                    "Leakage captured (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                    "Share of leakage": st.column_config.NumberColumn(format="percent"),
                    "LR-only recall": st.column_config.NumberColumn(format="percent"),
                },
            )
            if 0.05 in r.index:
                at5 = r.loc[0.05]
                lr5 = l.loc[0.05] if 0.05 in l.index else None
                blend_note = (f" At 5% coverage both rank about the same share of fraud, but the blended Risk Score captures "
                              f"<b>{D.cr(hl['oot_top5_leakage_captured'])}</b> vs <b>{D.cr(lr5['leakage_captured'])}</b> for the "
                              "Logistic Regression alone - the anomaly signal surfaces unusual claims whose patterns the supervised model underweights."
                              if lr5 is not None else "")
                st.markdown(
                    f"<div style='font-size:.8rem;color:var(--cc-muted);line-height:1.5;margin-top:6px;'>At 5% coverage the blended score finds "
                    f"<b>{int(at5['fraud_claims_found']):,} of {int(at5['fraud_claims_found'] / max(at5['recall'], 1e-9)):,}</b> holdout fraud claims at "
                    f"<b>{at5['precision']:.1%}</b> precision (lift {at5['lift']:.1f}× over random auditing).{blend_note}</div>",
                    unsafe_allow_html=True,
                )

        C.section("What-if backtest on the holdout", "Apply the full ranked-list strategy to holdout claims and compare the conservative rule-based "
                  "savings estimate with the leakage recorded for the selected claims.")
        C.show_fig(_backtest_chart(bt, factor), key="mp_backtest")
        b5 = bt.loc[(bt["audit_pct"] - 0.05).abs().idxmin()]
        est5 = b5["exposure_audited"] * factor
        st.caption(
            f"At 5% coverage ({int(b5['claims_audited']):,} holdout claims) the rule-based exposure was {D.cr(b5['exposure_audited'])} and the "
            f"expected savings at current assumptions {D.cr(est5)}. Those claims actually contained "
            f"**{D.cr(b5['leakage_captured'])}** of leakage, {D.pct(b5['leakage_capture_rate'])} of all holdout leakage, at "
            f"{D.pct(b5['precision'])} precision - a ratio of **{b5['leakage_captured'] / max(est5, 1e-9):.2f}×** the estimate. "
            "The rule estimate is deliberately conservative; the gap is upside, not a guarantee."
        )

    # ------------------------------------------------------- SHAP + model facts
    C.section("Global explainability", "Linear SHAP values for the production Logistic Regression: how much each feature moves the predicted "
              "log-odds of fraud on average, and in which direction.")
    g1, g2 = st.columns([1.55, 1.0], gap="medium")
    with g1:
        C.show_fig(_shap_global(imp, 15), key="mp_shap")
    with g2:
        _model_facts_panel(fm, hl, ev, validation)
        st.caption("The Downloads ZIP includes the full feature ranking and per-claim SHAP values under `data/processed/`.")

    # ------------------------------------------------------- methodology expander
    if validation:
        with st.expander("How validation was designed"):
            st.markdown(
                f"""
- **Out-of-time split.** The evaluated model was fitted on claims admitted {ev['train_period'][0]} to {ev['train_period'][1]} and
  tested on later claims admitted {ev['test_period'][0]} to {ev['test_period'][1]} — a genuine forward-in-time holdout, not a random split.
- **No label leakage into features.** Peer aggregates are leave-one-out; fraud labels, ring membership and leakage amounts never enter the
  design matrix. The duplicate detector sees only claim attributes.
- **Production refit.** After validation, the same recipe was refitted on all {n:,} claims so every claim has a score from a model that has
  seen the whole book. Ranks in the worklist come from that refit; validation metrics are computed on the holdout model.
- **What validation covers.** Metrics reflect the supplied labels for the active dataset and a single forward-in-time holdout window.
  Fraud patterns shift over time and labels can be incomplete, so track precision on confirmed audit outcomes after go-live.
- **Calibration matters for decision support.** The Brier score of {ev['brier']:.4f} and the decile plot show whether probabilities track
  observed fraud rates; the dashboard still uses ranking and conservative savings assumptions rather than raw probabilities.
- **Monitoring plan.** Track precision, recall proxies (confirmed leakage per audit hour), score drift, calibration and subgroup
  performance by tier and provider type monthly; retrain after enough confirmed outcomes accumulate.
"""
            )
    else:
        weak_note = (
            f"- **Unlabeled supervision.** Because no complete labels were supplied, the Logistic Regression half of the blend is fitted on "
            f"deterministic rule-based pseudo-labels ({D.pct(fm.get('weak_label_rate', 0.0))} positive). These pseudo-labels are used only to fit "
            "the model; they are never written back to the scored book and no validation metrics are derived from them.\n"
            if "weak_label_rate" in fm else
            f"- **Label handling.** {str(ev.get('reason') or 'The supplied labels cannot support a two-class out-of-time split.')} "
            "The production model uses the supplied labels directly; validation metrics are omitted rather than estimated.\n"
        )
        with st.expander("How the production model is built"):
            st.markdown(
                f"""
- **Two-signal blend.** Each claim receives a Risk Score of 0-100: {fm['risk_weights']['logistic_regression_prob']:.2f} × Logistic
  Regression probability + {fm['risk_weights']['isolation_forest_percentile']:.2f} × Isolation Forest anomaly percentile.
- **Label and feature isolation.** Fraud labels, ring membership and leakage amounts never enter the design matrix; peer aggregates are
  leave-one-out and the duplicate detector sees only claim attributes.
{weak_note}- **Production refit.** The Logistic Regression is fitted on all {n:,} claims in the active book. Risk bands come from score
  quantiles: Critical top 2%, High next 6%, Medium next 17%, Low remaining 75%.
- **Ranking, not proof.** A high score or top audit rank is a reason to inspect a claim, not proof of fraud. Exposure is a pre-audit
  rule-based estimate and expected savings apply the confirmation and recovery rates from the sidebar.
- **Enabling validation.** Upload a complete two-class labels file covering the claims and spanning date ranges that allow an earlier
  training window and a later holdout window; validation panels then appear here automatically.
"""
            )
