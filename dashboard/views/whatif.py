"""What-If Simulator - size the exposure, savings and net benefit of auditing the top X% of claims."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import components as C
from dashboard import data as D


def render(ctx: dict) -> None:
    scored = D.load_scored()
    metrics = D.load_metrics()
    factor = ctx["confirm"] * ctx["recovery"]
    order = scored.sort_values("audit_rank").reset_index(drop=True)
    n = len(order)
    cum_expo = order["exposure_amount"].cumsum().to_numpy()
    total_expo = float(cum_expo[-1])

    C.page_header(
        "What if we audit the top X% of claims?",
        "Auditors have limited time, so coverage is a budget decision. Choose how much of the ranked book to audit and see "
        "the exposure reached, the expected savings, the cost of the programme and the marginal return of each extra percentage point.",
        chips=["Ranked by risk score", "Rule-based exposure", "Savings = exposure × confirmation × recovery"],
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.55, 1.0, 1.15], gap="large")
        with c1:
            coverage = st.slider("Share of the book audited (top-ranked claims first)", min_value=1, max_value=25, value=5, step=1,
                                 format="%d%%", key="wi_coverage")
        with c2:
            cost_per = st.number_input("Illustrative audit cost per claim (₹)", min_value=0, max_value=10000, value=1000, step=250,
                                       key="wi_cost", help="Fully-loaded cost of reviewing one claim, including records retrieval.")
        with c3:
            st.markdown(
                f"<div style='font-size:.78rem;color:var(--cc-muted);line-height:1.55;padding-top:6px;'>"
                f"Savings assumptions from the sidebar:<br><b>confirmation {ctx['confirm']:.0%}</b> × "
                f"<b>recovery {ctx['recovery']:.0%}</b> = <b>{factor:.0%}</b> of audited exposure.</div>",
                unsafe_allow_html=True,
            )

    pct_cov = coverage / 100.0
    top_n = int(np.ceil(pct_cov * n))
    queue = order.head(top_n)
    expo = float(cum_expo[top_n - 1])
    gross = expo * factor
    cost = top_n * float(cost_per)
    net = gross - cost
    roi = (net / cost) if cost > 0 else np.nan
    band_counts = queue["risk_band"].value_counts()
    expo_share = (expo / total_expo) if total_expo > 0 else 0.0

    C.kpi_row([
        {"label": "Claims audited", "value": f"{top_n:,}", "tone": "navy",
         "sub": f"{coverage}% of {n:,} claims · {int(band_counts.get('Critical', 0)):,} Critical, {int(band_counts.get('High', 0)):,} High"},
        {"label": "Exposure reached", "value": D.cr(expo), "tone": "orange",
         "sub": f"{D.pct(expo_share)} of all rule-based exposure"},
        {"label": "Expected gross savings", "value": D.cr(gross), "tone": "green",
         "sub": f"Exposure × {factor:.0%} · about {D.inr(gross / max(top_n, 1))} per audited claim"},
        {"label": "Audit programme cost", "value": D.inr(cost), "tone": "teal",
         "sub": f"{top_n:,} claims × {D.inr(cost_per)} illustrative cost"},
        {"label": "Net expected benefit", "value": D.cr(net), "tone": "green" if net >= 0 else "red",
         "sub": ("₹ %.1f returned per ₹1 of audit cost" % roi) if cost > 0 else "No audit cost assumed"},
    ])

    top_band_note = ""
    if int(band_counts.get("Critical", 0)) == int(order["risk_band"].eq("Critical").sum()):
        top_band_note = (f" This queue already covers <b>all {int(order['risk_band'].eq('Critical').sum()):,} Critical claims</b>; "
                         "each extra point adds High and Medium claims with lower average exposure.")
    C.callout(
        f"<b>{coverage}% coverage = {top_n:,} claims.</b> On the current book that reaches <b>{D.cr(expo)}</b> of rule-based exposure "
        f"and <b>{D.cr(gross)}</b> of expected savings against <b>{D.inr(cost)}</b> of illustrative audit cost, a net expected "
        f"benefit of <b>{D.cr(net)}</b>." + top_band_note,
        kind="teal",
    )

    # ------------------------------------------------------------------ curves
    curve = D.load_csv("whatif_curve.csv").copy()
    xs = curve["audit_pct"].to_numpy() * 100.0
    expo_cr = curve["exposure_audited"].to_numpy() / 1e7
    sav_cr = expo_cr * factor
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=expo_cr, name="Exposure reached (₹ Cr)", mode="lines", line=dict(color="#0E7C7B", width=3, shape="spline", smoothing=0.6),
        fill="tozeroy", fillcolor="rgba(14,124,123,0.10)",
        customdata=np.stack([curve["claims_audited"], curve["fraud_flags"]], axis=-1),
        hovertemplate="<b>Top %{x:.1f}% audited</b><br>Claims: %{customdata[0]:,}<br>Exposure: ₹ %{y:,.2f} Cr<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=sav_cr, name=f"Expected savings @ {factor:.0%} (₹ Cr)", mode="lines",
        line=dict(color="#0B1F3A", width=3, shape="spline", smoothing=0.6),
        hovertemplate="<b>Top %{x:.1f}% audited</b><br>Expected savings: ₹ %{y:,.2f} Cr<extra></extra>",
    ))
    fig.add_vline(x=coverage, line=dict(color="#E67E22", width=2, dash="dash"))
    fig.add_trace(go.Scatter(
        x=[coverage], y=[expo / 1e7], mode="markers", showlegend=False, marker=dict(color="#E67E22", size=11, line=dict(color="#fff", width=2)),
        hovertemplate=f"<b>Selected: {coverage}% coverage</b><br>Exposure: ₹ {expo / 1e7:,.2f} Cr<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[coverage], y=[gross / 1e7], mode="markers", showlegend=False, marker=dict(color="#0B1F3A", size=11, line=dict(color="#fff", width=2)),
        hovertemplate=f"<b>Selected: {coverage}% coverage</b><br>Expected savings: ₹ {gross / 1e7:,.2f} Cr<extra></extra>",
    ))
    fig.add_annotation(x=coverage, y=gross / 1e7, text=f" {coverage}% → {D.cr(gross)}", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(size=11.5, color="#0B1F3A", family=C.FONT_STACK))
    C.style_fig(fig, height=380, title="Exposure and expected savings vs audit coverage", legend=True, top=48)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(size=11.5), bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=8, r=14, t=50, b=10), hovermode="x unified")
    fig.update_xaxes(title_text="Share of claims audited, highest risk first (%)", ticksuffix="%")
    fig.update_yaxes(title_text="₹ Crore")
    C.show_fig(fig, key="wi_curve")

    # ------------------------------------------------------- marginal analysis
    C.section("Marginal return of every extra point of coverage",
              "Cumulative rows at standard coverage steps plus the selected coverage. Incremental savings compare with the previous row.")
    steps = sorted(set([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, int(coverage)]))
    rows = []
    prev_gross = 0.0
    for s_pct in steps:
        k = int(np.ceil(s_pct / 100.0 * n))
        e = float(cum_expo[k - 1])
        g = e * factor
        rows.append({
            "Selected": "▶" if s_pct == coverage else "",
            "Coverage": f"{s_pct}%",
            "Claims audited": k,
            "Exposure reached (₹ Cr)": e / 1e7,
            "Expected savings (₹ Cr)": g / 1e7,
            "Incremental savings vs prior row (₹ Cr)": (g - prev_gross) / 1e7,
            "Share of total exposure": (e / total_expo) if total_expo > 0 else 0.0,
            "Net benefit after audit cost (₹ Cr)": (g - k * float(cost_per)) / 1e7,
        })
        prev_gross = g
    mt = pd.DataFrame(rows)
    st.dataframe(
        mt, hide_index=True, width="stretch", height=min(470, 38 + 35 * len(mt)),
        column_config={
            "Selected": st.column_config.TextColumn("", width="small"),
            "Claims audited": st.column_config.NumberColumn(format="localized"),
            "Exposure reached (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            "Expected savings (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            "Incremental savings vs prior row (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            "Share of total exposure": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "Net benefit after audit cost (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    dl_cols = st.columns([1.0, 2.2], gap="small")
    with dl_cols[0]:
        q_export = queue[["audit_rank", "claim_id", "risk_band", "risk_score", "claim_amount", "paid_amount", "exposure_amount",
                          "exposure_reason", "claim_status", "hospital_name", "city", "doctor_name", "procedure_name",
                          "top_drivers_text"]].copy()
        q_export["expected_savings_at_current_assumptions"] = (q_export["exposure_amount"] * factor).round(0)
        C.download(
            f"Download top {coverage}% queue ({top_n:,} claims, CSV)", q_export.to_csv(index=False).encode("utf-8-sig"),
            f"ClaimClarity_top{coverage}pct_audit_queue.csv", width="stretch",
        )
    with dl_cols[1]:
        st.caption("The queue is ranked by risk score. The same list is available claim-by-claim in the Audit Worklist page "
                   "and in `reports/audit_list_top250.csv` for the top 250.")

    # ---------------------------------------------------- holdout backtest
    has_backtest = D.validation_available(metrics) and bool(metrics.get("backtest_whatif_oot"))
    C.section("Holdout backtest - does the ranking hold up when leakage is actually realised?",
              "Same strategy applied to the out-of-time holdout. Supplied labels are used here for measurement only "
              "- they are never model inputs and never shown on operational pages.")
    if not has_backtest:
        C.callout(
            "<b>No labelled out-of-time holdout is available for this dataset.</b> The coverage curve and marginal-return table "
            "above are computed from pre-audit rule-based exposure and the ranked book, so they remain valid for planning. "
            "ROC, precision-recall, top-k and holdout backtest results appear once a labeled dataset with enough history is active.",
            kind="navy",
        )
    else:
        bt = pd.DataFrame(metrics["backtest_whatif_oot"]).copy()
        bt = bt[bt["audit_pct"].isin([0.01, 0.02, 0.05, 0.10, 0.15, 0.20])].copy()
        bt["audit_cov"] = bt["audit_pct"] * 100
        bt["rule_est"] = bt["exposure_audited"] * factor
        bt["ratio"] = np.where(bt["rule_est"] > 0, bt["leakage_captured"] / bt["rule_est"], np.nan)

        chart_l, chart_r = st.columns([1.25, 1.0], gap="medium")
        with chart_l:
            bfig = go.Figure()
            bfig.add_trace(go.Bar(
                x=bt["audit_cov"], y=bt["leakage_captured"] / 1e7, name="Actual leakage captured (labelled holdout)",
                marker_color="#0B1F3A", width=2.8,
                customdata=np.stack([bt["claims_audited"], bt["fraud_claims_found"], bt["precision"] * 100, bt["leakage_capture_rate"] * 100], axis=-1),
                hovertemplate="<b>Top %{x:.0f}% audited</b><br>Actual leakage captured: ₹ %{y:,.2f} Cr<br>Claims: %{customdata[0]:,}"
                              "<br>Fraud found: %{customdata[1]:,} · Precision: %{customdata[2]:.1f}%"
                              "<br>Share of total holdout leakage: %{customdata[3]:.1f}%<extra></extra>",
            ))
            bfig.add_trace(go.Bar(
                x=bt["audit_cov"], y=bt["rule_est"] / 1e7, name=f"Rule-based savings estimate @ {factor:.0%}",
                marker_color="#19A7A0", width=2.8,
                hovertemplate="<b>Top %{x:.0f}% audited</b><br>Rule-based savings estimate: ₹ %{y:,.2f} Cr<extra></extra>",
            ))
            C.style_fig(bfig, height=345, title="Backtest: actual leakage captured vs pre-audit rule estimate", legend=True, top=52)
            bfig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.08, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
                               margin=dict(l=8, r=10, t=58, b=10))
            bfig.update_xaxes(title_text="Share of holdout claims audited (%)", ticksuffix="%", dtick=5)
            bfig.update_yaxes(title_text="₹ Crore")
            C.show_fig(bfig, key="wi_backtest_chart")

        with chart_r:
            tbl = pd.DataFrame({
                "Coverage": [f"{v:.0f}%" for v in bt["audit_cov"]],
                "Claims": bt["claims_audited"].astype(int),
                "Fraud found": bt["fraud_claims_found"].astype(int),
                "Precision": bt["precision"],
                "Recall": bt["recall"],
                "Leakage captured (₹ Cr)": bt["leakage_captured"] / 1e7,
                "Rule estimate (₹ Cr)": bt["rule_est"] / 1e7,
                "Actual ÷ estimate": bt["ratio"],
            })
            st.dataframe(
                tbl, hide_index=True, width="stretch", height=345,
                column_config={
                    "Claims": st.column_config.NumberColumn(format="localized"),
                    "Fraud found": st.column_config.NumberColumn(format="localized"),
                    "Precision": st.column_config.NumberColumn(format="percent"),
                    "Recall": st.column_config.NumberColumn(format="percent"),
                    "Leakage captured (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                    "Rule estimate (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                    "Actual ÷ estimate": st.column_config.NumberColumn(format="%.2fx"),
                },
            )

        nearest = bt.iloc[(bt["audit_pct"] - pct_cov).abs().argmin()]
        ratio_txt = f"{nearest['ratio']:.1f}×" if pd.notna(nearest["ratio"]) else "n/a"
        C.callout(
            f"<b>Reading the backtest:</b> on holdout claims the rule-based exposure estimate is deliberately conservative - actual "
            f"confirmed leakage captured is about <b>{ratio_txt}</b> the savings estimate at {nearest['audit_cov']:.0f}% coverage "
            f"(closest step to your selection). Precision stays above <b>{bt['precision'].min() * 100:.0f}%</b> across these coverage "
            f"levels while recall of fraud rises from {bt['recall'].min() * 100:.0f}% to {bt['recall'].max() * 100:.0f}%. "
            "Use the conservative rule estimate for business cases and treat the ratio as upside, not a promise.",
            kind="navy",
        )
