"""Executive Overview - whole-book KPIs, risk mix, leakage trends and hotspots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard import components as C
from dashboard import data as D


def _donut(band_df: pd.DataFrame) -> go.Figure:
    df = band_df.set_index("risk_band").reindex(D.BAND_ORDER).reset_index()
    fig = go.Figure(go.Pie(
        labels=df["risk_band"], values=df["claims"], hole=0.66, sort=False, direction="clockwise",
        marker=dict(colors=[D.BAND_COLORS[b] for b in df["risk_band"]], line=dict(color="#FFFFFF", width=2)),
        textinfo="percent", textfont=dict(color="#FFFFFF", size=12, family=C.FONT_STACK), insidetextorientation="horizontal",
        customdata=np.stack([df["exposure"] / 1e7, df["claim_amount"] / 1e7, df["avg_risk"]], axis=-1),
        hovertemplate="<b>%{label}</b><br>Claims: %{value:,} (%{percent})<br>Exposure: ₹ %{customdata[0]:,.2f} Cr"
                      "<br>Claimed: ₹ %{customdata[1]:,.2f} Cr<br>Avg risk score: %{customdata[2]:.1f}<extra></extra>",
    ))
    total = int(df["claims"].sum())
    fig.add_annotation(text=f"<b style='font-size:22px;color:#0B1F3A'>{total:,}</b><br><span style='font-size:11px;color:#66758C'>claims scored</span>",
                       x=0.5, y=0.5, showarrow=False, align="center")
    C.style_fig(fig, height=330, title="Risk band mix (claims)", legend=True, top=36)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5, font=dict(size=11.5)))
    fig.update_layout(margin=dict(l=6, r=6, t=36, b=34))
    return fig


def _monthly_chart(monthly: pd.DataFrame) -> go.Figure:
    m = monthly.copy()
    m["exposure_cr"] = m["exposure_amount"] / 1e7
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=m["month_label"], y=m["exposure_cr"], name="Exposure (₹ Cr)", marker_color="#0E7C7B", marker_line_width=0,
        customdata=np.stack([m["claims"], m["high_risk_claims"], m["claim_amount"] / 1e7, m["exposure_mom_pct"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Exposure: ₹ %{y:,.2f} Cr<br>Claims: %{customdata[0]:,}"
                      "<br>High/Critical: %{customdata[1]:,}<br>Claimed: ₹ %{customdata[2]:,.1f} Cr"
                      "<br>MoM: %{customdata[3]:+.1f}%<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=m["month_label"], y=m["high_risk_claims"], name="High / Critical claims", mode="lines+markers",
        line=dict(color="#E67E22", width=2.4), marker=dict(size=5.5, color="#E67E22", line=dict(color="#fff", width=1)),
        hovertemplate="<b>%{x}</b><br>High/Critical claims: %{y:,}<extra></extra>",
    ), secondary_y=True)
    C.style_fig(fig, height=330, title="Monthly leakage exposure and high-risk claims", legend=True, top=44)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(size=11)),
                      margin=dict(l=8, r=48, t=48, b=10), bargap=0.28)
    fig.update_yaxes(title_text="Exposure (₹ Cr)", secondary_y=False, title_font=dict(size=11.5), rangemode="tozero")
    fig.update_yaxes(title_text="High / Critical claims", secondary_y=True, showgrid=False, rangemode="tozero", title_font=dict(size=11.5))
    fig.update_xaxes(tickangle=0, nticks=9)
    return fig


def _hospital_bar(hs: pd.DataFrame) -> go.Figure:
    top = hs.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["exposure_amount"] / 1e7, y=top["hospital_name"], orientation="h",
        marker=dict(color="#0E7C7B", line=dict(width=0)),
        text=[f"₹ {v / 1e7:,.1f} Cr" for v in top["exposure_amount"]], textposition="outside",
        textfont=dict(size=11, color="#2A3A52"), cliponaxis=False,
        customdata=np.stack([top["city"], top["claims"], top["high_risk_claims"], top["pct_high_risk"] * 100,
                             top["avg_ratio"], top["claim_amount"] / 1e7], axis=-1),
        hovertemplate="<b>%{y}</b> · %{customdata[0]}<br>Exposure: ₹ %{x:,.2f} Cr<br>Claimed: ₹ %{customdata[5]:,.1f} Cr"
                      "<br>Claims: %{customdata[1]:,} · High/Critical: %{customdata[2]:,} (%{customdata[3]:.1f}%)"
                      "<br>Avg billed vs benchmark: %{customdata[4]:.2f}x<extra></extra>",
    ))
    C.style_fig(fig, height=345, title="Top 10 hospitals by rule-based exposure", top=38)
    fig.update_xaxes(title_text="Exposure (₹ Cr)", range=[0, top["exposure_amount"].max() / 1e7 * 1.28])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11.5))
    fig.update_layout(margin=dict(l=6, r=16, t=38, b=10))
    return fig


def _trigger_bar(scored: pd.DataFrame) -> go.Figure:
    g = (scored.groupby("exposure_reason", observed=True)
         .agg(claims=("claim_id", "size"), exposure=("exposure_amount", "sum"),
              avg_ratio=("claim_to_benchmark", "mean")).reset_index())
    g = g[g["exposure_reason"] != "No rule-based exposure"].sort_values("exposure")
    if g.empty:
        fig = go.Figure()
        fig.add_annotation(text="No rule-based exposure triggers in this dataset", x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font=dict(size=13, color="#66758C", family=C.FONT_STACK))
        C.style_fig(fig, height=345, title="What drives exposure - audit triggers", top=38)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig
    colors = [D.TRIGGER_COLORS.get(r, "#5B6B8C") for r in g["exposure_reason"]]
    fig = go.Figure(go.Bar(
        x=g["exposure"] / 1e7, y=g["exposure_reason"], orientation="h", marker=dict(color=colors, line=dict(width=0)),
        text=[f"₹ {v / 1e7:,.1f} Cr" for v in g["exposure"]], textposition="outside",
        textfont=dict(size=11, color="#2A3A52"), cliponaxis=False,
        customdata=np.stack([g["claims"], g["avg_ratio"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>Exposure: ₹ %{x:,.2f} Cr<br>Claims: %{customdata[0]:,}"
                      "<br>Avg billed vs benchmark: %{customdata[1]:.2f}x<extra></extra>",
    ))
    C.style_fig(fig, height=345, title="What drives exposure - audit triggers", top=38)
    fig.update_xaxes(title_text="Exposure (₹ Cr)", range=[0, g["exposure"].max() / 1e7 * 1.30])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11.5))
    fig.update_layout(margin=dict(l=6, r=16, t=38, b=10))
    return fig


def _shap_bar(imp: pd.DataFrame) -> go.Figure:
    top = imp.head(9).iloc[::-1].copy()
    top["short"] = [D.short_feature(n, 40) for n in top["feature"]]
    colors = ["#C0392B" if d > 0 else "#0E7C7B" for d in top["direction"]]
    fig = go.Figure(go.Bar(
        x=top["mean_abs_shap"], y=top["short"], orientation="h", marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.2f}" for v in top["mean_abs_shap"]], textposition="outside", textfont=dict(size=11, color="#2A3A52"),
        cliponaxis=False,
        customdata=np.stack([top["importance_share_pct"], top["mean_shap"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.3f} log-odds<br>Share of total importance: %{customdata[0]:.1f}%"
                      "<br>Average signed SHAP: %{customdata[1]:+.3f}<extra></extra>",
    ))
    C.style_fig(fig, height=350, title="Model drivers - mean |SHAP| (top 9)", top=38)
    fig.update_xaxes(title_text="Mean |SHAP| contribution (log-odds)", range=[0, top["mean_abs_shap"].max() * 1.28])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11.5))
    fig.update_layout(margin=dict(l=6, r=20, t=38, b=10))
    return fig


def _procedure_bar(ps: pd.DataFrame) -> go.Figure:
    top = ps.head(9).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["exposure_amount"] / 1e7, y=[D.short_feature(n, 34) for n in top["procedure_name"]], orientation="h",
        marker=dict(color="#0B1F3A", line=dict(width=0)),
        text=[f"₹ {v / 1e7:,.1f} Cr" for v in top["exposure_amount"]], textposition="outside",
        textfont=dict(size=11, color="#2A3A52"), cliponaxis=False,
        customdata=np.stack([top["claims"], top["avg_ratio"], top["pct_high_risk"] * 100, top["benchmark_cost"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>Exposure: ₹ %{x:,.2f} Cr<br>Claims: %{customdata[0]:,}"
                      "<br>Avg billed vs benchmark: %{customdata[1]:.2f}x · High/Critical: %{customdata[2]:.1f}%"
                      "<br>Benchmark: ₹ %{customdata[3]:,.0f}<extra></extra>",
    ))
    C.style_fig(fig, height=350, title="Top procedures by rule-based exposure", top=38)
    fig.update_xaxes(title_text="Exposure (₹ Cr)", range=[0, top["exposure_amount"].max() / 1e7 * 1.28])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11.5))
    fig.update_layout(margin=dict(l=6, r=16, t=38, b=10))
    return fig


def render(ctx: dict) -> None:
    scored = D.load_scored()
    book = D.load_book()
    metrics = D.load_metrics()
    meta = D.active_meta()
    hs = D.load_csv("hospital_summary.csv")
    ps = D.load_csv("procedure_summary.csv")
    pairs = D.load_csv("pair_summary.csv")
    monthly = D.load_csv("monthly_summary.csv")
    imp = D.load_shap_importance()

    factor = ctx["confirm"] * ctx["recovery"]
    n = len(scored)
    total_claimed = float(scored["claim_amount"].sum())
    total_paid = float(scored["paid_amount"].sum())
    exposure = float(scored["exposure_amount"].sum())
    high = int(scored["is_high_risk"].sum())
    crit = int((scored["risk_band"] == "Critical").sum())
    top5 = scored.nsmallest(int(np.ceil(0.05 * n)), "audit_rank")
    top5_n, top5_expo = len(top5), float(top5["exposure_amount"].sum())
    top5_sav = top5_expo * factor
    n_hosp = int(meta.get("n_hospitals") or scored["hospital_id"].nunique())
    n_docs = int(meta.get("n_doctors") or scored["doctor_id"].nunique())
    n_proc = int(meta.get("n_procedures") or scored["procedure_code"].nunique())
    n_pat = int(meta.get("n_patients") or scored["patient_id"].nunique())
    period = D.period_range(meta, book)
    exposure_share = exposure / total_claimed if total_claimed > 0 else 0.0

    C.page_header(
        "Claims overview",
        f"{n_hosp:,} hospitals · {n_docs:,} doctors · {n_proc:,} procedures",
        chips=[f"{n:,} claims", f"{n_hosp} hospitals", f"{n_docs} doctors", f"{n_proc} procedures", period],
    )

    C.kpi_row([
        {"label": "Claims scored", "value": f"{n:,}", "tone": "navy",
         "sub": f"{n_pat:,} patient IDs"},
        {"label": "Total claimed", "value": D.cr(total_claimed), "tone": "navy",
         "sub": f"Recorded payments {D.cr(total_paid)}" if meta.get("quality", {}).get("Missing or invalid payments", 0) < n else "Payments unavailable"},
        {"label": "Rule-based exposure", "value": D.cr(exposure), "tone": "orange",
         "sub": f"{D.pct(exposure_share)} of claimed value · largest applicable basis"},
        {"label": "Expected savings on all flags", "value": D.cr(exposure * factor), "tone": "green",
         "sub": f"Exposure × {ctx['confirm']:.0%} confirmation × {ctx['recovery']:.0%} recovery"},
        {"label": "High / Critical claims", "value": f"{high:,}", "tone": "red",
         "sub": f"{D.pct(high / n)} of claims · {crit:,} Critical (top 2%)"},
    ])

    C.callout(f"<b>Top 5%</b> · {top5_n:,} claims · {D.cr(top5_expo)} exposure · {D.cr(top5_sav)} estimated savings")
    if meta.get("quality"):
        from dashboard.views.cases import quality
        with st.expander("Data quality and cleaned download"):
            quality(meta)

    band = (scored.groupby("risk_band", observed=True)
            .agg(claims=("claim_id", "size"), exposure=("exposure_amount", "sum"), claim_amount=("claim_amount", "sum"),
                 avg_risk=("risk_score", "mean")).reset_index())

    row1 = st.columns([0.95, 1.35], gap="medium")
    with row1[0]:
        C.show_fig(_donut(band), key="ov_donut")
    with row1[1]:
        C.show_fig(_monthly_chart(monthly), key="ov_monthly")

    row2 = st.columns(2, gap="medium")
    with row2[0]:
        C.show_fig(_hospital_bar(hs), key="ov_hosp")
    with row2[1]:
        C.show_fig(_trigger_bar(scored), key="ov_trigger")

    row3 = st.columns(2, gap="medium")
    with row3[0]:
        C.show_fig(_shap_bar(imp), key="ov_shap")
        st.caption("Mean absolute SHAP value of each feature in the production Logistic Regression (log-odds scale). "
                   "Red bars raise predicted risk on average; teal bars lower it. Because most claims are clean, a low "
                   "base rate can make a large claim look protective on its own - context features and interactions decide.")
    with row3[1]:
        C.show_fig(_procedure_bar(ps), key="ov_proc")

    C.section("Provider rings on the radar",
              "Doctor-hospital pairs ordered by the ring-signal score. Rates are shrunk toward the book average so low-volume "
              "pairs cannot dominate; a pair is flagged for investigation only with at least 15 claims and a score of 45+.")
    ring = pairs[pairs["claims"] >= 8].sort_values(["ring_signal_score", "claims"], ascending=False).head(8).copy()
    if ring.empty:
        st.caption("No doctor-hospital pair has reached the 8-claim watchlist threshold in this dataset yet.")
    else:
        ring_view = ring[["pair_rank", "doctor_name", "hospital_name", "city", "main_category", "claims", "high_risk_claims",
                          "pct_high_risk", "avg_ratio", "ring_signal_score", "ring_tier"]].rename(columns={
            "pair_rank": "Rank", "doctor_name": "Doctor", "hospital_name": "Hospital", "city": "City",
            "main_category": "Main category", "claims": "Claims", "high_risk_claims": "High/Critical",
            "pct_high_risk": "High-risk share", "avg_ratio": "Billed vs benchmark", "ring_signal_score": "Ring signal",
            "ring_tier": "Tier", "doctor_id": "Doctor ID", "hospital_id": "Hospital ID",
        })
        st.dataframe(
            ring_view, hide_index=True, width="stretch", height=308,
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Ring signal": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f", width="small"),
                "High-risk share": st.column_config.NumberColumn(format="percent", width="small"),
                "Billed vs benchmark": st.column_config.NumberColumn(format="%.2fx", width="small"),
                "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                "High/Critical": st.column_config.NumberColumn(format="localized", width="small"),
            },
        )
        st.caption("High-risk share and billed-vs-benchmark are raw descriptive rates for the pair. Open "
                   "*Providers & Ring Signals* for the full watchlist and pair-level drill-down.")
