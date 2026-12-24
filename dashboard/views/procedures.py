"""Procedure Benchmarking - procedure-wise billed cost vs schedule benchmark and hospital outliers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import components as C
from dashboard import data as D


def _scatter(ps: pd.DataFrame) -> go.Figure:
    df = ps.copy()
    top_names = df.nlargest(5, "exposure_amount")["procedure_code"].tolist()
    df["label"] = np.where(df["procedure_code"].isin(top_names),
                           [D.short_feature(n, 22) for n in df["procedure_name"]], "")
    fig = go.Figure(go.Scatter(
        x=df["benchmark_cost"] / 1e5, y=df["avg_claim_amount"] / 1e5, mode="markers+text", name="Procedures",
        legendrank=1,
        text=df["label"], textposition="top center", textfont=dict(size=10, color="#2A3A52"),
        marker=dict(
            color=df["excess_share"] * 100, colorscale=[[0, "#0E7C7B"], [0.45, "#E0B417"], [1, "#B83227"]],
            colorbar=dict(title=dict(text="Claims billed<br>>1.35× (%)", font=dict(size=10.5)), thickness=11, len=0.78, tickfont=dict(size=10)),
            size=df["claims"], sizemode="area", sizeref=df["claims"].max() / (44 ** 2), sizemin=4.5,
            line=dict(color="#FFFFFF", width=1.3), opacity=0.9,
        ),
        customdata=np.stack([df["procedure_name"], df["category"], df["complexity"], df["claims"], df["avg_ratio"],
                             df["p90_ratio"], df["excess_share"] * 100, df["exposure_amount"] / 1e7, df["pct_high_risk"] * 100], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} · %{customdata[2]}<br>Benchmark: ₹ %{x:,.2f} L<br>Avg billed: ₹ %{y:,.2f} L"
                      "<br>Avg vs benchmark: %{customdata[4]:.2f}x · P90 %{customdata[5]:.2f}x<br>Claims: %{customdata[3]:,}"
                      "<br>Billed >1.35×: %{customdata[6]:.1f}% · High/Critical: %{customdata[8]:.1f}%"
                      "<br>Exposure: ₹ %{customdata[7]:,.2f} Cr<extra></extra>",
    ))
    lim = max(df["avg_claim_amount"].max(), df["benchmark_cost"].max()) / 1e5 * 1.08
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Billed = benchmark",
                             line=dict(color="#0B1F3A", width=1.6, dash="dash"), hoverinfo="skip", legendrank=2))
    fig.add_trace(go.Scatter(x=[0, lim / 1.25], y=[0, lim], mode="lines", name="Billed = 1.25× benchmark",
                             line=dict(color="#E67E22", width=1.3, dash="dot"), hoverinfo="skip", legendrank=3))
    C.style_fig(fig, height=430, title="Procedure cost benchmarking - average billed vs benchmark rate", legend=True, top=54)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
                      margin=dict(l=8, r=12, t=58, b=10))
    fig.update_xaxes(title_text="Benchmark rate (₹ Lakh)", range=[0, lim])
    fig.update_yaxes(title_text="Average billed amount (₹ Lakh)", range=[0, lim])
    return fig


def _proc_hist(mdf: pd.DataFrame, proc_name: str) -> go.Figure:
    vals = mdf["claim_to_benchmark"].clip(upper=2.5)
    fig = go.Figure(go.Histogram(
        x=vals, nbinsx=42, marker=dict(color="#0E7C7B", line=dict(color="#FFFFFF", width=0.6)),
        hovertemplate="Billed vs benchmark: %{x:.2f}x<br>Claims: %{y}<extra></extra>", name="Claims",
    ))
    fig.add_vline(x=1.0, line=dict(color="#0B1F3A", width=1.8, dash="dash"))
    fig.add_annotation(x=1.0, y=1.0, yref="paper", text=" Benchmark", showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(size=10.5, color="#0B1F3A", family=C.FONT_STACK))
    fig.add_vline(x=1.25, line=dict(color="#E67E22", width=1.8, dash="dash"))
    fig.add_annotation(x=1.25, y=0.93, yref="paper", text=" 1.25× allowance", showarrow=False, xanchor="left", yanchor="bottom",
                       font=dict(size=10.5, color="#B8620F", family=C.FONT_STACK))
    C.style_fig(fig, height=330, title=f"Claim-level billed vs benchmark - {D.short_feature(proc_name, 34)}", top=38)
    fig.update_xaxes(title_text="Claim amount ÷ benchmark rate (×; clipped at 2.5× for display)", range=[0.4, 2.55])
    fig.update_yaxes(title_text="Claims", rangemode="tozero")
    fig.update_layout(bargap=0.08)
    return fig


def _hospital_ratio(mdf: pd.DataFrame, proc_name: str, benchmark: float) -> go.Figure:
    g = (mdf.groupby(["hospital_id", "hospital_name"], observed=True)
         .agg(claims=("claim_id", "size"), avg_ratio=("claim_to_benchmark", "mean"), avg_billed=("claim_amount", "mean"),
              high_risk=("is_high_risk", "sum"), exposure=("exposure_amount", "sum")).reset_index())
    g = g[g["claims"] >= 10].sort_values("avg_ratio", ascending=False).head(10).sort_values("avg_ratio")
    if g.empty:
        g = (mdf.groupby(["hospital_id", "hospital_name"], observed=True)
             .agg(claims=("claim_id", "size"), avg_ratio=("claim_to_benchmark", "mean"), avg_billed=("claim_amount", "mean"),
                  high_risk=("is_high_risk", "sum"), exposure=("exposure_amount", "sum")).reset_index()
             .sort_values("avg_ratio", ascending=False).head(10).sort_values("avg_ratio"))
    colors = ["#B83227" if v > 1.35 else ("#E67E22" if v > 1.25 else "#0E7C7B") for v in g["avg_ratio"]]
    fig = go.Figure(go.Bar(
        x=g["avg_ratio"], y=g["hospital_name"].map(lambda s: D.short_feature(s, 30)), orientation="h", marker=dict(color=colors),
        text=[f"{v:.2f}×" for v in g["avg_ratio"]], textposition="outside", textfont=dict(size=10.5, color="#2A3A52"), cliponaxis=False,
        customdata=np.stack([g["claims"], g["avg_billed"], g["high_risk"], g["exposure"] / 1e7], axis=-1),
        hovertemplate="<b>%{y}</b><br>Avg billed vs benchmark: %{x:.2f}x<br>Claims: %{customdata[0]}<br>Avg billed: ₹ %{customdata[1]:,.0f}"
                      "<br>High/Critical: %{customdata[2]}<br>Exposure: ₹ %{customdata[3]:,.2f} Cr<extra></extra>",
    ))
    C.style_fig(fig, height=330, title=f"Top hospitals by average billed vs benchmark - {D.short_feature(proc_name, 30)}", top=38)
    fig.add_vline(x=1.25, line=dict(color="#B83227", width=1.2, dash="dash"))
    fig.update_xaxes(title_text="Average billed ÷ benchmark (×)", range=[0, max(1.6, g["avg_ratio"].max() * 1.22)])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11))
    fig.update_layout(margin=dict(l=6, r=24, t=40, b=10))
    return fig


def render(ctx: dict) -> None:
    scored = D.load_scored()
    ps = D.load_csv("procedure_summary.csv")
    factor = ctx["confirm"] * ctx["recovery"]
    total_exposure = float(ps["exposure_amount"].sum())

    top_proc = ps.sort_values("exposure_amount", ascending=False).iloc[0]
    above = ps[ps["avg_ratio"] > 1.15]
    worst_excess = ps.sort_values("excess_share", ascending=False).iloc[0]
    total_claimed = float(ps["total_claim_amount"].sum())

    C.page_header(
        "Procedure cost benchmarking",
        "Compare what hospitals bill for each procedure against the schedule benchmark rate, find the procedures where upcoding "
        "concentrates, and see which hospitals bill a given procedure furthest above the benchmark.",
        chips=[f"{len(ps)} procedures", "Benchmark = schedule reference rate", "Allowance = 1.25× tier-adjusted benchmark"],
    )

    C.kpi_row([
        {"label": "Procedures benchmarked", "value": f"{len(ps)}", "tone": "navy",
         "sub": f"Categories: {ps['category'].nunique()} · benchmark rates from the procedure master"},
        {"label": "Claimed value benchmarked", "value": D.cr(total_claimed), "tone": "navy",
         "sub": f"Exposure {D.cr(total_exposure)} · expected savings {D.cr(total_exposure * factor)}"},
        {"label": "Highest-exposure procedure", "value": D.cr(float(top_proc["exposure_amount"])), "tone": "orange",
         "sub": f"{D.short_feature(str(top_proc['procedure_name']), 52)} · avg billed {top_proc['avg_ratio']:.2f}× benchmark"},
        {"label": "Procedures with avg bill > 1.15×", "value": f"{len(above)}", "tone": "red",
         "sub": f"of {len(ps)} · {len(above) / len(ps):.0%} of procedures show sustained above-benchmark billing"},
        {"label": "Most excess-billing concentrated", "value": D.pct(float(worst_excess["excess_share"])), "tone": "amber",
         "sub": f"{D.short_feature(str(worst_excess['procedure_name']), 44)} · share of claims billed > 1.35×"},
    ])

    C.callout(
        "<b>How the benchmark works:</b> each procedure has a schedule benchmark rate. A hospital's tier (metro / Tier-2 / Tier-3) "
        "scales the benchmark by the median tier ratio observed in the book, and the exposure rule allows up to <b>1.25×</b> the "
        "tier-adjusted benchmark before treating the excess as exposure. Claims above <b>1.35×</b> are reported as high-billing for "
        "monitoring. Peer-relative features inside the model also compare each claim with the same hospital-procedure peer group, "
        "so a claim can look normal against the schedule yet abnormal for its peer group.",
        kind="teal",
    )

    C.show_fig(_scatter(ps), key="pr_scatter")
    st.caption("Each bubble is a procedure; bubble area is claim volume and colour is the share of that procedure's claims billed "
               "more than 1.35× benchmark. Procedures below the dashed line are billed at or under benchmark on average; those above "
               "the dotted line average more than 1.25× benchmark.")

    C.section("Procedure benchmark table", f"All {len(ps)} procedures in the active book, sortable by any column. Exposure is the sum of rule-based exposure across the procedure's claims.")
    pv = pd.DataFrame({
        "Procedure": ps["procedure_name"].to_numpy(),
        "Category": ps["category"].to_numpy(),
        "Complexity": ps["complexity"].to_numpy(),
        "Benchmark (₹)": ps["benchmark_cost"].to_numpy(),
        "Avg billed (₹)": ps["avg_claim_amount"].round(0).to_numpy(),
        "Avg vs benchmark": ps["avg_ratio"].to_numpy(),
        "P90 vs benchmark": ps["p90_ratio"].to_numpy(),
        "Claims": ps["claims"].to_numpy(),
        "Billed >1.35×": ps["excess_share"].to_numpy(),
        "High-risk share": ps["pct_high_risk"].to_numpy(),
        "Exposure (₹ Cr)": (ps["exposure_amount"] / 1e7).round(2).to_numpy(),
        "Avg risk score": ps["avg_risk_score"].round(1).to_numpy(),
    })
    st.dataframe(
        pv, hide_index=True, width="stretch", height=430,
        column_config={
            "Procedure": st.column_config.TextColumn(width="large"),
            "Benchmark (₹)": st.column_config.NumberColumn(format="localized"),
            "Avg billed (₹)": st.column_config.NumberColumn(format="localized"),
            "Avg vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
            "P90 vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
            "Claims": st.column_config.NumberColumn(format="localized", width="small"),
            "Billed >1.35×": st.column_config.NumberColumn(format="percent"),
            "High-risk share": st.column_config.NumberColumn(format="percent"),
            "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            "Avg risk score": st.column_config.NumberColumn(format="%.1f", width="small"),
        },
    )

    C.section("Procedure drill-down", "Choose a procedure to see its claim-level distribution and the hospitals that bill it furthest above benchmark.")
    opt = ps.sort_values("exposure_amount", ascending=False)
    labels = {r.procedure_code: f"{r.procedure_name} · {D.cr(float(r.exposure_amount))} exposure · avg {r.avg_ratio:.2f}× benchmark"
              for r in opt.itertuples(index=False)}
    codes = opt["procedure_code"].tolist()
    code = st.selectbox("Procedure", codes, index=0, format_func=lambda c: labels.get(c, c), key="pr_code")
    prow = ps[ps["procedure_code"] == code].iloc[0]
    mdf = scored[scored["procedure_code"] == code]
    n_m = len(mdf)
    above135 = int((mdf["claim_to_benchmark"] > 1.35).sum())

    C.kpi_row([
        {"label": "Benchmark rate", "value": D.inr(prow["benchmark_cost"]), "tone": "navy",
         "sub": f"{prow['complexity']} · {prow['category']} · benchmark stay {prow['benchmark_avg_los']:.0f} days"},
        {"label": "Average billed", "value": D.inr(prow["avg_claim_amount"]), "tone": "teal",
         "sub": f"{prow['avg_ratio']:.2f}× benchmark · median {D.inr(prow['median_claim_amount'])} · P90 {D.inr(prow['p90_claim_amount'])}"},
        {"label": "Claims billed > 1.35×", "value": D.pct(float(prow["excess_share"])), "tone": "red",
         "sub": f"{above135:,} of {n_m:,} claims · P90 claim is {prow['p90_ratio']:.2f}× benchmark"},
        {"label": "High / Critical share", "value": D.pct(float(prow["pct_high_risk"])), "tone": "orange",
         "sub": f"{int(prow['high_risk_claims']):,} claims · avg risk score {prow['avg_risk_score']:.1f}"},
        {"label": "Rule-based exposure", "value": D.cr(float(prow["exposure_amount"])), "tone": "purple",
         "sub": f"Expected savings {D.cr(float(prow['exposure_amount']) * factor)} · {D.inr(float(prow['exposure_per_claim']))} per claim"},
    ])

    c1, c2 = st.columns([1.0, 1.05], gap="medium")
    with c1:
        C.show_fig(_proc_hist(mdf, str(prow["procedure_name"])), key="pr_hist")
    with c2:
        C.show_fig(_hospital_ratio(mdf, str(prow["procedure_name"]), float(prow["benchmark_cost"])), key="pr_hosp")
    st.caption("Left: each bar counts claims by billed amount ÷ benchmark. Right: hospitals with at least 10 claims for this procedure "
               "(or all hospitals if none reach 10), coloured red above 1.35×, amber above 1.25× and teal at or below 1.25×. "
               "Small-hospital averages are noisier - read them alongside claim counts and the exposure column.")
