"""Monthly Leakage Report - month KPIs, concentration, resubmissions and the full generated report."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import components as C
from dashboard import data as D


def _trend(monthly: pd.DataFrame, selected: str) -> go.Figure:
    m = monthly.copy()
    m["exposure_cr"] = m["exposure_amount"] / 1e7
    colors = ["#E67E22" if v == selected else "#8FC7C3" for v in m["admission_month"]]
    fig = go.Figure(go.Bar(
        x=m["month_label"], y=m["exposure_cr"], marker=dict(color=colors),
        text=[f"₹ {v:.1f} Cr" if mo == selected else "" for v, mo in zip(m["exposure_cr"], m["admission_month"])],
        textposition="outside", textfont=dict(size=11, color="#B8620F"), cliponaxis=False,
        customdata=np.stack([m["claims"], m["high_risk_claims"], m["claim_amount"] / 1e7, m["exposure_mom_pct"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Exposure: ₹ %{y:,.2f} Cr<br>Claims: %{customdata[0]:,}"
                      "<br>High/Critical: %{customdata[1]:,}<br>Claimed: ₹ %{customdata[2]:,.1f} Cr"
                      "<br>MoM: %{customdata[3]:+.1f}%<extra></extra>",
    ))
    C.style_fig(fig, height=335, title="Monthly rule-based exposure - selected month highlighted", top=38)
    fig.update_layout(margin=dict(l=8, r=16, t=38, b=10), bargap=0.30)
    fig.update_yaxes(title_text="Exposure (₹ Cr)", rangemode="tozero", range=[0, m["exposure_cr"].max() * 1.20])
    fig.update_xaxes(nticks=10, range=[-0.6, len(m) - 0.15])
    return fig


def _band_donut(mdf: pd.DataFrame) -> go.Figure:
    g = (mdf.groupby("risk_band", observed=True)
         .agg(claims=("claim_id", "size"), exposure=("exposure_amount", "sum")).reindex(D.BAND_ORDER).fillna(0).reset_index())
    fig = go.Figure(go.Pie(
        labels=g["risk_band"], values=g["claims"], hole=0.66, sort=False, direction="clockwise",
        marker=dict(colors=[D.BAND_COLORS[b] for b in g["risk_band"]], line=dict(color="#FFFFFF", width=2)),
        textinfo="percent", textfont=dict(color="#FFFFFF", size=12, family=C.FONT_STACK),
        customdata=g["exposure"] / 1e7,
        hovertemplate="<b>%{label}</b><br>Claims: %{value:,} (%{percent})<br>Exposure: ₹ %{customdata:,.2f} Cr<extra></extra>",
    ))
    fig.add_annotation(text=f"<b style='font-size:21px;color:#0B1F3A'>{len(mdf):,}</b><br><span style='font-size:11px;color:#66758C'>claims this month</span>",
                       x=0.5, y=0.5, showarrow=False, align="center")
    C.style_fig(fig, height=335, title="Risk band mix for the selected month", legend=True, top=36)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5, font=dict(size=11.5)),
                      margin=dict(l=6, r=6, t=36, b=34))
    return fig


def _clean_report_body(text: str) -> str:
    lines = text.splitlines()
    idx = next((i for i, ln in enumerate(lines) if ln.startswith("## ")), 0)
    body = "\n".join(lines[idx:])
    body = re.sub(r"^### ", "##### ", body, flags=re.MULTILINE)
    body = re.sub(r"^## ", "#### ", body, flags=re.MULTILINE)
    return body


def render(ctx: dict) -> None:
    monthly = D.load_csv("monthly_summary.csv").sort_values("admission_month").reset_index(drop=True)
    scored = D.load_scored()
    dups = D.load_csv("duplicate_pairs_enriched.csv")
    factor = ctx["confirm"] * ctx["recovery"]
    months = monthly["admission_month"].tolist()
    label_map = dict(zip(monthly["admission_month"], monthly["month_label"]))

    C.page_header(
        "Monthly leakage report",
        "One page per reporting month: what was billed, how much leakage exposure the rules attach, where it concentrates by hospital "
        "and procedure, which resubmissions were detected, and the full written report ready for the audit committee.",
        chips=[f"{len(months)} monthly report{'s' if len(months) != 1 else ''} generated",
               f"Latest: {label_map[months[-1]]}", "Markdown + CSV saved under reports/monthly/"],
    )

    sel_cols = st.columns([1.1, 2.4], gap="small")
    with sel_cols[0]:
        month = st.selectbox("Reporting month", months, index=len(months) - 1, format_func=lambda m: label_map[m], key="mr_month")

    row = monthly.loc[monthly["admission_month"] == month].iloc[0]
    idx = int(monthly.index[monthly["admission_month"] == month][0])
    prev = monthly.iloc[idx - 1] if idx > 0 else None
    mdf = scored[scored["admission_month"] == month]
    n_m = len(mdf)
    exposure = float(row["exposure_amount"])
    claimed = float(row["claim_amount"])
    label = str(row["month_label"])
    mom = float(row["exposure_mom_pct"]) if pd.notna(row["exposure_mom_pct"]) else np.nan
    mom_txt = "first month in the book" if pd.isna(mom) else f"{mom:+.1f}% vs previous month"
    mom_kind = "" if pd.isna(mom) else ("up" if mom >= 0 else "down")

    hs_m = (mdf.groupby("hospital_id", observed=True)
            .agg(hospital=("hospital_name", "first"), city=("city", "first"), claims=("claim_id", "size"),
                 claimed=("claim_amount", "sum"), exposure=("exposure_amount", "sum"), high=("is_high_risk", "sum"),
                 ratio=("claim_to_benchmark", "mean")).reset_index().sort_values("exposure", ascending=False))
    top_h = hs_m.iloc[0]
    dup_m = dups[pd.to_datetime(dups["duplicate_submitted"]).dt.strftime("%Y-%m") == month]
    watch_m = (mdf.groupby(["doctor_id", "hospital_id"], observed=True)
               .agg(doctor=("doctor_name", "first"), hospital=("hospital_name", "first"), claims=("claim_id", "size"),
                    high=("is_high_risk", "sum"), ratio=("claim_to_benchmark", "mean"), exposure=("exposure_amount", "sum")).reset_index())
    watch_m = watch_m[watch_m["claims"] >= 5].copy()
    watch_m["high_pct"] = watch_m["high"] / watch_m["claims"]

    C.kpi_row([
        {"label": "Claims admitted", "value": f"{n_m:,}", "tone": "navy",
         "sub": f"{label} · average claim {D.inr(row['avg_claim_amount'])}"},
        {"label": "Claimed value", "value": D.cr(claimed), "tone": "navy",
         "sub": f"Paid / settled {D.cr(float(row['paid_amount']))}"},
        {"label": "Rule-based exposure", "value": D.cr(exposure), "tone": "orange",
         "sub": f"{D.pct(exposure / claimed)} of claimed · {mom_txt}"},
        {"label": "Expected savings", "value": D.cr(exposure * factor), "tone": "green",
         "sub": f"At {factor:.0%} of exposure (sidebar assumptions)"},
        {"label": "High / Critical claims", "value": f"{int(row['high_risk_claims']):,}", "tone": "red",
         "sub": f"{D.pct(float(row['high_risk_claims']) / n_m)} of the month · {int(row['critical_claims']):,} Critical"},
    ])

    C.callout(
        f"<b>{label} at a glance.</b> Exposure of <b>{D.cr(exposure)}</b> ({mom_txt}), expected savings <b>{D.cr(exposure * factor)}</b>. "
        f"The most exposed hospital is <b>{top_h['hospital']}</b> ({top_h['city']}) with <b>{D.cr(float(top_h['exposure']))}</b> "
        f"({D.pct(float(top_h['exposure']) / exposure)} of the month's exposure). "
        f"<b>{len(dup_m):,}</b> near-duplicate resubmission(s) were submitted during the month, worth "
        f"<b>{D.cr(float(dup_m['duplicate_exposure'].sum()))}</b>. The full narrative and tables are in section 6 below.",
        kind="teal",
    )

    r1 = st.columns([1.3, 0.95], gap="medium")
    with r1[0]:
        C.show_fig(_trend(monthly, month), key="mr_trend")
    with r1[1]:
        C.show_fig(_band_donut(mdf), key="mr_donut")

    C.section("Where the month's exposure sits", "Top providers and procedures for the selected month, ranked by rule-based exposure.")
    r2 = st.columns(2, gap="medium")
    with r2[0]:
        ht = hs_m.head(6).copy()
        hv = pd.DataFrame({
            "Hospital": ht["hospital"].to_numpy(), "City": ht["city"].to_numpy(), "Claims": ht["claims"].astype(int).to_numpy(),
            "Claimed (₹ Cr)": (ht["claimed"] / 1e7).round(2).to_numpy(), "Exposure (₹ Cr)": (ht["exposure"] / 1e7).round(2).to_numpy(),
            "High/Critical": ht["high"].astype(int).to_numpy(), "High-risk share": (ht["high"] / ht["claims"]).to_numpy(),
            "Avg billing vs benchmark": ht["ratio"].to_numpy(),
        })
        st.dataframe(
            hv, hide_index=True, width="stretch", height=270,
            column_config={
                "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                "Claimed (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "High/Critical": st.column_config.NumberColumn(format="localized", width="small"),
                "High-risk share": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                "Avg billing vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
            },
        )
    with r2[1]:
        ps_m = (mdf.groupby("procedure_code", observed=True)
                .agg(procedure=("procedure_name", "first"), claims=("claim_id", "size"), avg_billed=("claim_amount", "mean"),
                     benchmark=("benchmark_cost", "first"), ratio=("claim_to_benchmark", "mean"), high=("is_high_risk", "mean"),
                     exposure=("exposure_amount", "sum")).reset_index().sort_values("exposure", ascending=False).head(6))
        pv = pd.DataFrame({
            "Procedure": ps_m["procedure"].map(lambda s: D.short_feature(s, 36)).to_numpy(),
            "Claims": ps_m["claims"].astype(int).to_numpy(),
            "Avg billed (₹)": ps_m["avg_billed"].round(0).to_numpy(),
            "Benchmark (₹)": ps_m["benchmark"].to_numpy(),
            "Avg vs benchmark": ps_m["ratio"].to_numpy(),
            "High-risk share": ps_m["high"].to_numpy(),
            "Exposure (₹ Cr)": (ps_m["exposure"] / 1e7).round(2).to_numpy(),
        })
        st.dataframe(
            pv, hide_index=True, width="stretch", height=270,
            column_config={
                "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                "Avg billed (₹)": st.column_config.NumberColumn(format="localized"),
                "Benchmark (₹)": st.column_config.NumberColumn(format="localized"),
                "Avg vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
                "High-risk share": st.column_config.NumberColumn(format="percent"),
                "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    r3 = st.columns(2, gap="medium")
    with r3[0]:
        wt = watch_m.sort_values(["high_pct", "exposure"], ascending=[False, False]).head(5).copy()
        if wt.empty:
            st.caption("No doctor-hospital pair reached the five-claim watchlist threshold this month.")
        else:
            wv = pd.DataFrame({
                "Doctor": wt["doctor"].to_numpy(), "Hospital": wt["hospital"].map(lambda s: D.short_feature(s, 28)).to_numpy(),
                "Claims": wt["claims"].astype(int).to_numpy(), "High/Critical": wt["high"].astype(int).to_numpy(),
                "High-risk share": wt["high_pct"].to_numpy(), "Avg vs benchmark": wt["ratio"].to_numpy(),
                "Exposure (₹ Cr)": (wt["exposure"] / 1e7).round(2).to_numpy(),
            })
            st.dataframe(
                wv, hide_index=True, width="stretch", height=228,
                column_config={
                    "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                    "High/Critical": st.column_config.NumberColumn(format="localized", width="small"),
                    "High-risk share": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                    "Avg vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
                    "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                },
            )
    with r3[1]:
        dt = dup_m.sort_values("duplicate_exposure", ascending=False).head(5).copy()
        if dt.empty:
            st.caption("No near-duplicate resubmissions were submitted this month.")
        else:
            dv = pd.DataFrame({
                "Cluster": dt["dup_group_id"].to_numpy(), "Original claim": dt["primary_claim_id"].to_numpy(),
                "Resubmission": dt["duplicate_claim_id"].to_numpy(), "Hospital": dt["hospital_name"].map(lambda s: D.short_feature(s, 26)).to_numpy(),
                "Gap (days)": dt["admission_gap_days"].astype(int).to_numpy(), "Amount diff": dt["amount_diff_pct"].to_numpy(),
                "Exposure (₹)": dt["duplicate_exposure"].to_numpy(), "Band": dt["duplicate_risk_band"].to_numpy(),
            })
            st.dataframe(
                dv, hide_index=True, width="stretch", height=228,
                column_config={
                    "Gap (days)": st.column_config.NumberColumn(format="%d", width="small"),
                    "Amount diff": st.column_config.NumberColumn(format="%.1f%%", width="small"),
                    "Exposure (₹)": st.column_config.NumberColumn(format="localized"),
                    "Band": st.column_config.TextColumn(width="small"),
                },
            )
    st.caption("Left: doctor-hospital pairs with at least five claims this month, ranked by share of High/Critical claims. "
               "Right: the largest near-duplicate resubmissions submitted during the month.")

    # ------------------------------------------------------------ full report
    C.section(f"Full monthly leakage report - {label}", "Generated by the pipeline for every month of the book. Download the Markdown or read it here.")
    report = D.load_monthly_report(month)
    dl = st.columns([1.0, 2.2], gap="small")
    with dl[0]:
        C.download(
            f"Download report - {label} (.md)", report.encode("utf-8"),
            f"ClaimClarity_Monthly_Leakage_Report_{month}.md", "text/markdown", width="stretch",
        )
    with dl[1]:
        st.caption("Each report contains ten sections: executive summary, risk mix, top hospitals, procedure benchmarking, doctor-hospital "
                   "watchlist, duplicate clusters, audit worklist, 12-month trend, recommended actions and methodology.")
    with st.container(border=True):
        st.markdown(_clean_report_body(report))

    with st.expander("All monthly reports at a glance"):
        allv = pd.DataFrame({
            "Month": monthly["month_label"],
            "Claims": monthly["claims"].astype(int),
            "Claimed (₹ Cr)": (monthly["claim_amount"] / 1e7).round(2),
            "Paid (₹ Cr)": (monthly["paid_amount"] / 1e7).round(2),
            "Exposure (₹ Cr)": (monthly["exposure_amount"] / 1e7).round(2),
            "Expected savings (₹ Cr)": (monthly["exposure_amount"] * factor / 1e7).round(2),
            "High / Critical": monthly["high_risk_claims"].astype(int),
            "Exposure MoM %": monthly["exposure_mom_pct"].round(1),
        })
        st.dataframe(
            allv, hide_index=True, width="stretch", height=420,
            column_config={
                "Claims": st.column_config.NumberColumn(format="localized"),
                "Claimed (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "Paid (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "Expected savings (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "High / Critical": st.column_config.NumberColumn(format="localized"),
                "Exposure MoM %": st.column_config.NumberColumn(format="%+.1f%%"),
            },
        )
