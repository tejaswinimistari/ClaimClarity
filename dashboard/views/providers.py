"""Providers & Ring Signals - hospital outliers, doctor-hospital pair watchlist and pair drill-down."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard import components as C
from dashboard import data as D


def _hospital_scatter(hs: pd.DataFrame, book_high_share: float) -> go.Figure:
    df = hs.copy()
    label = df.nlargest(6, "exposure_amount")["hospital_name"].tolist()
    df["label"] = np.where(df["hospital_name"].isin(label), df["hospital_name"].str.replace(" Hospital", "", regex=False).str.replace(" Medical Centre", "", regex=False), "")
    fig = go.Figure()
    max_expo = float(df["exposure_amount"].max()) if len(df) else 0.0
    size_vals = df["exposure_amount"].astype(float) if max_expo > 0 else pd.Series(1.0, index=df.index)
    sizeref = (max_expo / (50 ** 2)) if max_expo > 0 else 1.0
    for tier in ["Tier-1 Metro", "Tier-2", "Tier-3"]:
        sub = df[df["tier"] == tier]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["avg_ratio"], y=sub["pct_high_risk"] * 100, mode="markers+text", name=tier,
            text=sub["label"], textposition="top center", textfont=dict(size=10.2, color="#2A3A52"),
            marker=dict(
                color=D.TIER_COLORS.get(tier, "#5B6B8C"), opacity=0.80, line=dict(color="#FFFFFF", width=1.4),
                size=size_vals.loc[sub.index], sizemode="area", sizeref=sizeref, sizemin=5,
            ),
            customdata=np.stack([sub["hospital_name"], sub["city"], sub["claims"], sub["claim_amount"] / 1e7,
                                 sub["exposure_amount"] / 1e7, sub["pct_high_risk"] * 100, sub["avg_ratio"],
                                 sub["excess_share"] * 100, sub["exposure_per_claim"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Claims: %{customdata[2]:,}<br>Claimed: ₹ %{customdata[3]:,.1f} Cr"
                          "<br>Exposure: ₹ %{customdata[4]:,.2f} Cr<br>High/Critical: %{customdata[5]:.1f}%"
                          "<br>Avg billed vs benchmark: %{customdata[6]:.2f}x<br>Claims billed >1.35×: %{customdata[7]:.1f}%"
                          "<br>Exposure per claim: ₹ %{customdata[8]:,.0f}<extra></extra>",
        ))
    fig.add_vline(x=1.25, line=dict(color="#B83227", width=1.4, dash="dash"))
    fig.add_annotation(x=1.25, y=1.01, yref="paper", text="1.25× benchmark allowance", showarrow=False, xanchor="left",
                       font=dict(size=10.5, color="#B83227", family=C.FONT_STACK))
    fig.add_hline(y=book_high_share * 100, line=dict(color="#5F6F86", width=1.2, dash="dot"))
    fig.add_annotation(x=1.005, xref="paper", y=book_high_share * 100, text=f"Book high-risk share {book_high_share * 100:.1f}%",
                       showarrow=False, yanchor="bottom", xanchor="right", font=dict(size=10.5, color="#5F6F86", family=C.FONT_STACK))
    C.style_fig(fig, height=400, title="Hospital outlier map - billing vs benchmark (x) and high-risk claim share (y)", legend=True, top=54)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11.5)),
                      margin=dict(l=8, r=18, t=58, b=10))
    fig.update_xaxes(title_text="Average billed amount vs benchmark rate (×)", tickformat=".2f")
    fig.update_yaxes(title_text="Share of claims rated High or Critical (%)", ticksuffix="%", rangemode="tozero")
    return fig


def _pair_monthly(mdf: pd.DataFrame) -> go.Figure:
    g = (mdf.groupby("admission_month", observed=True)
         .agg(claims=("claim_id", "size"), high=("is_high_risk", "sum")).reset_index())
    if g.empty:
        return go.Figure()
    g["high_pct"] = np.where(g["claims"] > 0, g["high"] / g["claims"] * 100, 0)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=g["admission_month"], y=g["claims"], name="Claims", marker_color="#0E7C7B",
        customdata=np.stack([g["high"], g["high_pct"]], axis=-1),
        hovertemplate="<b>%{x}</b><br>Claims: %{y}<br>High/Critical: %{customdata[0]} (%{customdata[1]:.0f}%)<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=g["admission_month"], y=g["high_pct"], name="High/Critical share (%)", mode="lines+markers",
        line=dict(color="#E67E22", width=2.4), marker=dict(size=6, color="#E67E22", line=dict(color="#fff", width=1)),
        hovertemplate="<b>%{x}</b><br>High/Critical share: %{y:.0f}%<extra></extra>",
    ), secondary_y=True)
    C.style_fig(fig, height=320, title="Monthly volume and high-risk share for this pair", legend=True, top=52)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(size=10.5)),
                      margin=dict(l=8, r=8, t=56, b=10), bargap=0.25)
    fig.update_yaxes(title_text="Claims", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="High/Critical share (%)", secondary_y=True, showgrid=False, range=[0, 105], ticksuffix="%")
    fig.update_xaxes(nticks=7)
    return fig


def _pair_procedures(mdf: pd.DataFrame) -> go.Figure:
    g = (mdf.groupby("procedure_name", observed=True)
         .agg(claims=("claim_id", "size"), high=("is_high_risk", "sum"), avg_ratio=("claim_to_benchmark", "mean"),
              exposure=("exposure_amount", "sum")).reset_index()
         .sort_values("claims", ascending=True).tail(7))
    if g.empty:
        return go.Figure()
    g["high_pct"] = g["high"] / g["claims"] * 100
    fig = go.Figure(go.Bar(
        x=g["claims"], y=[D.short_feature(n, 34) for n in g["procedure_name"]], orientation="h",
        marker=dict(color="#0B1F3A"),
        text=[f"{v:.0f}%" for v in g["high_pct"]], textposition="outside", textfont=dict(size=10.5, color="#B83227"),
        cliponaxis=False,
        customdata=np.stack([g["high"], g["high_pct"], g["avg_ratio"], g["exposure"] / 1e7], axis=-1),
        hovertemplate="<b>%{y}</b><br>Claims: %{x}<br>High/Critical: %{customdata[0]} (%{customdata[1]:.0f}%)"
                      "<br>Avg billed vs benchmark: %{customdata[2]:.2f}x<br>Exposure: ₹ %{customdata[3]:,.2f} Cr<extra></extra>",
    ))
    C.style_fig(fig, height=320, title="Procedure mix - label shows High/Critical share", top=38)
    fig.update_xaxes(title_text="Claims", rangemode="tozero", range=[0, g["claims"].max() * 1.3])
    fig.update_yaxes(automargin=True, tickfont=dict(size=11.2))
    fig.update_layout(margin=dict(l=6, r=26, t=40, b=10))
    return fig


def render(ctx: dict) -> None:
    scored = D.load_scored()
    hs = D.load_csv("hospital_summary.csv")
    docs = D.load_csv("doctor_summary.csv")
    pairs = D.load_csv("pair_summary.csv")
    n = len(scored)
    book_high_share = float(scored["is_high_risk"].mean())

    priority = pairs[pairs["ring_tier"] == "Priority investigation"]
    monitor = pairs[pairs["ring_tier"] == "Enhanced monitoring"]
    flagged = pairs[pairs["ring_tier"] != "Routine"]
    top_h = hs.iloc[0] if len(hs) else None
    top_h_expo = D.cr(top_h["exposure_amount"]) if top_h is not None else "-"
    top_h_sub = (
        f"{top_h['hospital_name']} · {top_h['city']} · {D.pct(top_h['pct_high_risk'])} high-risk claims"
        if top_h is not None else "No hospital records available"
    )

    C.page_header(
        "Providers and fraud-ring signals",
        "Compare provider billing, high-risk shares and recurring doctor–hospital pairs.",
        chips=[f"{len(hs)} hospitals", f"{len(docs)} doctors", f"{int((pairs['claims'] >= 8).sum())} pairs with 8+ claims"],
    )

    C.kpi_row([
        {"label": "Hospitals in book", "value": f"{len(hs)}", "tone": "navy",
         "sub": f"{int((hs['tier'] == 'Tier-1 Metro').sum())} Tier-1 metro · {int((hs['tier'] == 'Tier-2').sum())} Tier-2 · {int((hs['tier'] == 'Tier-3').sum())} Tier-3"},
        {"label": "Priority investigation pairs", "value": f"{len(priority)}", "tone": "red",
         "sub": "Signal score ≥ 45 and at least 15 claims"},
        {"label": "Enhanced monitoring pairs", "value": f"{len(monitor)}", "tone": "orange",
         "sub": "Signal score ≥ 28 and at least 8 claims"},
        {"label": "Exposure at flagged pairs", "value": D.cr(flagged["exposure_amount"].sum()), "tone": "purple",
         "sub": f"{len(flagged)} pairs · expected savings {D.cr(flagged['exposure_amount'].sum() * ctx['confirm'] * ctx['recovery'])}"},
        {"label": "Most exposed hospital", "value": top_h_expo, "tone": "teal",
         "sub": top_h_sub},
    ])

    tab_map, tab_ring, tab_docs = st.tabs(["Hospital outlier map", "Doctor-hospital ring watchlist", "Doctor leaderboard"])

    # ================================================================ hospital map
    with tab_map:
        C.show_fig(_hospital_scatter(hs, book_high_share), key="pv_scatter")
        st.caption("Each bubble is a hospital; bubble area is rule-based exposure. The vertical line is the 1.25× benchmark allowance "
                   "used by the exposure rule; the dotted horizontal line is the book-wide share of High/Critical claims. "
                   "Hospitals in the top-right quadrant combine above-benchmark billing with an unusually high share of risky claims.")

        C.section("Hospital outlier table", "Sortable. Exposure is the sum of rule-based exposure across the hospital's claims; "
                  "exposure per claim shows where large bills concentrate.")
        f1, f2, f3 = st.columns([1.5, 1.2, 1.3], gap="small")
        with f1:
            tiers = st.multiselect("Hospital tier", ["Tier-1 Metro", "Tier-2", "Tier-3"], default=["Tier-1 Metro", "Tier-2", "Tier-3"], key="pv_tiers")
        with f2:
            sort_by = st.selectbox("Sort by", ["Exposure", "Exposure per claim", "High-risk share", "Avg billing vs benchmark", "Claims"], key="pv_sort")
        with f3:
            min_claims = st.slider("Minimum claims", 0, 500, 0, 25, key="pv_minclaims")
        h = hs[hs["tier"].isin(tiers) & (hs["claims"] >= min_claims)].copy()
        sort_map = {"Exposure": "exposure_amount", "Exposure per claim": "exposure_per_claim",
                    "High-risk share": "pct_high_risk", "Avg billing vs benchmark": "avg_ratio", "Claims": "claims"}
        h = h.sort_values(sort_map[sort_by], ascending=False)
        hv = pd.DataFrame({
            "Rank": range(1, len(h) + 1),
            "Hospital": h["hospital_name"].to_numpy(),
            "City": h["city"].to_numpy(),
            "Tier": h["tier"].to_numpy(),
            "Claims": h["claims"].to_numpy(),
            "Claimed (₹ Cr)": (h["claim_amount"] / 1e7).round(2).to_numpy(),
            "Exposure (₹ Cr)": (h["exposure_amount"] / 1e7).round(2).to_numpy(),
            "High/Critical": h["high_risk_claims"].to_numpy(),
            "High-risk share": h["pct_high_risk"].to_numpy(),
            "Avg billing vs benchmark": h["avg_ratio"].to_numpy(),
            "Excess-billing share": h["excess_share"].to_numpy(),
            "Exposure per claim (₹)": h["exposure_per_claim"].round(0).to_numpy(),
        })
        st.dataframe(
            hv, hide_index=True, width="stretch", height=430,
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                "Claimed (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "High/Critical": st.column_config.NumberColumn(format="localized"),
                "High-risk share": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                "Avg billing vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
                "Excess-billing share": st.column_config.NumberColumn(format="percent"),
                "Exposure per claim (₹)": st.column_config.NumberColumn(format="localized"),
            },
        )

    # ================================================================ ring watchlist
    with tab_ring:
        C.callout(
            "<b>Ring-signal score (0-100)</b> = 40% shrunk High/Critical share + 20% shrunk excess-billing share + 15% shrunk "
            "complex-on-mild share + 10% shrunk category-mismatch share + 15% volume score. Each rate is shrunk toward the book "
            "average with a prior weight of 8 claims, so a pair with one risky claim cannot look like a ring. "
            "<b>Priority investigation</b> = score ≥ 45 with at least 15 claims; <b>Enhanced monitoring</b> = score ≥ 28 with at least "
            "8 claims. The score ranks pairs for human review; it is not proof of collusion.",
            kind="navy",
        )
        watch = pairs[pairs["claims"] >= 8].sort_values(["ring_signal_score", "claims"], ascending=False).reset_index(drop=True)
        show_all = st.toggle("Show all pairs with at least 8 claims", value=False, key="pv_show_all")
        wview = watch.copy() if show_all else watch.head(15).copy()
        wview.insert(0, "Watch rank", range(1, len(wview) + 1))
        wv = pd.DataFrame({
            "Watch rank": wview["Watch rank"].to_numpy(),
            "Doctor": wview["doctor_name"].to_numpy(),
            "Hospital": wview["hospital_name"].to_numpy(),
            "City": wview["city"].to_numpy(),
            "Claims": wview["claims"].to_numpy(),
            "High/Critical": wview["high_risk_claims"].to_numpy(),
            "High-risk share": wview["pct_high_risk"].to_numpy(),
            "Avg billing vs benchmark": wview["avg_ratio"].to_numpy(),
            "Complex-on-mild share": wview["gap2_share"].to_numpy(),
            "Share of doctor's claims": wview["pair_share_of_doctor"].to_numpy(),
            "Ring signal": wview["ring_signal_score"].to_numpy(),
            "Tier": wview["ring_tier"].to_numpy(),
        })
        st.dataframe(
            wv, hide_index=True, width="stretch", height=430,
            column_config={
                "Watch rank": st.column_config.NumberColumn(width="small"),
                "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                "High/Critical": st.column_config.NumberColumn(format="localized", width="small"),
                "High-risk share": st.column_config.NumberColumn(format="percent"),
                "Avg billing vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
                "Complex-on-mild share": st.column_config.NumberColumn(format="percent"),
                "Share of doctor's claims": st.column_config.NumberColumn(format="percent"),
                "Ring signal": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            },
        )
        st.caption("Top 15 pairs shown by default; toggle to see every pair with at least 8 claims. Pairs with fewer than 8 claims are "
                   "excluded from the watchlist because their rates are too noisy to act on.")

        if watch.empty:
            st.info("No doctor-hospital pair has at least 8 claims in this dataset yet. Pair-level drill-down becomes available once a pair passes the 8-claim threshold.")
        else:
            C.section("Pair drill-down", "Pick a doctor-hospital pair to see its trend, procedure mix and highest-risk claims.")
            opt_labels = {
                (r.doctor_id, r.hospital_id): f"#{int(r.pair_rank)} · {r.doctor_name} @ {r.hospital_name}, {r.city} · score {r.ring_signal_score:.1f} · {r.ring_tier}"
                for r in watch.itertuples(index=False)
            }
            options = list(opt_labels.keys())
            sel = st.selectbox("Doctor-hospital pair", options, index=0, format_func=lambda k: opt_labels.get(k, str(k)), key="pv_pair")
            pr = pairs[(pairs["doctor_id"] == sel[0]) & (pairs["hospital_id"] == sel[1])].iloc[0]
            mdf = scored[(scored["doctor_id"] == sel[0]) & (scored["hospital_id"] == sel[1])]

            C.kpi_row([
                {"label": "Pair claims", "value": f"{int(pr['claims']):,}", "tone": "navy",
                 "sub": f"{D.pct(pr['pair_share_of_doctor'])} of doctor's claims · {D.pct(pr['pair_share_of_hospital'])} of hospital's claims"},
                {"label": "High / Critical share", "value": D.pct(float(pr["pct_high_risk"])), "tone": "red" if pr["ring_tier"] == "Priority investigation" else "orange",
                 "sub": f"{int(pr['high_risk_claims']):,} of {int(pr['claims']):,} claims · book average {D.pct(book_high_share)}"},
                {"label": "Rule-based exposure", "value": D.cr(float(pr["exposure_amount"])), "tone": "orange",
                 "sub": f"Expected savings {D.cr(float(pr['exposure_amount']) * ctx['confirm'] * ctx['recovery'])} · avg {D.inr(float(pr['exposure_amount']) / max(float(pr['claims']), 1.0))} per claim"},
                {"label": "Avg billed vs benchmark", "value": f"{float(pr['avg_ratio']):.2f}×", "tone": "teal",
                 "sub": f"{D.pct(float(pr['excess_share']))} of claims billed above 1.35× · {D.pct(float(pr['gap2_share']))} complex-on-mild"},
            ])

            c1, c2 = st.columns([1.15, 1.0], gap="medium")
            with c1:
                C.show_fig(_pair_monthly(mdf), key="pv_pair_month")
            with c2:
                C.show_fig(_pair_procedures(mdf), key="pv_pair_proc")

            top_claims = mdf.nsmallest(8, "audit_rank")
            C.section("Highest-risk claims for this pair", "Ranked by risk score. Full detail and SHAP explanations are in the Audit Worklist.")
            tc = pd.DataFrame({
                "Audit rank": top_claims["audit_rank"].to_numpy(),
                "Claim": top_claims["claim_id"].to_numpy(),
                "Band": top_claims["risk_band"].to_numpy(),
                "Risk score": top_claims["risk_score"].to_numpy(),
                "Claimed (₹)": top_claims["claim_amount"].to_numpy(),
                "Exposure (₹)": top_claims["exposure_amount"].to_numpy(),
                "Exposure basis": top_claims["exposure_reason"].to_numpy(),
                "Procedure": top_claims["procedure_name"].to_numpy(),
                "Admission": top_claims["admission_date"].dt.strftime("%d %b %Y").to_numpy(),
            })
            st.dataframe(
                tc, hide_index=True, width="stretch", height=300,
                column_config={
                    "Audit rank": st.column_config.NumberColumn(width="small"),
                    "Risk score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f", width="small"),
                    "Claimed (₹)": st.column_config.NumberColumn(format="localized"),
                    "Exposure (₹)": st.column_config.NumberColumn(format="localized"),
                },
            )

    # ================================================================ doctor leaderboard
    with tab_docs:
        C.section("Doctor leaderboard", "Doctors with enough volume to judge. High-risk share is the percentage of a doctor's claims rated "
                  "High or Critical; compare it with the book average below.")
        max_doc_claims = max(1, int(docs["claims"].max())) if len(docs) else 1
        doc_step = 1 if max_doc_claims <= 20 else (5 if max_doc_claims <= 100 else 10)
        d1, d2, d3 = st.columns([1.4, 1.3, 1.1], gap="small")
        with d1:
            min_doc = st.slider("Minimum claims", 0, max_doc_claims, min(max_doc_claims, 10 if max_doc_claims < 20 else 60),
                                doc_step, key="pv_doc_min")
        with d2:
            doc_sort = st.selectbox("Sort by", ["High-risk share", "Exposure", "Claims", "Avg billing vs benchmark"], key="pv_doc_sort")
        with d3:
            non_aff_only = st.toggle("Non-affiliated billing > 0", value=False, key="pv_doc_nonaff",
                                     help="Doctors who billed at least one claim at a hospital where they are not empanelled.")
        dd = docs[docs["claims"] >= min_doc].copy()
        if non_aff_only:
            dd = dd[dd["non_affiliated_claims"] > 0]
        dsort_map = {"High-risk share": "pct_high_risk", "Exposure": "exposure_amount", "Claims": "claims", "Avg billing vs benchmark": "avg_ratio"}
        dd = dd.sort_values(dsort_map[doc_sort], ascending=False).head(25)
        dv = pd.DataFrame({
            "Rank": range(1, len(dd) + 1),
            "Doctor": dd["doctor_name"].to_numpy(),
            "Specialization": dd["specialization"].to_numpy(),
            "Main hospital": dd["top_hospital_name"].to_numpy(),
            "Claims": dd["claims"].to_numpy(),
            "Exposure (₹ Cr)": (dd["exposure_amount"] / 1e7).round(2).to_numpy(),
            "High/Critical": dd["high_risk_claims"].to_numpy(),
            "High-risk share": dd["pct_high_risk"].to_numpy(),
            "Avg billing vs benchmark": dd["avg_ratio"].to_numpy(),
            "Non-affiliated share": dd["non_affiliated_share"].to_numpy(),
            "Exposure per claim (₹)": dd["exposure_per_claim"].round(0).to_numpy(),
        })
        st.dataframe(
            dv, hide_index=True, width="stretch", height=455,
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Claims": st.column_config.NumberColumn(format="localized", width="small"),
                "Exposure (₹ Cr)": st.column_config.NumberColumn(format="%.2f"),
                "High/Critical": st.column_config.NumberColumn(format="localized", width="small"),
                "High-risk share": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
                "Avg billing vs benchmark": st.column_config.NumberColumn(format="%.2fx"),
                "Non-affiliated share": st.column_config.NumberColumn(format="percent"),
                "Exposure per claim (₹)": st.column_config.NumberColumn(format="localized"),
            },
        )
        high_docs = docs[(docs["claims"] >= min(60, max_doc_claims))]
        n_outlier = int((high_docs["pct_high_risk"] > 0.30).sum())
        C.callout(
            f"<b>{n_outlier} of {len(high_docs)} doctors</b> with at least {min(60, max_doc_claims)} claims have more than 30% of their claims rated High or "
            f"Critical, against a book average of {D.pct(book_high_share)}. High volume alone is not a red flag - check whether the "
            "doctor's excess-billing share and concentration at one hospital (see the ring watchlist) move with it. "
            "Apparent outliers can also be specialists who legitimately treat sicker patients; confirm with case-mix review before acting.",
            kind="teal",
        )
