"""Duplicate Detection - near-duplicate resubmission clusters ranked by risk and exposure."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import components as C
from dashboard import data as D

ALL = "All"


def _monthly_dups(dups: pd.DataFrame) -> go.Figure:
    d = dups.copy()
    d["sub_month"] = pd.to_datetime(d["duplicate_submitted"]).dt.strftime("%Y-%m")
    g = d.groupby("sub_month", observed=True).agg(pairs=("duplicate_claim_id", "size"), exposure=("duplicate_exposure", "sum")).reset_index()
    g["label"] = pd.to_datetime(g["sub_month"] + "-01").dt.strftime("%b %y")
    fig = go.Figure(go.Bar(
        x=g["label"], y=g["pairs"], marker=dict(color="#5B4B8A"),
        customdata=np.stack([g["exposure"] / 1e7], axis=-1),
        hovertemplate="<b>%{x}</b><br>Resubmissions detected: %{y}<br>Exposure: ₹ %{customdata[0]:,.2f} Cr<extra></extra>",
    ))
    C.style_fig(fig, height=320, title="Resubmissions detected by submission month", top=38)
    fig.update_yaxes(title_text="Matched pairs", rangemode="tozero")
    fig.update_xaxes(nticks=10)
    return fig


def _gap_chart(dups: pd.DataFrame) -> go.Figure:
    g = dups["admission_gap_days"].clip(upper=5).value_counts().sort_index().reset_index()
    g.columns = ["gap", "pairs"]
    colors = ["#0E7C7B" if v <= 3 else "#E67E22" for v in g["gap"]]
    fig = go.Figure(go.Bar(
        x=g["gap"].astype(int).astype(str), y=g["pairs"], marker=dict(color=colors),
        text=g["pairs"].astype(str), textposition="outside", textfont=dict(size=11, color="#2A3A52"), cliponaxis=False,
        hovertemplate="Admission gap: %{x} days<br>Matched pairs: %{y}<extra></extra>",
    ))
    C.style_fig(fig, height=320, title="Days between original and resubmission admission", top=38)
    fig.update_xaxes(title_text="Admission gap (days, shown up to 5+)", type="category")
    fig.update_yaxes(title_text="Matched pairs", rangemode="tozero", range=[0, g["pairs"].max() * 1.2])
    return fig


def render(ctx: dict) -> None:
    scored = D.load_scored()
    dups = D.load_csv("duplicate_pairs_enriched.csv")
    total_exposure = float(scored["exposure_amount"].sum())

    if dups.empty:
        C.page_header(
            "Near-duplicate detection",
            "ClaimClarity compares patient, hospital, procedure, admission dates and billed amounts.",
            chips=["0 matched pairs", "No resubmissions flagged", "Detector runs before scoring"],
        )
        C.kpi_row([
            {"label": "Clusters detected", "value": "0", "tone": "purple", "sub": "No near-duplicate clusters in this dataset"},
            {"label": "Exposure at risk", "value": D.cr(0), "tone": "orange", "sub": "No duplicate exposure"},
            {"label": "Avg admission gap", "value": "-", "tone": "navy", "sub": "Rule allows up to 3 days between linked claims"},
            {"label": "Avg amount difference", "value": "-", "tone": "teal", "sub": "Rule allows up to 8%"},
            {"label": "Hospitals affected", "value": "0", "tone": "navy", "sub": f"of {scored['hospital_id'].nunique()} hospitals in the book"},
        ])
        C.callout(
            "<b>No near-duplicate resubmissions detected.</b> No two claims in the active book share the same patient, hospital and "
            "procedure with admission dates within 3 days and billed amounts within 8%. The detector runs on every pipeline run, so "
            "clusters will appear here automatically when resubmissions are present.",
            kind="teal",
        )
        return

    suspects = int(scored["is_dup_suspect"].sum())
    n_groups = int(dups["dup_group_id"].nunique())
    n_triples = int((dups.groupby("dup_group_id")["duplicate_claim_id"].size() == 2).sum())
    exposure = float(dups["duplicate_exposure"].sum())
    hospitals = dups["hospital_id"].nunique()
    exposure_share = (exposure / total_exposure) if total_exposure > 0 else 0.0

    C.page_header(
        "Near-duplicate detection",
        "Resubmitting the same episode under a fresh claim ID is one of the cheapest leaks to execute and one of the easiest to block. "
        "ClaimClarity compares patient, hospital, procedure, admission dates and billed amounts.",
        chips=[f"{len(dups):,} matched pairs", f"{suspects:,} claims flagged as resubmissions", "Detector runs before scoring"],
    )

    C.kpi_row([
        {"label": "Clusters detected", "value": f"{n_groups:,}", "tone": "purple",
         "sub": f"{len(dups):,} matched pairs · {suspects:,} claims flagged as a resubmission"},
        {"label": "Exposure at risk", "value": D.cr(exposure), "tone": "orange",
         "sub": f"{D.pct(exposure_share)} of total rule-based exposure · expected savings {D.cr(exposure * ctx['confirm'] * ctx['recovery'])}"},
        {"label": "Avg admission gap", "value": f"{dups['admission_gap_days'].mean():.1f} days", "tone": "navy",
         "sub": f"Median {dups['admission_gap_days'].median():.0f} days · rule allows up to 3 days between linked claims"},
        {"label": "Avg amount difference", "value": f"{dups['amount_diff_pct'].mean():.1f}%", "tone": "teal",
         "sub": f"Median {dups['amount_diff_pct'].median():.1f}% · rule allows up to 8%"},
        {"label": "Hospitals affected", "value": f"{hospitals}", "tone": "navy",
         "sub": f"of {scored['hospital_id'].nunique()} hospitals in the book"},
    ])

    C.callout(
        "<b>Matching rule:</b> same patient + hospital + procedure, admission dates within 3 days, and billed amounts within 8%. "
        "Linked claims are grouped transitively into clusters. A flagged resubmission is treated as 100% exposure. "
        "<b>Why the model still matters:</b> staged bilateral surgeries and genuine repeat sessions (dialysis, LASIK, lithotripsy) can "
        "look identical to a duplicate, so duplicate flags are enriched with the risk score and context before an auditor acts. "
        "The gap shown in the table is measured from the earliest claim in the cluster.",
        kind="teal",
    )

    c1, c2 = st.columns([1.35, 1.0], gap="medium")
    with c1:
        C.show_fig(_monthly_dups(dups), key="dup_month")
    with c2:
        C.show_fig(_gap_chart(dups), key="dup_gap")

    C.section("Matched pairs", "Filter and sort the queue. Exposure is the billed amount of the resubmitted claim; the original is not double-counted.")
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.15, 1.2, 1.3, 1.25], gap="small")
        with f1:
            bands = st.multiselect("Resubmission risk band", D.BAND_ORDER, default=D.BAND_ORDER, key="dp_bands")
        with f2:
            statuses = st.multiselect("Resubmission status", sorted(dups["duplicate_status"].unique()),
                                      default=sorted(dups["duplicate_status"].unique()), key="dp_status")
        with f3:
            hospitals_list = [ALL] + sorted(dups["hospital_name"].unique())
            hosp = st.selectbox("Hospital", hospitals_list, key="dp_hosp")
        with f4:
            sort_by = st.selectbox("Sort by", ["Resubmission risk score", "Exposure at risk", "Claim amount", "Admission gap"],
                                   key="dp_sort")

    d = dups[dups["duplicate_risk_band"].isin(bands) & dups["duplicate_status"].isin(statuses)].copy()
    if hosp != ALL:
        d = d[d["hospital_name"] == hosp]
    sort_map = {"Resubmission risk score": ("duplicate_risk_score", False), "Exposure at risk": ("duplicate_exposure", False),
                "Claim amount": ("duplicate_claim_amount", False), "Admission gap": ("admission_gap_days", True)}
    sc, asc = sort_map[sort_by]
    d = d.sort_values([sc, "duplicate_exposure"], ascending=[asc, False]).reset_index(drop=True)

    if d.empty:
        st.warning("No duplicate pairs match the current filters.")
        return

    st.markdown(
        f"<div style='font-size:.9rem;margin:2px 0 6px 0;'>Showing <b>{len(d):,}</b> of {len(dups):,} matched pairs · "
        f"exposure in view <b>{D.cr(float(d['duplicate_exposure'].sum()))}</b></div>", unsafe_allow_html=True,
    )

    dv = pd.DataFrame({
        "Cluster": d["dup_group_id"].to_numpy(),
        "Original claim": d["primary_claim_id"].to_numpy(),
        "Resubmission": d["duplicate_claim_id"].to_numpy(),
        "Resubmitted on": pd.to_datetime(d["duplicate_submitted"]).dt.strftime("%d %b %Y").to_numpy(),
        "Gap (days)": d["admission_gap_days"].astype(int).to_numpy(),
        "Amount diff (%)": d["amount_diff_pct"].to_numpy(),
        "Resubmission claim (₹)": d["duplicate_claim_amount"].to_numpy(),
        "Exposure (₹)": d["duplicate_exposure"].to_numpy(),
        "Resubmission risk": d["duplicate_risk_score"].to_numpy(),
        "Band": d["duplicate_risk_band"].to_numpy(),
        "Resubmission status": d["duplicate_status"].to_numpy(),
        "Hospital": d["hospital_name"].to_numpy(),
        "City": d["city"].to_numpy(),
        "Doctor": d["doctor_name"].to_numpy(),
        "Procedure": d["procedure_name"].to_numpy(),
    })
    st.dataframe(
        dv, hide_index=True, width="stretch", height=455,
        column_config={
            "Cluster": st.column_config.TextColumn(width="small"),
            "Original claim": st.column_config.TextColumn(width="small"),
            "Resubmission": st.column_config.TextColumn(width="small"),
            "Resubmitted on": st.column_config.TextColumn(width="small"),
            "Gap (days)": st.column_config.NumberColumn(format="%d", width="small"),
            "Amount diff (%)": st.column_config.NumberColumn(format="%.1f%%", width="small"),
            "Resubmission claim (₹)": st.column_config.NumberColumn(format="localized"),
            "Exposure (₹)": st.column_config.NumberColumn(format="localized"),
            "Resubmission risk": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f", width="small"),
            "Band": st.column_config.TextColumn(width="small"),
            "Resubmission status": st.column_config.TextColumn(width="small"),
            "Hospital": st.column_config.TextColumn(width="medium"),
            "City": st.column_config.TextColumn(width="small"),
            "Doctor": st.column_config.TextColumn(width="small"),
            "Procedure": st.column_config.TextColumn(width="medium"),
        },
    )
    dl = st.columns([1.0, 2.2], gap="small")
    with dl[0]:
        export = d[["dup_group_id", "primary_claim_id", "duplicate_claim_id", "duplicate_submitted", "admission_gap_days",
                    "amount_diff_pct", "duplicate_claim_amount", "duplicate_exposure", "duplicate_risk_score", "duplicate_risk_band",
                    "duplicate_status", "hospital_name", "city", "doctor_name", "procedure_name"]]
        C.download(
            f"Download filtered pairs ({len(d):,} rows, CSV)", export.to_csv(index=False).encode("utf-8-sig"),
            f"ClaimClarity_duplicate_pairs_{len(d)}.csv", width="stretch",
        )
    with dl[1]:
        st.caption(f"{n_triples} clusters contain three linked claims; {n_groups - n_triples} are pairs. Sort by exposure to block the most expensive resubmissions first.")

    top_group = d.groupby("dup_group_id").agg(pairs=("duplicate_claim_id", "size"), exposure=("duplicate_exposure", "sum"), hospital=("hospital_name", "first")).sort_values("exposure", ascending=False).head(1)
    if len(top_group):
        tg = top_group.iloc[0]
        C.callout(
            f"<b>Largest cluster in view:</b> {top_group.index[0]} · {int(tg['pairs'])} resubmission(s) at {tg['hospital']} carrying "
            f"<b>{D.cr(tg['exposure'])}</b> of exposure. Block the resubmitted claim IDs and recover any amount already paid out.",
            kind="warn",
        )
