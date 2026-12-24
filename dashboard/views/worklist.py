"""Audit Worklist - filterable ranked claims, row drill-down and per-claim SHAP waterfall."""
from __future__ import annotations

import html as html_lib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import components as C
from dashboard import data as D

ALL = "All"


def _pick_changed() -> None:
    # Choosing from the dropdown overrides any row selected in the table.
    st.session_state.pop("wl_table", None)


def _waterfall(shap_row: pd.Series, base_value: float, lr_prob: float, max_pos: int = 6, max_neg: int = 4):
    pretty = D.shap_pretty_map()
    s = pd.Series({pretty.get(raw, raw): float(v) for raw, v in shap_row.items()}, dtype=float)
    s = s.sort_values(ascending=False)
    pos = s[s > 0.02].head(max_pos)
    neg = s[s < -0.02].sort_values().head(max_neg)  # most negative first
    chosen = list(neg.index[::-1]) + list(pos.index[::-1])
    # order bottom -> top: biggest negatives first, then positives, so the total lands on top
    labels = [D.short_feature(n, 34) for n in chosen]
    values = [float(s[n]) for n in chosen]
    used = set(chosen)
    rest = float(s[~s.index.isin(used)].sum())
    if abs(rest) > 0.01:
        labels.append(f"Other features ({int((~s.index.isin(used)).sum())})")
        values.append(rest)

    total = base_value + float(s.sum())
    x_labels = ["Base rate (prior log-odds)"] + labels + ["Predicted log-odds"]
    measure = ["absolute"] + ["relative"] * len(values) + ["total"]
    y_values = [base_value] + values + [total]
    texts = [f"{base_value:.2f}"] + [f"{v:+.2f}" for v in values] + [f"{total:.2f}"]

    running = [base_value]
    for v in values:
        running.append(running[-1] + v)
    lo, hi = min(running + [base_value, total]), max(running + [base_value, total])
    pad = max(0.6, 0.14 * (hi - lo))

    fig = go.Figure(go.Waterfall(
        orientation="h", measure=measure, y=x_labels, x=y_values, text=texts, textposition="outside",
        textfont=dict(size=10.5, color="#2A3A52"),
        increasing=dict(marker=dict(color="#C0392B")),
        decreasing=dict(marker=dict(color="#0E7C7B")),
        totals=dict(marker=dict(color="#0B1F3A")),
        connector=dict(line=dict(color="#B9C4D3", width=1.2)),
        cliponaxis=False,
        hovertemplate="%{y}<br>Contribution: %{x:+.3f} log-odds<extra></extra>",
    ))
    C.style_fig(fig, height=max(360, 34 * len(x_labels) + 70), title="Why this claim scored the way it did - SHAP contributions (log-odds)", top=46)
    fig.update_xaxes(title_text="Log-odds", range=[lo - pad, hi + pad], zeroline=True, zerolinecolor="#98A6B8", zerolinewidth=1)
    fig.update_yaxes(autorange=True, tickfont=dict(size=11.5), automargin=True)
    fig.update_layout(margin=dict(l=6, r=26, t=48, b=10))
    return fig, total


def _kv(label: str, value: str, sub: str | None = None) -> str:
    sub_html = f"<small>{sub}</small>" if sub else ""
    return f'<div class="kv"><div class="k">{label}</div><div class="v">{value}{sub_html}</div></div>'


def _dossier_html(r: pd.Series) -> str:
    def e(v) -> str:
        return html_lib.escape(str(v))

    adm = pd.Timestamp(r["admission_date"]).strftime("%d %b %Y")
    dis = pd.Timestamp(r["discharge_date"]).strftime("%d %b %Y")
    los_sub = f"{int(r['los_days'])} days in hospital · procedure avg {r['avg_los_days']:.0f} days ({r['los_to_avg_ratio']:.2f}×)"
    cells = [
        _kv("Claim", e(r["claim_id"]), f"Submitted {pd.Timestamp(r['claim_submitted_date']).strftime('%d %b %Y')} · {int(r['submission_lag_days'])} days after discharge"),
        _kv("Claim status", e(r["claim_status"]), f"Risk band: {e(r['risk_band'])} · audit rank #{int(r['audit_rank']):,}"),
        _kv("Admission → discharge", f"{adm} → {dis}", los_sub),
        _kv("Patient", f"{e(r['gender'])}, {int(r['patient_age'])} yrs", f"{e(r['policy_type'])} policy · sum insured {D.inr(r['policy_sum_insured'])} · utilisation {r['sum_insured_utilization']:.0%}"),
        _kv("Hospital", e(r["hospital_name"]), f"{e(r['city'])} · {e(r['hospital_tier'])} · {e(r['network_status'])}"),
        _kv("Treating doctor", e(r["doctor_name"]), f"{int(r['doctor_experience_years'])} yrs experience · {int(r['doctor_volume']):,} claims in book"),
        _kv("Procedure", e(r["procedure_name"]), f"{e(r['procedure_category'])} · {e(r['procedure_complexity'])} · code {e(r['procedure_code'])}"),
        _kv("Diagnosis", f"{e(r['diagnosis_category'])} · {e(r['diagnosis_severity'])}", f"Complexity minus severity gap: {int(r['clinical_gap'])}"),
        _kv("Billed amount", D.inr(r["claim_amount"]), f"Paid {D.inr(r['paid_amount'])} · benchmark {D.inr(r['benchmark_cost'])}"),
        _kv("Billed vs benchmark", f"{r['claim_to_benchmark']:.2f}× procedure benchmark", f"Tier-adjusted allowance {D.inr(r['allowed_amount'])} (includes 1.25× multiplier)"),
    ]
    return '<div class="cs-panel"><div class="p-title">Claim dossier</div><div class="cs-kv">' + "".join(cells) + "</div></div>"


def _flags_html(r: pd.Series) -> str:
    flags = []
    if int(r["is_dup_suspect"]) == 1:
        flags.append(f'<span class="cs-pill flag red">Near-duplicate suspect · original {html_lib.escape(str(r["dup_primary_claim_id"]))} · '
                     f'{r["dup_days_gap"]:.0f}-day gap · {r["dup_amount_diff_pct"]:.1f}% amount difference</span>')
    if int(r["is_non_affiliated_doctor"]) == 1:
        flags.append('<span class="cs-pill flag red">Doctor not empanelled at this hospital</span>')
    if int(r["is_clinical_gap2"]) == 1:
        flags.append(f'<span class="cs-pill flag amber">Complex procedure on mild diagnosis (gap {int(r["clinical_gap"])})</span>')
    if int(r["category_mismatch"]) == 1:
        flags.append('<span class="cs-pill flag amber">Procedure category does not match diagnosis category</span>')
    if float(r["excess_exposure"]) > 0:
        flags.append(f'<span class="cs-pill flag amber">Above tier-adjusted allowance by {D.inr(r["excess_exposure"])}</span>')
    if int(r["los_days"]) > 10:
        flags.append(f'<span class="cs-pill flag amber">Stay: {int(r["los_days"])} days · procedure reference: {r["avg_los_days"]:.0f} days</span>')
    if float(r["los_to_avg_ratio"]) < 0.5:
        flags.append(f'<span class="cs-pill flag">Discharged in {r["los_to_avg_ratio"]:.0%} of expected stay</span>')
    if int(r["is_weekend_admission"]) == 1:
        flags.append('<span class="cs-pill flag">Weekend admission</span>')
    if not flags:
        flags.append('<span class="cs-pill flag ok">No hard rule trigger - ranked by model pattern</span>')
    return f'<div style="margin:2px 0 10px"><span class="cs-callout-title">Signals</span>{"".join(flags)}</div>'


def _exposure_panel(r: pd.Series, factor: float) -> str:
    comps = [
        ("Billed above 1.25× tier-adjusted benchmark (excess only)", float(r["excess_exposure"])),
        ("Complex procedure on mild diagnosis (80% of claim)", float(r["unnecessary_exposure"])),
        ("Doctor not empanelled at hospital (100% of claim)", float(r["phantom_exposure"])),
        ("Near-duplicate resubmission (100% of claim)", float(r["duplicate_exposure"])),
    ]
    rows = []
    for name, val in comps:
        active = val > 0
        style = "color:var(--cc-text);font-weight:620;" if active else "color:var(--cc-muted);"
        tag = ' <span style="font-size:.66rem;color:var(--cc-accent);font-weight:700;">ACTIVE</span>' if active else ""
        rows.append(
            f'<div style="display:flex;justify-content:space-between;gap:12px;padding:4px 0;border-bottom:1px dashed var(--cc-line);font-size:.82rem;{style}">'
            f'<span>{name}{tag}</span><span style="white-space:nowrap;">{D.inr(val) if active else "-"}</span></div>'
        )
    rows.append(
        f'<div style="display:flex;justify-content:space-between;gap:12px;padding:8px 0 4px 0;font-size:.9rem;font-weight:760;">'
        f'<span>Rule-based exposure (largest applicable basis)</span><span style="white-space:nowrap;">{D.inr(r["exposure_amount"])}</span></div>'
    )
    rows.append(
        f'<div style="display:flex;justify-content:space-between;gap:12px;padding:2px 0 2px 0;font-size:.82rem;color:var(--cc-accent);font-weight:650;">'
        f'<span>Expected savings at {factor:.0%} of exposure</span><span style="white-space:nowrap;">{D.inr(r["exposure_amount"] * factor)}</span></div>'
    )
    basis = html_lib.escape(str(r["exposure_reason"]))
    return (
        '<div class="cs-panel" style="margin-top:12px;"><div class="p-title">Exposure build-up - rule-based amount at risk</div>'
        + "".join(rows)
        + f'<div style="font-size:.76rem;color:var(--cc-muted);margin-top:8px;line-height:1.45;">Basis applied: <b>{basis}</b>. Components are not additive: '
          'the rule takes the single largest applicable basis. Benchmark allowance = tier median ratio × 1.25. '
          'Expected savings = exposure × confirmation rate × recovery rate.</div></div>'
    )


def render(ctx: dict) -> None:
    scored = D.load_scored()
    dups = D.load_csv("duplicate_pairs_enriched.csv")
    shap_meta = D.load_shap_meta()
    factor = ctx["confirm"] * ctx["recovery"]

    n_book = len(scored)
    C.page_header(
        "Audit worklist",
        "Rank 1 is the first claim to review. Select a row for billing details, exposure rules and SHAP drivers of the logistic model.",
        chips=[f"{n_book:,} claims ranked", "Click a row to drill down", "Download the filtered queue"],
    )

    with st.container(border=True):
        size_col, stay_col = st.columns(2)
        limit = size_col.selectbox("Queue size", ["All matches", "Top 100", "Top 250", "Top 500"],
                                   key="wl_limit", help="Applies after filters, in risk rank order. The CSV uses the same selection.")
        stay = stay_col.selectbox("Hospital stay", ["All stays", "Over 10 days", "Over twice the procedure reference"],
                                  key="wl_stay", help="Review the clinical context. A long stay alone does not create rupee exposure.")
        f1 = st.columns([1.25, 1.1, 0.95, 1.05], gap="small")
        with f1[0]:
            bands = st.multiselect("Risk band", D.BAND_ORDER, default=D.BAND_ORDER, key="wl_bands")
        with f1[1]:
            statuses = st.multiselect("Claim status", sorted(scored["claim_status"].unique()), default=sorted(scored["claim_status"].unique()), key="wl_status")
        with f1[2]:
            cities = [ALL] + sorted(scored["city"].unique())
            city = st.selectbox("City", cities, key="wl_city")
        with f1[3]:
            hosp_pool = scored if city == ALL else scored[scored["city"] == city]
            hospitals = [ALL] + sorted(hosp_pool["hospital_name"].unique())
            hosp = st.selectbox("Hospital", hospitals, key="wl_hosp")

        f2 = st.columns([1.25, 1.15, 1.35, 1.0], gap="small")
        with f2[0]:
            cats = st.multiselect("Procedure category", sorted(scored["procedure_category"].unique()), default=[], placeholder="All categories", key="wl_cats")
        with f2[1]:
            min_score = st.slider("Minimum risk score", 0, 100, 0, 1, key="wl_minscore")
        with f2[2]:
            query = st.text_input("Search claim ID, hospital, doctor or procedure", value="", placeholder="e.g. CLM124955 or CABG", key="wl_query")
        with f2[3]:
            exposure_only = st.toggle("Only claims with exposure", value=False, key="wl_expo",
                                      help="Show only claims where a rule attaches a rupee exposure amount.")

    f = scored.copy()
    f = f[f["risk_band"].isin(bands) & f["claim_status"].isin(statuses) & (f["risk_score"] >= min_score)]
    if city != ALL:
        f = f[f["city"] == city]
    if hosp != ALL:
        f = f[f["hospital_name"] == hosp]
    if cats:
        f = f[f["procedure_category"].isin(cats)]
    if exposure_only:
        f = f[f["exposure_amount"] > 0]
    if stay == "Over 10 days":
        f = f[f.los_days > 10]
    elif stay == "Over twice the procedure reference":
        f = f[(f.avg_los_days > 0) & (f.los_days > 2 * f.avg_los_days)]
    if query.strip():
        q = query.strip().lower()
        mask = (f["claim_id"].str.lower().str.contains(q, regex=False)
                | f["hospital_name"].str.lower().str.contains(q, regex=False)
                | f["doctor_name"].str.lower().str.contains(q, regex=False)
                | f["procedure_name"].str.lower().str.contains(q, regex=False))
        f = f[mask]
    f = f.sort_values("audit_rank").reset_index(drop=True)
    if limit != "All matches":
        f = f.head(int(limit.split()[-1]))

    if f.empty:
        st.info("No claims match these filters. Try all stays, more risk bands or a lower minimum score.")
        return

    expo_sum = float(f["exposure_amount"].sum())
    crit_n = int((f["risk_band"] == "Critical").sum())
    info = st.columns([1.7, 1.3], gap="small")
    with info[0]:
        st.markdown(
            f"<div style='font-size:.9rem;padding-top:6px;'>Showing <b>{len(f):,}</b> of {n_book:,} claims, ranked by risk score · "
            f"queue exposure <b>{D.cr(expo_sum)}</b> · expected savings <b>{D.cr(expo_sum * factor)}</b></div>",
            unsafe_allow_html=True,
        )
    with info[1]:
        export = f[["audit_rank", "claim_id", "risk_band", "risk_score", "lr_prob", "claim_amount", "paid_amount",
                    "exposure_amount", "exposure_reason", "claim_status", "admission_date", "hospital_id", "hospital_name",
                    "city", "doctor_id", "doctor_name", "procedure_code", "procedure_name", "is_dup_suspect",
                    "los_days", "avg_los_days", "is_non_affiliated_doctor", "is_clinical_gap2", "category_mismatch", "top_drivers_text"]].copy()
        export["estimated_savings_at_current_assumptions"] = (export["exposure_amount"] * factor).round(0)
        C.download(
            f"Download filtered queue ({len(f):,} claims, CSV)", export.to_csv(index=False).encode("utf-8-sig"),
            f"ClaimClarity_audit_queue_{len(f)}_claims.csv", width="stretch",
        )

    view = f[["audit_rank", "claim_id", "risk_band", "risk_score", "claim_amount", "exposure_amount", "exposure_reason",
              "los_days", "avg_los_days", "hospital_name", "city", "doctor_name", "procedure_name", "claim_status", "top_drivers_text"]].rename(columns={
        "los_days": "Stay (days)", "avg_los_days": "Reference (days)",
        "audit_rank": "Rank", "claim_id": "Claim ID", "risk_band": "Band", "risk_score": "Risk score",
        "claim_amount": "Claimed (₹)", "exposure_amount": "Exposure (₹)", "exposure_reason": "Exposure basis",
        "hospital_name": "Hospital", "city": "City", "doctor_name": "Doctor", "procedure_name": "Procedure",
        "claim_status": "Status", "top_drivers_text": "Top SHAP drivers",
    })
    col_cfg = {
        "Rank": st.column_config.NumberColumn("Rank", width="small", format="%d", help="Audit priority: 1 = audit first"),
        "Claim ID": st.column_config.TextColumn("Claim ID", width="small"),
        "Band": st.column_config.TextColumn("Band", width="small"),
        "Risk score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f", width="small"),
        "Claimed (₹)": st.column_config.NumberColumn("Claimed (₹)", format="localized", width="small"),
        "Exposure (₹)": st.column_config.NumberColumn("Exposure (₹)", format="localized", width="small"),
        "Exposure basis": st.column_config.TextColumn("Exposure basis", width="medium"),
        "Hospital": st.column_config.TextColumn("Hospital", width="medium"),
        "City": st.column_config.TextColumn("City", width="small"),
        "Doctor": st.column_config.TextColumn("Doctor", width="small"),
        "Procedure": st.column_config.TextColumn("Procedure", width="medium"),
        "Status": st.column_config.TextColumn("Status", width="small"),
        "Top SHAP drivers": st.column_config.TextColumn("Top SHAP drivers", width="medium"),
    }
    event = st.dataframe(
        view, hide_index=True, width="stretch", height=458, key="wl_table", on_select="rerun", selection_mode="single-row",
        column_config=col_cfg, column_order=list(view.columns),
    )
    rows: list[int] = []
    try:
        rows = list(event.selection.rows) if event is not None else []
    except Exception:  # noqa: BLE001
        rows = []

    top = f.nsmallest(500, "audit_rank")
    options = top["claim_id"].tolist()
    label_map = {
        r.claim_id: f"#{int(r.audit_rank):,} · {r.claim_id} · {r.risk_band} · score {r.risk_score:.1f} · {r.hospital_name} · {D.compact_inr(r.exposure_amount)} exposure"
        for r in top.itertuples(index=False)
    }
    if "wl_pick" in st.session_state and st.session_state["wl_pick"] not in options:
        del st.session_state["wl_pick"]
    chosen_id = None
    if rows and 0 <= rows[0] < len(view):
        chosen_id = str(view.iloc[rows[0]]["Claim ID"])
    pick = st.selectbox(
        "Or pick a claim from the top 500 of the current filter", options, index=0, key="wl_pick",
        format_func=lambda cid: label_map.get(cid, cid), on_change=_pick_changed,
        help="Selecting here clears the highlighted table row and loads that claim's drill-down.",
    )
    if chosen_id is None:
        chosen_id = pick
    r = scored.loc[scored["claim_id"] == chosen_id].iloc[0]

    C.section(f"Claim drill-down · {chosen_id}",
              "Everything below is known before an audit: the claim as submitted, the rule-based exposure build-up and the model's reasoning.")

    C.kpi_row([
        {"label": "Risk score", "value": f"{r['risk_score']:.1f} / 100", "tone": "red" if r["risk_band"] in ("Critical", "High") else "teal",
         "sub": f"{r['risk_band']} band · LR probability {r['lr_prob']:.1%} · IF anomaly percentile {r['if_anomaly_pct'] * 100:.0f}"},
        {"label": "Rule-based exposure", "value": D.inr(r["exposure_amount"]), "tone": "orange",
         "sub": str(r["exposure_reason"])},
        {"label": "Billed vs benchmark", "value": f"{r['claim_to_benchmark']:.2f}×", "tone": "navy",
         "sub": f"{D.inr(r['claim_amount'])} billed vs {D.inr(r['benchmark_cost'])} benchmark"},
        {"label": "Expected savings", "value": D.inr(r["exposure_amount"] * factor), "tone": "green",
         "sub": f"At {ctx['confirm']:.0%} confirmation × {ctx['recovery']:.0%} recovery"},
    ])

    left, right = st.columns([1.02, 1.0], gap="medium")
    with left:
        st.markdown(_flags_html(r), unsafe_allow_html=True)
        st.markdown(_dossier_html(r), unsafe_allow_html=True)
        st.markdown(_exposure_panel(r, factor), unsafe_allow_html=True)
    with right:
        shap = D.load_shap()
        if chosen_id in shap.index:
            base = float(shap_meta["base_value_log_odds"])
            fig, total = _waterfall(shap.loc[chosen_id], base, float(r["lr_prob"]))
            C.show_fig(fig, key="wl_shap")
            st.markdown(
                f"<div style='font-size:.8rem;color:var(--cc-muted);line-height:1.5;margin:-4px 2px 0 2px;'>"
                f"<b>Base rate</b> (prior log-odds) {base:.2f} &nbsp;→&nbsp; <b>predicted log-odds</b> {total:.2f} &nbsp;→&nbsp; "
                f"<b>LR fraud probability {r['lr_prob']:.1%}</b>. Red bars push risk up, teal bars pull it down; values are exact "
                f"Linear SHAP contributions. The Isolation Forest anomaly percentile ({r['if_anomaly_pct'] * 100:.0f}) is blended "
                f"into the 0-100 risk score. Top drivers: <b>{html_lib.escape(str(r['top_drivers_text']))}</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("No SHAP values stored for this claim.")

    matches = dups[(dups["primary_claim_id"] == chosen_id) | (dups["duplicate_claim_id"] == chosen_id)].copy()
    if len(matches):
        C.section("Near-duplicate matches for this claim",
                  "Same patient, hospital and procedure, admission within 3 days and billed amount within 8%.")
        m = matches.copy()
        look = scored.set_index("claim_id")
        is_primary = m["primary_claim_id"] == chosen_id
        m["Counterpart"] = np.where(is_primary, m["duplicate_claim_id"], m["primary_claim_id"])
        m["Role"] = np.where(is_primary, "This claim is the original", "This claim is the resubmission")
        m["Counterpart band"] = m["Counterpart"].map(look["risk_band"])
        m["Counterpart exposure (₹)"] = np.where(is_primary, m["duplicate_exposure"], m["Counterpart"].map(look["exposure_amount"]))
        mv = m[["dup_group_id", "Role", "Counterpart", "Counterpart band", "admission_gap_days", "amount_diff_pct",
                "Counterpart exposure (₹)"]].rename(columns={
            "dup_group_id": "Cluster", "admission_gap_days": "Admission gap (days)", "amount_diff_pct": "Amount difference (%)",
        })
        st.dataframe(mv, hide_index=True, width="stretch", height=120,
                     column_config={"Counterpart exposure (₹)": st.column_config.NumberColumn(format="localized")})
