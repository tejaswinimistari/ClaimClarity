"""Field-driven views for tabular exports without a fixed insurance schema."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import components as C, data as D
from src.analysis import insurance_summary


def download(df, name, label):
    C.download(label, df.to_csv(index=False).encode("utf-8-sig"), name+".csv", key="download_"+name)


def downloads():
    a = D.current()
    meta = a["meta"]
    C.page_header("Downloads", "Save what you need before starting a new analysis.")
    key = {"medical":"claims", "complaints":"complaints", "general":"records"}[meta["kind"]]
    download(a["tables"][key], "clean_"+key, "Cleaned records")
    summary = pd.DataFrame({"Missing in source":meta["quality"]["missing"]})
    if meta.get("types"):
        summary["Type"] = pd.Series(meta["types"])
        summary["Invalid"] = pd.Series(meta["invalid"])
    download(summary.rename_axis("Column").reset_index(), "quality", "Column quality report")
    if not a["tables"]["excluded"].empty:
        download(a["tables"]["excluded"], "excluded", "Excluded rows and reasons")
    if a.get("bundle"):
        C.download("Reports, Power BI tables and SQLite", a["bundle"], "ClaimClarity.zip", "application/zip", icon=":material/folder_zip:")
    else:
        download(profile(a["tables"][key], meta), "profile", "Field summary")


def profile(df, meta):
    rows = []
    for col, role in meta["types"].items():
        series = df[col].dropna()
        row = {"Field":col, "Type":role, "Present":len(series), "Distinct":series.nunique(), "Blank":len(df)-len(series)}
        if role == "Number" and len(series) and col not in meta["blocked"]:
            row.update(Minimum=series.min(), Median=series.median(), Average=series.mean(), Maximum=series.max())
        rows.append(row)
    return pd.DataFrame(rows)


def bars(labels, values, title):
    fig = go.Figure(go.Bar(y=list(range(len(values))), x=values, orientation="h", customdata=list(map(str, labels)),
                           marker_color="#365ce7", hovertemplate="%{customdata}: %{x:,.3~f}<extra></extra>"))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(values))), ticktext=[D.short_feature(str(x), 30) for x in labels])
    C.style_fig(fig, title=title, height=max(220, 85+27*len(values)))
    C.show_fig(fig, key="bars")


def summarize(d, group, measures):
    choice = st.selectbox("Measure", [None, *measures], format_func=lambda x: x or "Row count")
    if choice:
        agg = st.radio("Calculation", ["Median", "Average", "Sum", "Minimum", "Maximum"], horizontal=True)
        agg_key = {"Median":"median", "Average":"mean", "Minimum":"min", "Maximum":"max", "Sum":"sum"}[agg]
        if agg_key == "sum":
            st.caption("Sum adds each nonblank row once. Check that the field is additive and uses one unit.")
        s = d.groupby(group, dropna=False)[choice]
        values = s.sum(min_count=1) if agg_key == "sum" else s.agg(agg_key)
        return values, f"{agg} · {choice}"
    return d.groupby(group, dropna=False).size(), "Rows"


def render(ctx):
    a = D.current()
    meta, df = a["meta"], a["tables"]["records"]
    page = ctx["page"]
    numbers = [c for c,r in meta["types"].items() if r=="Number" and c not in meta["blocked"] and df[c].notna().any()]
    groups = [c for c,r in meta["types"].items() if r in ("Category","Identifier","Text") and c not in meta["blocked"] and df[c].notna().any()]
    dates = [c for c,r in meta["types"].items() if r=="Date" and df[c].notna().any()]
    descriptions = {"Executive Overview":"Each row counts once. Numeric summaries use available values in the source units.",
                    "Records":"Filter the cleaned table and export your selection.",
                    "Breakdown":"Compare groups or examine the distribution of one measure.",
                    "Review Flags":"Inspect possible quality issues. Flags are prompts for review.",
                    "Monthly Report":"Choose a date field and a measure to compare months."}
    C.page_header(page, descriptions[page])
    if page=="Executive Overview":
        C.kpi_row([{"label":k,"value":v} for k,v in [
            ("Records", f"{len(df):,}"), ("Fields", str(len(df.columns))), ("Numeric measures", str(len(numbers))),
            ("Complete cells", f"{df.notna().mean().mean():.1%}")]])
        metrics, flags = insurance_summary(df, meta)
        if metrics:
            C.section("Insurance measures", "Amounts use source units. Each median uses nonblank rows.")
            C.kpi_row(metrics)
            if any(m["label"] == "Loss ratio" for m in metrics):
                st.caption("Loss ratio assumes additive amounts for the same coverage periods, currency and accounting basis. Check for repeated totals.")
        for label, mask in flags.items():
            st.caption(f"{label}: {mask.sum():,} {'row' if mask.sum()==1 else 'rows'} · inspect in Review Flags")
        st.dataframe(profile(df, meta), width="stretch", hide_index=True)
        if groups:
            groups.sort(key=lambda c: meta["types"][c] != "Category")
            col = st.selectbox("Category or identifier", groups)
            top = df[col].value_counts().head(12).sort_values()
            bars(top.index, top.values, "Most frequent values · rows")
        elif numbers:
            histogram(df, numbers)
    elif page=="Records":
        col = st.selectbox("Search field", df.columns.tolist())
        query = st.text_input("Contains", placeholder="Type a value or part of an identifier")
        if query:
            df = df[df[col].astype("string").str.contains(query, regex=False, case=False, na=False)]
        if st.toggle("Rows with missing information"):
            df = df[df.isna().any(axis=1)]
        st.caption(f"{len(df):,} matching rows")
        st.dataframe(df, width="stretch", hide_index=True)
        download(df, "selection", "Save selection")
    elif page=="Breakdown":
        if groups or dates:
            col = st.selectbox("Group by", groups + dates)
            group = df[col].astype("string").fillna("(Missing)")
            result, label = summarize(df, group, numbers)
            result = result.sort_values(ascending=False)
            top = result.dropna().head(15).sort_values()
            if len(top):
                bars(top.index, top.values, "Top groups · "+label)
            table = result.rename_axis("Group").reset_index(name=label)
            st.dataframe(table, hide_index=True, width="stretch")
            download(table, "breakdown", "Save comparison")
        if numbers:
            histogram(df, numbers)
        elif not (groups or dates):
            st.info("No comparable fields were found.")
    elif page=="Review Flags":
        _, flags = insurance_summary(df, meta)
        options = [*flags, "Incomplete rows", "Exact repeats"]
        if numbers:
            options.append("Numeric outliers")
        flag = st.radio("Review", options, horizontal=True)
        if flag in flags:
            mask = flags[flag]
        elif flag=="Incomplete rows":
            mask = df.isna().any(axis=1)
        elif flag=="Exact repeats":
            mask = df.duplicated(keep=False)
        else:
            col = st.selectbox("Measure to check", numbers)
            s = df[col]
            if s.count()<4:
                st.info("At least four numeric observations are needed.")
                return
            q1, q3 = s.quantile([.25,.75])
            spread = 1.5 * (q3-q1)
            mask = (s<q1-spread) | (s>q3+spread)
            st.caption(f"Outside the 1.5 × IQR range: {q1-spread:,.2f} to {q3+spread:,.2f}.")
        st.write(f"**{mask.sum():,}** of {len(df):,} rows flagged")
        if mask.any():
            st.dataframe(df[mask], hide_index=True, width="stretch")
            download(df[mask], "review", "Save flagged rows")
    elif dates:
        col = st.selectbox("Date field", dates)
        valid = df.dropna(subset=[col])
        st.caption(f"{len(valid):,} dated rows · {len(df)-len(valid):,} undated rows excluded")
        result, label = summarize(valid, valid[col].dt.strftime("%Y-%m"), numbers)
        fig = go.Figure(go.Bar(x=result.index, y=result.values, marker_color="#365ce7"))
        C.style_fig(fig, title=label+" by month")
        C.show_fig(fig)
        table = result.rename_axis("Month").reset_index(name=label)
        st.dataframe(table, hide_index=True, width="stretch")
        download(table, "monthly", "Save monthly report")
    else:
        st.info("No usable dates were found.")


def histogram(df, numbers):
    col = st.selectbox("Distribution", numbers)
    fig = go.Figure(go.Histogram(x=df[col].dropna(), marker_color="#008f91"))
    C.style_fig(fig, title="Frequency distribution")
    C.show_fig(fig, key="distribution")
