"""Complaint views and shared input quality report."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dashboard import components as C, data as D
from src.complaints import monthly, summarize

PLUM, CLAY = "#385CE7", "#F07348"


def quality(meta):
    q = meta.get("quality")
    if not q:
        return
    C.kpi_row([{"label": label, "value": f"{q[key]:,}"} for label, key in
               [("Source rows", "input_rows"), ("Duplicates removed", "duplicates"),
                ("Invalid rows excluded", "excluded"), ("Clean rows", "clean_rows")]])
    fields = pd.Series(q["missing"], name="Missing").sort_values(ascending=False).rename_axis("Source column").reset_index()
    fields["Missing (%)"] = (fields.Missing * 100 / q["input_rows"]).round(2)
    if meta.get("types"):
        fields["Type"] = fields["Source column"].map(meta["types"])
        fields["Invalid"] = fields["Source column"].map(meta["invalid"])
    st.dataframe(fields, hide_index=True, width="stretch", height=min(360, 38 + len(fields)*35))
    for key, value in q.items():
        if key not in ("input_rows", "clean_rows", "duplicates", "excluded", "missing") and value:
            st.write(f"{key}: {value:,}")
    if meta.get("kind") == "complaints":
        st.caption("Missing categories appear as Unspecified. Missing closure dates and recovery amounts stay blank. Only closed files with valid dates contribute to resolution time.")
    for warning in meta.get("warnings", []):
        st.text(warning)
    filename = {"general":"records", "complaints":"complaints", "medical":"claims"}[meta["kind"]]
    for filename, title in [(filename, "Download cleaned data"),
                            ("excluded", "Download excluded row numbers and reasons")]:
        table = D.current()["tables"].get(filename)
        if table is not None and not table.empty:
            C.download(title, table.to_csv(index=False), f"{filename}.csv", key=f"clean_{filename}")


def chart(fig, title, key, height=310):
    C.style_fig(fig, height=height, title=title, top=50, legend=len(fig.data)>1)
    C.show_fig(fig, key=key)


def ranking(d, column, title):
    counts = d.groupby(column)["File No."].nunique().nlargest(10).sort_values()
    labels = [D.short_feature(str(x), 30) for x in counts.index]
    fig = go.Figure(go.Bar(x=counts.values, y=list(range(len(counts))), orientation="h", marker_color=PLUM,
                           customdata=counts.index, hovertemplate="%{customdata}: %{x:,} files<extra></extra>"))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(labels))), ticktext=labels)
    chart(fig, title, column, max(210, len(counts)*27+85))


def render(ctx):
    page = ctx["page"]
    meta = D.active_meta()
    if page == "Data Quality":
        C.page_header(page, "Source completeness and cleaning results before analysis.")
        quality(meta)
        return
    d = D.current()["tables"]["complaints"]
    C.page_header(page, "Complaint files by opening date." + (" Recovery is counted once per file and company, in source currency." if meta["has_recovery"] else ""))
    c1, c2 = st.columns(2)
    company = c1.selectbox("Company", [None, *sorted(d.Company.unique())], format_func=lambda x: x or "All companies", key="case_company")
    year = c2.selectbox("Opening year", [None, *sorted(d.Opened.dt.year.unique().tolist())], format_func=lambda x: str(x or "All years"), key="case_year")
    if company:
        d = d[d.Company == company]
    if year:
        d = d[d.Opened.dt.year == year]
    if d.empty:
        st.info("No complaint files match these filters.")
        return
    if page == "Complaint Register":
        search = st.text_input("Find a file number", key="case_search")
        statuses = st.multiselect("Status", sorted(d.Status.unique()), key="case_status")
        if search:
            d = d[d["File No."].str.contains(search.strip(), regex=False, case=False)]
        if statuses:
            d = d[d.Status.isin(statuses)]
        if d.empty:
            st.info("No files match the search.")
            return
    files, pairs = summarize(d)
    closed = files.Status.eq("Closed")
    days = files["Days to close"].dropna()
    amount = pairs.Recovery.sum(min_count=1)
    metrics = [{"label": "Complaint files", "value": f"{len(files):,}", "sub": f"{d.Company.nunique():,} companies"}]
    known = files.Status.ne("Unspecified")
    if known.any():
        metrics.append({"label":"Closed", "value":f"{closed[known].mean():.1%}", "sub":f"{closed.sum():,} of {known.sum():,} known statuses"})
    if len(days):
        metrics.append({"label":"Median time to close", "value":f"{days.median():g} days"})
    if pd.notna(amount):
        metrics.append({"label":"Recorded recovery", "value":f"{amount:,.2f}"})
    C.kpi_row(metrics)
    if page in ("Executive Overview", "Monthly Report"):
        m = monthly(d)
        fig = go.Figure(go.Bar(x=m.Opened, y=m.Files, name="Opened", marker_color=PLUM))
        fig.add_scatter(x=m.Opened, y=m.Closed, name="Of those, closed", line=dict(color=CLAY, width=2))
        chart(fig, "Files by opening month", "case_trend")
        if page == "Monthly Report":
            if "Recovery" in m:
                chart(go.Figure(go.Bar(x=m.Opened, y=m.Recovery, marker_color=CLAY)), "Recovery by opening month", "case_amount")
            st.dataframe(m, hide_index=True, width="stretch")
            C.download("Download monthly report", m.to_csv(index=False), "monthly_complaints.csv")
        else:
            left, right = st.columns(2)
            with left:
                if d.Reason.ne("Unspecified").any():
                    ranking(d, "Reason", "Files by reason")
            with right:
                if d.Coverage.ne("Unspecified").any():
                    ranking(d, "Coverage", "Files by coverage")
    elif page in ("Companies & Recoveries", "Companies"):
        table = pairs.groupby("Company").agg(Files=("File No.", "size"), Closed=("Status", lambda s: s.eq("Closed").sum()),
                                              Recovery=("Recovery", lambda s: s.sum(min_count=1))).sort_values("Recovery", ascending=False)
        if pd.isna(amount):
            table = table.drop(columns="Recovery").sort_values("Files", ascending=False)
        ranking(d, "Company", "Companies with the most files")
        st.dataframe(table, width="stretch")
        C.download("Download company totals", table.to_csv(), "companies.csv")
    elif page == "Reasons & Outcomes":
        st.caption("One file can have several reasons or outcomes. Each category counts a file once.")
        for key in ("Reason", "SubReason", "Disposition", "Conclusion", "Status"):
            if d[key].ne("Unspecified").any():
                ranking(d, key, f"Files by {key.lower()}")
        if len(days):
            chart(go.Figure(go.Histogram(x=days, marker_color=CLAY)), "Days to close · completed files", "case_days")
    else:
        st.caption(f"{d['File No.'].nunique():,} files · {len(d):,} detail rows. Repeated file/company rows can show the same recovery.")
        st.dataframe(d, hide_index=True, width="stretch")
        C.download("Download filtered details", d.to_csv(index=False), "complaint_details.csv")
