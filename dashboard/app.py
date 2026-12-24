"""ClaimClarity · upload-first insurance analytics."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from dashboard import components as C, data as D
from dashboard.views import cases, duplicates, explore, model_perf, monthly, overview, procedures, providers, upload, whatif, worklist

st.set_page_config(page_title="ClaimClarity · Insurance analytics", page_icon=C.asset_uri("clarity.svg"),
                   layout="wide", initial_sidebar_state="expanded")
C.inject_css()

HOME, GUIDE, UPLOAD = "Homepage", "Guide to the Website", "Upload Data"
START = [GUIDE, UPLOAD, "Data Quality", "Executive Overview"]
END = ["Downloads"]
MEDICAL = ["Audit Worklist", "Providers & Ring Signals", "Duplicate Detection", "Procedure Benchmarking",
           "What-If Simulator", "Model Performance", "Monthly Report"]
COMPLAINTS = ["Complaint Register", "Companies & Recoveries", "Reasons & Outcomes", "Monthly Report"]
FLEX = ["Records", "Breakdown", "Review Flags", "Monthly Report"]
CARDS = {
    GUIDE: ("explore", "Learn the workflow and read each chart."),
    UPLOAD: ("upload_file", "Choose a file and check its fields."),
    "Data Quality": ("fact_check", "Review blanks, repeats and exclusions."),
    "Executive Overview": ("space_dashboard", "See key figures and distributions."),
    "Records": ("table_rows", "Search, filter and inspect individual rows."),
    "Breakdown": ("donut_large", "Compare categories and numeric fields."),
    "Review Flags": ("rule", "Find repeated rows and unusual values."),
    "Monthly Report": ("calendar_month", "Track changes over time by month."),
    "Downloads": ("download", "Save cleaned data and reports."),
    "Complaint Register": ("table_rows", "Find files by number, year or status."),
    "Companies & Recoveries": ("apartment", "Compare insurers and recorded recoveries."),
    "Companies": ("apartment", "Compare file counts and closures by insurer."),
    "Reasons & Outcomes": ("donut_large", "Explore issues, decisions and closure time."),
    "Audit Worklist": ("assignment", "Review ranked claims and risk drivers."),
    "Providers & Ring Signals": ("hub", "Check hospital and doctor patterns."),
    "Duplicate Detection": ("difference", "Inspect possible repeat submissions."),
    "Procedure Benchmarking": ("monitoring", "Compare billed costs with benchmarks."),
    "What-If Simulator": ("tune", "Test audit budgets and potential savings."),
    "Model Performance": ("query_stats", "Inspect model drivers and validation."),
}
MEDICAL_VIEWS = {"Executive Overview": overview.render, "Audit Worklist": worklist.render,
                 "What-If Simulator": whatif.render, "Providers & Ring Signals": providers.render,
                 "Duplicate Detection": duplicates.render, "Procedure Benchmarking": procedures.render,
                 "Model Performance": model_perf.render, "Monthly Report": monthly.render}


def _has_dataset() -> bool:
    return bool(st.session_state.get("analysis"))


def navigate(page):
    if page == UPLOAD and _has_dataset():
        st.session_state.pending = "upload"
        return
    st.session_state.page = page


def clear():
    if _has_dataset():
        st.session_state.pending = "clear"
        return
    st.session_state.clear()


@st.dialog("Discard the current dataset?")
def confirm_discard():
    pending = st.session_state.get("pending")
    if pending == "upload":
        st.warning("Open Upload Data? The current analysis will be deleted and a fresh upload session will start.")
    else:
        st.warning("The current analysis will be deleted. Download any files you need first.")
    if st.button("Continue", type="primary", key="discard_yes", width="stretch"):
        st.session_state.pop("pending", None)
        st.session_state.clear()
        st.session_state.page = UPLOAD if pending == "upload" else HOME
        st.rerun()
    if st.button("Cancel", key="discard_no", width="stretch"):
        st.session_state.pop("pending", None)
        st.rerun()


def guide():
    C.page_header(GUIDE, "Use the cards or the left menu. Select ClaimClarity at the top of the menu to return home; your analysis stays open.")
    for title, detail in [
        ("01   Choose your data", "Open **Upload Data** and select a file."),
        ("02   Check before analyzing", "The **Check the data** tab shows each column's type, filled values and examples, plus the suggested analysis. Confirm the mode and mapping, then analyze."),
        ("03   Review cleaning", "**Data Quality** shows missing values, repeats and excluded rows. If a mapping looks wrong, start a new upload."),
        ("04   Explore results", "Use **Executive Overview** for the summary, **Records** to search, **Breakdown** to compare and **Review Flags** for outliers."),
        ("05   Use specialist pages", "Complaint and medical files unlock their own pages, such as the audit queue, provider signals and savings simulator."),
        ("06   Download or clear", "Download exports before leaving. The homepage keeps this analysis; a refresh or **Clear session** discards it."),
    ]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(detail)
    with st.expander("How medical claim reviews work"):
        st.markdown("""
1. **Check the bill.** Compare the procedure cost with its benchmark and review the length of stay.
2. **Check for repeats.** Same patient, hospital and procedure within three days with a similar bill can be a resubmission.
3. **Review the evidence.** Open **Audit Worklist**, try **Top 500** or **Over 10 days**, and read the SHAP drivers.
4. **Look for patterns.** **Providers & Ring Signals** and **Procedure Benchmarking** show repeated behaviour.
5. **Plan the budget.** **What-If Simulator** compares expected recovery with audit cost.
        """)
    with st.expander("How to read the results"):
        st.markdown("""
- **Bars and trends:** Hover for the value. A month with no rows can be absent. A count of records may exceed the number of distinct policies.
- **Insurance measures:** The loss ratio divides total incurred losses by total earned premium across comparable rows. A ratio of 80% means 80 units of losses per 100 units earned, before expenses.
- **Complaints:** Closure rate uses files with a known status. Resolution time is the median days for closed files with valid dates.
- **Medical risk:** Critical is the highest-ranked 2%, followed by High at 6%. Check the claim evidence and SHAP drivers. A flag alone cannot establish fraud.
- **Savings:** Exposure uses the largest applicable rule per claim. Multiply by the confirmation and recovery rates in the sidebar. Actual savings depend on the audit.
        """)
    st.button("Start a new upload", icon=":material/upload_file:", key="guide_upload", on_click=navigate, args=(UPLOAD,), type="primary")


def button(label, index, home):
    icon, text = CARDS[label]
    if kind and label == UPLOAD:
        text = "Clear current results and choose a new file."
    key = ("tile_" if home else "side_") + str(index)
    caption = f"**{label}**  \n{text}" if home else label
    st.button(caption, key=key, icon=f":material/{icon}:", width="stretch",
              on_click=navigate, args=(label,), type="primary" if not home and label == page else "secondary",
              help=text if not home and kind and label == UPLOAD else None)


meta = D.active_meta()
kind = meta.get("kind")
middle = {"medical":MEDICAL, "complaints":COMPLAINTS}.get(kind, FLEX)
if kind == "complaints" and not meta["has_recovery"]:
    middle = ["Companies" if x=="Companies & Recoveries" else x for x in middle]
if kind == "general" and not meta["date_field"]:
    middle = [x for x in middle if x != "Monthly Report"]
pages = START + middle + END
page = st.session_state.get("page", HOME)
if page not in pages:
    page = HOME
if st.session_state.get("pending"):
    confirm_discard()
if page != UPLOAD:
    # Streamlit 1.69 otherwise keeps uploader bytes until the browser disconnects.
    # Only the cleaned result is needed after leaving the upload form.
    run = get_script_run_ctx()
    if run is not None:
        run.uploaded_file_mgr.remove_session_files(run.session_id)

if page == HOME:
    C.home_header(meta)
    with st.container(key="workspace"):
        for start in range(0, len(pages), 3):
            for i, col in enumerate(st.columns(3, gap="small")):
                if start + i < len(pages):
                    with col:
                        button(pages[start+i], start+i, True)
    if kind:
        st.button("Clear session", key="home_clear", on_click=clear, icon=":material/delete_outline:")
else:
    with st.sidebar:
        st.button("**Claim**Clarity", key="brand_home", help="Return to homepage", width="stretch",
                  on_click=navigate, args=(HOME,))
        for i, label in enumerate(pages, start=1):
            button(label, i, False)
        if kind:
            st.divider()
            st.text(meta["name"])
            st.button("Clear session", key="clear", on_click=clear, icon=":material/delete_outline:", width="stretch")
        if kind == "medical":
            with st.expander("Savings assumptions"):
                st.slider("Leakage confirmation rate", .30, 1., .70, .05, key="confirm_rate")
                st.slider("Recovery rate on confirmed leakage", .30, 1., .80, .05, key="recovery_rate")
    ctx = {"page":page, "confirm":st.session_state.get("confirm_rate", .70), "recovery":st.session_state.get("recovery_rate", .80)}
    if page == GUIDE:
        guide()
    elif page == UPLOAD:
        upload.render(ctx)
    elif not kind:
        C.page_header(page, CARDS[page][1])
        st.info("Upload a file to use this page. The available tools depend on your columns.")
        st.button("Upload data", type="primary", key="empty_upload", on_click=navigate, args=(UPLOAD,))
    elif page == "Data Quality":
        cases.render(ctx)
        st.button("Open overview", key="to_overview", type="primary", on_click=navigate, args=("Executive Overview",))
    elif page == "Downloads":
        explore.downloads()
    elif kind == "complaints":
        cases.render(ctx)
    elif kind == "medical":
        MEDICAL_VIEWS[page](ctx)
    else:
        explore.render(ctx)
