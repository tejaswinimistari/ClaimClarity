"""Prepare the current upload and keep only the selected analysis."""
from io import BytesIO
import json
import pandas as pd
import streamlit as st
from dashboard import components as C
from src import analysis as A
from src.ingest import IngestError


def _type_label(s: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(s):
        return "Number"
    sample = s.dropna().astype(str).head(300)
    if sample.empty:
        return "Empty"
    try:
        dates = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        dates = pd.to_datetime(sample, errors="coerce")
    if dates.notna().mean() > .9:
        return "Date-like"
    if pd.to_numeric(sample, errors="coerce").notna().mean() > .9:
        return "Number-like"
    return "Text"


def _profile(df: pd.DataFrame) -> pd.DataFrame:
    """Quick column evaluation: type, coverage, distinct values and examples."""
    rows = []
    for col in df.columns:
        s = df[col]
        entry = {"Column": str(col), "Looks like": _type_label(s),
                 "Filled": int(s.notna().sum()), "Distinct": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            entry["Values"] = f"{s.min():g} to {s.max():g}"
        else:
            vals = s.dropna().astype(str).unique()[:3]
            entry["Values"] = ", ".join(v[:22] for v in vals)
        rows.append(entry)
    return pd.DataFrame(rows)


def _reason(mode: str) -> str:
    if mode == A.CASES:
        return "Company, file number, opened date or status fields were recognised."
    if mode == A.MEDICAL:
        return "Patient, hospital, procedure, amount and admission or submission date fields were recognised."
    return ("No complaint or medical signature matched, so rows are explored as a flexible table. "
            "Nothing is scored as a medical claim.")


def render(ctx):
    C.page_header("Upload data", "Choose one export, matching batches, or medical claims with supporting tables.")
    files = st.file_uploader("CSV, TSV, TXT, Excel (.xlsx), JSON, JSONL or Parquet",
                             type=["csv","tsv","txt","xlsx","json","jsonl","ndjson","parquet"],
                             accept_multiple_files=True, key="up_files")
    if not files:
        st.caption("No saved uploads. Choose a file to start.")
        return
    source = [(f.name, f.getvalue()) for f in files]
    token = "_".join(str(f.file_id) for f in files)
    try:
        sheet = None
        if len(files)==1 and files[0].name.lower().endswith(".xlsx"):
            with pd.ExcelFile(BytesIO(source[0][1]), engine="openpyxl") as workbook:
                sheet = st.selectbox("Sheet", workbook.sheet_names, key=f"sheet_{token}")
            token += str(sheet)
        elif any(f.name.lower().endswith(".xlsx") for f in files):
            st.caption("Multiple workbooks: only the first sheet of each is read.")
        frames = A.read_files(source, sheet)
        first = frames[0][1]
        choices = [A.GENERAL, A.CASES, A.MEDICAL]
        suggestion = A.suggest(first)
        if len(frames)>1 and any(A.suggest(d)==A.MEDICAL for _,d in frames):
            suggestion = A.MEDICAL

        check_tab, run_tab = st.tabs(["1 · Check the data", "2 · Confirm the analysis"])
        with check_tab:
            repeats = int(first.duplicated().sum())
            line = f"{len(first):,} rows · {len(first.columns)} columns · {repeats:,} exact repeats"
            currencies = A.currencies(first)
            if currencies:
                line += " · currencies: " + ", ".join(sorted(currencies))
            st.caption(line)
            st.dataframe(_profile(first), hide_index=True, width="stretch")
            st.info(f"Suggested analysis: **{suggestion}**. {_reason(suggestion)} "
                    "It is already selected in the next tab; change it only if this check says otherwise.")
            with st.expander("First rows"):
                st.dataframe(first.head(30), hide_index=True, width="stretch")

        with run_tab:
            mode = st.selectbox("Analysis mode", choices, index=choices.index(suggestion), key="mode_"+token)
            options = {}
            if mode == A.GENERAL:
                st.caption("Counts and comparisons use the rows in your file. Keep repeats if two identical rows can be separate transactions.")
                options["deduplicate"] = st.checkbox("Remove exact repeated rows after trimming", key="dedup_"+token)
                options["dayfirst"] = st.radio("Ambiguous dates", ["Day first", "Month first"], horizontal=True,
                                                key="order_"+token) == "Day first"
                with st.expander("Adjust column types"):
                    fields = st.multiselect("Fields to override", list(first), key="fields_"+token)
                    options["types"] = {col: st.selectbox(col, A.TYPES, key=f"type_{token}_{i}_{col}") for i,col in enumerate(fields)}
            elif mode == A.MEDICAL:
                st.caption("For INR inpatient claims with patient, hospital, doctor, procedure, amount and admission or submission date. At least 20 clean claims are required.")
                with st.expander("Medical column mapping"):
                    st.code('{"claims":{"claim_amount":"Invoice INR","admission_date":"Service start"}}', language="json")
                    overrides = json.loads(st.text_area("Mapping JSON", "{}", key="mapping_"+token))
                    if not isinstance(overrides, dict) or any(not isinstance(x,dict) for x in overrides.values()):
                        raise IngestError("Use a JSON object with a table name and field mappings.")
                    options["overrides"] = overrides
            else:
                st.caption("File number, company, opened date and status identify complaint records. Use ISO or month-first dates. Recovery counts once per file and company.")
            payload = A.prepare(source, frames=frames, mode=mode, **options)
            meta = payload["meta"]
            q = meta["quality"]
            st.markdown(f"**Cleaning preview** · {q['input_rows']:,} source rows → {q['clean_rows']:,} retained · "
                        f"{q['duplicates']:,} repeats removed · {q['excluded']:,} excluded")
            for warning in meta.get("warnings", []):
                st.text(warning)
            if q.get("Unparseable values left blank"):
                st.warning(f"{q['Unparseable values left blank']:,} unparseable values will be blank. Check column types before continuing.")
            df = payload["tables"][{"general":"records","complaints":"complaints","medical":"claims"}[meta["kind"]]]
            st.dataframe(df.head(12), hide_index=True, width="stretch", height=min(288, 40+len(df)*35))
            with st.expander("Detected fields"):
                if meta.get("types"):
                    st.dataframe(pd.DataFrame({"Column":list(meta["types"]), "Type":list(meta["types"].values()),
                                              "Invalid":list(meta["invalid"].values())}), hide_index=True)
                    if meta["insurance"]:
                        st.json(meta["insurance"])
                elif meta.get("columns_mapped"):
                    st.json(meta["columns_mapped"])
                else:
                    st.write(list(df))
            if st.button("Analyze data", type="primary", key="up_run", icon=":material/arrow_forward:", icon_position="right"):
                with st.spinner("Analyzing cleaned records…"):
                    result = A.analyze(payload)
                st.session_state.clear()
                st.session_state.analysis = result
                st.session_state.page = "Data Quality"
                st.rerun()
    except json.JSONDecodeError:
        st.error("Check the mapping JSON. Use double quotes around table, field and column names.")
    except IngestError as exc:
        st.error(str(exc))
    except Exception:
        st.error("Unable to process this file. Check the format, date order and column types, or try a flat UTF-8 CSV in Flexible table mode.")
