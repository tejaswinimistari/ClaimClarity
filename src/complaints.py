"""Insurance complaint exports: retain detail, count files, and reconcile company recoveries."""
import sqlite3
import pandas as pd

FIELDS = ["Company", "File No.", "Opened", "Closed", "Coverage", "SubCoverage",
          "Reason", "SubReason", "Disposition", "Conclusion", "Recovery", "Status"]


def columns(df):
    from src.ingest import _norm
    lookup = {_norm(c): c for c in df.columns}
    aliases = {"File No.": ["complaintid", "casenumber", "caseid", "filenumber", "complaintnumber"],
               "Company": ["insurer", "companyname", "insurancecompany", "insurername"],
               "Opened": ["openeddate", "dateopened", "complaintdate", "datereceived", "receiveddate", "opendate"],
               "Closed": ["closeddate", "dateclosed", "closedon", "resolutiondate", "resolveddate"],
               "Status": ["casestatus", "complaintstatus"], "Recovery": ["recoveryamount", "amountrecovered"],
               "Conclusion": ["outcome"], "Reason": ["complaintreason"]}
    return {name: next(lookup[k] for k in [_norm(name), *aliases.get(name, [])] if k in lookup)
            for name in FIELDS if any(k in lookup for k in [_norm(name), *aliases.get(name, [])])}


def matches(df):
    return {"File No.", "Opened", "Company", "Status"} <= columns(df).keys()


def prepare(loaded, name, company):
    from src.ingest import _clean_str, _to_num, IngestError
    raw = loaded.frames["complaints"]
    mapping = columns(raw)
    d = pd.DataFrame({k: _clean_str(raw[v]) for k, v in mapping.items()}).reindex(columns=FIELDS)
    missing = {v: int(d[k].isna().sum()) for k,v in mapping.items()}
    dates = d.Opened.dropna().str.extract(r"^(\d{1,2})[/-](\d{1,2})[/-]\d{4}$").astype(float)
    dayfirst = bool((dates[0] > 12).any() and not (dates[1] > 12).any())
    for col in ("Opened", "Closed"):
        s = d[col].astype("string")
        iso = s.str.match(r"^\d{4}-", na=False)
        d[col] = pd.to_datetime(s.where(~iso), errors="coerce", format="mixed", dayfirst=dayfirst).fillna(
            pd.to_datetime(s.where(iso), errors="coerce", format="mixed")).dt.normalize()
    amount = _to_num(d.Recovery)
    invalid = int((d.Recovery.notna() & (amount.isna() | amount.lt(0))).sum())
    d["Recovery"] = amount.where(amount >= 0).round(2)
    rejected = d["File No."].isna() | d.Opened.isna()
    issues = pd.DataFrame({"Input row": d.index[rejected] + 2,
                           "Reason": "Missing file number or invalid opening date"})
    d = d.loc[~rejected].copy()
    if d.empty:
        raise IngestError("No complaint has both a file number and a valid opening date.")
    bad_end = d.Closed < d.Opened
    d.loc[bad_end, "Closed"] = pd.NaT
    for key in FIELDS:
        if key not in ("Recovery", "Opened", "Closed"):
            d[key] = d[key].fillna("Unspecified")
    d["Status"] = d.Status.str.replace(r"(?i)^(closed|resolved)$", "Closed", regex=True)
    if d.groupby("File No.")[["Status", "Opened"]].nunique().gt(1).any().any():
        raise IngestError("A file has several statuses or opening dates. Choose Flexible table to explore individual events.")
    dup = int(d.duplicated().sum())
    d = d.drop_duplicates().reset_index(drop=True)
    key = ["File No.", "Company"]
    groups = d.groupby(key, sort=False)
    conflicts = groups.Recovery.transform("nunique").gt(1)
    d["Recovery conflict"] = conflicts
    # One file may describe several issues. A repeated amount belongs to the file/company.
    d["Recovery"] = groups.Recovery.transform("first").mask(conflicts)
    d["Days to close"] = (d.Closed - d.Opened).dt.days.where(d.Status.eq("Closed")).astype("Int64")
    quality = {"input_rows": len(raw), "clean_rows": len(d), "duplicates": dup,
               "excluded": len(issues), "missing": missing,
               "Invalid recovery values": invalid, "Closing date before opening": int(bad_end.sum()),
               "Conflicting file/company recoveries excluded": len(d.loc[conflicts, key].drop_duplicates()),
               "Missing recovery pairs": len(d.loc[d.Recovery.isna(), key].drop_duplicates())}
    meta = {"name": name.strip() or "Insurance complaints", "company": company.strip(),
            "kind": "complaints", "source_type": "upload", "label_mode": "n/a",
            "n_files": int(d["File No."].nunique()), "n_companies": int(d.Company.nunique()),
            "period": [d.Opened.min().date().isoformat(), d.Opened.max().date().isoformat()],
            "quality": quality, "uploaded_files": loaded.files_info, "columns_mapped": mapping,
            "has_recovery": bool(d.Recovery.notna().any()), "warnings": []}
    return {"tables": {"complaints": d, "excluded": issues}, "meta": meta}


def summarize(d):
    pairs = d.drop_duplicates(["File No.", "Company"])
    files = d.drop_duplicates("File No.")
    return files, pairs


def monthly(d):
    files, pairs = summarize(d)
    by_month = files.groupby(files.Opened.dt.to_period("M"))
    out = by_month.size().to_frame("Files")
    out["Closed"] = files.Status.eq("Closed").groupby(files.Opened.dt.to_period("M")).sum()
    if pairs.Recovery.notna().any():
        out["Recovery"] = pairs.Recovery.groupby(pairs.Opened.dt.to_period("M")).sum(min_count=1)
    out.index = out.index.astype(str)
    return out.rename_axis("Opened").reset_index()


def build_outputs():
    from src.config import RAW_DIR, PROCESSED_DIR, POWERBI_DIR, REPORTS_DIR, DB_PATH, ensure_dirs
    ensure_dirs()
    d = pd.read_csv(RAW_DIR / "complaints.csv", dtype={"File No.": str}, parse_dates=["Opened", "Closed"])
    files, pairs = summarize(d)
    tables = {"ComplaintDetails": d.drop(columns="Recovery"), "Files": files[["File No.", "Opened", "Closed", "Status", "Days to close"]],
              "CompanyRecoveries": pairs[["File No.", "Company", "Recovery", "Recovery conflict"]],
              "Monthly": monthly(d)}
    d.to_parquet(PROCESSED_DIR / "complaints.parquet", index=False)
    with sqlite3.connect(DB_PATH) as conn:
        for key, frame in tables.items():
            frame.to_sql(key, conn, if_exists="replace", index=False)
            frame.to_csv(POWERBI_DIR / f"{key}.csv", index=False)
    tables["Monthly"].to_csv(REPORTS_DIR / "monthly_complaints.csv", index=False)
    print(f"Analyzed {len(files):,} complaint files across {len(pairs):,} file/company pairs.")
