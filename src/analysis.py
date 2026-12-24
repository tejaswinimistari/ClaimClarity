"""Upload routing and session-scoped analysis. No shared workspace or dataset registry."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from src import complaints, ingest
from src.config import BASE_DIR
from src.ingest import IngestError, _clean_str, _norm

GENERAL = "Flexible table"
MEDICAL = "Medical claims · INR"
CASES = "Insurance complaints"
TYPES = ["Auto", "Identifier", "Category", "Number", "Date", "Text"]
ID_END = re.compile(r"(?:^|[\W_])(id|no|number|code|ref|zip|pin|phone|mobile|postcode|account|reference|serial|vin|pan|ssn|aadhaar)$", re.I)
DATE_NAME = re.compile(r"date|timestamp|^opened$|^closed$|^dob$|^inception$|expiry|^month$|^effective$|^renewal$|^period$", re.I)
MONEY = re.compile(r"premium|amount|payment|payout|revenue|recovery|reserve|suminsured|assured|deductible|cost|charge|loss|balance|commission|salary|value|price", re.I)
UNIT_FIELDS = {"currency", "currencycode", "ccy", "isocurrency", "claimcurrency", "billingcurrency", "policycurrency"}


def currencies(df):
    return {v for c in df if _norm(c) in UNIT_FIELDS
            for v in _clean_str(df[c]).dropna().str.upper().unique()}


def insurance_fields(roles):
    """Match only unambiguous roles. Preserve source grain for all calculations."""
    matches = {}
    for label, pattern, role in [
        ("Policies", r"policy(id|no|num|number|ref|reference)|policynbr", "Identifier"),
        ("Claims", r"claim(id|no|num|number|ref|reference)|claimnbr", "Identifier"),
        ("Members", r"(customer|member|insured|policyholder|client)(id|no|num|number)", "Identifier"),
        ("Earned premium", r"(net|gross)?earnedpremium(amount)?", "Number"),
        ("Incurred losses", r"(net|gross)?(incurred(loss(es)?|claims?)|claimsincurred)(amount)?", "Number"),
        ("Premium", r"(written|annual|gross|net|total)?premium(amount)?", "Number"),
        ("Billed", r"(claimed|billed|claim|requested)amount|amountclaimed", "Number"),
        ("Paid", r"(paid|settled|settlement|claimpaid)amount|amountpaid", "Number"),
        ("Start", r"(policy|coverage|cover)?(start|effective|inception)(date)?", "Date"),
        ("End", r"(policy|coverage|cover)?(end|expiry|expiration)(date)?", "Date"),
    ]:
        fields = [c for c,t in roles.items() if t == role and re.fullmatch(pattern, _norm(c))]
        if len(fields) == 1:
            matches[label] = fields[0]
    return matches


def insurance_summary(df, meta):
    fields = meta["insurance"]
    metrics, flags = [], {}
    for name in ("Policies","Claims","Members"):
        if name in fields:
            ids = df[fields[name]].dropna()
            if len(ids):
                metrics.append({"label":name, "value":f"{ids.nunique():,}", "sub":"Distinct identifiers"})
    if {"Start","End"} <= fields.keys():
        flags["End before start"] = df[fields["End"]] < df[fields["Start"]]
    for name in ("Premium", "Earned premium", "Paid"):
        if name in fields:
            amounts = df[fields[name]].dropna()
            if len(amounts):
                metrics.append({"label":f"Median {name.lower()}", "value":f"{amounts.median():,.2f}", "sub":f"{len(amounts):,} recorded rows"})
    def comparable(a,b):
        if not {a,b} <= fields.keys():
            return False
        x,y = fields[a], fields[b]
        return (meta["units"][x] == meta["units"][y] and "%" not in meta["units"][x]
                and all(_norm(x).startswith(k) == _norm(y).startswith(k) for k in ("net","gross")))
    if comparable("Billed","Paid"):
        flags["Payment above billed amount"] = df[fields["Paid"]] > df[fields["Billed"]]
    if comparable("Earned premium","Incurred losses"):
        pair = df[[fields["Earned premium"], fields["Incurred losses"]]].dropna()
        earned, losses = pair.sum()
        if earned > 0 and len(pair)==len(df):
            metrics.append({"label":"Loss ratio", "value":f"{losses/earned:.1%}", "sub":"Incurred losses ÷ earned premium"})
    return metrics, flags


def read_files(files, sheet=None):
    frames = []
    for filename, data in files:
        try:
            if filename.lower().endswith(".xlsx"):
                df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0,
                                   dtype="string", keep_default_na=False, engine="openpyxl")
            elif filename.lower().endswith((".json", ".jsonl", ".ndjson")):
                text = data.decode("utf-8-sig")
                records = json.loads(text) if text.lstrip().startswith("[") else [json.loads(s) for s in text.splitlines() if s.strip()]
                df = pd.json_normalize(records)
            elif filename.lower().endswith(".parquet"):
                df = pd.read_parquet(io.BytesIO(data))
            else:
                df = ingest.read_table(filename, data)
            if df.empty:
                raise IngestError("No records found. Choose a table with a header and at least one row.")
            df.columns = [" ".join(str(c).split()) or f"Column {i+1}" for i,c in enumerate(df)]
            if not df.columns.is_unique:
                raise IngestError("Column names overlap after trimming spaces. Give each field a unique name.")
            frames.append((filename, df.reset_index(drop=True)))
        except IngestError:
            raise
        except Exception as exc:
            raise IngestError("Could not read this file. Check the file type, header and column layout.") from exc
    if not frames:
        raise IngestError("Choose a file to analyze.")
    return frames


def suggest(df):
    if complaints.matches(df) and not ("Recovery" in complaints.columns(df) and len(currencies(df)) > 1):
        return CASES
    keys = {_norm(c) for c in df}
    def has(*fields):
        return any(_norm(alias) in keys for f in fields for alias in ingest.ALIASES[f])
    if (len(df) >= ingest.MIN_CLAIMS and not (currencies(df) - {"INR","₹","RS","RUPEES"})
            and has("claim_amount") and has("admission_date", "claim_submitted_date")
            and has("hospital_id", "hospital_name") and has("procedure_code", "procedure_name")
            and has("patient_id") and has("doctor_id", "doctor_name")):
        return MEDICAL
    return GENERAL


def as_number(s):
    text = s.str.replace(r"^\((.+)\)$", r"-\1", regex=True)
    text = text.str.replace(r"(?i)^(?:INR|USD|EUR|GBP|rs\.?|[$₹€£])\s*", "", regex=True)
    text = text.str.replace(r"(?i)\s*(?:INR|USD|EUR|GBP|%)$", "", regex=True)
    grouped = text.str.fullmatch(r"-?\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?", na=False)
    text = text.mask(grouped, text.str.replace(",", "", regex=False))
    return pd.to_numeric(text, errors="coerce").astype("float64").replace([np.inf, -np.inf], np.nan)


def as_date(s, dayfirst):
    iso = s.str.match(r"^\d{4}[-/]|^\d{8}$", na=False)
    def parse(x, day):
        return pd.to_datetime(x, errors="coerce", format="mixed", dayfirst=day, utc=True).dt.tz_localize(None)
    dates = parse(s.where(iso), False).fillna(parse(s.where(~iso), dayfirst))
    serial = pd.to_numeric(s.where(s.str.fullmatch(r"\d{5}(?:\.0+)?", na=False)), errors="coerce")
    return dates.fillna(pd.to_datetime(serial, unit="D", origin="1899-12-30", errors="coerce"))


def infer(name, s, dayfirst):
    sample = s.dropna().head(2000)
    if not len(sample):
        return "Text"
    key = _norm(name)
    if (ID_END.search(name) or re.search(r"(?:policy|claim|agent|customer|member|client|product|vehicle|insurer|person|transaction|file|contract|employee|broker)(id|num|number|no|code|ref)$", key)
            or sample.str.fullmatch(r"0\d+|\d{16,}").any()):
        return "Identifier"
    if DATE_NAME.search(name) or sample.str.match(r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() > .8:
        if as_date(sample, dayfirst).notna().mean() >= .6:
            return "Date"
    if key in {"year", "fy", "policyyear", "month", "status", "grade", "class", "gender", "flag", "isfraud"}:
        return "Category"
    if as_number(sample).notna().mean() >= (.65 if MONEY.search(key) else .95):
        return "Number"
    return "Text" if sample.str.len().median() > 65 else "Category"


def flexible(df, name, types=None, dayfirst=True, deduplicate=False):
    raw = df.apply(_clean_str)
    empty = raw.isna().all(axis=1)
    repeated = raw.duplicated() & ~empty
    valid = ~empty & (~repeated if deduplicate else True)
    data = raw.loc[valid].copy()
    if data.empty:
        raise IngestError("No populated records found after cleaning.")
    invalid, roles, units = {}, {}, {}
    for col in data:
        s = data[col]
        role = (types or {}).get(col, "Auto")
        if role == "Auto":
            role = infer(col, s, dayfirst)
        if role == "Number":
            data[col] = as_number(s)
            marks = set(s.str.extract(r"(?i)(USD|INR|EUR|GBP|₹|\$|€|£|%)", expand=False).dropna().str.upper())
            units[col] = sorted(marks)
        if role == "Date":
            data[col] = as_date(s, dayfirst)
        roles[col] = role
        invalid[col] = int((s.notna() & data[col].isna()).sum())
    mixed = len(currencies(raw)) > 1
    blocked = [c for c,u in units.items() if len(u)>1 or (mixed and (u or MONEY.search(_norm(c)) or _norm(c) in ("paid","claimsincurred")))]
    for col in blocked:
        # Preserve the original currency symbols in the cleaned download.
        data[col] = raw.loc[valid, col]
        roles[col] = "Text"
        invalid[col] = 0
    excluded = pd.DataFrame({"Input row": df.index[~valid]+2,
                             "Reason": np.where(empty[~valid], "Empty row", "Repeated row")})
    q = {"input_rows": len(df), "clean_rows": len(data), "excluded": int(empty.sum()),
         "duplicates": int(repeated.sum()) if deduplicate else 0, "missing": raw.isna().sum().to_dict(),
         "Repeated rows retained": int(repeated.sum()) if not deduplicate else 0,
         "Unparseable values left blank": sum(invalid.values())}
    notes = []
    if blocked:
        notes.append("Mixed currencies or units: monetary summaries disabled for " + ", ".join(blocked))
    dates = [c for c,r in roles.items() if r == "Date" and data[c].notna().any()]
    period = [data[dates[0]].min().date().isoformat(), data[dates[0]].max().date().isoformat()] if dates else []
    insurance = insurance_fields({c:r for c,r in roles.items() if c not in blocked and data[c].notna().any()})
    meta = {"kind":"general", "name":name, "quality":q, "types":roles, "invalid":invalid, "units":units, "insurance":insurance,
            "blocked":blocked, "warnings":notes, "period":period, "date_field":dates[0] if dates else None}
    return {"tables":{"records":data.reset_index(drop=True), "excluded":excluded}, "meta":meta}


def prepare(files, name="", company="", overrides=None, *, frames=None, mode=None,
            types=None, dayfirst=True, deduplicate=False):
    frames = frames or read_files(files)
    name = name.strip() or Path(frames[0][0]).stem.replace("_", " ")
    mode = mode or suggest(frames[0][1])
    if mode != MEDICAL:
        if any(set(frame) != set(frames[0][1]) for _,frame in frames):
            raise IngestError("These tables have different columns. Analyze each separately or choose the medical reference-file workflow.")
        df = pd.concat([d for _,d in frames], ignore_index=True)
        if mode == GENERAL:
            return flexible(df, name, types, dayfirst, deduplicate)
        if not complaints.matches(df):
            raise IngestError("Complaints need a file number, company, opening date and status. Choose Flexible table to analyze other fields.")
        if "Recovery" in complaints.columns(df) and len(currencies(df)) > 1:
            raise IngestError("Multiple currencies found. Use Flexible table or upload each currency separately.")
        return complaints.prepare(ingest.LoadedUpload(frames={"complaints":df}), name, company)
    normalized = [(f"claims_{i}.csv" if len(frames)==1 else f"{Path(fn).stem}.csv",
                   df.to_csv(index=False).encode("utf8")) for i,(fn,df) in enumerate(frames)]
    loaded = ingest.load_upload(normalized)
    if "claims" not in loaded.frames or "complaints" in loaded.frames or loaded.warnings:
        raise IngestError("Check the file roles. Use one claims table plus optional reference tables.")
    df = loaded.frames["claims"]
    mapping = ingest.auto_mapping(df, "claims", (overrides or {}).get("claims"))
    for fields in [("patient_id",), ("hospital_id","hospital_name"), ("doctor_id","doctor_name"), ("procedure_code","procedure_name")]:
        if not any(mapping.get(f) and _clean_str(df[mapping[f]]).notna().any() for f in fields):
            raise IngestError(f"Medical scoring needs {fields[0].replace('_',' ')} information. Map a column or use Flexible table.")
    if (currencies(df) - {"INR","₹","RS","RUPEES"} or
            any(mapping.get(f) and df[mapping[f]].astype("string").str.contains(r"[$£€]|USD|GBP|EUR", case=False).any()
                for f in ("claim_amount","paid_amount","approved_amount","benchmark_cost"))):
        raise IngestError("Medical scoring requires INR. Choose Flexible table to keep the original units.")
    payload = ingest.normalize_upload(loaded, name, company, overrides)
    tables = payload["tables"]
    tables["excluded"] = payload.pop("excluded")
    payload["meta"].update(kind="medical", **{f"n_{k}":len(v) for k,v in tables.items() if k != "excluded"})
    return payload


def analyze(payload, timeout=900):
    """Keep outputs in the caller's session. Isolate file-based engines in a temporary directory."""
    meta = payload["meta"]
    if meta["kind"] == "general":
        return payload
    with TemporaryDirectory(prefix="claimclarity-") as tmp:
        root = Path(tmp)
        raw = root / "data/raw"
        raw.mkdir(parents=True)
        for key, df in payload["tables"].items():
            df.to_csv(raw / f"{key}.csv", index=False)
        if payload.get("labels") is not None:
            payload["labels"].to_csv(raw / "claim_ground_truth.csv", index=False)
        (raw / "dataset_meta.json").write_text(json.dumps(meta, default=str), encoding="utf8")
        cmd = ([sys.executable, "-c", "from src.complaints import build_outputs; build_outputs()"]
               if meta["kind"] == "complaints" else [sys.executable, "run_pipeline.py", "--skip-generate"])
        result = subprocess.run(cmd, cwd=BASE_DIR, env={**os.environ, "CASEBOOK_OUTPUT":tmp, "PYTHONUTF8":"1"},
                                capture_output=True, timeout=timeout)
        if result.returncode:
            raise IngestError("Specialized analysis could not finish. Check identifiers, dates and amounts, or choose Flexible table.")
        files = {}
        if meta["kind"] == "medical":
            for p in (root/"data/processed").glob("*"):
                if p.is_file() and p.suffix in (".csv", ".json", ".parquet"):
                    files[p.relative_to(root).as_posix()] = p.read_bytes()
            for p in (root/"reports/monthly").glob("*.md"):
                files[p.relative_to(root).as_posix()] = p.read_bytes()
        bundle = io.BytesIO()
        with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
            for p in root.rglob("*"):
                if p.is_file() and raw not in p.parents and (root/"data/processed" not in p.parents or p.name in ("shap_importance.csv", "shap_values.parquet")):
                    archive.write(p, p.relative_to(root).as_posix().replace("ClaimShield_", "ClaimClarity_"))
        return {"meta":meta, "tables":payload["tables"], "files":files, "bundle":bundle.getvalue()}
