"""ClaimClarity dashboard - session data access and formatting helpers."""
from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

def current():
    return st.session_state.get("analysis", {})


def artifact(name):
    return BytesIO(current()["files"]["data/processed/" + name])

BAND_ORDER = ["Critical", "High", "Medium", "Low"]
BAND_COLORS = {
    "Critical": "#B83227",
    "High": "#E67E22",
    "Medium": "#E0B417",
    "Low": "#2E8B57",
}
BAND_SOFT = {
    "Critical": "#FBEAE8",
    "High": "#FDF0E3",
    "Medium": "#FCF6DC",
    "Low": "#E8F5EE",
}
TIER_COLORS = {"Tier-1 Metro": "#0B1F3A", "Tier-2": "#0E7C7B", "Tier-3": "#E67E22"}
TRIGGER_COLORS = {
    "Billed above peer-tier benchmark": "#0E7C7B",
    "Complex procedure on mild diagnosis": "#B83227",
    "Doctor not empanelled at hospital": "#E67E22",
    "Near-duplicate resubmission": "#5B4B8A",
    "No rule-based exposure": "#C5CEDA",
}
PALETTE = ["#0B1F3A", "#0E7C7B", "#E67E22", "#2E8B57", "#B83227", "#5B4B8A", "#3E7CB1", "#C9A227", "#19A7A0", "#7A8CA8"]

RISK_BAND_HELP = {
    "Critical": "Top 2% of claims by risk score - hold payment and audit before settlement.",
    "High": "Next 6% (up to the top 8%) - audit within 48 hours; request medical records.",
    "Medium": "Next 17% (up to the top 25%) - sample audit or automated secondary review.",
    "Low": "Remaining 75% - auto-adjudicate and monitor.",
}


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def _is_missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def inr(x, decimals: int = 0, symbol: bool = True) -> str:
    """Indian-grouped rupee amount, e.g. inr(457600) -> '₹ 4,57,600'."""
    if _is_missing(x):
        return "-"
    x = float(x)
    neg = x < 0
    s = f"{abs(x):,.{decimals}f}"
    intpart, _, dec = s.partition(".")
    if len(intpart) > 3:
        last3, rest = intpart[-3:], intpart[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        intpart = ",".join(groups + [last3])
    body = intpart + ("." + dec if dec else "")
    return ("-" if neg else "") + (("₹ " if symbol else "") + body)


def cr(x, decimals: int = 2, symbol: bool = True) -> str:
    """Crore amount, e.g. cr(1.68e8) -> '₹ 16.83 Cr'."""
    if _is_missing(x):
        return "-"
    return ("₹ " if symbol else "") + f"{float(x) / 1e7:,.{decimals}f} Cr"


def compact_inr(x, symbol: bool = True) -> str:
    """Compact rupee amount: Cr / L / plain rupees."""
    if _is_missing(x):
        return "-"
    x = float(x)
    pre = "₹ " if symbol else ""
    if abs(x) >= 1e7:
        return f"{pre}{x / 1e7:,.2f} Cr"
    if abs(x) >= 1e5:
        return f"{pre}{x / 1e5:,.2f} L"
    return inr(x, symbol=symbol)


def pct(x, digits: int = 1) -> str:
    if _is_missing(x):
        return "-"
    return f"{float(x) * 100:.{digits}f}%"


def signed_pct(x, digits: int = 1) -> str:
    if _is_missing(x):
        return "-"
    return f"{float(x):+.{digits}f}%"


def num(x) -> str:
    if _is_missing(x):
        return "-"
    return f"{int(round(float(x))):,}"


# --------------------------------------------------------------------------- #
# Session-local loaders. Never use process-wide Streamlit caches for uploaded data.
# --------------------------------------------------------------------------- #
def load_scored() -> pd.DataFrame:
    df = pd.read_parquet(artifact("claims_scored.parquet"))
    for c in ["admission_date", "discharge_date", "claim_submitted_date"]:
        df[c] = pd.to_datetime(df[c])
    df["admission_month"] = df["admission_date"].dt.strftime("%Y-%m")
    df["month_label"] = df["admission_date"].dt.strftime("%b %Y")
    df["is_high_risk"] = df["risk_band"].isin(["Critical", "High"])
    return df


def load_csv(name: str) -> pd.DataFrame:
    from src.config import ID_TYPES
    return pd.read_csv(artifact(name), dtype=ID_TYPES)


def load_json(name: str) -> dict:
    return json.loads(artifact(name).read())


def active_meta() -> dict:
    return current().get("meta", {})


def period_range(meta: dict, book: dict | None = None) -> str:
    if book and book.get("first_admission") and book.get("last_admission"):
        return f"{book['first_admission']} to {book['last_admission']}"
    period = meta.get("period") or []
    if len(period) >= 2 and period[0] and period[1]:
        return f"{period[0]} to {period[1]}"
    return "-"


def validation_available(metrics: dict) -> bool:
    ev = metrics.get("evaluation", {}) if isinstance(metrics, dict) else {}
    return bool((ev.get("availability") or {}).get("validation"))


def load_book() -> dict:
    return load_json("book_summary.json")


def load_metrics() -> dict:
    return load_json("model_metrics.json")


def load_shap() -> pd.DataFrame:
    df = pd.read_parquet(artifact("shap_values.parquet")).set_index("claim_id")
    return df.astype("float32")


def load_shap_meta() -> dict:
    return load_json("shap_meta.json")


def load_shap_importance() -> pd.DataFrame:
    return load_csv("shap_importance.csv")


def load_monthly_report(month: str) -> str:
    return current()["files"][f"reports/monthly/ClaimShield_Monthly_Leakage_Report_{month}.md"].decode()


def shap_pretty_map() -> dict[str, str]:
    meta = load_shap_meta()
    return dict(zip(meta["raw_names"], meta["pretty_names"]))


def short_feature(name, limit: int = 38) -> str:
    name = "" if _is_missing(name) else str(name)
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"
