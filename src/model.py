"""ClaimShield - risk models, SHAP explainability, what-if engine and audit outputs.

Models
------
1. Logistic Regression (supervised)  : fraud probability from claim + peer features.
2. Isolation Forest (unsupervised)   : anomaly score, no labels used.
3. ClaimShield Risk Score (0-100)    : 80% LR probability + 20% IF anomaly percentile.

Validation is out-of-time: the last 6 months of admissions are never used to fit the
model that is evaluated on them. The production model is then refit on 100% of claims.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import shap
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DEFAULT_AUDIT_PCT,
    DEFAULT_CONFIRMATION_RATE,
    DEFAULT_RECOVERY_RATE,
    IF_WEIGHT,
    LR_WEIGHT,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    RISK_BAND_QUANTILES,
    SEED,
    active_label_mode,
    ensure_dirs,
    read_active_meta,
    resolve_oot_start,
)
from src.features import (
    CATEGORICAL_FEATURES,
    CATEGORY_LABELS,
    FEATURE_LABELS,
    NUMERIC_FEATURES,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = SEED
AUDIT_PCT_GRID = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25]


# ----------------------------------------------------------------------------
# Naming helpers
# ----------------------------------------------------------------------------
def make_pretty_name(raw: str) -> str:
    if raw.startswith("num__"):
        key = raw[len("num__"):]
        return FEATURE_LABELS.get(key, key)
    if raw.startswith("cat__"):
        rest = raw[len("cat__"):]
        # features sorted by length so the longest matching prefix wins
        for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if rest.startswith(col + "_"):
                val = rest[len(col) + 1:]
                return CATEGORY_LABELS.get(col, {}).get(val, f"{col}: {val}")
        return rest
    return raw


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def _make_pipeline() -> Pipeline:
    return Pipeline([
        ("prep", _make_preprocessor()),
        ("clf", LogisticRegression(max_iter=4000, C=1.0, solver="lbfgs", random_state=RANDOM_STATE)),
    ])


def _fit_isolation_forest(X_num: np.ndarray) -> tuple[StandardScaler, IsolationForest]:
    scaler = StandardScaler().fit(X_num)
    iso = IsolationForest(
        n_estimators=300, contamination=0.08, max_samples="auto",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    iso.fit(scaler.transform(X_num))
    return scaler, iso


def _anomaly_raw(scaler: StandardScaler, iso: IsolationForest, X_num: np.ndarray) -> np.ndarray:
    return -iso.score_samples(scaler.transform(X_num))


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _topk_table(scores: np.ndarray, y: np.ndarray, leakage: np.ndarray, paid: np.ndarray, exposure: np.ndarray,
                ks: list[float]) -> list[dict]:
    n = len(scores)
    order = np.argsort(-scores, kind="mergesort")
    rows = []
    total_fraud = int(y.sum())
    total_leak = float(leakage.sum())
    for k in ks:
        m = min(n, max(1, int(np.ceil(k * n))))
        idx = order[:m]
        found = int(y[idx].sum())
        leak = float(leakage[idx].sum())
        rows.append({
            "audit_pct": float(k),
            "claims_audited": int(m),
            "fraud_claims_found": found,
            "precision": found / m,
            "recall": found / total_fraud if total_fraud else 0.0,
            "lift": (found / m) / y.mean() if y.mean() else 0.0,
            "leakage_captured": leak,
            "leakage_capture_rate": leak / total_leak if total_leak else 0.0,
            "claim_amount_audited": float(paid[idx].sum()),
            "exposure_audited": float(exposure[idx].sum()),
        })
    return rows


def _calibration_table(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "prob": prob})
    df["bin"] = pd.qcut(df["prob"].rank(method="first"), q=n_bins, labels=False)
    g = df.groupby("bin").agg(mean_predicted=("prob", "mean"), fraction_fraud=("y", "mean"), claims=("y", "size")).reset_index()
    return g


# ----------------------------------------------------------------------------
# SHAP
# ----------------------------------------------------------------------------
def _compute_shap(pipe: Pipeline, X: pd.DataFrame, claim_ids: np.ndarray, background_size: int = 800) -> dict:
    prep: ColumnTransformer = pipe.named_steps["prep"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    X_t = prep.transform(X)
    raw_names = [str(c) for c in prep.get_feature_names_out()]
    pretty = [make_pretty_name(c) for c in raw_names]

    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng.choice(len(X_t), size=min(background_size, len(X_t)), replace=False)
    background = X_t[bg_idx]
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.LinearExplainer(clf, masker)
    sv = explainer.shap_values(X_t)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv, dtype=np.float64)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    base_value = float(np.ravel(explainer.expected_value)[-1])
    # additivity check: decision = base + sum(shap)
    decision = float(clf.intercept_[0]) + X_t @ clf.coef_[0]
    err = float(np.max(np.abs(decision - (base_value + sv.sum(axis=1)))))
    return {
        "shap": sv.astype(np.float32),
        "raw_names": raw_names,
        "pretty_names": pretty,
        "base_value": base_value,
        "additivity_max_error": err,
        "claim_ids": claim_ids,
    }


def _top_drivers(shap_values: np.ndarray, pretty_names: list[str], top_n: int = 3) -> pd.DataFrame:
    n = shap_values.shape[0]
    out = {}
    order = np.argsort(-shap_values, axis=1)[:, :top_n]
    for rank in range(top_n):
        idx = order[:, rank]
        vals = shap_values[np.arange(n), idx]
        names = np.array(pretty_names, dtype=object)[idx]
        keep = vals > 0
        out[f"top_driver_{rank + 1}"] = np.where(keep, names, "")
        out[f"top_driver_{rank + 1}_shap"] = np.where(keep, np.round(vals, 3), 0.0)
    text = []
    for i in range(n):
        parts = []
        for rank in range(top_n):
            nm = out[f"top_driver_{rank + 1}"][i]
            if nm:
                parts.append(f"{nm} (+{out[f'top_driver_{rank + 1}_shap'][i]:.2f})")
        text.append("; ".join(parts) if parts else "No material positive drivers")
    out["top_drivers_text"] = text
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Helpers for uploads (weak supervision and empty evaluation artefacts)
# ----------------------------------------------------------------------------
def _weak_labels(df: pd.DataFrame) -> np.ndarray:
    """Deterministic heuristic pseudo-labels for unlabeled uploads.

    Used ONLY to fit the supervised half of the blend; nothing is written back to
    the scored book and no validation metric is derived from these pseudo-labels.
    """
    n = len(df)
    expo = pd.to_numeric(df["exposure_amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pos = expo > 0
    n_pos = int(pos.sum())
    lo = max(2, int(round(0.02 * n)))
    hi = max(lo, int(round(0.15 * n)))
    if lo <= n_pos <= hi and n_pos < n:
        return pos.astype(int)
    # Too few (or too many) rule-flagged claims: rank by a transparent suspicion heuristic.
    def flag(col: str) -> np.ndarray:
        if col not in df.columns:
            return np.zeros(n)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ratio = pd.to_numeric(df.get("claim_to_tier_benchmark", pd.Series(np.ones(n))), errors="coerce").fillna(1.0)
    ratio = np.log1p(np.clip(ratio.to_numpy(dtype=float), 0.0, 20.0))
    log_exp = np.log1p(np.maximum(expo, 0.0))
    exp_norm = log_exp / log_exp.max() if log_exp.max() > 0 else np.zeros(n)
    score = (1.5 * flag("is_dup_suspect") + 0.8 * flag("is_non_affiliated_doctor")
             + 0.8 * flag("is_clinical_gap2") + 0.6 * flag("category_mismatch")
             + 0.5 * ratio + 0.5 * exp_norm)
    k = min(n - 1, max(2, int(round(0.10 * n))))
    order = np.argsort(-score, kind="mergesort")
    y = np.zeros(n, dtype=int)
    y[order[:k]] = 1
    return y


_EMPTY_TOPK_COLS = [
    "audit_pct", "claims_audited", "fraud_claims_found", "precision", "recall", "lift",
    "leakage_captured", "leakage_capture_rate", "claim_amount_audited", "exposure_audited", "model",
]
_EMPTY_BACKTEST_COLS = [
    "audit_pct", "claims_audited", "fraud_claims_found", "precision", "recall", "leakage_captured",
    "leakage_capture_rate", "exposure_audited", "rule_estimated_savings", "actual_vs_rule_estimate",
    "total_paid_audited",
]
_EMPTY_OOT_COLS = [
    "claim_id", "admission_date", "hospital_id", "procedure_code", "claim_amount", "paid_amount",
    "exposure_amount", "lr_prob", "if_anomaly_pct", "risk_score", "audit_rank_oot",
]


def _write_empty_eval_artefacts() -> None:
    pd.DataFrame(columns=["fpr", "tpr"]).to_csv(PROCESSED_DIR / "roc_curve.csv", index=False)
    pd.DataFrame(columns=["recall", "precision"]).to_csv(PROCESSED_DIR / "pr_curve.csv", index=False)
    pd.DataFrame(columns=["bin", "mean_predicted", "fraction_fraud", "claims"]).to_csv(
        PROCESSED_DIR / "calibration.csv", index=False)
    pd.DataFrame(columns=_EMPTY_TOPK_COLS).to_csv(PROCESSED_DIR / "topk_metrics.csv", index=False)
    pd.DataFrame(columns=_EMPTY_BACKTEST_COLS).to_csv(PROCESSED_DIR / "whatif_backtest.csv", index=False)
    pd.DataFrame(columns=_EMPTY_OOT_COLS).to_parquet(PROCESSED_DIR / "oot_predictions.parquet", index=False)


# ----------------------------------------------------------------------------
# Main training / scoring entry point
# ----------------------------------------------------------------------------
def train_and_score() -> dict:
    ensure_dirs()
    meta = read_active_meta()
    label_mode = active_label_mode(meta)
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    truth_path = RAW_DIR / "claim_ground_truth.csv"
    labeled = label_mode == "labeled" and truth_path.exists()
    if labeled:
        truth = pd.read_csv(truth_path, dtype={"claim_id": str})
        df = feats.merge(truth[["claim_id", "is_fraud", "fraud_type", "leakage_amount", "should_have_paid"]],
                         on="claim_id", how="left")
        assert df["is_fraud"].notna().all(), "ground truth missing for some claims"
        df["is_fraud"] = df["is_fraud"].astype(int)
    else:
        df = feats.copy()
    n = len(df)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_fraud"].to_numpy() if labeled else None
    oot_start = resolve_oot_start(df["admission_date"], meta)
    admiss = pd.to_datetime(df["admission_date"])
    train_mask = (admiss < oot_start).to_numpy() if oot_start is not None else np.zeros(n, dtype=bool)
    test_mask = ~train_mask
    can_validate = False
    if labeled and oot_start is not None and train_mask.any() and test_mask.any():
        y_train = y[train_mask]
        y_test = y[test_mask]
        can_validate = len(np.unique(y_train)) == 2 and len(np.unique(y_test)) == 2
    else:
        y_train = y_test = None
    if labeled and not can_validate:
        reason = ("Labels are single-class or the admission dates do not provide both a training "
                  "and a holdout window with both classes.")
    elif not labeled:
        reason = "No complete fraud labels were supplied; the model runs in unlabeled scoring mode."
    else:
        reason = ""

    # ================= 1) Out-of-time validation =================
    if can_validate:
        assert y is not None and y_train is not None and y_test is not None
        X_train, X_test = X.loc[train_mask], X.loc[test_mask]
        pipe_oot = _make_pipeline()
        pipe_oot.fit(X_train, y_train)
        prob_test = pipe_oot.predict_proba(X_test)[:, 1]

        scaler_oot, iso_oot = _fit_isolation_forest(X_train[NUMERIC_FEATURES].to_numpy())
        raw_train_if = _anomaly_raw(scaler_oot, iso_oot, X_train[NUMERIC_FEATURES].to_numpy())
        raw_test_if = _anomaly_raw(scaler_oot, iso_oot, X_test[NUMERIC_FEATURES].to_numpy())
        if_sorted = np.sort(raw_train_if)
        if_pct_test = np.searchsorted(if_sorted, raw_test_if, side="right") / len(if_sorted)
        if_pct_test = np.clip(if_pct_test, 0.0, 1.0)
        risk_test = 100.0 * (LR_WEIGHT * prob_test + IF_WEIGHT * if_pct_test)

        roc_auc = float(roc_auc_score(y_test, prob_test))
        pr_auc = float(average_precision_score(y_test, prob_test))
        brier = float(brier_score_loss(y_test, prob_test))
        pred_05 = (prob_test >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred_05, labels=[0, 1])
        prec_c, rec_c, thr_c = precision_recall_curve(y_test, prob_test)
        f1_arr = 2 * prec_c * rec_c / np.maximum(prec_c + rec_c, 1e-12)
        best_i = int(np.argmax(f1_arr[:-1]))
        best_thr = float(thr_c[best_i]) if best_i < len(thr_c) else 0.5

        fpr, tpr, _ = roc_curve(y_test, prob_test)
        roc_idx = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
        roc_df = pd.DataFrame({"fpr": fpr[roc_idx], "tpr": tpr[roc_idx]})
        pr_idx = np.unique(np.linspace(0, len(prec_c) - 1, 400).astype(int))
        pr_df = pd.DataFrame({"recall": rec_c[pr_idx], "precision": prec_c[pr_idx]})
        calib_df = _calibration_table(y_test, prob_test, 10)

        test_leak = df.loc[test_mask, "leakage_amount"].to_numpy(dtype=float)
        test_paid = df.loc[test_mask, "paid_amount"].to_numpy(dtype=float)
        test_exp = df.loc[test_mask, "exposure_amount"].to_numpy(dtype=float)
        topk_prob = _topk_table(prob_test, y_test, test_leak, test_paid, test_exp, [0.01, 0.02, 0.05, 0.10])
        topk_blend = _topk_table(risk_test, y_test, test_leak, test_paid, test_exp, [0.01, 0.02, 0.05, 0.10, 0.20])
        topk_final_csv = pd.DataFrame(topk_blend).assign(model="Risk Score (LR + Isolation Forest)")
        pd.concat([topk_final_csv, pd.DataFrame(topk_prob).assign(model="Logistic Regression only")],
                  ignore_index=True).to_csv(PROCESSED_DIR / "topk_metrics.csv", index=False)

        # Backtest: what would auditing the top X% of OOT claims by our Risk Score have recovered?
        backtest = []
        for k in AUDIT_PCT_GRID:
            m = min(len(y_test), max(1, int(np.ceil(k * len(y_test)))))
            top = np.argsort(-risk_test, kind="mergesort")[:m]
            exp_sum = float(test_exp[top].sum())
            leak = float(test_leak[top].sum())
            backtest.append({
                "audit_pct": k,
                "claims_audited": int(m),
                "fraud_claims_found": int(y_test[top].sum()),
                "precision": float(y_test[top].mean()),
                "recall": float(y_test[top].sum() / y_test.sum()),
                "leakage_captured": leak,
                "leakage_capture_rate": float(leak / test_leak.sum()),
                "exposure_audited": exp_sum,
                "rule_estimated_savings": exp_sum * DEFAULT_CONFIRMATION_RATE * DEFAULT_RECOVERY_RATE,
                "actual_vs_rule_estimate": float(leak / (exp_sum * DEFAULT_CONFIRMATION_RATE * DEFAULT_RECOVERY_RATE)) if exp_sum > 0 else np.nan,
                "total_paid_audited": float(test_paid[top].sum()),
            })
        backtest_df = pd.DataFrame(backtest)
        backtest_df.to_csv(PROCESSED_DIR / "whatif_backtest.csv", index=False)
    else:
        roc_df = pr_df = calib_df = topk_final_csv = backtest_df = None
        _write_empty_eval_artefacts()

    # ================= 2) Production model (fit on 100% of claims) =================
    y_prod = y if labeled else _weak_labels(df)
    pipe = _make_pipeline()
    pipe.fit(X, y_prod)
    lr_prob = pipe.predict_proba(X)[:, 1]

    scaler_full, iso_full = _fit_isolation_forest(X[NUMERIC_FEATURES].to_numpy())
    raw_if = _anomaly_raw(scaler_full, iso_full, X[NUMERIC_FEATURES].to_numpy())
    if_pct = rankdata(raw_if, method="average") / n  # (0, 1], higher = more anomalous

    risk_raw = 100.0 * (LR_WEIGHT * lr_prob + IF_WEIGHT * if_pct)
    risk_score = np.round(risk_raw, 2)

    # Risk bands from quantiles of the risk score distribution
    crit_thr = float(np.quantile(risk_raw, 1 - RISK_BAND_QUANTILES["Critical"]))
    high_thr = float(np.quantile(risk_raw, 1 - RISK_BAND_QUANTILES["High"]))
    med_thr = float(np.quantile(risk_raw, 1 - RISK_BAND_QUANTILES["Medium"]))
    risk_band = np.select(
        [risk_raw >= crit_thr, risk_raw >= high_thr, risk_raw >= med_thr],
        ["Critical", "High", "Medium"], default="Low",
    )
    order = np.argsort(-risk_raw, kind="mergesort")
    audit_rank = np.empty(n, dtype=int)
    audit_rank[order] = np.arange(1, n + 1)

    # ================= 3) SHAP explainability (production model) =================
    shap_res = _compute_shap(pipe, X, df["claim_id"].to_numpy())
    sv = shap_res["shap"]
    drivers = _top_drivers(sv, shap_res["pretty_names"], top_n=3)

    shap_df = pd.DataFrame(sv, columns=shap_res["raw_names"])
    shap_df.insert(0, "claim_id", df["claim_id"].to_numpy())
    shap_df.to_parquet(PROCESSED_DIR / "shap_values.parquet", index=False)

    imp = pd.DataFrame({
        "raw_feature": shap_res["raw_names"],
        "feature": shap_res["pretty_names"],
        "mean_abs_shap": np.abs(sv).mean(axis=0),
        "mean_shap": sv.mean(axis=0),
        "direction": np.sign(sv.mean(axis=0)),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["importance_share_pct"] = np.round(imp["mean_abs_shap"] / imp["mean_abs_shap"].sum() * 100, 2)
    imp.to_csv(PROCESSED_DIR / "shap_importance.csv", index=False)
    shap_meta = {
        "raw_names": shap_res["raw_names"],
        "pretty_names": shap_res["pretty_names"],
        "base_value_log_odds": shap_res["base_value"],
        "additivity_max_error": shap_res["additivity_max_error"],
        "note": "SHAP values are log-odds contributions from the production Logistic Regression.",
    }
    (PROCESSED_DIR / "shap_meta.json").write_text(json.dumps(shap_meta, indent=2), encoding="utf-8")

    # ================= 4) Scored book + saved artefacts =================
    out_cols_drop = ["is_fraud", "fraud_type", "leakage_amount", "should_have_paid"]
    scored = df.drop(columns=out_cols_drop, errors="ignore").copy()
    scored["lr_prob"] = np.round(lr_prob, 6)
    scored["if_anomaly_pct"] = np.round(if_pct, 4)
    scored["risk_score"] = risk_score
    scored["risk_band"] = risk_band
    scored["audit_rank"] = audit_rank
    scored = pd.concat([scored, drivers], axis=1)
    scored = scored.sort_values("audit_rank").reset_index(drop=True)
    scored.to_parquet(PROCESSED_DIR / "claims_scored.parquet", index=False)

    # OOT predictions file (for model-performance page) - only when labelled validation exists
    if can_validate:
        oot = df.loc[test_mask, ["claim_id", "admission_date", "hospital_id", "procedure_code", "claim_amount", "paid_amount", "exposure_amount"]].copy()
        oot["is_fraud"] = y_test
        oot["fraud_type"] = df.loc[test_mask, "fraud_type"].to_numpy()
        oot["leakage_amount"] = test_leak
        oot["lr_prob"] = prob_test
        oot["if_anomaly_pct"] = if_pct_test
        oot["risk_score"] = risk_test
        oot["audit_rank_oot"] = pd.Series(-risk_test).rank(method="first").astype(int).to_numpy()
        oot.to_parquet(PROCESSED_DIR / "oot_predictions.parquet", index=False)

    # Forward-looking what-if curve on the whole book (pre-payment audit planning)
    curve = []
    for k in AUDIT_PCT_GRID:
        m = min(n, max(1, int(np.ceil(k * n))))
        top = scored.iloc[:m]
        exp = float(top["exposure_amount"].sum())
        curve.append({
            "audit_pct": k,
            "claims_audited": int(m),
            "claim_amount_audited": float(top["claim_amount"].sum()),
            "paid_amount_audited": float(top["paid_amount"].sum()),
            "exposure_audited": exp,
            "expected_savings": exp * DEFAULT_CONFIRMATION_RATE * DEFAULT_RECOVERY_RATE,
            "critical_claims": int((top["risk_band"] == "Critical").sum()),
            "high_claims": int((top["risk_band"] == "High").sum()),
            "avg_risk_score": float(top["risk_score"].mean()),
            "fraud_flags": int((top["lr_prob"] >= 0.5).sum()),
        })
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(PROCESSED_DIR / "whatif_curve.csv", index=False)

    # Headline numbers
    m5 = int(np.ceil(DEFAULT_AUDIT_PCT * n))
    top5 = scored.iloc[:m5]
    exp5 = float(top5["exposure_amount"].sum())
    sav5 = exp5 * DEFAULT_CONFIRMATION_RATE * DEFAULT_RECOVERY_RATE
    top250_n = int(min(250, n))
    top250_exposure = float(scored.iloc[:top250_n]["exposure_amount"].sum())
    headline = {
        "total_claims": int(n),
        "total_claim_amount": float(scored["claim_amount"].sum()),
        "total_paid_amount": float(scored["paid_amount"].sum()),
        "total_rule_exposure": float(scored["exposure_amount"].sum()),
        "audit_pct": DEFAULT_AUDIT_PCT,
        "top5_claims": int(m5),
        "top5_exposure": exp5,
        "top5_expected_savings": sav5,
        "top5_avg_risk": float(top5["risk_score"].mean()),
        "top5_critical": int((top5["risk_band"] == "Critical").sum()),
        "top250_claims": top250_n,
        "top250_exposure": top250_exposure,
        "top250_expected_savings": top250_exposure * DEFAULT_CONFIRMATION_RATE * DEFAULT_RECOVERY_RATE,
    }
    if can_validate:
        bt5 = backtest_df.loc[backtest_df["audit_pct"] == 0.05].iloc[0].to_dict()
        headline.update({
            "oot_top5_precision": float(bt5["precision"]),
            "oot_top5_recall": float(bt5["recall"]),
            "oot_top5_leakage_captured": float(bt5["leakage_captured"]),
            "oot_top5_leakage_capture_rate": float(bt5["leakage_capture_rate"]),
        })

    # Audit list top 250
    audit_cols = [
        "audit_rank", "claim_id", "risk_score", "risk_band", "lr_prob", "if_anomaly_pct",
        "claim_amount", "paid_amount", "exposure_amount", "exposure_reason", "claim_status",
        "admission_date", "hospital_id", "hospital_name", "city", "hospital_tier",
        "doctor_id", "doctor_name", "procedure_code", "procedure_name", "procedure_category",
        "diagnosis_category", "diagnosis_severity", "dup_group_id", "is_dup_suspect",
        "top_driver_1", "top_driver_1_shap", "top_driver_2", "top_driver_2_shap",
        "top_driver_3", "top_driver_3_shap", "top_drivers_text",
    ]
    top250 = scored[audit_cols].head(top250_n).copy()
    top250.to_csv(REPORTS_DIR / "audit_list_top250.csv", index=False, encoding="utf-8-sig")

    band_summary = scored.groupby("risk_band", observed=True).agg(
        claims=("claim_id", "count"),
        claim_amount=("claim_amount", "sum"),
        exposure=("exposure_amount", "sum"),
        avg_risk=("risk_score", "mean"),
        avg_lr_prob=("lr_prob", "mean"),
    ).reindex(["Critical", "High", "Medium", "Low"]).reset_index()
    band_summary["claim_share_pct"] = band_summary["claims"] / n * 100
    band_summary.to_csv(PROCESSED_DIR / "risk_band_summary.csv", index=False)

    if can_validate:
        eval_mode = "labeled_oot"
        evaluation = {
            "mode": eval_mode,
            "label_mode": "labeled",
            "availability": {"validation": True, "labels": True, "weak_labels": False},
            "split": "out-of-time holdout by admission date",
            "train_period": [str(df.loc[train_mask, "admission_date"].min().date()), str(df.loc[train_mask, "admission_date"].max().date())],
            "test_period": [str(df.loc[test_mask, "admission_date"].min().date()), str(df.loc[test_mask, "admission_date"].max().date())],
            "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
            "fraud_rate_train": float(y_train.mean()), "fraud_rate_test": float(y_test.mean()),
            "roc_auc": roc_auc, "pr_auc": pr_auc, "brier": brier,
            "precision_at_0_5": float(precision_score(y_test, pred_05, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_test, pred_05, zero_division=0)),
            "f1_at_0_5": float(f1_score(y_test, pred_05, zero_division=0)),
            "confusion_matrix_at_0_5": cm.tolist(),
            "best_f1_threshold": best_thr,
            "best_f1": float(f1_arr[best_i]),
            "best_f1_precision": float(prec_c[best_i]),
            "best_f1_recall": float(rec_c[best_i]),
        }
    else:
        eval_mode = "labeled" if labeled else "unlabeled"
        evaluation = {
            "mode": eval_mode,
            "label_mode": "labeled" if labeled else "unlabeled",
            "availability": {"validation": False, "labels": bool(labeled), "weak_labels": not labeled},
            "split": None,
            "reason": reason,
        }

    final_model = {
        "risk_weights": {"logistic_regression_prob": LR_WEIGHT, "isolation_forest_percentile": IF_WEIGHT},
        "risk_band_thresholds": {"Critical": round(crit_thr, 2), "High": round(high_thr, 2), "Medium": round(med_thr, 2)},
        "band_definitions": "Critical = top 2% by risk score; High = next 6%; Medium = next 17%; Low = remaining 75%",
        "isolation_forest": {"n_estimators": 300, "contamination": 0.08, "features": NUMERIC_FEATURES},
        "logistic_regression": {"C": 1.0, "solver": "lbfgs", "n_features_transformed": int(sv.shape[1])},
        "shap_additivity_max_error": shap_res["additivity_max_error"],
        "shap_base_value_log_odds": shap_res["base_value"],
    }
    if not labeled:
        final_model["weak_label_rate"] = float(y_prod.mean())

    metrics = {
        "evaluation": evaluation,
        "topk_risk_score_oot": topk_blend if can_validate else [],
        "topk_lr_only_oot": topk_prob if can_validate else [],
        "backtest_whatif_oot": backtest if can_validate else [],
        "final_model": final_model,
        "assumptions": {"confirmation_rate": DEFAULT_CONFIRMATION_RATE, "recovery_rate": DEFAULT_RECOVERY_RATE},
        "headline": headline,
    }
    (PROCESSED_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    if can_validate:
        roc_df.to_csv(PROCESSED_DIR / "roc_curve.csv", index=False)
        pr_df.to_csv(PROCESSED_DIR / "pr_curve.csv", index=False)
        calib_df.to_csv(PROCESSED_DIR / "calibration.csv", index=False)

    return metrics


if __name__ == "__main__":
    m = train_and_score()
    ev = m["evaluation"]
    if ev["availability"]["validation"]:
        print(f"OOT ROC-AUC: {ev['roc_auc']:.4f} | PR-AUC: {ev['pr_auc']:.4f} | Brier: {ev['brier']:.4f}")
        print(f"At 0.5: precision {ev['precision_at_0_5']:.3f} recall {ev['recall_at_0_5']:.3f} f1 {ev['f1_at_0_5']:.3f}")
        print("Top-k (OOT, risk score):")
        print(pd.DataFrame(m["topk_risk_score_oot"])[["audit_pct", "claims_audited", "precision", "recall", "leakage_capture_rate"]].round(3).to_string(index=False))
    else:
        print(f"Evaluation mode: {ev['mode']} - {ev.get('reason', '')}")
    print("Headline:", json.dumps(m["headline"], indent=2))
    print("SHAP additivity error:", m["final_model"]["shap_additivity_max_error"])
