"""ClaimShield - one-command end-to-end pipeline.

Usage:
    python run_pipeline.py                     # generate data + full pipeline
    python run_pipeline.py --skip-generate     # reuse data/raw CSVs
    python run_pipeline.py --steps model,aggregates,database,sql,reports
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time

STEPS = [
    ("generate", "src.data_generation", "generate_all", "Generate synthetic claims book + hidden ground truth"),
    ("features", "src.features", "build_features", "Duplicate detection, peer benchmarks, features, exposure rules"),
    ("model", "src.model", "train_and_score", "Out-of-time validation, LR + Isolation Forest, SHAP, audit list"),
    ("aggregates", "src.aggregates", "build_aggregates", "Hospital / doctor / pair / procedure / monthly aggregates"),
    ("powerbi", "src.powerbi_export", "build_powerbi_export", "Power BI star schema, DAX measures, theme"),
    ("database", "src.build_database", "build_database", "Load SQLite analytics database"),
    ("sql", "src.sql_runner", "run_sql_queries", "Execute SQL analyst query library"),
    ("monthly", "src.monthly_report", "build_monthly_reports", "Monthly leakage reports (Markdown)"),
    ("reports", "src.reporting", "build_reports", "Model card + executive summary"),
]
STEP_NAMES = [s[0] for s in STEPS]


def main() -> int:
    parser = argparse.ArgumentParser(description="ClaimShield end-to-end pipeline")
    parser.add_argument("--steps", default=",".join(STEP_NAMES), help="comma-separated subset of steps to run")
    parser.add_argument("--skip-generate", action="store_true", help="skip data generation (reuse data/raw)")
    args = parser.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if args.skip_generate and "generate" in steps:
        steps.remove("generate")
    unknown = [s for s in steps if s not in STEP_NAMES]
    if unknown:
        print(f"Unknown steps: {unknown}. Valid steps: {STEP_NAMES}")
        return 2

    from src.config import RAW_DIR
    if "generate" not in steps and not (RAW_DIR / "claims.csv").exists():
        parser.error("No offline claims input. Dashboard uploads are session-only.")
    t_all = time.time()
    for name, module_name, func_name, desc in STEPS:
        if name not in steps:
            continue
        t0 = time.time()
        print(f"\n[{STEP_NAMES.index(name) + 1}/{len(STEPS)}] {name.upper()} - {desc}", flush=True)
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)
        func()
        print(f"    done in {time.time() - t0:.1f}s", flush=True)

    from src.config import PROCESSED_DIR, REPORTS_DIR

    print("\n" + "=" * 72)
    print(f"ClaimShield pipeline finished in {time.time() - t_all:.1f}s")
    print("=" * 72)
    try:
        from src.config import read_active_meta
        book = json.loads((PROCESSED_DIR / "book_summary.json").read_text(encoding="utf-8"))
        metrics = json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))
        meta = read_active_meta()
        ev = metrics["evaluation"]
        hl = metrics["headline"]
        print(f"Dataset                 : {meta.get('name', 'Active dataset')} ({meta.get('label_mode', 'labeled')})")
        print(f"Claims scored           : {book['total_claims']:,}")
        print(f"Total claimed           : INR {book['total_claim_amount'] / 1e7:,.2f} Cr")
        print(f"Rule-based exposure     : INR {book['total_exposure'] / 1e7:,.2f} Cr")
        if ev.get("availability", {}).get("validation", "roc_auc" in ev):
            print(f"OOT ROC-AUC / PR-AUC    : {ev['roc_auc']:.4f} / {ev['pr_auc']:.4f}")
        else:
            print(f"Validation              : {ev.get('mode', 'unlabeled')} - no labelled holdout metrics reported")
        print(f"Top 5% audit ({hl['top5_claims']:,} claims): exposure INR {hl['top5_exposure'] / 1e7:,.2f} Cr -> expected savings INR {hl['top5_expected_savings'] / 1e7:,.2f} Cr")
        print(f"Top {hl['top250_claims']} claims        : exposure INR {hl['top250_exposure'] / 1e7:,.2f} Cr -> expected savings INR {hl['top250_expected_savings'] / 1e7:,.2f} Cr")
        print(f"Artifacts               : {PROCESSED_DIR}")
        print(f"Reports                 : {REPORTS_DIR}")
        print("Next: streamlit run dashboard/app.py   |   Power BI CSVs: data/powerbi/")
    except Exception as exc:  # noqa: BLE001
        print(f"(Summary skipped: {exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
