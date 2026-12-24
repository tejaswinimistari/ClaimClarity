"""Flatten a generated medical demo into one portable, explicitly selected CSV."""
from pathlib import Path
import pandas as pd


def export(raw: Path, destination: Path):
    if not (raw / "generation_summary.json").exists():
        raise ValueError("Select a generated demo folder.")
    df = pd.read_csv(raw / "claims.csv")
    for table, key, aliases in [
        ("patients", "patient_id", {"age": "patient_age", "city": "patient_city", "state": "patient_state"}),
        ("hospitals", "hospital_id", {"city": "hospital_city", "state": "hospital_state", "tier": "hospital_tier", "bed_count": "hospital_bed_count"}),
        ("doctors", "doctor_id", {"specialization": "doctor_specialization", "primary_hospital_id": "doctor_primary_hospital_id",
                                  "secondary_hospital_id": "doctor_secondary_hospital_id", "experience_years": "doctor_experience_years"}),
        ("procedures", "procedure_code", {"category": "procedure_category", "complexity": "procedure_complexity"}),
    ]:
        df = df.merge(pd.read_csv(raw / f"{table}.csv").rename(columns=aliases), on=key, how="left", validate="m:1")
    outcomes = pd.read_csv(raw / "claim_ground_truth.csv")[["claim_id", "is_fraud", "fraud_type", "leakage_amount"]]
    df = df.merge(outcomes, on="claim_id", how="left", validate="1:1")
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False, encoding="utf-8-sig")
    print(f"{len(df):,} synthetic claims, {len(df.columns)} columns -> {destination}")


if __name__ == "__main__":
    import sys
    export(Path(sys.argv[1]), Path("real dataset/Synthetic_Medical_Claims.csv"))
