"""ClaimShield - run the SQL analyst query library, export CSV results + a markdown digest."""
from __future__ import annotations

import re
import sqlite3

import pandas as pd

from src.config import DB_PATH, REPORTS_DIR, SQL_DIR, ensure_dirs

QUERY_FILE = SQL_DIR / "analytics_queries.sql"


def parse_queries(text: str) -> list[dict]:
    """Split the query file into blocks delimited by lines starting with '-- @query:'."""
    parts = re.split(r"^--\s*@query:\s*(.+?)\s*$", text, flags=re.MULTILINE)
    queries = []
    for i in range(1, len(parts), 2):
        name = parts[i].strip()
        body = parts[i + 1]
        desc = ""
        lines = []
        for line in body.splitlines():
            if line.strip().lower().startswith("-- @description:"):
                desc = line.split(":", 1)[1].strip()
            elif line.strip().startswith("--"):
                continue
            else:
                lines.append(line)
        sql = "\n".join(lines).strip().rstrip(";").strip()
        if sql:
            queries.append({"name": name, "description": desc, "sql": sql})
    return queries


def run_sql_queries(write_markdown: bool = True) -> dict:
    ensure_dirs()
    out_dir = REPORTS_DIR / "sql"
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = parse_queries(QUERY_FILE.read_text(encoding="utf-8"))
    conn = sqlite3.connect(DB_PATH)
    results = {}
    md = ["# ClaimClarity - SQL Analysis Digest", "",
          f"Executed **{len(queries)}** queries from `sql/analytics_queries.sql` against `data/claimshield.db` (SQLite).",
          "Full result sets are saved in `reports/sql/<query>.csv`.", ""]
    try:
        for q in queries:
            df = pd.read_sql_query(q["sql"], conn)
            results[q["name"]] = df
            df.to_csv(out_dir / f"{q['name']}.csv", index=False, encoding="utf-8-sig")
            md.append(f"## {q['name']}")
            md.append("")
            if q["description"]:
                md.append(f"*{q['description']}*")
                md.append("")
            md.append(f"Rows returned: {len(df)}")
            md.append("")
            md.append("```text")
            md.append(df.head(12).to_string(index=False))
            md.append("```")
            md.append("")
    finally:
        conn.close()
    if write_markdown:
        (REPORTS_DIR / "sql_analysis.md").write_text("\n".join(md), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_sql_queries()
    for name, df in res.items():
        print(f"{name:<32} {len(df):>4} rows, {len(df.columns):>2} cols")
    print("\nData quality checks:")
    print(res["data_quality_checks"].to_string(index=False))
