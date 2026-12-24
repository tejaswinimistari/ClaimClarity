"""Integration helpers for the upload-only dashboard."""
import io
from pathlib import Path
import json
import sqlite3
from zipfile import ZipFile
from streamlit.testing.v1 import AppTest
import pandas as pd
from src import analysis as A

ROOT = Path(__file__).resolve().parents[1]


def check(app):
    assert not app.exception and not app.error, [e.value for e in list(app.exception)+list(app.error)]
    return app


def fresh():
    app = check(AppTest.from_file(str(ROOT/"dashboard/app.py"), default_timeout=360).run())
    assert len(app.button)==9 and not app.sidebar.button and "analysis" not in app.session_state
    return app


def visit(app, name):
    pages = {b.label:b for b in app.sidebar.button}
    assert "Homepage" not in pages and "Home" not in pages
    if name=="Homepage":
        return check(app.button(key="brand_home").click().run())
    assert name in pages, (name, list(pages))
    button = pages[name]
    return check(button.click().run())


def upload(app, filename, content):
    if not app.sidebar.button:
        check(app.button(key="tile_1").click().run())
    else:
        visit(app, "Upload Data")
    if app.session_state.get("pending"):
        check(app.button(key="discard_yes").click().run())
    assert "analysis" not in app.session_state
    check(app.file_uploader(key="up_files").upload(filename,content,"text/csv").run())
    check(app.button(key="up_run").click().run())
    assert app.session_state["page"]=="Data Quality"
    return app.session_state["analysis"]


def walk(app):
    for b in list(app.sidebar.button):
        if b.key != "brand_home" and b.label not in ("Upload Data","Clear session"):
            visit(app,b.label)


def flexible():
    app = fresh()
    check(app.button(key="tile_0").click().run())
    assert app.button(key="brand_home").label.replace("**","")=="ClaimClarity"
    visit(app,"Homepage")
    data = b"Policy ID,Premium,Start Date,Line,Currency\n001,500,2024-01-02,Motor,USD\n002,,2024-02-29,Life,USD\n003,350,2025-04-03,Life,USD\n"
    a = upload(app,"policy.csv",data)
    assert a["meta"]["types"] == {"Policy ID":"Identifier","Premium":"Number","Start Date":"Date","Line":"Category","Currency":"Category"}
    assert a["tables"]["records"]["Policy ID"].iloc[0]=="001"
    assert a["tables"]["records"].Premium.sum()==850
    walk(app)
    assert "analysis" not in fresh().session_state
    other = upload(app,"notes.csv",b"Branch,Decision\nA,Accepted\nB,Rejected\n")
    assert other["meta"]["name"]=="notes" and not other.get("files")
    assert "Monthly Report" not in [b.label for b in app.sidebar.button]
    walk(app)
    visit(app,"Upload Data")
    assert app.session_state.get("pending")=="upload" and "analysis" in app.session_state
    check(app.button(key="discard_no").click().run())
    assert "analysis" in app.session_state
    check(app.button(key="clear").click().run())
    assert "analysis" in app.session_state and app.session_state.get("pending")=="clear"
    check(app.button(key="discard_yes").click().run())
    assert "analysis" not in app.session_state and not app.sidebar.button
    assert not (ROOT/"data/datasets/registry.json").exists()


def formats():
    data = pd.DataFrame({"Customer ID":["0001","0002"], "Premium":[100,200], "Currency":["USD","EUR"]})
    for ext in ("parquet","json","jsonl","xlsx","csv","tsv"):
        buf=io.BytesIO()
        if ext=="xlsx":
            data.to_excel(buf,index=False)
        elif ext=="parquet":
            data.to_parquet(buf,index=False)
        elif ext.startswith("json"):
            buf.write(data.to_json(orient="records",lines=ext=="jsonl").encode())
        else:
            data.to_csv(buf,index=False,sep="\t" if ext=="tsv" else ",")
        result=A.prepare([("new."+ext, buf.getvalue())])
        assert result["tables"]["records"].iloc[0,0]=="0001", ext
        assert result["meta"]["blocked"]==["Premium"], ext
    for data in (b"",b"header\n",b"x,y\nNull,N/A"):
        try:
            A.prepare([("bad.csv",data)])
        except A.IngestError:
            continue
        raise AssertionError("Empty input was accepted")
    data=b'code,price\n123,5\n123,5\n'
    assert len(A.prepare([("test.csv",data)],deduplicate=True)["tables"]["records"])==1
    assert len(A.prepare([("test.csv",data)])["tables"]["records"])==2


def complaints():
    src=next((ROOT/"real dataset").glob("Insurance_Company_Complaints*.csv"))
    app=fresh()
    result=upload(app,src.name,src.read_bytes())
    assert result["meta"]["n_files"]==20537
    assert result["meta"]["quality"]["duplicates"]==783
    d=result["tables"]["complaints"]
    assert len(d)==37484
    assert round(d.drop_duplicates(["File No.","Company"]).Recovery.sum(),2)==24306633.29
    with ZipFile(io.BytesIO(result["bundle"])) as z, sqlite3.connect(":memory:") as db:
        db.deserialize(z.read("data/claimshield.db"))
        assert db.execute("select count(*) from Files where Status='Closed'").fetchone()[0]==19993
        assert db.execute("select count(*),round(sum(Recovery),2) from CompanyRecoveries").fetchone()==(21005,24306633.29)
        assert len([f for f in z.namelist() if f.startswith("data/powerbi/")])==4
        assert not any("raw/" in f for f in z.namelist())
    walk(app)
    visit(app,"Complaint Register")
    check(app.selectbox(key="case_year").select(2022).run())
    check(app.text_input(key="case_search").set_value("nonexistent").run())
    visit(app,"Homepage")
    assert not app.sidebar.button
    check(app.button(key="home_clear").click().run())
    check(app.button(key="discard_yes").click().run())
    assert "analysis" not in app.session_state


def sample():
    src=ROOT/"real dataset/Synthetic_Medical_Claims.csv"
    app=fresh()
    result=upload(app,src.name,src.read_bytes())
    assert result["meta"]["n_claims"]==29_266 and result["meta"]["kind"]=="medical"
    assert result["meta"]["label_mode"]=="labeled"
    metrics=json.loads(result["files"]["data/processed/model_metrics.json"])
    assert round(metrics["headline"]["total_rule_exposure"]/1e7,2)==39.39, metrics["headline"]
    assert result["tables"]["doctors"]["secondary_hospital_id"].eq("").any()
    with ZipFile(io.BytesIO(result["bundle"])) as z:
        assert {"data/claimshield.db", "data/processed/shap_values.parquet", "data/powerbi/FactClaims.csv"} <= set(z.namelist())
        assert "data/powerbi/ClaimClarity_Theme.json" in z.namelist()
        assert z.read("reports/ClaimClarity_Monthly_Leakage_Report_LATEST.md").startswith(b"# ClaimClarity")
        assert not any("raw/" in f for f in z.namelist())
    walk(app)
    visit(app,"Audit Worklist")
    check(app.selectbox(key="wl_limit").select("Top 500").run())
    assert len(app.dataframe[0].value)==500
    check(app.selectbox(key="wl_stay").select("Over 10 days").run())
    assert len(app.dataframe[0].value)==148 and (app.dataframe[0].value["Stay (days)"]>10).all()
    visit(app,"Homepage")
    assert app.session_state["analysis"]["meta"]["n_claims"]==29266
    check(app.button(key="tile_3").click().run())
    visit(app,"What-If Simulator")
    check(app.slider(key="confirm_rate").set_value(.50).run())
    visit(app,"Homepage")
    assert not app.sidebar.button
    check(app.button(key="home_clear").click().run())
    check(app.button(key="discard_yes").click().run())
    assert "analysis" not in app.session_state


def insurance():
    rows = b"""Policy ID,Claim No,Earned Premium,Incurred Losses,Start Date,End Date,Claim Amount,Paid Amount
001,122,100,40,2024-06-01,2024-02-01,10,50
002,200,200,110,2024-02-01,2024-11-01,10,1"""
    app=fresh()
    result=upload(app,"motor.csv",rows)
    metrics, flags=A.insurance_summary(result["tables"]["records"],result["meta"])
    assert {m["label"]:m["value"] for m in metrics}["Loss ratio"]=="50.0%"
    assert {k:int(v.sum()) for k,v in flags.items()}=={"End before start":1,"Payment above billed amount":1}
    walk(app)
    result=A.prepare([("partial.csv",rows.replace(b",110,",b",,"))])
    assert "Loss ratio" not in [m["label"] for m in A.insurance_summary(result["tables"]["records"],result["meta"])[0]]
    result=A.prepare([("currencies.csv",b"Product,Premium\nA,$400\nB,EUR 300")])
    assert result["meta"]["blocked"]==["Premium"] and result["tables"]["records"].Premium.iloc[0]=="$400"


def isolation():
    one,two = fresh(),fresh()
    upload(one,"A.csv",b"Policy ID,Premium\n001,9999")
    upload(two,"B.csv",b"Complaint ID,Insurer,Opened,Complaint Status\n002,B,2025-09-01,Open")
    assert "Companies" in [b.label for b in two.sidebar.button]
    walk(two)
    visit(one,"Records")
    assert one.dataframe[0].value["Policy ID"].tolist()==["001"]
    check(one.button(key="clear").click().run())
    check(one.button(key="discard_yes").click().run())
    visit(two,"Complaint Register")
    assert two.dataframe[0].value["File No."].tolist()==["002"]
    assert not (ROOT/"data/raw/complaints.csv").exists()
