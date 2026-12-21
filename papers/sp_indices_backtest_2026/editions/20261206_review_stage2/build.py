"""Rebuild the historical advisor control and current Stage 2 paper with pinned fit/TeX tools."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

HERE=Path(__file__).resolve().parent
TEX="sp_indices_backtest_2026.tex"
JOB="sp_indices_business_white_paper_20261206_rev12"

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def tree(folder):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}

def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def make_table(out):
    regimes=pd.read_csv(out/"regimes.csv").query("series=='medium_70'").set_index("regime")
    rows=[]
    for k,name in (("frozen_provisional","Archived, provisional"),("carry","Carried"),("market_model","Ridge estimate")):
        row=regimes.loc[k]
        rows.append(name+" & "+" & ".join(f"{int(row[col]):,}" for col in ("closes","funded_issues","vintage_closes"))+r"\\")
    return r"\newcommand{\stageTwoRows}{%"+"\n"+"\n".join(rows)+"%\n}\n"

def build(a):
    project=a.project.resolve()
    old=project/"editions/20261206_advisor"
    source=a.manuscript or project/"paper"/TEX
    bundle=a.desktop or project/"private/review_stage2_20261206/bloomberg_responses.zip"
    if digest(bundle)!="f86362cbe3a23e8e4c378735ad99e576494502b1fb8492ac17b701961541aae8":
        raise ValueError("Desktop responses differ from the versioned pilot")
    out=a.out.resolve()
    if out.is_relative_to(project) or project.is_relative_to(out):
        raise ValueError("Choose a fresh output directory outside the paper project")
    out.mkdir(parents=True,exist_ok=False)
    for var in ("MPLCONFIGDIR","NUMBA_CACHE_DIR","PYTHONPYCACHEPREFIX"):
        os.environ[var]=str(out/"cache"/var.lower())
    os.environ["MPLBACKEND"]="Agg"
    previous=a.reference or old/"paper"
    if digest(previous/TEX)!="8db07cb160697214607d4b04fd6e96dd123746ccf4092bf913352d1af43fa9fa":
        raise ValueError("The revision-11 manuscript differs from its receipt")
    original=json.loads((old/"verification.json").read_bytes())
    subprocess.run([sys.executable,"-IBu",old/"build.py","--project",project,"--manuscript",previous,"--out",out/"control"],check=True)
    prior=out/"control/paper"
    assert digest(prior/"advisor_tables.tex")==original["tables"]
    status=load("qualify").collect(project,bundle,out/"evidence")
    check=json.loads((HERE/"exchange_check.json").read_bytes())
    if a.jpx_raw and load("check_exchange").run(project,a.jpx_raw)!=check:
        raise ValueError("Independent exchange check differs from the retained audit")
    assert status["jpx_nodes"]==check["fixed_180_day_nodes"] and check["maximum_forward_difference_index_points"]<.01
    paper=out/"paper"
    paper.mkdir()
    keep=set(original["sources"]) | {"advisor_tables.tex"} | {
        f.relative_to(prior).as_posix() for f in (prior/"figures").glob("advisor_*")}
    for name in sorted(keep-{TEX}):
        dst=paper/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(prior/name,dst)
    shutil.copyfile(source,paper/TEX)
    (paper/"stage2_rows.tex").write_text(make_table(out/"evidence"),encoding="ascii")
    for pass_no in (1,2,3):
        with (out/f"tex-pass-{pass_no}.log").open("wb") as f:
            subprocess.run(["pdflatex","--disable-installer","-no-shell-escape","-recorder","-halt-on-error",
                            "-interaction=nonstopmode","-jobname="+JOB,TEX],cwd=paper,stdout=f,stderr=subprocess.STDOUT,check=True)
    log=(paper/(JOB+".log")).read_text(encoding="utf-8",errors="replace")
    if any(s in log for s in ("undefined references","multiply defined","Rerun to get","Overfull","LaTeX Warning: Reference","LaTeX Warning: Citation")):
        raise ValueError("Check final LaTeX log for bad boxes or references")
    pdf=paper/(JOB+".pdf")
    body=subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",pdf,"-"])
    words=" ".join(body.decode("utf-8").split())
    for phrase in ("7.54%","Exchange evidence for the Nikkei smile","70 fixed-field","34,510","2.96","Two-sided"):
        if phrase not in words:
            raise ValueError("Missing Stage 2 or main-case text: "+phrase)
    with TemporaryDirectory(dir=out) as tmp:
        prefix=Path(tmp)/"page"
        subprocess.run(["pdftoppm","-r","120",pdf,prefix],check=True,capture_output=True)
        pages=sorted(Path(tmp).glob("page-*.ppm"),key=lambda f:int(f.stem.split("-")[-1]))
        hashes=[digest(f) for f in pages]
    result=dict(edition=JOB,series=original["series"],estimator=original["estimator"],flags=original["flags"],
                revision11_receipt=digest(old/"verification.json"),desktop_snapshot=digest(bundle),
                input_manifest=digest(HERE/"inputs.json"),exchange_check=digest(HERE/"exchange_check.json"),
                code={p.name:digest(p) for p in sorted(HERE.glob("*.py"))},
                sources={f:digest(paper/f) for f in sorted(keep|{"stage2_rows.tex"})},evidence=tree(out/"evidence"),
                document_text_sha256=sha256(body).hexdigest(),page_hashes_120dpi=hashes,pages=len(hashes),
                published_pdf_sha256=digest(pdf),stage2=status)
    for name,value in json.loads((HERE/"inputs.json").read_bytes()).items():
        if digest(project/name)!=value:
            raise ValueError("Stage 2 input has changed: "+name)
    expected=HERE/"verification.json"
    if expected.exists():
        saved=json.loads(expected.read_bytes())
        for k in result.keys()-{"published_pdf_sha256"}:
            if result[k]!=saved[k]: raise ValueError("Edition verification differs in "+k)
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"Verified {len(hashes)} pages, {status['fixed_observations']} fixed-field readings and {status['qualified_dates']} qualified dates.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=HERE.parents[1])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--desktop",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--manuscript",type=Path)
    parser.add_argument("--jpx-raw",type=Path)
    build(parser.parse_args())

