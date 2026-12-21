"""Rebuild the 6 December advisor edition from pinned ledgers in a fresh output folder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
JOB="sp_indices_business_white_paper_20261206_rev11"
TEX="sp_indices_backtest_2026.tex"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def generate(project, source, out):
    # The local edition imports only its own exhibit generator and the pinned Python environment.
    sys.path.insert(0,str(HERE))
    from exhibits import Exhibits
    frozen=project/"replication/whole_paper"
    inventory=json.loads((frozen/"frozen_inventory_20261206.json").read_text())
    out.mkdir(parents=True,exist_ok=False)
    paper=out/"paper"
    (paper/"figures").mkdir(parents=True)
    # The retained TeX programs and figures referenced by this manuscript are the inputs.
    # Generated advisor tables/figures must be regenerated even when supplied with the draft.
    dependencies={TEX}
    todo=[TEX]
    while todo:
        rel=todo.pop()
        body=(source/rel).read_text(encoding="utf-8")
        for name in re.findall(r"\\input\{([^}]+)\}",body):
            child=name if name.endswith(".tex") else name+".tex"
            if child!="advisor_tables.tex" and child not in dependencies:
                dependencies.add(child)
                todo.append(child)
        for fig in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}",body):
            if not fig.startswith("figures/advisor_"):
                dependencies.add(fig)
    dependencies.add("authorship-bars.sty")
    for rel in dependencies:
        path=source/rel
        if rel!=TEX and digest(path)!=inventory["paper/"+rel]:
            raise ValueError("Changed retained publication input: "+rel)
        shutil.copyfile(path,paper/rel)
    exhibits=Exhibits(project/"replication",out/"evidence",paper)
    exhibits.run()
    for path,sha in exhibits.inputs.items():
        if sha!=inventory["replication/"+path]:
            raise ValueError("Ledger differs from the qualified edition: "+path)
    lock=json.loads((frozen/"locks/tex-windows.json").read_text())
    binaries={name:digest(Path(shutil.which(name))) for name in lock["executables"]}
    if binaries!=lock["executables"]:
        raise ValueError("PDF tools differ from the qualified versions")
    command=["pdflatex","--disable-installer","-no-shell-escape","-recorder","-halt-on-error","-interaction=nonstopmode","-jobname="+JOB,TEX]
    for n in range(3):
        with (out/f"tex_pass_{n+1}.log").open("wb") as log:
            subprocess.run(command,cwd=paper,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(paper/(JOB+".log")).read_text(encoding="utf-8",errors="replace")
    if any(message in log for message in ("undefined references","multiply defined","Rerun to get","Overfull", "LaTeX Warning: Reference","LaTeX Warning: Citation")):
        raise ValueError("Inspect the final LaTeX log for unresolved references or bad boxes")
    resources={}
    for line in (paper/(JOB+".fls")).read_text(encoding="utf-8").splitlines():
        if not line.startswith("INPUT "): continue
        path=(paper/line[6:]).resolve()
        if path.is_relative_to(paper): continue
        ix=next((i for i,x in enumerate(path.parts) if x.lower()=="miktex"),None)
        if ix is None: raise ValueError("Unexpected external TeX input: "+str(path))
        key="/".join(path.parts[ix:])
        value=digest(path)
        if key in resources and value!=resources[key]: raise ValueError(key)
        if key in lock["inputs"] and value!=lock["inputs"][key]: raise ValueError(key)
        resources[key]=value
    pdf=paper/(JOB+".pdf")
    body=subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",pdf,"-"])
    text=body.decode("utf-8")
    for phrase in ("7.54%","Eighteen of 178","30.82%","2.06","23 bp","0.86","SSPA validation at matched maturity monitoring","Conclusion"):
        if phrase not in text and phrase not in " ".join(text.split()):
            raise ValueError("Missing verification text: "+phrase)
    with TemporaryDirectory(dir=out) as tmp:
        base=Path(tmp)
        subprocess.run(["pdftoppm","-r","120",pdf,base/"page"],check=True,capture_output=True)
        pages=sorted(base.glob("page-*.ppm"),key=lambda f:int(f.stem.split("-")[-1]))
        hashes=[digest(f) for f in pages]
    assert len(hashes)==len(text.split("\f"))-1
    receipt=dict(edition=JOB,python=sys.version,series=dict(scenario="estimated_6m",basis="cash_backed",issuance_margin=.02,composition="individual",brc_mark="coupon-accrual reporting",cash_total_return="BIL_TR"),
                 estimator=dict(cmas="Q3 2026 USD, eleven factors",beta_months=120,stat_alpha_months=120,sensitivity_months=60,prior="Global Equity",rates_vol_beta="<= 0",private_equity_beta=0,alpha_admission=1.0,sp_cap=.10),
                 flags=["nky_input_basis","return_endpoint_has_nky_estimate","funded_contracts_issued_on_estimate","nav_reconstructed","return_uses_recovery"],
                 sources={f:digest(source/f) for f in sorted(dependencies)},python_locks={f.name:digest(f) for f in sorted((frozen/"locks").glob("*.txt"))},
                 code={n:digest(HERE/n) for n in ("build.py","exhibits.py")},tools=binaries,tex_inputs=resources,
                 reference_inventory=digest(frozen/"frozen_inventory_20261206.json"),evidence={f.name:digest(f) for f in sorted((out/"evidence").glob("*"))},
                 tables=digest(paper/"advisor_tables.tex"),published_pdf_sha256=digest(pdf),pages=len(hashes),page_hashes_120dpi=hashes,text_sha256=hashlib.sha256(body).hexdigest())
    expected=HERE/"verification.json"
    if expected.exists():
        saved=json.loads(expected.read_text())
        for key in receipt.keys()-{"published_pdf_sha256"}:
            if receipt[key]!=saved[key]: raise ValueError("Rebuild differs in "+key)
    dump(out/"verification.json",receipt)
    print(f"Verified {len(hashes)} pages, {len(exhibits.inputs)} ledger and data inputs, and {len(receipt['evidence'])} evidence files.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=HERE.parents[1])
    p.add_argument("--manuscript",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    project=args.project.resolve()
    out=args.out.resolve()
    if out.is_relative_to(project) or project.is_relative_to(out): p.error("Use a fresh directory outside the project.")
    generate(project,(args.manuscript or project/"paper").resolve(),out)

