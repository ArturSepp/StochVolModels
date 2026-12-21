"""Rebuild revision 12, create the Stage 3 exhibits and validate revision 13."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from paper_tables import tables,manuscript
TEX="sp_indices_backtest_2026.tex"
JOB="sp_indices_business_white_paper_20261206_rev13"
def sha(f):
    with f.open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()
def tree(folder):return {f.relative_to(folder).as_posix():sha(f) for f in sorted(folder.rglob("*")) if f.is_file()}
def build(a):
    p=a.project.resolve();out=a.out.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError("Use a fresh directory outside the paper project")
    out.mkdir(parents=True,exist_ok=False)
    ed=p/"editions/20261206_review_stage2";control=json.loads((ed/"verification.json").read_bytes())
    previous=ed/"paper"/TEX
    if not previous.exists():previous=p/"paper"/TEX
    if sha(previous)!=control["sources"][TEX]: raise ValueError("Revision 12 manuscript differs")
    cb=a.previous_build or out/"control"
    if not a.previous_build:
        subprocess.run([sys.executable,"-IBu",ed/"build.py","--project",p,"--manuscript",previous,"--out",cb],check=True)
    checked=json.loads((cb/"verification.json").read_bytes())
    assert all(v==checked[k] for k,v in control.items() if k!="published_pdf_sha256")
    evidence=HERE/"evidence"
    manifest=json.loads((HERE/"inputs.json").read_bytes())
    for name,h in manifest["paper_inputs"].items():
        if sha(p/name)!=h:raise ValueError("Source changed: "+name)
    bundle=a.archive or p/"private/review_stage3_20261206/numerical_run.zip"
    assert sha(bundle)==manifest["numerical_archive"]
    assert tree(evidence)==manifest["evidence"]
    paper=out/"paper";paper.mkdir()
    for name,h in control["sources"].items():
        f=cb/"paper"/name
        assert sha(f)==h
        dest=paper/name;dest.parent.mkdir(exist_ok=True,parents=True)
        if name!=TEX:shutil.copyfile(f,dest)
    (paper/TEX).write_text(manuscript(previous),encoding="utf-8")
    shutil.copyfile(HERE/"stage3_section.tex",paper/"stage3_section.tex")
    (paper/"stage3_tables.tex").write_text(tables(evidence),encoding="ascii")
    sources=tree(paper)
    for i in range(1,4):
        with (out/f"tex-pass-{i}.log").open("wb") as log:
            subprocess.run(["pdflatex","--disable-installer","-no-shell-escape","-halt-on-error","-interaction=nonstopmode","-jobname="+JOB,TEX],cwd=paper,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(paper/(JOB+".log")).read_text(encoding="utf-8",errors="replace")
    if any(msg in log for msg in ("undefined references","multiply defined","Rerun to get","Overfull","LaTeX Warning: Reference","LaTeX Warning: Citation")):raise ValueError("Unresolved reference or overflowing typeset content")
    pdf=paper/(JOB+".pdf")
    body=subprocess.check_output(["pdftotext","-enc","UTF-8","-layout",pdf,"-"])
    text=" ".join(body.decode().split())
    for phrase in ("7.54%","7.16%","0.68%","Exchange evidence for the Nikkei smile","Correlation and simulation precision","65,536","760 funded","37 common funded"):
        if phrase not in text:raise ValueError("Missing result: "+phrase)
    with TemporaryDirectory(dir=out) as tmp:
        subprocess.run(["pdftoppm","-r","120",pdf,Path(tmp)/"p"],capture_output=True,check=True)
        pages=sorted(Path(tmp).glob("*.ppm"),key=lambda f:int(f.stem.split("-")[-1]))
        hashes=[sha(f) for f in pages]
    receipt=dict(edition=JOB,series=control["series"],estimator=control["estimator"],flags=control["flags"],sources=sources,
                 code={f.name:sha(f) for f in sorted(HERE.glob("*.py"))},inputs=sha(HERE/"inputs.json"),
                 prior=sha(ed/"verification.json"),pages=len(hashes),page_hashes_120dpi=hashes,
                 document_text_sha256=hashlib.sha256(body).hexdigest(),published_pdf_sha256=sha(pdf))
    expected=HERE/"verification.json"
    if expected.exists():
        original=json.loads(expected.read_bytes())
        for k in receipt.keys()-{"published_pdf_sha256"}:
            if receipt[k]!=original[k]:raise ValueError("Edition differs: "+k)
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(f"Verified {len(hashes)} pages; previous {control['pages']} pages; {len(sources)} sources.")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--project",type=Path,default=HERE.parents[1]);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--previous-build",type=Path);parser.add_argument("--archive",type=Path)
    build(parser.parse_args())

