"""Build the Stage 4 advisor edition from its verified predecessor and dated evidence."""
import argparse,hashlib,json,shutil,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tables import render,manuscript

TEX="sp_indices_backtest_2026.tex"
JOB="sp_indices_business_white_paper_20261206_rev14"
def sha(f):
    with f.open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def tree(p):return {f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob("*")) if f.is_file()}

def build(a):
    p=a.project.resolve();out=a.out.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError("Choose a fresh output directory outside the project")
    out.mkdir(parents=True,exist_ok=False)
    prev=p/"editions/20261206_review_stage3";saved=json.loads((prev/"verification.json").read_bytes())
    ctrl=a.previous_build or out/"control"
    if not a.previous_build:
        subprocess.run([sys.executable,"-IBu",prev/"build.py","--project",p,"--out",ctrl],check=True)
    recent=json.loads((ctrl/"verification.json").read_bytes())
    assert all(recent[k]==v for k,v in saved.items() if k!="published_pdf_sha256")
    ev=HERE/"evidence";inputs=json.loads((HERE/"inputs.json").read_bytes())
    for k,v in inputs["paper_inputs"].items():
        if sha(p/k)!=v:raise ValueError("Changed source "+k)
    assert tree(ev)==inputs["evidence"]
    bundle=a.archive or p/"private/review_stage4_20261206/numerical_run.zip"
    assert sha(bundle)==inputs["numerical_archive"]
    for n,d in inputs["editional_inputs"].items():assert sha(HERE/n)==d
    paper=out/"paper";paper.mkdir()
    for name,d in saved["sources"].items():
        source=ctrl/"paper"/name;assert sha(source)==d
        dest=paper/name;dest.parent.mkdir(exist_ok=True,parents=True)
        if name==TEX:dest.write_text(manuscript(source),encoding="utf-8")
        else:shutil.copyfile(source,dest)
    shutil.copyfile(HERE/"stage4_section.tex",paper/"stage4_section.tex")
    (paper/"stage4_tables.tex").write_text(render(ev),encoding="ascii")
    sources=tree(paper)
    for i in range(1,4):
        with (out/f"tex-pass-{i}.log").open("wb") as log:
            subprocess.run(["pdflatex","--disable-installer","-no-shell-escape","-halt-on-error","-interaction=nonstopmode","-jobname="+JOB,TEX],cwd=paper,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(paper/(JOB+".log")).read_text(encoding="utf-8",errors="replace")
    for warning in ("undefined references","multiply defined","Rerun to get","Overfull","LaTeX Warning: Reference","LaTeX Warning: Citation"):
        if warning in log:raise ValueError(warning)
    pdf=paper/(JOB+".pdf");body=subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",pdf,"-"])
    words=" ".join(body.decode().split())
    for phrase in ("7.54%","7.74%","3.42%","Dealer terms, fees and correlation","21 differed","8.55%","Treasury-bill","Retrying a missed monthly issue"):
        if phrase not in words:raise ValueError("Missing exhibit content "+phrase)
    with TemporaryDirectory(dir=out) as temp:
        subprocess.run(["pdftoppm","-r","120",pdf,Path(temp)/"p"],check=True,capture_output=True)
        pages=[sha(f) for f in sorted(Path(temp).glob("*.ppm"),key=lambda f:int(f.stem.split("-")[-1]))]
    receipt=dict(edition=JOB,series=saved["series"],estimator=saved["estimator"],flags=saved["flags"],sources=sources,
        code={f.name:sha(f) for f in sorted(HERE.glob("*.py"))},inputs=sha(HERE/"inputs.json"),prior=sha(prev/"verification.json"),
        pages=len(pages),page_hashes_120dpi=pages,document_text_sha256=hashlib.sha256(body).hexdigest(),published_pdf_sha256=sha(pdf))
    if (HERE/"verification.json").exists():
        orig=json.loads((HERE/"verification.json").read_bytes())
        for k in receipt.keys()-{"published_pdf_sha256"}:
            if receipt[k]!=orig[k]:raise ValueError("Changed release "+k)
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print("Verified previous",saved["pages"],"pages and current",len(pages),"pages.",flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--project",type=Path,default=HERE.parents[1])
    a.add_argument("--out",type=Path,required=True);a.add_argument("--previous-build",type=Path);a.add_argument("--archive",type=Path)
    build(a.parse_args())

