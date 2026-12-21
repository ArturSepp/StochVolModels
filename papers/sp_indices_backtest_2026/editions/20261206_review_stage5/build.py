"""Rebuild the advisor paper using its exact revision-14 sources and Stage 5 evidence."""
import argparse,hashlib,json,shutil,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tables import manuscript,render
JOB="sp_indices_business_white_paper_20261206_rev15"
TEX="sp_indices_backtest_2026.tex"
def sha(f):
    with f.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def tree(d):return {f.relative_to(d).as_posix():sha(f) for f in sorted(d.rglob("*")) if f.is_file()}
def build(p,out,archive):
    p=p.resolve();out=out.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError("Choose a new output folder outside the project")
    out.mkdir(exist_ok=False,parents=True)
    prev=p/"editions/20261206_review_stage4"
    saved=json.loads((prev/"verification.json").read_bytes())
    source=prev/"paper" if (prev/"paper").exists() else p/"paper"
    expected=saved["sources"]|{saved["edition"]+".pdf":saved["published_pdf_sha256"]}
    assert tree(source)==expected
    evidence=HERE/"evidence"
    pins=json.loads((HERE/"inputs.json").read_bytes())
    assert tree(evidence)==pins["evidence"]
    for n,d in pins["paper_inputs"].items():
        if sha(p/n)!=d:raise ValueError("Changed project input "+n)
    for n,d in pins["editional_inputs"].items():assert sha(HERE/n)==d,n
    archive=archive or p/"private/review_stage5_20261206/numerical_run.zip"
    assert sha(archive)==pins["numerical_archive"]
    paper=out/"paper"
    for name in saved["sources"]:
        dest=paper/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if name==TEX:dest.write_text(manuscript(source/name),encoding="utf-8")
        else:shutil.copyfile(source/name,dest)
    for n in ("stage5_client.tex","stage5_factor.tex","stage5_allocation.tex"):shutil.copyfile(HERE/n,paper/n)
    (paper/"stage5_tables.tex").write_text(render(evidence),encoding="ascii")
    shutil.copyfile(evidence/"rolling_alpha.pdf",paper/"figures/stage5_rolling_alpha.pdf")
    sources=tree(paper)
    for i in range(1,4):
        with (out/f"tex-pass-{i}.log").open("wb") as log:
            subprocess.run(["pdflatex","--disable-installer","-no-shell-escape","-halt-on-error","-interaction=nonstopmode","-jobname="+JOB,TEX],cwd=paper,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(paper/(JOB+".log")).read_text(encoding="utf-8",errors="replace")
    for flag in ("Overfull","undefined references","multiply defined","Rerun to get","LaTeX Warning: Reference","LaTeX Warning: Citation"):
        if flag in log:raise ValueError(flag)
    pdf=paper/(JOB+".pdf")
    body=subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",pdf,"-"])
    words=" ".join(body.decode().split())
    for phrase in ("Counting a client","Held-out attribution and input sensitivity","The investment decision at matched risk","Financed covered","3.72%","9.27%","1.43%","Treasury-bill"):
        if phrase not in words:raise ValueError("Missing text "+phrase)
    with TemporaryDirectory(dir=out) as temp:
        subprocess.run(["pdftoppm","-r","120",pdf,Path(temp)/"p"],check=True,capture_output=True)
        pages=[sha(f) for f in sorted(Path(temp).glob("*.ppm"),key=lambda f:int(f.stem.split("-")[-1]))]
    receipt=dict(edition=JOB,series=saved["series"],estimator=saved["estimator"],flags=saved["flags"],sources=sources,
                 code={f.name:sha(f) for f in HERE.glob("*.py")},inputs=sha(HERE/"inputs.json"),prior=sha(prev/"verification.json"),
                 pages=len(pages),page_hashes_120dpi=pages,document_text_sha256=hashlib.sha256(body).hexdigest(),published_pdf_sha256=sha(pdf))
    if (HERE/"verification.json").exists():
        ref=json.loads((HERE/"verification.json").read_bytes())
        for k in receipt.keys()-{"published_pdf_sha256"}:
            if receipt[k]!=ref[k]:raise ValueError("Changed edition "+k)
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print("Verified",len(pages),"pages including the new Stage 5 exhibits.")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--project",type=Path,default=HERE.parents[1])
    a.add_argument("--out",type=Path,required=True);a.add_argument("--archive",type=Path)
    options=a.parse_args();build(options.project,options.out,options.archive)

