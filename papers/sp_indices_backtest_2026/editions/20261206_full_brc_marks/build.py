"""Build revision 22 against the complete reference manuscript and its own reviewed page manifest."""
import argparse,hashlib,json,re,shutil,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent
PREV="sp_indices_business_white_paper_20261206_rev21"
JOB="sp_indices_business_white_paper_20261206_rev22"
TEX="sp_indices_backtest_2026.tex"
def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(p,obj):p.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
def build(project,out,evidence):
    sys.path.insert(0,str(HERE))
    from appendix import render
    inputs=read(evidence/"inputs.json")
    for name,digest in inputs["inputs"].items():
        if sha(project/name)!=digest:raise ValueError("Source input mismatch "+name)
    from acceptance import check
    check(evidence,HERE/"evidence",sha)
    if render(evidence)!=(HERE/"full_brc_marks.tex").read_text(encoding="utf8"):
        raise ValueError("Numerical evidence differs from the reviewed appendix")
    p=project.resolve();out=out.resolve()
    if out.is_relative_to(p) or p.is_relative_to(out):raise ValueError("Choose an independent fresh build folder")
    old=p/"editions/20261206_full_accrual_marks";receipt=read(old/"verification.json")
    reference=old/"paper" if (old/"paper").is_dir() else p/"paper"
    assert sha(reference/(PREV+".pdf"))==receipt["published_pdf_sha256"]
    assert receipt["series"]["issuance_margin"]==.02 and receipt["series"]["scenario"]=="estimated_6m" and receipt["series"]["cash_total_return"]=="BIL_TR"
    out.mkdir(parents=True,exist_ok=False);paper=out/"paper"
    for name,d in receipt["sources"].items():
        f=reference/name;dst=paper/name
        if sha(f)!=d:raise ValueError("Changed reference source "+name)
        dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dst)
    manuscript=paper/TEX;text=manuscript.read_text(encoding="utf-8")
    key=r"\phantomsection\addcontentsline{toc}{section}{References}"
    assert text.count(key)==1
    manuscript.write_text(text.replace(key,"\\input{full_brc_marks}\n\\clearpage\n"+key),encoding="utf-8")
    shutil.copyfile(HERE/"full_brc_marks.tex",paper/"full_brc_marks.tex")
    sources={f.relative_to(paper).as_posix():sha(f) for f in paper.rglob("*") if f.is_file()}
    for i in (1,2,3):
        with (out/f"latex-{i}.log").open("wb") as log:
            subprocess.run(["pdflatex","--disable-installer","-no-shell-escape","-recorder","-synctex=1","-halt-on-error","-interaction=nonstopmode","-jobname="+JOB,TEX],cwd=paper,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(paper/(JOB+".log")).read_text(encoding="utf-8",errors="replace")
    for trouble in ("Overfull","undefined references","multiply defined","Rerun to get","LaTeX Warning: Reference","LaTeX Warning: Citation"):
        if trouble in log:raise ValueError(trouble)
    pdf=paper/(JOB+".pdf")
    body=subprocess.check_output(["pdftotext","-layout","-enc","UTF-8",pdf,"-"])
    words=" ".join(body.decode().split())
    for phrase in ("Funded equity exposure","359,904","Treasury-bill","issue terms under LogSV", "36 common-strike values", "upper barrier", "Lower-barrier control", "98 pricing", "reproduction of the main case", "designated endpoint marks", "Full accrual repricing", "114,943 remaining marks", "115,135 valuations", "BRC issue coupons, daily position values", "Contract valuations against the frozen main case","3.72%","9.27%","Replication of the reported results"):
        if phrase not in words:raise ValueError("Missing text "+phrase)
    with TemporaryDirectory(dir=out) as tmp:
        subprocess.run(["pdftoppm","-r","120",pdf,Path(tmp)/"page"],check=True,capture_output=True)
        pages=[sha(f) for f in sorted(Path(tmp).glob("*.ppm"),key=lambda f:int(f.stem.rsplit("-",1)[1]))]
    if len(pages)!=receipt["pages"]+1:raise ValueError("Unexpected pagination")
    if pages[1:55]!=receipt["page_hashes_120dpi"][1:55]:raise ValueError("A previously reviewed results page changed")
    if set(sources)^set(receipt["sources"])!={"full_brc_marks.tex"}:raise ValueError("Unexpected change in paper dependencies")
    if [k for k,v in receipt["sources"].items() if sources[k]!=v]!=[TEX]:raise ValueError("Unexpected manuscript changes")
    result=dict(edition=JOB,previous=PREV,series=receipt["series"],estimator=receipt["estimator"],flags=receipt["flags"],sources=sources,
                evidence_sha256={name:sha(evidence/name) for name in ("inputs.json","qualification.json","by_index.csv","flags.csv","issue_coupons.parquet","position_marks.parquet","brc_daily_comparison.parquet")},
                pages=len(pages),page_hashes_120dpi=pages,document_text_sha256=hashlib.sha256(body).hexdigest(),
                previous_receipt_sha256=sha(old/"verification.json"),published_pdf_sha256=sha(pdf))
    if (HERE/"reviewed.json").exists():
        expected=read(HERE/"reviewed.json")
        for k in result.keys()-{"published_pdf_sha256"}:
            if result[k]!=expected[k]:raise ValueError("Reviewed release differs in "+k)
    dump(out/"verification.json",result)
    print("Verified",len(pages),"pages and all retained numerical exhibits.")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--project",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--evidence",type=Path,default=HERE/"evidence")
    args=ap.parse_args();build(args.project,args.out,args.evidence)

