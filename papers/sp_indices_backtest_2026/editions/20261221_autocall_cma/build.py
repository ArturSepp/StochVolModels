"""Offline reproduction and validation of the autocall allocation study. Use an empty output path."""
import argparse,hashlib,json,sys,shutil,subprocess,os,tempfile
from importlib.metadata import version
from pathlib import Path
E=Path(__file__).resolve().parent
JOB='sp_indices_business_white_paper_20261221_rev24'
TEX='sp_indices_backtest_2026.tex'
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def invoke(args,**kw):subprocess.run(list(map(str,args)),check=True,**kw)
def text(pdf):
    raw=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(pdf),'-'])
    pages=[' '.join(i.split()[:-1]) for i in raw.decode('utf8').split('\f') if i.strip()]
    return pages,hashlib.sha256(raw).hexdigest()
def main(project,out,evidence):
    old=project/'editions/20261221_benchmarks'
    ref=read(old/'verification.json')
    archive=old/'paper'
    if not archive.is_dir():archive=project/'paper'
    basepdf=archive/(ref['edition']+'.pdf')
    assert sha(basepdf)==ref['published_pdf_sha256']
    assert not out.is_relative_to(project) and not out.is_relative_to(E)
    out.mkdir(parents=True,exist_ok=False)
    paper=out/'paper'
    invoke([sys.executable,'-IBu',E/'check.py',project,evidence])
    if evidence!=(E/'evidence'):
        import pandas as pd
        for f in (E/'evidence').glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(evidence/f.name),atol=1e-7,rtol=1e-8)
    invoke([sys.executable,'-IBu',E/'update.py',project,out,evidence])
    sources={f.relative_to(paper).as_posix():sha(f) for f in paper.rglob('*') if f.is_file()}
    assert len(sources)==len(ref['sources'])+4
    assert set(ref['sources']).issubset(sources)
    print('Numerical checks complete. Compiling the paper.')
    for i in range(3):
        with (out/f'latex-{i+1}.log').open('wb') as stream:
            invoke(['pdflatex','--disable-installer','-no-shell-escape','-halt-on-error','-recorder',
                 '-interaction=nonstopmode','-jobname='+JOB,TEX],cwd=paper,stdout=stream,stderr=subprocess.STDOUT)
    log=(paper/(JOB+'.log')).read_text(encoding='utf8',errors='replace')
    for item in ['Overfull','undefined references','multiply defined','Rerun to get','LaTeX Warning: Reference','LaTeX Warning: Citation']:
        if item in log:raise ValueError(item)
    pdf=paper/(JOB+'.pdf')
    a,_=text(basepdf)
    b,txt=text(pdf)
    assert len(b)==62 and len(a)==60
    excluded={1,9,10,13,14,15,16,17,18,20,21,22,23,24,34,35,45,46,47,48,49,50,51,60}
    same=[]
    for n,page in enumerate(a,1):
        if page==b[n-1+(n>13)+(n>23)]:same.append(n)
        else:assert n in excluded,(n,page[:60])
    required={1:['eleven USD indices','99.82%','0.033'],11:['535.28','1,198'],13:['6.06','1.46','10.84'],
              14:['0.705','7.3426','7.3423','0.033','2.59','3.04'],15:['6.76','6.06','0.71'],
              16:['0.414','0.148','0.0008'],17:['40.9','1.44','1.91'],18:['0.86','7.00','1.46'],
              21:['76.48','78.65','0.887'],25:['0.803','74.41','75.06','60.1'],
              48:['1.21','2.66','6.81'],49:['60.1','6.55'],52:['6.76','2.24','0.32'],
              53:['576','21 matched'],62:['20261221','Solactive']}
    for k,checks in required.items():
        for s in checks:assert s in b[k-1],(k,s)
    assert all('??' not in x and len(x)>100 for x in b)
    print('Text and tables checked. Rendering all pages.')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        invoke(['pdftoppm','-r','120',pdf,Path(tmp)/'page'],capture_output=True)
        renders=[sha(f) for f in sorted(Path(tmp).glob('page-*.ppm'),key=lambda k:int(k.stem.split('-')[-1]))]
    assert len(set(renders))==len(b)
    checks=read(evidence/'checks.json')
    manifest={f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file() and f.name!='verification.json' and '__pycache__' not in f.parts}
    report=dict(edition=JOB,previous=ref['edition'],pages=len(b),sources=sources,edition_files=manifest,series=ref['series'],
        estimator=ref['estimator'],flags=ref['flags'],autocall_source='editions/20261221_benchmarks/inputs/comparison.csv, SOLATCLU',
        study=checks,source_sha256=sha(old/'inputs/comparison.csv'),
        unchanged_prior_text_pages=same,page_hashes_120dpi=renders,document_text_sha256=txt,published_pdf_sha256=sha(pdf),
        packages={k:version(k) for k in ('numpy','pandas','scipy','pandas_market_calendars','matplotlib','pyarrow')})
    if (E/'verification.json').exists() and evidence==E/'evidence':
        verified=read(E/'verification.json')
        assert verified['document_text_sha256']==txt
        assert verified['page_hashes_120dpi']==renders
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Verified',len(b),'pages and',len(sources),'source files.',sha(pdf))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--evidence',type=Path,default=E/'evidence')
    o=p.parse_args()
    main(o.project.resolve(),o.out.resolve(),o.evidence.resolve())



