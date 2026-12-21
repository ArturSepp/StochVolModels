"""Offline reproduction and validation of the MATF rates interpretation. Use an empty output path."""
import argparse,hashlib,json,sys,shutil,subprocess,os,tempfile
from importlib.metadata import version
from pathlib import Path
E=Path(__file__).resolve().parent
JOB='sp_indices_business_white_paper_20261221_rev26'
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
    old=project/'editions/20261221_long_only'
    ref=read(old/'verification.json')
    archive=old/'paper'
    if not archive.is_dir():archive=project/'paper'
    basepdf=archive/(ref['edition']+'.pdf')
    assert sha(basepdf)==ref['published_pdf_sha256']
    assert not out.is_relative_to(project) and not out.is_relative_to(E)
    out.mkdir(parents=True,exist_ok=False)
    paper=out/'paper'
    invoke([sys.executable,'-IBu',old/'check.py',project,old/'evidence'])
    if evidence!=(E/'evidence'):
        import pandas as pd
        for f in (E/'evidence').glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(evidence/f.name),atol=1e-7,rtol=1e-8)
    invoke([sys.executable,'-IBu',E/'update.py',project,out,evidence])
    sources={f.relative_to(paper).as_posix():sha(f) for f in paper.rglob('*') if f.is_file()}
    assert len(sources)==len(ref['sources'])+2
    if evidence==E/'evidence':
        assert sha(out/'discount_summary.csv')==sha(E/'discount_summary.csv')
    else:
        pd.testing.assert_frame_equal(pd.read_csv(out/'discount_summary.csv'),pd.read_csv(E/'discount_summary.csv'),atol=1e-7,rtol=1e-8)
    changed={k for k,v in sources.items() if ref['sources'].get(k)!=v}
    assert changed=={TEX,'matf_autocall.tex','rates.tex','figures/rates_diagnostic.pdf'},changed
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
    assert len(b)==63 and len(a)==62
    excluded={1,16,25,62}
    same=[]
    for n,page in enumerate(a,1):
        if page==b[n-1+(n>=50)]:same.append(n)
        else:assert n in excluded,(n,page[:60])
    required={1:['eleven USD indices','99.82%','4.59'],11:['535.28','1,198'],13:['5.38','3.89','12.45'],
              14:['4.588','7.3670','7.3525','1.444','20.27','20.99'],15:['9.97','5.38','4.59','6.06'],
              16:['0.412','0.115','0.0154','0.539','0.0247'],17:['54.1','11.65','1.87'],18:['6.43','6.08','3.89'],
              21:['73.28','74.14','0.824'],22:['0.0088','0.5388','0.0056','0.0081','0.0058'],
              25:['0.539','0.009','72.42','73.23','59.8','D.3'],42:['0.73','1.85'],45:['3.46','2.81'],46:['0.21'],
              48:['1.33','2.74','6.70'],49:['59.8','6.55'],53:['9.97','5.48','2.53'],
              50:['0.98','2.94','0.5388','0.0088','1.79','1.75','0.45','0.328','0.232','0.525'],
              54:['288','21 matched'],55:['0.337'],63:['20261221','Solactive']}
    for k,checks in required.items():
        for s in checks:assert s in b[k-1],(k,s)
    assert all('??' not in x and len(x)>100 for x in b)
    print('Text and tables checked. Rendering all pages.')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        invoke(['pdftoppm','-r','120',pdf,Path(tmp)/'page'],capture_output=True)
        renders=[sha(f) for f in sorted(Path(tmp).glob('page-*.ppm'),key=lambda k:int(k.stem.split('-')[-1]))]
    assert len(set(renders))==len(b)
    checks=ref['study']
    for n in (13,14,15,17,18,21,22,23,24,26,48,49):
        assert renders[n-1]==ref['page_hashes_120dpi'][n-1],n
    manifest={f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file() and f.name!='verification.json' and '__pycache__' not in f.parts}
    report=dict(edition=JOB,previous=ref['edition'],pages=len(b),sources=sources,edition_files=manifest,series=ref['series'],
        estimator=ref['estimator'],flags=ref['flags'],autocall_source='editions/20261221_benchmarks/inputs/comparison.csv, SOLATCLU',
        study=checks,portfolio_source_sha256=sha(old/'evidence/matched.csv'),source_sha256=sha(project/'editions/20261221_benchmarks/inputs/comparison.csv'),
        long_only_annual_fits=110,joint_refit_draws=400,unchanged_prior_text_pages=same,page_hashes_120dpi=renders,document_text_sha256=txt,published_pdf_sha256=sha(pdf),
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







