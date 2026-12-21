"""Offline reproduction and validation of the 60/40 portfolio stress comparison. Use an empty output path."""
import argparse,hashlib,json,sys,subprocess,tempfile
from importlib.metadata import version
from pathlib import Path
E=Path(__file__).resolve().parent
JOB='sp_indices_business_white_paper_20261221_rev28'
TEX='sp_indices_backtest_2026.tex'
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def invoke(args,**kw):subprocess.run(list(map(str,args)),check=True,**kw)
def text(pdf):
    raw=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(pdf),'-'])
    pages=[' '.join(i.split()[:-1]) for i in raw.decode('utf8').split('\f') if i.strip()]
    return pages,hashlib.sha256(raw).hexdigest()
def main(project,out):
    old=project/'editions/20261221_client_stress'
    ref=read(old/'verification.json')
    archive=old/'paper'
    if not archive.is_dir():archive=project/'paper'
    basepdf=archive/(ref['edition']+'.pdf')
    assert sha(basepdf)==ref['published_pdf_sha256']
    assert not out.is_relative_to(project) and not out.is_relative_to(E)
    out.mkdir(parents=True,exist_ok=False)
    paper=out/'paper'
    invoke([sys.executable,'-IBu',E/'update.py',project,out])
    sources={f.relative_to(paper).as_posix():sha(f) for f in paper.rglob('*') if f.is_file()}
    assert len(sources)==len(ref['sources'])
    for name in ['portfolio_stress.csv','portfolio_paths.csv']:
        assert sha(out/name)==sha(E/'evidence'/name),name
    changed={k for k,v in sources.items() if ref['sources'].get(k)!=v}
    assert changed=={TEX,'advisor_tables.tex','stage5_client.tex','figures/client_stress.pdf'},changed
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
    assert len(b)==len(a)==63, (len(a),len(b))
    same=[i for i,(old_page,new_page) in enumerate(zip(a,b),1) if old_page==new_page]
    assert set(range(1,64))-set(same)=={19,20}
    assert a[18].split('3.2 Risk proxies')[0] == b[18].split('3.2 Risk proxies')[0]
    required={19:['60/40','SPTGGUT','48%','32%','20%','13.01','22.80','14.14','23.90','11.27','20.00',
              '+12.81','4.25','+12.30','5.52','+12.82','4.20','2.80','1.74','2.87','0.52','4.22'],
              20:['Portfolio returns and drawdowns against 60/40','US autocall ladder','30.82','8.92','10.95',
              '5.51','10.41','10.24','2.60','1.92','0.529','0.297','1.28%','2.63%']}
    for k,checks in required.items():
        for s in checks:assert s in b[k-1],(k,s)
    assert all('??' not in x and len(x)>100 for x in b)
    print('Text and tables checked. Rendering all pages.')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        invoke(['pdftoppm','-r','120',pdf,Path(tmp)/'page'],capture_output=True)
        renders=[sha(f) for f in sorted(Path(tmp).glob('page-*.ppm'),key=lambda k:int(k.stem.split('-')[-1]))]
    assert len(set(renders))==len(b)
    checks=ref['study']
    for n in same:
        assert renders[n-1]==ref['page_hashes_120dpi'][n-1],n
    assert sha(project/"editions/20261221_long_only/evidence/matched.csv")==ref["portfolio_source_sha256"]
    manifest={f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file() and not f.is_relative_to(E/'paper') and f.name!='verification.json' and '__pycache__' not in f.parts}
    report=dict(edition=JOB,previous=ref['edition'],pages=len(b),sources=sources,edition_files=manifest,series=ref['series'],
        estimator=ref['estimator'],flags=ref['flags'],autocall_source='editions/20261221_benchmarks/inputs/comparison.csv, SOLATCLU',
        study=checks,portfolio_source_sha256=ref['portfolio_source_sha256'],
        brc_daily_sha256=sha(project/'replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet'),
        benchmark_sha256=sha(project/'replication/.market_cache/SPTGGUT_Index_PX_LAST.csv'),
        client_stress=dict(pages=[19,20],weight=.20,unrebalanced=True,benchmark_weight=.80,benchmark='SPTGGUT Index',
                           window_count=2,portfolios=3,common_closes=[39,232],us_closes=[42,252],daily_portfolio_observations=859),
        source_sha256=sha(project/'editions/20261221_benchmarks/inputs/comparison.csv'),
        long_only_annual_fits=110,joint_refit_draws=400,unchanged_prior_text_pages=same,page_hashes_120dpi=renders,document_text_sha256=txt,published_pdf_sha256=sha(pdf),
        packages={k:version(k) for k in ('numpy','pandas','scipy','pandas_market_calendars','matplotlib','pyarrow')})
    if (E/'verification.json').exists():
        verified=read(E/'verification.json')
        assert verified['edition_files']==manifest and verified['sources']==sources
        assert verified['document_text_sha256']==txt
        assert verified['page_hashes_120dpi']==renders
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Verified',len(b),'pages and',len(sources),'source files.',sha(pdf))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    o=p.parse_args()
    main(o.project.resolve(),o.out.resolve())
