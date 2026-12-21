"""Offline reproduction and validation of the monthly rebalancing comparison of 60/40 and the two client portfolios. Use an empty output path."""
import argparse,hashlib,json,sys,subprocess,tempfile
from importlib.metadata import version
from pathlib import Path
E=Path(__file__).resolve().parent
JOB='sp_indices_business_white_paper_20261221_rev30'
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
    old=project/'editions/20261221_portfolio_history'
    ref=read(old/'verification.json')
    archive=old/'paper'
    if not archive.is_dir():archive=project/'paper'
    basepdf=archive/(ref['edition']+'.pdf')
    assert sha(basepdf)==ref['published_pdf_sha256']
    assert not out.is_relative_to(project) and not out.is_relative_to(E)
    out.mkdir(parents=True,exist_ok=False)
    paper=out/'paper'
    invoke([sys.executable,'-IBu',E/'history.py','--project',project,'--out',out])
    invoke([sys.executable,'-IBu',E/'exhibit.py',project,out])
    sources={f.relative_to(paper).as_posix():sha(f) for f in paper.rglob('*') if f.is_file()}
    assert len(sources)==len(ref['sources'])
    for name in ['daily_portfolios.csv','daily_summary.csv','qis_ra.csv','qis_weekly.csv','monthly_rebalances.csv']:
        assert sha(out/name)==sha(E/'evidence'/name),name
    changed={k for k,v in sources.items() if ref['sources'].get(k)!=v}
    assert changed=={'client_full_history.tex','figures/client_full_history.pdf'},changed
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
    assert len(b)==len(a)==64, (len(a),len(b))
    same=[n for n in range(1,65) if a[n-1]==b[n-1]]
    assert set(range(1,65))-set(same)=={21}
    assert b[0].endswith('References 64')
    required={1:['3.2 Risk proxies for client portfolios with structured-product exposure',
                 'Rolling exposures to multi-asset tradable factors 22', '5 Conclusion 27'],
              19:['60/40','SPTGGUT','13.01','22.80','14.14','23.90','11.27','20.00'],
              20:['Portfolio returns and drawdowns against 60/40','US autocall ladder','30.82','8.92'],
              21:['Monthly rebalancing over the full common history','29 October 2010','24 November 2026',
                  '3,748','80% in 60/40','335.59','322.72','324.02','12.87','1.30','QIS risk-adjusted',
                  '222.72','224.02','235.59','7.56','7.59','7.82','9.66','9.95','0.604','0.610','0.614',
                  '21.69','23.48','21.21','0.70','0.67','26.2','2.7','21.53','23.89','22.80',
                  '14 October 2022','23 March 2020'],
              22:['Rolling exposures to multi-asset tradable factors','193 common monthly closes']}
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
        client_stress=ref['client_stress'],
        client_history=dict(page=21,opening_sp_weight=.20,opening_benchmark_weight=.80,unrebalanced=False,
                            rebalance='Last common close each completed month, effective from the next return',
                            subsequent_resets=192,first_reset='2010-11-30',last_reset='2026-10-30',added_trading_costs=0,
                            start='2010-10-29',end='2026-11-24',common_closes=3748,verified_overlap=507,
                            weekly_frequency='W-WED',weekly_observations=838,regression_returns=837,qis='6.1.2'),
        input_hashes={k:sha(project/k) for k in [
            'editions/20261221_benchmarks/inputs/comparison_indices.csv',
            'replication/whole_paper/wheels/qis-6.1.2-py3-none-any.whl',
            'replication/rosaa_snapshot/resources/fx_hedging_data_domestic_rates.csv',
            'editions/20261206_advisor/evidence/qis_Full.csv',
            'editions/20261221_portfolio_history/evidence/daily_portfolios.csv',
            'editions/20261221_portfolio_history/evidence/qis_ra.csv']},
        source_sha256=sha(project/'editions/20261221_benchmarks/inputs/comparison.csv'),
        long_only_annual_fits=110,joint_refit_draws=400,unchanged_prior_text_pages=same,page_hashes_120dpi=renders,document_text_sha256=txt,published_pdf_sha256=sha(pdf),
        packages={k:version(k) for k in ('numpy','pandas','scipy','pandas_market_calendars','matplotlib','pyarrow')})
    if (E/'verification.json').exists():
        verified=read(E/'verification.json')
        assert verified['input_hashes']==report['input_hashes']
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
