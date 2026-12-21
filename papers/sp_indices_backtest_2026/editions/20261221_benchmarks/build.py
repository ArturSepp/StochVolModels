"""Offline reproduction and validation of the benchmark revision. Use an empty output path."""
import argparse,hashlib,json,sys,shutil,subprocess,os,tempfile
from importlib.metadata import version
from pathlib import Path
E=Path(__file__).resolve().parent
JOB='sp_indices_business_white_paper_20261221_rev23'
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
    old=project/'editions/20261206_full_brc_marks'
    ref=read(old/'verification.json')
    archive=old/'paper'
    if not archive.is_dir():archive=project/'paper'
    basepdf=archive/(ref['edition']+'.pdf')
    assert sha(basepdf)==ref['published_pdf_sha256']
    assert not out.is_relative_to(project) and not out.is_relative_to(E)
    out.mkdir(parents=True,exist_ok=False)
    paper=out/'paper'
    for f,expected in ref['sources'].items():
        assert sha(archive/f)==expected,f
        (paper/f).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(archive/f,paper/f)
    for f in (TEX,'external_benchmarks.tex'):shutil.copyfile(E/f,paper/f)
    def script(file,*args):invoke([sys.executable,'-IBu',E/file,*args])
    script('replay.py','--out',out/'replay')
    numerical=out/'analysis'
    script('numbers.py','--project',project,'--out',numerical)
    import numpy as np
    import pandas as pd
    for f in (E/'evidence').glob('*.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(numerical/f.name),atol=1e-9,rtol=0)
    script('figures.py','--evidence',numerical,'--paper',paper,'--cache',numerical/'mpl')
    sources={f.relative_to(paper).as_posix():sha(f) for f in paper.rglob('*') if f.is_file()}
    changed={f for f,h in sources.items() if ref['sources'].get(f)!=h}
    assert changed=={TEX,'external_benchmarks.tex','sspa_continuous_stats.tex','advisor_tables.tex','figures/sspa_continuous_70.pdf',
           'figures/solactive_autocall.pdf','figures/comparison_6040.pdf'},changed
    print('All numerical exhibits reconciled. Compiling revision 23.')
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
    assert len(b)==60 and len(a)==57
    excluded={1,2,6,7,8,9,21,34,57}
    for n,page in enumerate(a,1):
        if n not in excluded:
            assert page==b[n-1+3*(n>9)],n
    required={1:['eleven USD indices','99.82%'],7:['4.31','8.92','12.86','5.51'],8:['74.01%','81.74%','35.2%','94.5%'],
        9:['1.79 points','5.80'],10:['SOUS20RC','SOLATCLU'],11:['535.28','533.77','1,171','468,058','1,198','1.43','1.82'],
        12:['19.03%','4.56%','87.23%','14.49%'],37:['76.87%','99.60%','0.015','1,839'],60:['20261221','Solactive']}
    for k,checks in required.items():
        for s in checks:assert s in b[k-1],(k,s)
    for n in (8,11,12):
        assert '26' in b[n-1]
    assert all('??' not in x and len(x)>100 for x in b)
    print('Core pages and prior MATF and portfolio text reconciled. Checking the rendered PDF.')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        invoke(['pdftoppm','-r','120',pdf,Path(tmp)/'page'],capture_output=True)
        renders=[sha(f) for f in sorted(Path(tmp).glob('page-*.ppm'),key=lambda k:int(k.stem.split('-')[-1]))]
    assert len(set(renders))==len(b)
    checks=read(out/'replay/replay_checks.json')
    assert checks['max_nav_difference']<1e-8
    manifest={f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file() and f.name!='verification.json' and '__pycache__' not in f.parts}
    report=dict(edition=JOB,previous=ref['edition'],pages=len(b),sources=sources,edition_files=manifest,series=ref['series'],
        estimator=ref['estimator'],flags=ref['flags'],full_autocall_replay=checks,rolling_weeks=26,
        unchanged_prior_text_pages=len(a)-len(excluded),page_hashes_120dpi=renders,document_text_sha256=txt,published_pdf_sha256=sha(pdf),
        packages={k:version(k) for k in ('numpy','pandas','scipy','pandas_market_calendars','matplotlib','pyarrow')})
    if (E/'verification.json').exists():
        verified=read(E/'verification.json')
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

