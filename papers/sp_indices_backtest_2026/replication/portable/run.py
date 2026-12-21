"""Run one clean, offline revision 30 profile. Called by reproduce.ps1 only."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROLE, project, output, MODE, WORKERS = sys.argv[1:]
P, OUT = Path(project).resolve(), Path(output).resolve()
R, E = P/'replication', P/'editions'
HERE = Path(__file__).resolve().parent
MODEL = E/'20261221_long_only'
FACTORS = E/'20261206_review_stage5'
AUTO = E/'20261221_benchmarks'
MONTHLY = E/'20261221_portfolio_monthly'
STRESS = E/'20261221_portfolio_stress'
RATES = E/'20261221_rates'
FITS = OUT/'models'
PY = Path(sys.executable)
if sys.prefix.lower() != r'c:\python\stochvolmodelscheck312' or not sys.flags.isolated or not __debug__:
    raise RuntimeError('Use the PowerShell launcher and the clean verification interpreter.')


def read(path):
    return json.loads(path.read_bytes())


def run(script, *args, worker=False):
    command = [PY, '-IBu', script]
    if worker:
        command = [PY, '-IBSu', R/'_matf_classic_worker.py', R/'rosaa_snapshot',
                   Path(sys.prefix)/'Lib/site-packages', script]
    print('Running', script.name, flush=True)
    subprocess.run([str(x) for x in [*command, *args]], cwd=OUT, check=True)


def compare_csv(actual, reference, names, tol=1e-9):
    import pandas as pd
    for name in names:
        src, ref = actual/name, reference/name
        try:
            pd.testing.assert_frame_equal(pd.read_csv(src), pd.read_csv(ref),
                                          atol=tol, rtol=tol/10, check_exact=False)
        except AssertionError as err:
            raise AssertionError(f'Mismatch in {name}: {err}') from err


def bridge():
    book = OUT/'funded'
    book.mkdir()
    run(R/'desktop_replay/rebuild.py', P, book)
    if MODE != 'Reprice':
        return
    for name, fields in [
        ('20261206_full_accrual_marks', ('all_daily_fields_exact','all_mark_values_exact',
                                         'all_mark_diagnostics_exact','all_supporting_books_exact')),
        ('20261206_full_brc_marks', ('all_main_fields_exact','all_funded_fields_exact')),
    ]:
        dest = OUT.parent/'repricing'/name
        run(E/name/'run.py','--project',P,'--out',dest,'--workers',WORKERS)
        receipt = read(dest/'evidence/qualification.json')
        reference = read(E/name/'evidence/qualification.json')
        if (receipt['status'] != 'complete' or not all(receipt[k] for k in fields)
                or receipt['wheel'] != reference['wheel'] or receipt['main_case'] != reference['main_case']
                or receipt.get('exact') != reference.get('exact')):
            raise ValueError(f'Full repricing failed for {name}')


def fit():
    import pandas as pd
    FITS.mkdir()
    accruals = OUT/'original-families'
    accruals.mkdir()
    run(FACTORS/'matf.py', P, accruals, 'annual', worker=True)
    # Independently rebuild the financed strategy from the archived share total returns.
    with zipfile.ZipFile(P/'private/review_stage5_20261206/numerical_run.zip') as cover:
        (accruals/'stock_gross_return.csv').write_bytes(cover.read('stock_gross_return.csv'))
        run(FACTORS/'covered.py', P, accruals, worker=True)
        pd.testing.assert_frame_equal(pd.read_parquet(accruals/'covered_daily.parquet'),
                                      pd.read_parquet(cover.open('covered_daily.parquet')),
                                      atol=1e-9, rtol=1e-10)
        run(FACTORS/'matf.py', P, accruals, 'covered', worker=True)
        pd.testing.assert_frame_equal(pd.read_csv(accruals/'fits_covered.csv'),
                                      pd.read_csv(cover.open('fits_covered.csv')), atol=1e-7, rtol=1e-8)
    original = pd.read_csv(accruals/'fits_main.csv')
    archived = pd.read_csv(FACTORS/'evidence/annual_estimates.csv').query("scenario=='main'")
    keys = ['series','year','span']
    keep = ['Accumulator','Decumulator']
    active = original[original.family.isin(keep)].set_index(keys).sort_index()
    ref = archived[archived.family.isin(keep)].set_index(keys).sort_index()
    assert len(active)==132
    pd.testing.assert_frame_equal(active, ref[active.columns], atol=1e-7, rtol=1e-8, check_exact=False)
    for name in ['fit','margin']:
        run(MODEL/(name+'.py'), P, FITS, worker=True)
    compare_csv(FITS, MODEL/'evidence', ['annual.csv','bootstrap.csv','heldout.csv','break_even.csv'], 1e-7)
    main = pd.concat([active.reset_index(),pd.read_csv(FITS/'annual.csv')], ignore_index=True)
    assert len(main)==242 and not main.duplicated(keys).any() and main.series.nunique()==11
    main.to_csv(OUT/'annual_all_11.csv', index=False)
    print('Matched all 242 annual regression rows for 11 indices and both spans.')
    rates = OUT/'rates'
    rates.mkdir()
    for f in ('auto_curve.csv','brcs.csv'):
        shutil.copyfile(RATES/'evidence'/f, rates/f)
    run(RATES/'fit.py', P, rates, worker=True)


def frontier():
    run(MODEL/'frontier.py', P, FITS, worker=True)
    run(MODEL/'check.py', P, FITS)
    names = [f.name for f in (MODEL/'evidence').glob('*.csv')]
    compare_csv(FITS, MODEL/'evidence', names, 1e-7)
    print('Matched', len(names), 'tables in the released model study.')


def report():
    import pandas as pd
    run(AUTO/'replay.py','--out',OUT/'autocall')
    run(AUTO/'numbers.py','--project',P,'--out',OUT/'benchmarks')
    compare_csv(OUT/'benchmarks', AUTO/'evidence', [p.name for p in (AUTO/'evidence').glob('*.csv')])
    # The replayed paths must agree before using the frozen panels for downstream calculations.
    if (OUT/'funded').is_dir():
        ten = pd.read_csv(OUT/'funded/nav.csv', index_col=0, parse_dates=True)
        us = pd.read_csv(OUT/'autocall/replayed_nav.csv', index_col=0, parse_dates=True).model
        panel = ten.join(us.rename('autocall'), how='inner')
        assert panel.shape[1] == 11 and panel.notna().all().all()
        panel.to_csv(OUT/'nav_all_11_common.csv')
    run(MODEL/'check.py', P, MODEL/'evidence')
    if MODE in ('All','Paper'):
        generated = OUT/'exhibits'
        (generated/'figures').mkdir(parents=True)
        shutil.copyfile(E/'20261206_full_brc_marks/paper/advisor_tables.tex',generated/'advisor_tables.tex')
        run(AUTO/'figures.py','--evidence',OUT/'benchmarks','--paper',generated,'--cache',OUT/'mpl')
        run(MODEL/'render.py', FITS if FITS.exists() else MODEL/'evidence', generated)
        curves = OUT/'curves'
        for name in ('brc','autocall'):
            run(RATES/(name+'.py'), P, curves)
        compare_csv(curves, RATES/'evidence', ['auto_curve.csv','brcs.csv'], 1e-8)
        refit = OUT/'rates' if (OUT/'rates').exists() else RATES/'evidence'
        shutil.copyfile(refit/'reruns.csv', curves/'reruns.csv')
        run(RATES/'update.py', P, OUT/'discount', curves)
    run(STRESS/'update.py', P, OUT/'stress')
    compare_csv(OUT/'stress', STRESS/'evidence', ['portfolio_stress.csv','portfolio_paths.csv'])
    if MODE in ('All','Paper'):
        run(MONTHLY/'build.py','--project',P,'--out',OUT/'monthly')
        # Reproduction of earlier exhibits is checked independently of the archived TeX.
        pdf = OUT/'monthly/paper/figures'
        figures = [*sorted((generated/'figures').glob('*.pdf')),
                   OUT/'discount/paper/figures/rates_diagnostic.pdf',
                   OUT/'stress/paper/figures/client_stress.pdf']
        for figure in figures:
            reference = pdf/figure.name
            for path in [reference,figure]:
                if not path.is_file():
                    raise FileNotFoundError(path)
            def render(path):
                return subprocess.check_output(['pdftoppm','-singlefile','-r','120', str(path)])
            original = render(reference)
            assert original.startswith(b'P6') and original == render(figure), figure
        print('Checked', len(figures), 'benchmark, portfolio and rates figure renders.')
    else:
        run(MONTHLY/'history.py','--project',P,'--out',OUT/'monthly')
        run(MONTHLY/'exhibit.py',P,OUT/'monthly')
    compare_csv(OUT/'monthly', MONTHLY/'evidence', [f.name for f in (MONTHLY/'evidence').glob('*.csv')])
    print('Verified the ladder, benchmarks, stress and monthly portfolios.')


if __name__ == '__main__':
    receipt = dict(role=ROLE, python=sys.version, base=sys.base_prefix,
                   lock_sha256=hashlib.sha256((HERE/(ROLE+'.txt')).read_bytes()).hexdigest(),
                   packages={p.metadata['Name']:p.version for p in metadata.distributions()})
    path = OUT/(ROLE+'-environment.json')
    path.write_text(json.dumps(receipt,indent=2),encoding='utf8')
    {'bridge':bridge,'report':report,'fit':fit,'frontier':frontier}[ROLE]()
    receipt['verified'] = True
    path.write_text(json.dumps(receipt,indent=2),encoding='utf8')
