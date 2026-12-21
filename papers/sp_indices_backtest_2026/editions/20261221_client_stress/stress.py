"""Compute the 20% client illustrations from the two dated USD histories."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd

WEIGHT = 0.20
WINDOWS = {
    'selloff': ('2020-01-31', '2020-03-31'),
    'rally': ('2024-01-31', '2025-01-31'),
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def calculate(project: Path, out: Path, reference: dict):
    fees = project/'replication/validation_candidates/20261203/embedded_fee_2pct'
    benchmark = project/'editions/20261221_benchmarks'
    brc_file = fees/'estimated_6m/daily.parquet'
    us_file = benchmark/'inputs/comparison.csv'
    fee_manifest = json.loads((fees/'manifest.json').read_bytes())
    assert fee_manifest['embedded_issue_margin'] == .02
    assert sha(brc_file) == fee_manifest['output_sha256']['estimated_6m/daily.parquet']
    assert sha(us_file) == reference['source_sha256']

    brc = pd.read_parquet(brc_file, columns=['date','nav','series','basis','composition'])
    brc = brc.query("series == 'medium_70' and basis == 'cash_backed' and composition == 'individual'")
    us = pd.read_csv(us_file, index_col='date', parse_dates=['date'], float_precision='round_trip',
                     usecols=['date','SOLATCLU'])
    # SOLATCLU is the futures-based reconstruction. SOLATCLU_bbg is the external comparator.
    books = {'brc': brc.set_index('date').nav.sort_index(), 'autocall': us.SOLATCLU.dropna()}
    check_brc = pd.read_csv(project/'editions/20261206_review_stage5/evidence/client_stress.csv')
    check_brc = check_brc.query("series == 'medium_70' and scenario == 'main'").set_index('window')
    check_us = pd.read_csv(benchmark/'evidence/autocall_stress.csv', index_col='start')
    rows, paths = [], []
    for window, (start, end) in WINDOWS.items():
        for proxy, history in books.items():
            assert history.index.is_unique and history.index.is_monotonic_increasing
            nav = history.loc[start:end]
            assert nav.index[0] == pd.Timestamp(start) and nav.index[-1] == pd.Timestamp(end)
            assert np.isfinite(nav).all() and (nav > 0).all()
            pct = 100 * (nav/nav.iloc[0] - 1)
            contribution = WEIGHT * pct
            drawdown = 100 * (nav/nav.cummax() - 1)
            peak = nav.loc[:drawdown.idxmin()].idxmax()
            if proxy == 'brc':
                a = check_brc.loc[window]
                assert len(nav) == a.closes
                np.testing.assert_allclose(
                    [pct.iloc[-1], drawdown.min(), contribution.iloc[-1], contribution.min()],
                    [100*a.return_usd, 100*a.drawdown, a.client_pp, a.opening_to_trough_pp],
                    rtol=0, atol=1e-10)
            else:
                a = check_us.loc[start]
                assert a.end == end and len(nav) == a.closes
                np.testing.assert_allclose([pct.iloc[-1], drawdown.min()], [a.rebuilt_pct, a.dd_pct],
                                           rtol=0, atol=1e-10)
            rows.append(dict(window=window, start=start, end=end, proxy=proxy, opening_weight=WEIGHT,
                             closes=len(nav), index_return_pct=pct.iloc[-1], contribution_pp=contribution.iloc[-1],
                             low_from_open_pp=contribution.min(), low_date=contribution.idxmin().date(),
                             sleeve_dd_pct=drawdown.min(), peak_date=peak.date(), dd_date=drawdown.idxmin().date()))
            paths.append(pd.DataFrame(dict(window=window, proxy=proxy, date=nav.index,
                                           contribution_pp=contribution, sleeve_dd_pct=drawdown)).reset_index(drop=True))

    results = pd.DataFrame(rows).set_index(['window','proxy'])
    comparison = results.contribution_pp.unstack()
    change = comparison.autocall - comparison.brc
    results['autocall_minus_brc_pp'] = results.index.get_level_values('window').map(change)
    assert np.allclose(change.loc[['selloff','rally']], [2.86618371221, .51645724979], atol=1e-10, rtol=0)
    daily = pd.concat(paths, ignore_index=True)
    assert len(daily) == 565 and not daily.duplicated(['window','proxy','date']).any()
    results.to_csv(out/'client_stress.csv', float_format='%.14g', lineterminator='\n')
    daily.to_csv(out/'contribution_paths.csv', index=False, float_format='%.14g', lineterminator='\n')
    return results, daily


def plot(daily, out):
    os.environ['MPLCONFIGDIR'] = str(out/'mpl')
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, gray, teal, rust = '#163652', '#536778', '#00796F', '#AE4F29'
    mpl.rcParams.update({'pdf.fonttype':42, 'font.size':9.4, 'text.color':ink})
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 2.84))
    fig.subplots_adjust(left=.077, right=.988, top=.715, bottom=.15, wspace=.16)
    ticks = {'selloff': ['2020-01-31','2020-02-14','2020-02-28','2020-03-16','2020-03-31'],
             'rally': ['2024-01-31','2024-04-30','2024-07-31','2024-10-31','2025-01-31']}
    for ax, window, title in zip(axs, WINDOWS, ['2020 sell-off','2024–25 rally']):
        ax.set_title(title, fontsize=10.6, weight='bold', loc='left', color=ink, pad=6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4, labelsize=9.1, colors=gray)
        ax.grid(axis='y', color='#DAE3E9', lw=.65)
        ax.axhline(0, color='#889EAD', lw=.9)
        dates = pd.to_datetime(ticks[window])
        ax.set_xticks(dates, dates.strftime('%d %b' if window=='selloff' else '%b %y'))
        ax.set_xlim(dates[0] - pd.Timedelta(days=1), dates[-1] + (dates[-1] - dates[0]) * .035)
        if window == 'selloff':
            ax.set_ylim(-6.6, 1.0)
            ax.set_yticks([-6,-4,-2,0])
            ax.set_ylabel('Contribution (pp)', color=gray)
        else:
            ax.set_ylim(-1.85, 3.45)
            ax.set_yticks([-1,0,1,2,3])
        for key, color, ls in [('brc',rust,'--'), ('autocall',teal,'-')]:
            x = daily[(daily.window==window) & (daily.proxy==key)].set_index('date').contribution_pp
            ax.plot(x.index, x, color=color, lw=1.65, ls=ls)
            ax.plot(x.index[-1], x.iloc[-1], 'o', color=color, ms=4)
            if x.min() < 0:
                t = x.idxmin()
                ax.plot(t, x.min(), 'o', color=color, ms=4)
                offset = (0,-10) if key == 'autocall' else (-6,0)
                ax.annotate(f'{x.min():.2f}'.replace('-', '−'), (t, x.min()), xytext=offset,
                            textcoords='offset points', ha='center' if key=='autocall' else 'right',
                            va='center', color=color, weight='bold', fontsize=9.5,
                            bbox=dict(facecolor='white', edgecolor='none', pad=.4))
    fig.legend([Line2D([],[],lw=2,color=teal),Line2D([],[],lw=2,color=rust,ls='--')],
               ['US autocall ladder','70% continuous BRC'], ncol=2, loc='upper center',
               frameon=False, borderaxespad=.06, fontsize=10)
    fig.savefig(out/'paper/figures/client_stress.pdf', metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

