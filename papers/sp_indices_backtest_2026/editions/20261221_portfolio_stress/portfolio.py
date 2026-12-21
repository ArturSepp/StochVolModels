"""USD client portfolios funded from the 60/40 index, with no transfers within a window."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

WINDOWS = {
    'selloff': ('2020-01-31', '2020-03-31', 39, 42),
    'rally': ('2024-01-31', '2025-01-31', 232, 252),
}
WEIGHTS = {
    '60/40':          (1.0, 0.0, 0.0),
    '60/40 + BRC':    (0.8, 0.2, 0.0),
    '60/40 + autocall': (0.8, 0.0, 0.2),
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_inputs(project, ref):
    rep = project/'replication'
    fees = rep/'validation_candidates/20261203/embedded_fee_2pct'
    benchmark = rep/'.market_cache/SPTGGUT_Index_PX_LAST.csv'
    brc = fees/'estimated_6m/daily.parquet'
    ladder = project/'editions/20261221_benchmarks/inputs/comparison.csv'
    fee_inputs = json.loads((fees/'input_hashes.json').read_bytes())
    fee_outputs = json.loads((fees/'manifest.json').read_bytes())
    assert sha(benchmark) == fee_inputs['.market_cache/SPTGGUT_Index_PX_LAST.csv']
    assert sha(brc) == ref['brc_daily_sha256'] == fee_outputs['output_sha256']['estimated_6m/daily.parquet']
    assert fee_outputs['embedded_issue_margin'] == .02 and sha(ladder) == ref['source_sha256']

    def closes(f, name):
        return pd.read_csv(f, parse_dates=['date'], index_col='date', usecols=['date', name],
                           float_precision='round_trip')[name].dropna()

    rows = pd.read_parquet(brc, columns=['date','nav','series','basis','composition'])
    rows = rows.query("series=='medium_70' and basis=='cash_backed' and composition=='individual'")
    raw = {
        'benchmark': closes(benchmark, 'SPTGGUT Index'),
        'brc': rows.set_index('date').nav.sort_index(),
        'autocall': closes(ladder, 'SOLATCLU'),  # reconstruction, not the published comparator
    }
    for values in raw.values():
        assert values.index.is_unique and values.index.is_monotonic_increasing
        assert np.isfinite(values).all() and (values > 0).all()
    prior = project/'editions/20261221_client_stress'
    for f in ('evidence/contribution_paths.csv', 'evidence/client_stress.csv'):
        assert sha(prior/f) == ref['edition_files'][f]
    contributions = pd.read_csv(prior/'evidence/contribution_paths.csv', parse_dates=['date'])
    sleeves = pd.read_csv(prior/'evidence/client_stress.csv').set_index(['window','proxy'])
    return pd.concat(raw, axis=1, sort=True), contributions, sleeves


def measure(nav):
    dd = 100 * (nav/nav.cummax() - 1)
    low = dd.idxmin()
    high = nav.loc[:low].idxmax()
    # Independent pairwise high-to-subsequent-low check, including the opening close.
    x = nav.to_numpy()
    brute = 100 * np.tril(x[:, None]/x[None, :] - 1).min()
    np.testing.assert_allclose(dd.min(), brute, rtol=0, atol=1e-11)
    np.testing.assert_allclose(nav.iloc[0], 100, rtol=0, atol=1e-12)
    return dd, high.date(), low.date()


def run(project: Path, out: Path, ref: dict):
    raw, prior, sleeves = read_inputs(project, ref)
    records, paths = [], []
    for window, (start, end, n_common, n_us) in WINDOWS.items():
        sample = raw.loc[start:end]
        assert sample.index[[0,-1]].equals(pd.to_datetime([start, end]))
        assert not sample.iloc[[0,-1]].isna().any().any()
        common = sample.dropna()
        assert len(common) == n_common and len(sample) == n_us
        assert len(sample[['benchmark','autocall']].dropna()) == n_us
        assert len(sample.brc.dropna()) == n_common
        evidence = prior[prior.window == window].pivot(index='date', columns='proxy', values='contribution_pp')
        norm = sample/sample.iloc[0]
        assert evidence.index.equals(sample.index)
        np.testing.assert_allclose((norm[['brc','autocall']]-1)*20, evidence[['brc','autocall']],
                                   rtol=0, atol=1e-10, equal_nan=True)
        totals = {}
        for name, weights in WEIGHTS.items():
            w = pd.Series(weights, index=sample.columns)
            assert np.isclose(w.sum(), 1) and (w >= 0).all()
            units = 100 * w[w>0]/sample.iloc[0][w>0]
            # Keep these units, with the index's internal reinvestment, until the window ends.
            native = sample[units.index].dropna().dot(units)
            assert len(native) == (n_common if w.brc else n_us)
            nav = native.loc[common.index]
            dd, peak, trough = measure(nav)
            native_dd, npeak, ntrough = measure(native)
            total = nav.iloc[-1]-100
            if w.benchmark == 1:
                expected = 100*(norm.benchmark-1)
                bench_return, bench_dd = total, dd.min()
            else:
                key = 'brc' if w.brc else 'autocall'
                expected = 80*(norm.benchmark-1) + evidence[key]
                np.testing.assert_allclose(total, .8*bench_return + sleeves.loc[(window,key),'contribution_pp'],
                                           rtol=0, atol=1e-10)
            np.testing.assert_allclose(native-100, expected.loc[native.index], rtol=0, atol=1e-10)
            totals[name] = total
            records.append(dict(window=window, start=start, end=end, portfolio=name,
                weight_6040=w.benchmark, weight_brc=w.brc, weight_autocall=w.autocall, common_closes=len(nav),
                total_return_pct=total, max_drawdown_pct=dd.min(), peak_date=peak, trough_date=trough,
                excess_return_pp=total-bench_return, drawdown_change_pp=dd.min()-bench_dd,
                available_closes=len(native), all_available_max_drawdown_pct=native_dd.min(),
                all_available_peak=npeak, all_available_trough=ntrough))
            paths.append(pd.DataFrame(dict(window=window, portfolio=name, date=native.index,
                common_close=native.index.isin(common.index), wealth_usd=native,
                total_return_pct=native-100, common_drawdown_pct=dd.reindex(native.index),
                all_available_drawdown_pct=native_dd)).reset_index(drop=True))
        np.testing.assert_allclose(totals['60/40 + autocall'] - totals['60/40 + BRC'],
                                   sleeves.loc[(window,'brc'),'autocall_minus_brc_pp'], rtol=0, atol=1e-10)
    summary = pd.DataFrame(records).set_index(['window','portfolio'])
    daily = pd.concat(paths, ignore_index=True)
    assert daily.common_close.sum() == 813 and len(daily) == 859
    assert not daily.duplicated(['window','portfolio','date']).any()
    np.testing.assert_allclose(summary.total_return_pct, [-13.00984,-14.13567,-11.26948,12.80595,12.30094,12.81740],
                               rtol=0, atol=.000006)
    np.testing.assert_allclose(summary.max_drawdown_pct, [-22.80284,-23.89711,-19.99837,-4.25059,-5.51684,-4.20194],
                               rtol=0, atol=.000006)
    gap = summary.all_available_max_drawdown_pct - summary.max_drawdown_pct
    assert gap.abs().gt(1e-10).sum() == 1
    assert round(summary.loc[('rally','60/40 + autocall'),'all_available_max_drawdown_pct'], 2) == -4.22
    summary.to_csv(out/'portfolio_stress.csv', float_format='%.14g', lineterminator='\n')
    daily.to_csv(out/'portfolio_paths.csv', index=False, float_format='%.14g', lineterminator='\n')
    print(summary[['total_return_pct','max_drawdown_pct','excess_return_pp','drawdown_change_pp']].to_string())
    return summary, daily

