"""Plot ATM volatility and skew time series from normalized CBOE option data.

The raw CBOE-derived files and their normalized Parquet caches remain local. OCA
computes the point-in-time constant-maturity series; this repository supplies
the experiment and visualization without copying the source data.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from stochvolmodels.data.fetch_option_chain import load_cboe_options_data

if TYPE_CHECKING:
    from option_chain_analytics import OptionsDataDFs

Ticker = Literal['SPX', 'VIX']

DEFAULT_START = pd.Timestamp('2023-10-02')
DEFAULT_END = pd.Timestamp('2023-10-31')
def _validate_cboe_data_path(path: Path, ticker: Ticker) -> Path:
    """Return a custom OCA directory containing a source file or normalized cache."""
    cache_name = f'{ticker.lower()}_options_oca.parquet'
    source_name = f'{ticker.lower()}_options.feather'
    path = path.expanduser().resolve()
    if not path.joinpath(cache_name).is_file() and not path.joinpath(source_name).is_file():
        raise FileNotFoundError(
            f'Cannot find {cache_name} or {source_name} under {path}. Pass the OCA '
            'provider directory containing a source file or normalized cache.'
        )
    return path


def compute_cboe_vol_time_series(
    options_data_dfs: OptionsDataDFs,
    days_before_roll: int = 30,
    freq: str = 'B',
    hour_offset: int = 21,
) -> pd.DataFrame:
    """Compute rolling ATM volatility and 25-delta skew on the CBOE schedule.

    Parameters
    ----------
    options_data_dfs : OptionsDataDFs
        Normalised observations. Use the latest available at or before each time.
    days_before_roll : int, default 30
        Minimum calendar days to expiry, including equality.
    freq : str, default 'B'
        Schedule frequency.
    hour_offset : int, default 21
        Schedule offset from midnight in UTC hours.

    Returns
    -------
    pandas.DataFrame
        Unnamed time index with ATM volatility in decimal units and 25-delta
        skew in decimal volatility per unit log-strike.

    Notes
    -----
    At time t choose the earliest expiry T >= t + days_before_roll. Omit times
    without an eligible expiry or finite ATM volatility. The skew is
    (IV_call(0.25) - IV_put(-0.25)) / ln(K_call / K_put).
    """
    from numbers import Integral

    from option_chain_analytics import (
        OptionsDataDFs,
        compute_atm_vol_skew_timeseries,
        create_chain_timeseries,
    )

    if not isinstance(options_data_dfs, OptionsDataDFs):
        raise ValueError(f'Expected OptionsDataDFs, got {options_data_dfs!r}')
    if not isinstance(days_before_roll, Integral) or days_before_roll < 0:
        raise ValueError(
            f'Expected non-negative integer days_before_roll, got {days_before_roll!r}'
        )
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError(f'Expected a schedule frequency, got {freq!r}')
    if not isinstance(hour_offset, Integral):
        raise ValueError(f'Expected an integer hour_offset, got {hour_offset!r}')

    chains = create_chain_timeseries(
        options_data=options_data_dfs,
        time_period=options_data_dfs.get_start_end_date(),
        freq=freq,
        hour_offset=hour_offset,
    )
    rolled = compute_atm_vol_skew_timeseries(
        chains=chains,
        days_before_roll=days_before_roll,
        delta=0.25,
    )
    return (
        rolled[['atm_vol', 'skew']]
        .rename(columns={'atm_vol': 'ATM volatility', 'skew': '25-delta skew'})
        .rename_axis(None)
        .dropna(how='all')
    )


def plot_atm_vols(
    vol_data: pd.DataFrame,
    ticker: str,
    days_before_roll: int = 30,
) -> plt.Figure:
    """Plot the constant-maturity ATM implied-volatility series."""
    fig, ax = plt.subplots(figsize=(12, 5), tight_layout=True)
    ax.plot(vol_data.index, vol_data['ATM volatility'], color='navy', linewidth=1.5)
    ax.set(
        title=f'{ticker} {days_before_roll}-day ATM implied volatility',
        xlabel='',
        ylabel='Volatility',
    )
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(alpha=0.3)
    return fig


def plot_skew(
    vol_data: pd.DataFrame,
    ticker: str,
    days_before_roll: int = 30,
) -> plt.Figure:
    """Plot OCA's constant-maturity 25-delta implied-volatility skew."""
    fig, ax = plt.subplots(figsize=(12, 5), tight_layout=True)
    ax.plot(vol_data.index, vol_data['25-delta skew'], color='darkred', linewidth=1.5)
    ax.axhline(0.0, color='black', linewidth=0.8)
    ax.set(title=f'{ticker} {days_before_roll}-day 25-delta skew', xlabel='', ylabel='Skew')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.grid(alpha=0.3)
    return fig


class Locals(Enum):
    PLOT_ATM_VOLS = 1
    PLOT_SKEW = 2
    PLOT_BOTH = 3


def run_local(
    local: Locals,
    ticker: Ticker = 'SPX',
    start: pd.Timestamp = DEFAULT_START,
    end: pd.Timestamp = DEFAULT_END,
    local_path: str | Path | None = None,
    days_before_roll: int = 30,
) -> tuple[plt.Figure, ...]:
    """Load one CBOE window and run the selected visualization case."""
    provider_path = (
        _validate_cboe_data_path(Path(local_path), ticker)
        if local_path is not None
        else None
    )
    options_data_dfs = load_cboe_options_data(
        ticker=ticker,
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
        local_path=provider_path,
    )
    vol_data = compute_cboe_vol_time_series(
        options_data_dfs=options_data_dfs,
        days_before_roll=days_before_roll,
    )
    if local == Locals.PLOT_ATM_VOLS:
        return (
            plot_atm_vols(
                vol_data=vol_data,
                ticker=ticker,
                days_before_roll=days_before_roll,
            ),
        )
    if local == Locals.PLOT_SKEW:
        return (
            plot_skew(
                vol_data=vol_data,
                ticker=ticker,
                days_before_roll=days_before_roll,
            ),
        )
    if local == Locals.PLOT_BOTH:
        return (
            plot_atm_vols(
                vol_data=vol_data,
                ticker=ticker,
                days_before_roll=days_before_roll,
            ),
            plot_skew(
                vol_data=vol_data,
                ticker=ticker,
                days_before_roll=days_before_roll,
            ),
        )
    raise NotImplementedError(local)


if __name__ == '__main__':
    run_local(local=Locals.PLOT_BOTH)
    plt.show()
