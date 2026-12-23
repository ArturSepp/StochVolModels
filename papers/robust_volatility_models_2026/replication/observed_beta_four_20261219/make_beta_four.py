"""Four-panel observed-beta figure for the 18 Dec 2026 revision (one panel per asset class).

Draws the trailing exponentially weighted least-squares slopes b_t of index changes on
reference returns, Delta I_t = a_t + b_t x_t + e_t, for the four asset classes of Section 7:
VIX on S&P 500 returns, GVZ on GLD returns and MOVE on ten-year yield changes (frozen tables
of ../empirical_bloomberg_20261029/tables) and BTC DVOL on bitcoin returns
(../dvol_diagnostics_20261030/tables), in one figure of two rows of two panels: span 65 with
its pointwise 95% HAC band and span 260. Each panel keeps its own date range and vertical
scale. Units are those of the saved tables, decimal volatility per log return for the
price-volatility indices and bp of yield volatility per bp of yield change for MOVE. The
price-volatility panels are labelled "level beta", and their units, decimal volatility per
log return, are stated in the caption.

Output: figures/beta_four.png and figures/beta_four_inputs.json (input paths and SHA-256
hashes), drawn at 6.3 x 3.5 in and 300 dpi, the size at which the manuscript includes the
figure, so that no scaling is applied and the smallest text is 7 pt. The variant
figures/beta_four_vxtlt.png (with figures/beta_four_vxtlt_inputs.json) puts VXTLT on TLT
returns in the place of MOVE: the MOVE slope is in yield units, so a positive MOVE slope is
a negative dependence in bond-price terms, the opposite convention to the other three panels.

The figure replaces beta_five.png of ../empirical_bloomberg_20261030 (VIX, OVX, MOVE, BTC
and ETH DVOL); OVX and ETH DVOL stay in the index table of the paper. Nothing is estimated
here, and the legacy ATM series are not drawn.
"""
from enum import Enum
# packages
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('REVIEW_REPLICATION_ROOT', BASE.parent))
FROZEN = ROOT / 'empirical_bloomberg_20261029' / 'tables'
DVOL = Path(os.environ.get('REVIEW_DVOL_ROOT', ROOT / 'dvol_diagnostics_20261030')) / 'tables'
FIG = BASE / 'figures'
COLORS = ['#245c8d', '#ba5c32']                        # span 65, span 260 (as run_descriptive.py)
SPANS = (65, 260)
FIGSIZE = (6.3, 3.5)                                   # inches: text width, 0.36 of text height
DPI = 300
Panel = Tuple[str, str, Dict[int, Path]]               # title, y label, span -> table
VIX = ('VIX on S&P 500 returns', 'level beta',
       {s: FROZEN / f'VIX_beta_span{s}.csv' for s in SPANS})
GVZ = ('GVZ on GLD returns', 'level beta',
       {s: FROZEN / f'GVZ_panel_beta_{s}.csv' for s in SPANS})
MOVE = ('MOVE on ten-year yield changes', 'bp vol / bp yield',
        {s: FROZEN / f'MOVE_beta_span{s}.csv' for s in SPANS})
VXTLT = ('VXTLT on TLT returns', 'level beta',
         {s: FROZEN / f'VXTLT_panel_beta_{s}.csv' for s in SPANS})
BTC = ('DVOL on bitcoin returns', 'level beta',
       {s: DVOL / f'btc_beta_{s}.csv' for s in SPANS})
FIGURES: Dict[str, List[Panel]] = {                    # row by row: top VIX, GVZ; bottom bonds, BTC
    'beta_four': [VIX, GVZ, MOVE, BTC],
    'beta_four_vxtlt': [VIX, GVZ, VXTLT, BTC],
}
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': DPI, 'savefig.dpi': DPI, 'axes.grid': True, 'grid.alpha': .18})


def read_beta(path: Path) -> pd.DataFrame:
    """Return columns beta, lower, upper indexed by date, NaN rows (warm-up) dropped."""
    if not path.exists():
        raise ValueError(f'missing beta table {path}')
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if frame.shape[1] != 3:
        raise ValueError(f'{path.name}: expected three value columns, found {list(frame.columns)}')
    frame.columns = ['beta', 'lower', 'upper']           # Bloomberg tables say low/high, DVOL lower/upper
    return frame.dropna()


def draw(panels: List[Panel]) -> Tuple[plt.Figure, Dict[str, str]]:
    """Draw the 2 x 2 figure; return it with the input paths and their SHA-256 hashes."""
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, layout='constrained')
    fig.get_layout_engine().set(w_pad=.03, h_pad=.03, wspace=.04, hspace=.06)
    inputs = {}
    for number, ((title, ylabel, tables), ax) in enumerate(zip(panels, axes.flat)):
        for span, color in zip(SPANS, COLORS):
            table = read_beta(tables[span])
            inputs[str(tables[span].relative_to(ROOT)).replace(os.sep, '/')] = hashlib.sha256(tables[span].read_bytes()).hexdigest()
            ax.plot(table.index, table['beta'], color=color, lw=.6, label=f'span {span}')
            if span == 65:
                ax.fill_between(table.index, table['lower'], table['upper'], color=color, alpha=.25,
                                lw=0, label='pointwise 95% HAC')
                first, last = table.index[0], table.index[-1]
        ax.axhline(0, color='black', lw=.5)
        ax.set(title=title, ylabel=ylabel)
        ax.set_xlim(first - (last - first) * .01, last + (last - first) * .01)
        ax.xaxis.set_major_locator(mdates.YearLocator(5 if (last - first).days > 12 * 365 else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        if number == 0:
            ax.legend(loc='lower left', handlelength=1., handletextpad=.4, borderpad=.3,
                      borderaxespad=.3, frameon=True, framealpha=.9, edgecolor='none')
    return fig, inputs


class Locals(Enum):
    MAKE_BETA_FOUR = 1


def run_local(local: Locals) -> None:
    if local is not Locals.MAKE_BETA_FOUR:
        raise ValueError(f'Unknown local case: {local}')
    FIG.mkdir(exist_ok=True)
    for name, panels in FIGURES.items():
        fig, inputs = draw(panels)
        fig.savefig(FIG / f'{name}.png')                 # no tight bbox: the size is exactly FIGSIZE
        plt.close(fig)
        (FIG / f'{name}_inputs.json').write_text(json.dumps({'figure': f'figures/{name}.png',
                                                             'inputs_sha256': inputs}, indent=2), encoding='utf-8')
        print('wrote', FIG / f'{name}.png', 'from', len(inputs), 'tables')


if __name__ == '__main__':
    run_local(local=Locals.MAKE_BETA_FOUR)
