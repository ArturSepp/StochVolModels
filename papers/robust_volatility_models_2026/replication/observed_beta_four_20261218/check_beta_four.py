"""Checks K1 to K3 of the 18 Dec 2026 brief for beta_four.png and beta_four_vxtlt.png.

K1 compares the SHA-256 hashes recorded in figures/*_inputs.json with the brief. K2 recomputes,
from the drawn span-65 tables, the share of days with a positive slope and prints the caption
table (first and last date, rows, shares with a positive slope, with the lower bound above zero
and with the upper bound below zero). K3 reads each PNG at its final pixel size and redraws the
figure with make_beta_four.draw to measure every text box: font size, containment in the figure
and pairwise overlap, the legend inside its panel and over no drawn data, and the height of the
95% band in pixels.
Exit status 1 if any check fails. Run after make_beta_four.py; nothing is written.
"""
from enum import Enum
# packages
import itertools
import json
import sys
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import make_beta_four as mb

EXPECTED_SHA = {   # first 16 hex of SHA-256, from the brief
    'empirical_bloomberg_20261029/tables/VIX_beta_span65.csv': 'cf66143d5f1e57fd',
    'empirical_bloomberg_20261029/tables/VIX_beta_span260.csv': '4555d6b0977c3830',
    'empirical_bloomberg_20261029/tables/GVZ_panel_beta_65.csv': 'efcccae13212b308',
    'empirical_bloomberg_20261029/tables/GVZ_panel_beta_260.csv': 'aa46aa904c776921',
    'empirical_bloomberg_20261029/tables/MOVE_beta_span65.csv': 'f5060fe15df96bd4',
    'empirical_bloomberg_20261029/tables/MOVE_beta_span260.csv': '8332931b7cd1ab18',
    'dvol_diagnostics_20261030/tables/btc_beta_65.csv': '76f676062fdcf627',
    'dvol_diagnostics_20261030/tables/btc_beta_260.csv': '0d89e9ea0a40a049',
    'empirical_bloomberg_20261029/tables/VXTLT_panel_beta_65.csv': '43a59a6719bbc57c',
    'empirical_bloomberg_20261029/tables/VXTLT_panel_beta_260.csv': '4a04b7fa251e2f93',
}
EXPECTED_POS = {'VIX': 0.0, 'GVZ': 53.4, 'MOVE': 63.9, 'DVOL': 34.8, 'VXTLT': 46.3}       # K2, percent
EXPECTED_BOUNDS = {'VIX': (0.0, 100.0), 'GVZ': (31.2, 21.3), 'MOVE': (32.9, 10.8),
                   'DVOL': (14.5, 42.9)}                                                  # lower>0, upper<0
EXPECTED_FIRST = {'VIX': '2000-04-05', 'GVZ': '2008-09-05', 'MOVE': '2000-04-03',
                  'DVOL': '2021-05-28', 'VXTLT': '2004-04-06'}
LAST = '2026-10-28'
MIN_PT = 7.0


def k1() -> bool:
    ok = True
    for name in mb.FIGURES:
        recorded = json.loads((mb.FIG / f'{name}_inputs.json').read_text(encoding='utf-8'))['inputs_sha256']
        for path, digest in recorded.items():
            match = EXPECTED_SHA.get(path) == digest[:16]
            ok &= match
            print(f'K1 {name:16s} {path:62s} {digest[:16]} {"ok" if match else "MISMATCH"}')
    return ok


def k2_and_caption() -> bool:
    ok = True
    print('\n| Panel | First date | Last date | Rows | Positive slope | Lower bound > 0 | Upper bound < 0 |')
    print('|---|---|---|---:|---:|---:|---:|')
    for title, _, tables in [mb.VIX, mb.GVZ, mb.MOVE, mb.BTC, mb.VXTLT]:
        key = title.split()[0]
        table = mb.read_beta(tables[65])
        pos, low, upp = (100 * (table['beta'] > 0).mean(), 100 * (table['lower'] > 0).mean(),
                         100 * (table['upper'] < 0).mean())
        first, last = str(table.index[0].date()), str(table.index[-1].date())
        checks = [round(pos, 1) == EXPECTED_POS[key], first == EXPECTED_FIRST[key], last == LAST]
        if key in EXPECTED_BOUNDS:
            checks += [round(low, 1) == EXPECTED_BOUNDS[key][0], round(upp, 1) == EXPECTED_BOUNDS[key][1]]
        ok &= all(checks)
        print(f'| {title} | {first} | {last} | {len(table)} | {pos:.1f}% | {low:.1f}% | {upp:.1f}% |'
              f' {"" if all(checks) else "MISMATCH"}')
    return ok


def k3() -> bool:
    ok = True
    for name, panels in mb.FIGURES.items():
        height, width = plt.imread(mb.FIG / f'{name}.png').shape[:2]
        size_ok = (width, height) == (round(mb.FIGSIZE[0] * mb.DPI), round(mb.FIGSIZE[1] * mb.DPI))
        ok &= size_ok
        print(f'\nK3 {name}: PNG {width} x {height} px = {width / mb.DPI:.2f} x {height / mb.DPI:.2f} in'
              f' at {mb.DPI} dpi {"ok" if size_ok else "WRONG SIZE"}')
        fig, _ = mb.draw(panels)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_box = fig.bbox
        texts = []
        for ax in fig.axes:
            texts += [ax.title, ax.xaxis.label, ax.yaxis.label]
            for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
                for tick in axis.get_major_ticks():
                    if lo <= tick.get_loc() <= hi and tick.label1.get_visible():
                        texts.append(tick.label1)
            legend = ax.get_legend()
            if legend is not None:
                texts += legend.get_texts()
                inside = ax.bbox.contains(*legend.get_window_extent(renderer).p0) and \
                    ax.bbox.contains(*legend.get_window_extent(renderer).p1)
                box = legend.get_window_extent(renderer).transformed(ax.transData.inverted())
                start, end = mdates.num2date(box.x0).date(), mdates.num2date(box.x1).date()
                covered = 0                              # days whose band or span-260 slope meets the box
                for span in mb.SPANS:
                    table = mb.read_beta(panels[0][2][span]).loc[str(start):str(end)]
                    low, high = (table['lower'], table['upper']) if span == 65 else (table['beta'],) * 2
                    covered += int(((low <= box.y1) & (high >= box.y0)).sum())
                ok &= inside and covered == 0
                print(f'   legend inside panel "{ax.get_title()}": {inside}; box {start} to {end},'
                      f' {box.y0:.2f} to {box.y1:.2f}; days of drawn data under it: {covered}')
        texts = [t for t in texts if t.get_visible() and t.get_text()]
        boxes = [t.get_window_extent(renderer) for t in texts]
        sizes = [t.get_fontsize() for t in texts]
        clipped = [t.get_text() for t, b in zip(texts, boxes)
                   if b.x0 < fig_box.x0 or b.y0 < fig_box.y0 or b.x1 > fig_box.x1 or b.y1 > fig_box.y1]
        overlaps = [(texts[i].get_text(), texts[j].get_text())
                    for i, j in itertools.combinations(range(len(texts)), 2) if boxes[i].overlaps(boxes[j])]
        ok &= min(sizes) >= MIN_PT and not clipped and not overlaps
        print(f'   {len(texts)} text boxes, font sizes {sorted(set(sizes))} pt (smallest {min(sizes)} pt),'
              f' outside figure: {clipped or "none"}, overlapping pairs: {overlaps or "none"}')
        for ax, (title, _, tables) in zip(fig.axes, panels):
            table = mb.read_beta(tables[65])
            px_per_unit = ax.bbox.height / np.diff(ax.get_ylim())[0]
            width_px = (table['upper'] - table['lower']).to_numpy() * px_per_unit
            visible = np.median(width_px) >= 2.
            ok &= visible
            print(f'   band "{title}": median width {np.median(width_px):.1f} px, '
                  f'{100 * (width_px >= 2).mean():.1f}% of days at least 2 px wide')
        plt.close(fig)
    return ok


class Locals(Enum):
    CHECK_BETA_FOUR = 1


def run_local(local: Locals) -> None:
    if local is not Locals.CHECK_BETA_FOUR:
        raise ValueError(f'Unknown local case: {local}')
    results = {'K1': k1(), 'K2': k2_and_caption(), 'K3': k3()}
    print('\n', results)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == '__main__':
    run_local(local=Locals.CHECK_BETA_FOUR)
