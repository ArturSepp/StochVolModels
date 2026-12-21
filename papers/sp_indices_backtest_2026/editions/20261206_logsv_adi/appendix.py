"""Generate both appendix pages from the accepted strike, value and calibration records."""
import csv
import json
from datetime import date
from pathlib import Path


def render(evidence):
    with (evidence/'comparison.csv').open(encoding='utf8',newline='') as stream:
        records=list(csv.DictReader(stream))
    with (evidence/'calibration.csv').open(encoding='utf8',newline='') as stream:
        fits=list(csv.DictReader(stream))
    audit=json.loads((evidence/'acceptance.json').read_bytes())
    assert (audit['status'],audit['contracts'],audit['cross_checks'])==('pass',18,36)
    paired={(r['day'],r['name'],r['side']):r for r in records}
    days=sorted({k[0] for k in paired})
    names=('SPX','SX5E','NKY')
    sides=('accumulator','decumulator')
    rows=[];reverse=[]
    for day in days:
        label=date.fromisoformat(day).strftime('%d %b %Y')
        rev=[label]
        for i,name in enumerate(names):
            cells=[label if i==0 else '',name]
            for side in sides:
                r=paired[day,name,side]
                cells.extend((f"{100*float(r['local_strike']):.2f}",f"{100*float(r['adi_strike']):.2f}",
                              f"{float(r['delta_strike_bp']):+.0f}",f"{float(r['adi_pv_at_local']):.2f}"))
                rev.append(f"{float(r['local_pv_at_adi']):.2f}")
            rows.append(' & '.join(cells)+r'\\')
        if day!=days[-1]:rows.append(r'\addlinespace[2pt]')
        reverse.append(' & '.join(rev)+r'\\')
    maxval=lambda k:audit['checks'][k]['maximum']
    def fmt(v,n=2):return f'{v:.{n}f}'
    stress=paired['2020-03-31','NKY','accumulator']
    deltas=audit['side_ranges']
    template=r"""\subsection*{Accumulator and decumulator issue terms under LogSV}
\begin{aitext}
How much does the volatility model change the strike an investor receives? We repriced the same 18 one-year contracts on three issue dates. Each model solves for the strike that gives an investor present value (PV) of $-\$2.00$ per \$100 of scheduled notional, the paper's embedded issuance fee. Valuing the original strike in both models isolates the effect of changing the model on a contract the investor could already hold.
\end{aitext}

\begin{center}\small
\textbf{Issue strikes and LogSV values at the local-volatility strike}\\[4pt]
{\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}llrrrrrrrr@{}}\toprule
& & \multicolumn{4}{c}{Accumulator} & \multicolumn{4}{c}{Decumulator}\\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
Issue date & Index & LV & LogSV & $\Delta$ bp & PV & LV & LogSV & $\Delta$ bp & PV\\\midrule
@ROWS@
\bottomrule\end{tabular}}
\end{center}
\begin{aitext}
LV denotes local volatility. Both strike columns are percentages of initial spot. The change is LogSV less LV in basis points of initial spot, computed before rounding. PV is the signed LogSV value per \$100 at the LV strike. Its LV value is $-\$2.00$ on every row. SPX is the S\&P 500, SX5E the EURO STOXX 50 and NKY the Nikkei 225.
\end{aitext}

\begin{center}\small
\textbf{Local-volatility value at the LogSV issue strike, USD per \$100}\\[4pt]
\begin{tabular}{@{}lrrrrrr@{}}\toprule
& \multicolumn{2}{c}{SPX} & \multicolumn{2}{c}{SX5E} & \multicolumn{2}{c}{NKY}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Issue date & Acc. & Dec. & Acc. & Dec. & Acc. & Dec.\\\midrule
@REVERSE@
\bottomrule\end{tabular}
\end{center}
\begin{aitext}
LogSV values every contract in the second table at $-\$2.00$. The largest accumulator difference occurred on 31 March 2020. LogSV valued the original Nikkei strike at $-\$@LOCK@$ and raised the strike from @L@ to @H@\% of spot to restore the fee target. Local volatility valued that revised contract at $-\$@CROSS@$.

All nine accumulator strikes rose, by @AMIN@ to @AMAX@ bp. At the original strikes their values rose by \$@PMIN@ to \$@PMAX@ per \$100. Seven decumulator strikes fell. The March 2020 SPX and SX5E strikes rose. Across the nine decumulators the original-strike PV changes ranged from $-\$@DMIN@$ to $+\$@DMAX@$. These are issue-date model sensitivities. The index histories and portfolio exhibits use the adopted local-volatility marks.
\end{aitext}
\clearpage
\subsection*{Calibration and numerical checks for the issue comparison}
\begin{aitext}
\textbf{Comparable contracts.} Both models use the original forward curve, USD discount factors, issuance fee, fixing dates and payment dates. The accumulator stops at an observed close at or above 105\% of initial spot. The decumulator stops at or below 95\%. A triggering close earns no fixing. Each surviving fixing receives one unit of the favourable spot--strike difference or twice the adverse difference, with the sign reversed for a decumulator. Each fixing is discounted back to issue from its contractual payment date.

\textbf{Volatility dynamics.} For each name and date we fit LogSV to five native-currency 180-day implied volatilities at strikes of 80, 90, 100, 110 and 120\% of spot. Initial and long-run volatility share one fitted level. Total volatility of volatility and equity--volatility correlation are also fitted. The mean-reversion coefficients are fixed at $\kappa_1=1$ per year and $\kappa_2=1/\sigma_0$. We minimize vanilla put-price residuals divided by market Black vegas. The one-expiry fit is carried through the one-year term. For USD settlement, both models use the archived equity--FX loading. LogSV assumes zero FX correlation with the independent volatility shock.

\textbf{Valuation.} A two-dimensional alternating-direction implicit (ADI) solver propagates the surviving distribution between fixings. A change of coordinates removes the mixed derivative while keeping both equity and volatility stochastic. The reported grid has 641 equity-coordinate nodes, 171 volatility nodes and three substeps per calendar day. A separate simulation evolves equity and volatility in their original coordinates, with 32,768 independent antithetic pairs per name and date.
\end{aitext}

\begin{center}\small
\textbf{Largest absolute discrepancy across the relevant checks}\\[4pt]
\begin{tabular}{@{}lr@{}}\toprule
Comparison & Maximum\\\midrule
Calibrated smile versus five market inputs (45 quotes) & @FIT@ IV bp\\
ADI vanilla versus independent Fourier valuation (45 quotes) & @FOURIER@ IV bp\\
Finest grid versus preceding grid (18 contracts) & @REFK@ strike bp / \$@REFV@ PV\\
Wider state domain (six March 2020 contracts) & @WK@ strike bp / \$@WV@ PV\\
Flat-volatility limit versus local volatility (both directions) & @FK@ strike bp / \$@FV@ PV\\
ADI versus simulation (36 common-strike values) & \$@MC@ PV / @Z@ SE$^{*}$\\
\bottomrule\end{tabular}
\end{center}

\begin{aitext}
$^{*}$The dollar and standard-error maxima can occur on different contracts. All 36 values passed a tolerance of four simulation standard errors plus \$0.025 per \$100. Doubling the simulation steps per day changed PV by at most \$@DT@. An IV basis point is 0.01 percentage point of implied volatility.

\textbf{Interpretation.} In March 2020 the SPX fit reached the correlation floor of $-0.97$. Refitting with a floor of $-0.995$ changed the LogSV strikes by @BA@ bp for the accumulator and @BD@ bp for the decumulator. The three-date comparison measures sensitivity to the fitted dynamics and the residual smile mismatch. The Nikkei input is model-estimated in March 2020 and frozen provisional on the other two dates. The pilot supplies no independent confirmation of the historical expiry or forward. The estimate and historical reconstruction flags retain their separate meanings.
\end{aitext}
"""
    bounds=[float(r['looser_bound_strike_bp']) for r in records if r['looser_bound_strike_bp']]
    a,d=deltas['accumulator'],deltas['decumulator']
    token=dict(ROWS='\n'.join(rows),REVERSE='\n'.join(reverse),LOCK=fmt(-float(stress['adi_pv_at_local'])),
        L=fmt(100*float(stress['local_strike'])),H=fmt(100*float(stress['adi_strike'])),CROSS=fmt(-float(stress['local_pv_at_adi'])),
        AMIN=fmt(a['delta_strike_bp'][0],0),AMAX=fmt(a['delta_strike_bp'][1],0),
        PMIN=fmt(a['pv_change_at_local'][0]),PMAX=fmt(a['pv_change_at_local'][1]),
        DMIN=fmt(-d['pv_change_at_local'][0]),DMAX=fmt(d['pv_change_at_local'][1]),
        FIT=fmt(max(float(r['max_fit_iv_bp']) for r in fits)),FOURIER=fmt(maxval('native_adi_fourier_iv_bp')),
        REFK=fmt(maxval('final_grid_strike_bp')),REFV=fmt(maxval('final_grid_pv'),4),
        WK=fmt(maxval('wide_domain_strike_bp'),3),WV=fmt(maxval('wide_domain_pv'),4),
        FK=fmt(maxval('flat_limit_strike_bp')),FV=fmt(maxval('flat_limit_pv'),4),
        MC=fmt(audit['mc_max_difference'],3),Z=fmt(audit['mc_max_z']),DT=fmt(audit['mc_max_timestep_change'],3),
        BA=f"{bounds[0]:+.0f}",BD=f"{bounds[1]:+.0f}")
    for k,v in token.items():template=template.replace('@'+k+'@',v)
    return template

