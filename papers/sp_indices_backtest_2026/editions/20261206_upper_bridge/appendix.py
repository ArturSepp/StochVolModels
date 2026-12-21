"""Generate the two monitoring pages directly from the qualified evidence."""
import csv,json
from datetime import date

def render(evidence):
    with (evidence/'comparison.csv').open(encoding='utf8',newline='') as stream:
        raw=list(csv.DictReader(stream))
    result=json.loads((evidence/'acceptance.json').read_bytes())
    assert (result['status'],len(raw))==('pass',18)
    def rows(side):
        lines=[];last=None
        for r in (x for x in raw if x['side']==side):
            day=r['day']
            if last and day!=last:lines.append(r'\addlinespace[2pt]')
            cells=[date.fromisoformat(day).strftime('%d %b %Y') if day!=last else '',r['name']]
            last=day
            values=[(100*float(r['mc_close_ko']),'.2f'),(100*float(r['mc_continuous_ko']),'.2f'),
                    (float(r['paired_ko_change']),'+.2f'),(100*float(r['close_strike']),'.2f'),
                    (100*float(r['continuous_strike']),'.2f'),(float(r['strike_change_bp']),'+.1f'),
                    (float(r['continuous_pv_at_close_strike']),'.3f')]
            lines.append(' & '.join(cells+[format(v,fmt) for v,fmt in values])+r'\\')
        return '\n'.join(lines)
    table=r"""\begin{center}\small
\textbf{@TITLE@}\\[4pt]
{\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}llrrrrrrr@{}}\toprule
& & \multicolumn{3}{c}{Knock-out probability (\%)} & \multicolumn{3}{c}{Strike (\% of spot)} & Investor PV\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Issue date & Index & Close & Cont. & $\Delta$ pp & Close & Cont. & $\Delta$ bp & at close strike\\\midrule
@ROWS@
\bottomrule\end{tabular}}
\end{center}"""
    def exhibit(title,side):return table.replace('@TITLE@',title).replace('@ROWS@',rows(side))
    def n(r,col):return float(r[col])
    accum=[r for r in raw if r['side']=='accumulator'];dec=[r for r in raw if r['side']=='decumulator']
    example=next(r for r in accum if r['day']=='2020-03-31' and r['name']=='SPX')
    body=r"""\subsection*{Continuous monitoring of the accumulator's upper barrier}
\begin{aitext}
A 105\% knock-out can be touched between scheduled closes and the index can finish the day below it. The paper's accumulator would continue accruing in that case. A continuously monitored version stops at the first touch. We priced both contracts on the same simulated index paths from issue to the last fixing, keeping the original forward curve, local volatility, USD settlement dates and 2\% issuance fee.
\end{aitext}

@UPPER@

\begin{aitext}
The probabilities are model estimates of at least one touch by the last fixing. Close monitoring observes only the contract's fixing closes. Continuous monitoring includes the intervals between them, including weekends. The change in probability is in percentage points (pp). Strikes are percentages of initial spot. The strike change is measured in basis points of initial spot before rounding. SPX is the S\&P 500, SX5E the EURO STOXX 50 and NKY the Nikkei 225.

At the original strike, every close-only contract has a signed investor present value (PV) of $-\$2.00$ per \$100 of scheduled notional. The last column values that same strike with continuous monitoring. The continuous issue strike restores the $-\$2.00$ target. The probability columns come from paired bridge simulation. The continuous strikes and PVs come from an independent absorbing-boundary calculation, which resolves small changes in the fee strike more precisely.

\textbf{March 2020 S\&P 500.} Continuous monitoring raised the estimated knock-out probability from @EX0@\% to @EX1@\%, a change of @EXD@ pp with a paired standard error of @EXSE@ pp. At the original strike of @EXK@\%, the investor value rose to $-\$@EXPV@$. Raising the strike to @EXK1@\% reduced that value back to the fee target.

Across the nine accumulators, continuous monitoring added @AMIN@ to @AMAX@ pp to the probability of termination. Strike changes ranged from @KMIN@ to @KMAX@ bp. Earlier termination removes future fixings, which can have either sign. A higher probability of stopping can therefore raise or lower the issue strike. These are issue-date comparisons. The historical accumulator indices continue to use scheduled closes.
\end{aitext}
\clearpage
\subsection*{Lower-barrier control and precision of the bridge comparison}
\begin{aitext}
The decumulator stops when the index reaches 95\% of its initial level. Applying the same monitoring comparison to this existing lower-barrier product tests the other direction. Both products cancel a triggering fixing and retain cash flows earned before the touch.
\end{aitext}

@LOWER@

\begin{aitext}
Units and conventions match the preceding page. Continuous monitoring added @DMIN@ to @DMAX@ pp to the decumulator knock-out probability. All nine decumulator fee strikes fell. The largest reduction, @DEC@ bp, occurred for the S\&P 500 in March 2020. At the original strike its investor value rose from $-\$2.00$ to $-\$@DVAL@$ per \$100.

\textbf{Bridge method.} For a step with both endpoints on the surviving side, let $d_0$ and $d_1$ be their positive log distances to the barrier and $v$ the step's integrated variance. The conditional touch probability is $\exp(-2d_0d_1/v)$ for $v>0$. A touching or breached endpoint cancels survival. We multiply the survival weights up to each fixing and discount that fixing to issue. The formula is exact within a frozen log-diffusion step. Its application to a varying local-volatility surface is a time-step approximation.

\textbf{Precision.} Each market uses @PAIRS@ independent antithetic pairs. Both conventions share paths, with two substeps per calendar day and a paired one-step check. The independent finite-difference solver uses an absorbing boundary for continuous monitoring and removes breached mass only on scheduled closes for the original rule. The largest simulation versus solver discrepancy in the \emph{change} due to monitoring was @ERRKO@ pp for knock-out probability, @ERRK@ bp for the fee strike and \$@ERRPV@ per \$100 for PV at the original strike. Refining the deterministic grid changed any fee strike by at most @GRID@ bp.

The model uses the paper's six-month Nikkei inputs. March 2020 carries a model estimate. October 2010 and October 2026 retain their frozen provisional flags. The continuous-monitoring results describe modelled intraday touches. The main case retains its 2\% fee, Treasury-bill cash, original product monitoring and historical reconstruction flags.
\end{aitext}
"""
    err=result['max_absolute_error']
    other=next(r for r in dec if r['day']==example['day'] and r['name']==example['name'])
    tokens=dict(UPPER=exhibit('Upper knock-out at 105\\% of initial spot', 'accumulator'),
        LOWER=exhibit('Lower knock-out at 95\\% of initial spot','decumulator'),
        EX0=f"{100*n(example,'mc_close_ko'):.2f}",EX1=f"{100*n(example,'mc_continuous_ko'):.2f}",
        EXD=f"{n(example,'paired_ko_change'):.2f}",EXSE=f"{n(example,'paired_ko_se'):.2f}",
        EXK=f"{100*n(example,'close_strike'):.2f}",EXK1=f"{100*n(example,'continuous_strike'):.2f}",
        EXPV=f"{-n(example,'continuous_pv_at_close_strike'):.3f}",
        AMIN=f"{min(n(r,'paired_ko_change') for r in accum):.2f}",AMAX=f"{max(n(r,'paired_ko_change') for r in accum):.2f}",
        DMIN=f"{min(n(r,'paired_ko_change') for r in dec):.2f}",DMAX=f"{max(n(r,'paired_ko_change') for r in dec):.2f}",
        KMIN=f"{min(n(r,'strike_change_bp') for r in accum):+.1f}",KMAX=f"{max(n(r,'strike_change_bp') for r in accum):+.1f}",
        DEC=f"{-n(other,'strike_change_bp'):.1f}",DVAL=f"{-n(other,'continuous_pv_at_close_strike'):.3f}",
        PAIRS=f"{result['pairs_per_market']:,}",ERRKO=f"{err['paired_ko']:.3f}",ERRK=f"{err['paired_strike_bp']:.2f}",
        ERRPV=f"{err['paired_pv']:.4f}",GRID=f"{err['pde_strike_grid_bp']:.2f}")
    for k,v in tokens.items():body=body.replace('@'+k+'@',v)
    return body

