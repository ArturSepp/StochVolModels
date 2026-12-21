"""Generate the appendix tables from the key-matched candidate comparisons."""
import csv
import json

def render(ev):
    def get(name):return json.loads((ev/name).read_bytes())
    def num(x):return f'{int(x):,}'
    def gap(x):
        x=float(x)
        if x==0:return '0'
        if abs(x)>=.001:return f'{x:.3g}'
        mantissa,exponent=f'{x:.2e}'.split('e')
        return rf'${mantissa}\times10^{{{int(exponent)}}}$'
    with (ev/'by_index.csv').open(encoding='utf8') as fp:by={r['series']:r for r in csv.DictReader(fp)}
    with (ev/'coupon_target_pilot.csv').open(encoding='utf8') as fp:
        march={x['series']:float(x['coupon']) for x in csv.DictReader(fp) if x['date']=='2020-03-31'}
    r,q=get('results.json'),get('qualification.json')
    assert q['status']=='complete'
    name={'low_60':r'60\% continuous','medium_70':r'70\% continuous','high_80':r'80\% continuous','maturity_70':r'70\% at maturity'}
    prices=[];daily=[]
    for k,label in name.items():
        x=by[k]
        prices.append(' & '.join([label,num(x['issued']),num(x['position_marks']),num(x['reconstructed_positions']),
                                 gap(x['max_coupon_gap_bp']),gap(x['max_mark_gap_per_100'])])+r' \\')
        daily.append(' & '.join([label,num(x['closes']),gap(x['max_nav_gap']),gap(x['max_return_gap_bp']),
                                 num(x['reconstructed_closes']),num(x['flag_rows_changed'])])+r' \\')
    page=r"""\subsection*{BRC issue coupons, daily position values and funded NAVs}
\begin{aitext}
We repriced the three continuous worst-of barrier reverse convertible (BRC) indices and their maturity-only control over @NDATE@ closes, from 29 October 2010 to 24 November 2026. The replay used the estimated six-month Nikkei volatility series, the dated forward and correlation inputs, and the original monitoring terms. Continuous contracts use native-market lows and closes for historical knock-in evidence.
\end{aitext}

\begin{center}\small
\textbf{Contract valuations against the frozen main case}\\[3pt]
\begin{tabular}{@{}lrrrrr@{}}\toprule
& Issued & Daily position & Repriced & Max.\ coupon & Max.\ mark\\
BRC knock-in & coupons & marks & recoveries & gap (bp) & gap (\$/\$100)\\\midrule
@PRICE@
\bottomrule\end{tabular}
\end{center}

\begin{aitext}
At issue, we set the coupon so that redemption plus discounted coupon equalled \$98 per \$100 face. On 31 March 2020 the 70\% continuous note quoted @CONT@, versus @MAT@ for the maturity-only control. A separate valuation recovered the \$98 target for all four structures on three dates. The book issued @ISS@ of @OPP@ scheduled notes. @SKIPS@ We used 4,096 paths with the original seed and shared expiry grid to value the daily book, including all @REC@ reconstructed positions, and checked @PAY@ settlements against observed fixings.
\end{aitext}

\begin{center}\small
\textbf{Funded daily histories against the frozen main case}\\[3pt]
\begin{tabular}{@{}lrrrrr@{}}\toprule
& Daily & Max.\ NAV & Max.\ return & Reconstructed & Rows with\\
BRC knock-in & NAVs & gap (points) & gap (bp) & NAV dates & a flag change\\\midrule
@DAILY@
\bottomrule\end{tabular}
\end{center}

\begin{aitext}
The index books each new BRC at par and accrues its fee-adjusted coupon over the life of the note. Eligible cash earns Treasury-bill income. Across @BRCS@ BRC index observations the maximum absolute cash difference was @CASH@ per 100 initial index points. Each series retained @EST@ closes flagged for a Nikkei estimate. We checked those flags separately from NAV reconstruction and return recovery.

The six accumulator and decumulator indices used the bridge marks documented on the preceding page. Across all ten adopted indices, @MAIN@ series-date observations produced @DIFF@ differing daily-book cells. The archive check verified all @FROZEN@ frozen files.
\end{aitext}
"""
    vals={'NDATE':num(q['days']),'PRICE':'\n'.join(prices),'DAILY':'\n'.join(daily),'ISS':num(q['issued']),'OPP':num(q['issue_attempts']),
          'REC':num(q['recovered']),'PAY':num(q['settlements']),'BRCS':num(q['brc_rows']),'CASH':gap(max(float(z['max_cash_gap']) for z in by.values())),
          'EST':num(next(iter({int(z['estimated_closes']) for z in by.values()}))),'MAIN':num(q['main_rows']),'DIFF':num(r['all_main']['differing_cells']),
          'FROZEN':num(q['frozen_files'])}
    assert len({z['estimated_closes'] for z in by.values()})==1
    vals.update(CONT=f"{100*march['medium_70']:.2f}"+r'\%',MAT=f"{100*march['maturity_70']:.2f}"+r'\%')
    vals['SKIPS']=(f"Market inputs prevented issuance on {num(len(r['skipped_dates']))} roll dates."
                   if set(r['skipped_status'])=={'market_unavailable'} else '')
    for k,v in vals.items():page=page.replace('@'+k+'@',v)
    return page

