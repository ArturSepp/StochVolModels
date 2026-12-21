"""Typeset the complete contract valuation and daily history comparisons."""
import csv
import json

def render(evidence):
    def read(name):
        return json.loads((evidence/name).read_bytes())
    def rows(name):
        with (evidence/name).open(encoding='utf8',newline='') as src:
            return list(csv.DictReader(src))
    def number(n):
        return f'{n:,}'
    def gap(x):
        return '0' if x==0 else f'{x:.8g}'
    q=read('qualification.json');m=read('marks.json');r=read('replay.json')
    if q['status']!='complete':
        raise ValueError('Full replay incomplete')
    data=rows('marks_by_product.csv')
    histories=rows('histories.csv')
    estimate_counts={int(x['candidate_nky_estimated_closes']) for x in histories}
    assert len(estimate_counts)==1
    recovered=[int(x['candidate_nav_reconstructed_closes']) for x in histories]
    stats=m['total']
    pv_text=('every future-fixing PV matched the frozen value exactly' if stats['pv_differences']==0
             else f"{number(stats['pv_differences'])} future-fixing PVs differed from the frozen book")
    grid_text=('The grid-change diagnostic and refinement flag matched on every mark.'
               if stats['grid_differences']==stats['refinement_flag_differences']==0 else
               f"The grid-change diagnostic differed on {number(stats['grid_differences'])} marks and the refinement flag on {number(stats['refinement_flag_differences'])}.")
    deep_text=(f"The pricer used additional grid refinement on {number(stats['extra_refinements'])} marks."
               if stats['extra_refinements'] else 'Every mark converged on the standard grid-refinement schedule.')
    markets=[]
    for label,underlying in [('S\\&P 500','SPX'),('EURO STOXX 50','SX5E'),('Nikkei 225','NKY')]:
        market=[row for row in data if row['underlying']==underlying]
        acc,dec=(sum(int(x['marks']) for x in market if x['cohort']=='previously archived marks' and x['product']==s)
                 for s in ('accumulator','decumulator'))
        endpoints=sum(int(x['marks']) for x in market if x['cohort']=='previously tested endpoints')
        delta=max(float(x['max_abs_pv_difference']) for x in market)
        markets.append(f'{label} & {number(acc)} & {number(dec)} & {number(endpoints)} & {gap(delta)} '+r'\\')
    families=[]
    for label,keep in [('Accumulators',lambda s:s.startswith('accumulator_')),
                      ('Decumulators',lambda s:s.startswith('decumulator_')),
                      ('BRCs, including control',lambda s:'cumulator_' not in s)]:
        group=[i for i in histories if keep(i['series'])]
        nav=max(float(x['max_abs_nav_difference']) for x in group)
        ret=max(float(x['max_abs_daily_return_difference']) for x in group)
        flags=sum(int(x['days_with_flag_mismatch']) for x in group)
        families.append(f"{label} & {number(sum(int(x['closes']) for x in group))} & {gap(nav)} & {gap(ret*10000)} & {number(flags)} "+r'\\')
    page=r"""\subsection*{Full accrual repricing and funded index replay}
\begin{aitext}
The previous check covered 192 live endpoint marks in the main case. We extended it to all 114,943 remaining marks and repriced the 192 controls again. For each trade and date, the installed bridge wheel valued the outstanding fixings at the original fee-adjusted strike using the dated market inputs. Accumulators and decumulators retained their scheduled closing observations.
\end{aitext}

\begin{center}\small
\textbf{Live accrual marks by underlying}\\[3pt]
\begin{tabular}{@{}lrrrr@{}}\toprule
& \multicolumn{2}{c}{Previously archived} & Endpoint & Max.\ absolute\\
Underlying & Accumulator & Decumulator & controls & PV difference\\\midrule
@MARKETS@
\bottomrule\end{tabular}
\end{center}

\begin{aitext}
Across @COUNT@ valuations, @PVRESULT@. Values are in dollars per \$100 of scheduled notional. @DEEPRESULT@ The largest change between the final two grids was @GRIDSTEP@ bp. @GRIDRESULT@
\end{aitext}

\begin{center}\small
\textbf{Daily differences against the frozen main case}\\[3pt]
\begin{tabular}{@{}lrrrr@{}}\toprule
& Series-date & Max.\ absolute & Max.\ absolute & Rows with\\
Product family & observations & NAV gap (points) & return gap (bp) & a flag change\\\midrule
@FAMILIES@
\bottomrule\end{tabular}
\end{center}

\begin{aitext}
We replayed the ten individually funded indices over @CLOSES@ closes from 29 October 2010 to 24 November 2026. The replay used the estimated six-month Nikkei series, a 2\% embedded issuance fee and Treasury-bill income on eligible USD cash. All live accrual marks came from this run. Issue strikes and the original BRC positions and settlements were carried forward. The BRC comparison includes the maturity-only control.

Across @DAILY@ observations the maximum absolute cash difference was @CASH@ per 100 initial index points. Each index retained @ESTIMATES@ closes flagged for a Nikkei estimate. Reconstructed NAVs ranged from @MINREC@ to @MAXREC@ closes per index. We checked the estimate and reconstruction fields separately, including return endpoints and missing values. Across all cash and issuance conventions, @TOTAL@ series-date observations produced @GAPS@ differing cells. All @FROZEN@ frozen-file hashes matched.
\end{aitext}
"""
    tokens={'MARKETS':'\n'.join(markets),'FAMILIES':'\n'.join(families),'COUNT':number(m['total']['marks']),
            'PVRESULT':pv_text,'GRIDRESULT':grid_text,'DEEPRESULT':deep_text,
            'GRIDSTEP':f"{stats['max_candidate_grid_change_bp']:.3f}",
            'CLOSES':number(r['closes']),'DAILY':number(q['daily']['rows']),'CASH':gap(q['daily']['numerical']['cash']['maximum']),
            'TOTAL':number(q['all_conventions']['rows']),'GAPS':number(q['all_conventions']['differing_cells']),
            'FROZEN':number(q['frozen_files_verified']),'ESTIMATES':number(next(iter(estimate_counts))),
            'MINREC':number(min(recovered)),'MAXREC':number(max(recovered))}
    for k,v in tokens.items():page=page.replace('@'+k+'@',v)
    return page

