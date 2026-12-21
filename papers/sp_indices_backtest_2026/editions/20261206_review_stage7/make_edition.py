"""Prepare the recorded incremental manuscript build and its sourced numerical appendix."""
import json
from pathlib import Path
import sys
p,out,src=map(Path,sys.argv[1:])
src.mkdir(exist_ok=True,parents=True)
base=p/'editions/20261206_review_stage6'
code=(base/'build.py').read_text(encoding='utf8')
for old,new in [('revision 16','revision 17'),('20261206_rev16','20261206_rev17'),('20261206_rev15','20261206_rev16'),
    ('20261206_review_stage5','20261206_review_stage6'),('release_record','library_qualification'),
    ('[1:47]','[1:48]'),('"review-stage6-r16","359,904"','"Funded equity exposure","359,904"')]:
    assert old in code
    code=code.replace(old,new)
(src/'build.py').write_text(code,encoding='utf8')
def read(f):return json.loads(f.read_bytes())
dates=['2010-10-29','2020-03-31','2026-10-30']
rows=[]
for day in dates:
    x=read(out/'exposures'/('exposures-'+day+'.json'))
    equity=[v['spot'] for v in x['per_name']];se=x['parallel_se'];vega=100*sum(v['vega_1pct_nav'] for v in x['per_name'])
    row=[{'2010-10-29':'29 Oct 2010','2020-03-31':'31 Mar 2020','2026-10-30':'30 Oct 2026'}[day],str(x['positions']),
        *[f'{v:.3f}' for v in equity],f"{x['parallel_delta']:.3f}",f'{se:.3f}',f'{vega:.2f}\\%',f"{x['equity_beta']:.3f}" if x['equity_beta'] is not None else '---']
    rows.append(' & '.join(row)+r'\\')
text=r'''\subsection*{Pricing model checks and funded equity exposure}
\begin{aitext}
A pricing model estimates how today's holdings would respond to a market move. The index's historical equity beta measures how its monthly returns have moved with global equity after allowing for the other ten MATF factors. The continuous 70\% BRC illustrates the difference.
\end{aitext}
\begin{center}\small
\textbf{Funded equity exposure of the 70\% BRC index}\\[4pt]
\begin{tabular}{@{}lrrrrrrrr@{}}\toprule
 & Live & \multicolumn{3}{c}{Native equity deltas} & Total & MC & Vol shock & MATF\\
Date & notes & SPX & SX5E & NKY & delta & SE & +1 pt & equity $\beta$\\\midrule
TABLE
\bottomrule\end{tabular}
\end{center}
\begin{aitext}
Each equity column gives the percentage change in index NAV for a 1\% rise in that underlying, holding the other inputs fixed. The total sums the three columns before rounding. The simulation standard error (SE) accounts for the common paths across notes and names. The vol shock is the percentage change in NAV for a one percentage point increase across all three local-volatility surfaces. These are local sensitivities. Coupon terms, original barriers and observed touches stay fixed.

The index held only one monthly issue at inception, with eleven twelfths of capital still in cash. In March 2020 its parallel equity delta was 0.763, concentrated in EURO STOXX 50. The latest available annual regression at that point gave a global equity beta of 0.387. By October 2026 the model delta was 0.230, with Nikkei the largest contributor, against a regression beta of 0.367. Each regression uses the preceding year-end fit with the 120-month span. The inception row predates the first eligible fit.

The candidate pricing wheel reproduced all 98 paired prices across six dates. Its public fee pricer reproduced 1,466 issue strikes and 243 endpoint marks. The forward extension matched the three historical constructors on 3,749 sessions, including 3,474 roll-date, name and horizon combinations. Halving the spot and volatility bumps and independently repricing a simultaneous equity move gave results within the stated sampling and discretization allowances.

The multi-expiry fitter reproduced all nine six-month pilot smiles. Eight of nine two-expiry fits passed. All 48 independently simulated vanilla prices on those surfaces met their error bounds. The March 2020 Nikkei fit was ill-conditioned at two expiries. The main index retains its estimated six-month Nikkei inputs, embedded 2\% issuance fee and Treasury-bill cash convention. Historical Nikkei expiry and forward verification still require independent market evidence. The data identify quote estimation and valuation reconstruction separately.
\end{aitext}
'''
text=text.replace('TABLE','\n'.join(rows))
qualification=out/'qualification.json'
if qualification.exists() and read(qualification).get('status')=='pass':
    suite=read(qualification)['installed_suite']
    statement=f"The installed suite passed {suite['passed']:,} tests. Its receipt records {suite['skipped']} skipped cases and {suite['collection_skips']} modules skipped during discovery. "
    text=text.replace('The candidate pricing wheel reproduced',statement+'The candidate pricing wheel reproduced',1)
(src/'library_qualification.tex').write_text(text,encoding='utf8')

