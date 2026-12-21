"""Regenerate only the two Section 3.2 pages from the saved revision 26 inputs."""
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress import calculate, plot, sha

project, out = [Path(s).resolve() for s in sys.argv[1:]]
assert not out.is_relative_to(project)
old = project/'editions/20261221_rates'
ref = json.loads((old/'verification.json').read_bytes())
base = old/'paper' if (old/'paper').exists() else project/'paper'
paper = out/'paper'
paper.mkdir(exist_ok=False, parents=True)
for file, expected in ref['sources'].items():
    assert sha(base/file) == expected, file
    (paper/file).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base/file, paper/file)

results, daily = calculate(project, out, ref)
plot(daily, out)
print(results[['index_return_pct','contribution_pp','autocall_minus_brc_pp','low_from_open_pp','sleeve_dd_pct']].to_string())


def change(file, begin, end, new):
    path = paper/file
    s = path.read_text(encoding='utf8')
    assert s.count(begin) == 1, begin
    i = s.index(begin)
    j = s.rindex(end) if file == 'stage5_client.tex' else s.index(end, i+len(begin))
    path.write_text(s[:i] + new + s[j:], encoding='utf8', newline='\n')


def number(value, sign=False):
    return '$' + format(value, '+.2f' if sign else '.2f') + '$'


def endpoint(key, label):
    b = results.loc[key,'brc']
    a = results.loc[key,'autocall']
    return ' & '.join([label, number(b.contribution_pp, True), number(a.contribution_pp, True),
                       number(a.autocall_minus_brc_pp, True)]) + r'\\' + '\n'


def detail(key, label):
    cols = [label]
    for window in ['selloff','rally']:
        r = results.loc[window,key]
        cols.extend([number(r.contribution_pp), number(r.sleeve_dd_pct)])
    return ' & '.join(cols) + r'\\' + '\n'


macro = r'\newcommand{\advisorClientRows}{%'
change('advisor_tables.tex', macro, '\n}', macro + '\n' +
       endpoint('selloff', '31 Jan--31 Mar 2020') +
       endpoint('rally', '31 Jan 2024--31 Jan 2025').rstrip())
macro = r'\newcommand{\stageFiveClientRows}{%'
change('stage5_tables.tex', macro, r'Financed covered &', macro + '\n' +
       detail('brc', r'70\% continuous BRC') + detail('autocall', 'US autocall ladder') +
       r'''Accumulator $1\times$ & -0.85 & -7.75 & 1.35 & -1.87 \\
Standalone decumulator $1\times$ & 0.47 & -2.36 & -0.11 & -4.95 \\
''')
change('sp_indices_backtest_2026.tex', r'Match a client holding to its underlyings',
       '\\clearpage\n\\input{stage5_client}', r'''Suppose a client already holds 20\% of the portfolio in structured products. We model that holding first with the continuous 70\% BRC, then with the reconstructed US autocall ladder. We keep the other 80\% identical and let the weights drift over each stress window in Section~\ref{sec:stress}. The 10\% cap in Section~\ref{sec:classic} applies only to the Classic USD Moderate allocation exercise.

\textbf{What did the holding contribute?} We multiply each index return by 0.20 to get its contribution to portfolio return in percentage points (pp). The last column gives the change in portfolio return when we substitute the autocall for the BRC.
\end{aitext}
\begin{center}\small
\begin{tabular}{lrrr}\toprule
Stress window & 70\% BRC (pp) & US autocall (pp) & Autocall less BRC (pp)\\\midrule
\advisorClientRows\bottomrule\end{tabular}\par
{\footnotesize Differences use unrounded returns. Both windows precede the launch of the Solactive index.}
\end{center}
\begin{aitext}
The autocall reduced the 2020 loss by 2.87 points and added 0.52 points in the rally relative to the BRC. The closing figures understate the losses a client faced during the sell-off. At its low on 18 March, the BRC had cost 6.03 points of opening wealth. The autocall's largest loss from the start was 1.39 points on 23 March.

\textbf{Choosing the proxy.} The BRC monitors a 70\% barrier continuously across three equity markets. The US notes reference a volatility target index, can redeem annually and test a 60\% downside barrier at maturity. Match the client's underlying, observation dates, barrier and remaining term before applying either history. A concentrated single-stock position can lose more than either proxy. The BRC includes the 2\% issue margin and Treasury-bill income on eligible cash. The ladder uses its own issuance and cash terms (Section~\ref{sec:autocall}). Neither history measures a dealer's exit price.
\end{aitext}

''')
change('stage5_client.tex', r'\subsubsection*{Counting', "\n\\end{aitext}", r'''\subsubsection*{How the 20\% holding affected client wealth}
\begin{center}
\includegraphics[width=\linewidth]{figures/client_stress.pdf}\par
{\footnotesize Labels show the largest losses from the opening date. The panels use different vertical scales.}
\par\medskip\small
\begin{tabular}{lrrrr}\toprule
&\multicolumn{2}{c}{Sell-off, 2020}&\multicolumn{2}{c}{Rally, 2024--25}\\
Holding at 20\% & End (pp) & Drawdown (\%) & End (pp) & Drawdown (\%)\\\midrule
\stageFiveClientRows
\bottomrule\end{tabular}\par
{\footnotesize End is the contribution over the full window. Drawdown measures the largest fall from a prior peak in the holding itself. The ladder uses US closes and the other indices use joint closes.}
\end{center}
\begin{aitext}
During the rally the autocall stayed at or above its opening value, yet fell 5.51\% from its December peak. To find the client's drawdown, value all holdings together on each date and measure the fall from the portfolio peak.
\end{aitext}
\subsubsection*{Counting a client's covering shares}
\begin{aitext}
Count shares retained after an accumulator fixing or held against a decumulator only once. The standalone decumulator added 0.47 points in the sell-off. With covering shares the position cost 2.60 points. The 2026 global equity beta rose from $-0.297$ to $+0.529$ with cover. Factors explained only about 48\% of the standalone decumulator's monthly variation, so check the client's fixing history as well.

The financed strategy splits USD 100 across twelve monthly accounts. Each rolls annually into three equal regional allocations. At $1\times$, each region invests two thirds in shares and holds one third in cash equal to the base notional. Shares cover twice the base notional at every tier. The ratio of base notional to cash determines the tier. Failed issues remain in bills until the next roll.

The derivative settles in USD cash. Shares stay invested until the roll even after knock-out, with gross dividends reinvested locally. Daily USD values include currency moves. Only cash earns the bill return. The covered strategy's annual alpha was $+1.28\%$ (conditional 95\% interval $-0.07\%$ to $+2.63\%$), before client taxes and trading costs.''')

