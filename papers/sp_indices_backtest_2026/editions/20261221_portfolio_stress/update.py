"""Build the two client stress pages from the archived revision 27 paper."""
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portfolio import run, sha
from chart import draw

project, out = [Path(s).resolve() for s in sys.argv[1:]]
assert not out.is_relative_to(project)
old = project/'editions/20261221_client_stress'
ref = json.loads((old/'verification.json').read_bytes())
base = old/'paper' if (old/'paper').exists() else project/'paper'
paper = out/'paper'
paper.mkdir(exist_ok=False, parents=True)
for file, expected in ref['sources'].items():
    assert sha(base/file) == expected, file
    (paper/file).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base/file, paper/file)

results, daily = run(project, out, ref)
draw(daily, out)


def change(file, begin, end, new):
    path = paper/file
    s = path.read_text(encoding='utf8')
    assert s.count(begin) == 1, begin
    i = s.index(begin)
    j = s.index(end, i+len(begin))
    path.write_text(s[:i] + new + s[j:], encoding='utf8', newline='\n')


def row(name, label):
    cols = [label]
    for window in ('selloff', 'rally'):
        r = results.loc[(window,name)]
        cols.extend(['$' + format(r.total_return_pct, '+.2f') + '$',
                     '$' + format(r.max_drawdown_pct, '.2f') + '$'])
    return ' & '.join(cols) + r'\\' + '\n'


macro = r'\newcommand{\advisorClientRows}{%'
change('advisor_tables.tex', macro, '\n}', macro + '\n' +
       row('60/40', r'100\% in 60/40') +
       row('60/40 + BRC', r'80\% in 60/40 + 20\% in 70\% BRC') +
       row('60/40 + autocall', r'80\% in 60/40 + 20\% in US autocall').rstrip())
change('sp_indices_backtest_2026.tex', r'Suppose a client already holds',
       '\\clearpage\n\\input{stage5_client}', r'''Suppose a client invests 80\% in our USD 60/40 benchmark, the S\&P Target Risk Balanced Total Return Index (SPTGGUT), and 20\% in either the continuous 70\% BRC or the reconstructed US autocall ladder. At policy weights this gives 48\% equities, 32\% bonds and 20\% structured products. The 10\% cap in Section~\ref{sec:classic} applies only to Classic USD Moderate.

We set the weights at the start of each window and let them drift. At each common close we add the values of the two holdings and measure the decline from the portfolio's own running peak. The table reports total USD return and maximum drawdown (DD).
\end{aitext}
\begin{center}\small
\begin{tabular}{lrrrr}\toprule
&\multicolumn{2}{c}{31 Jan--31 Mar 2020}&\multicolumn{2}{c}{31 Jan 2024--31 Jan 2025}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Opening allocation & Return (\%) & DD (\%) & Return (\%) & DD (\%)\\\midrule
\advisorClientRows\bottomrule\end{tabular}\par
{\footnotesize All portfolios use the same 39 and 232 closes, respectively. Both windows precede the launch of the Solactive index. Differences use unrounded values.}
\end{center}
\begin{aitext}
\textbf{2020 sell-off.} All three portfolios peaked on 12 February and bottomed on 23 March. Relative to 60/40, the BRC deepened the drawdown by 1.09 percentage points (pp) and reduced the period return by 1.13 pp. The autocall narrowed the drawdown by 2.80 pp and improved the return by 1.74 pp. Substituting the autocall for the BRC improved the return by 2.87 pp.

\textbf{2024--25 rally.} The autocall portfolio finished 0.01 pp ahead of 60/40 and 0.52 pp ahead of the BRC portfolio. The BRC lagged 60/40 by 0.51 pp and deepened the drawdown by 1.27 pp. The BRC portfolio reached its largest drawdown on 5 August and 60/40 on 7 August. The autocall portfolio's largest drawdown came in January 2025. Using all 252 US closes puts it at $-4.22\%$ compared with $-4.20\%$ on common dates.
\end{aitext}

''')
change('stage5_client.tex', r'\subsubsection*{How the 20', r"\subsubsection*{Counting", r'''\subsubsection*{Portfolio returns and drawdowns against 60/40}
\begin{center}
\includegraphics[width=\linewidth]{figures/client_stress.pdf}\par
{\footnotesize Dots mark each portfolio's maximum drawdown. The two windows use different vertical scales.}
\par\medskip\small
\begin{tabular}{lrrrr}\toprule
&\multicolumn{2}{c}{Sell-off, 2020}&\multicolumn{2}{c}{Rally, 2024--25}\\
20\% holding alone & Contribution (pp) & DD (\%) & Contribution (pp) & DD (\%)\\\midrule
\stageFiveClientRows
\bottomrule\end{tabular}\par
{\footnotesize Contribution equals 20\% of the index return. DD covers that index alone on its own closing dates. The 80\% in 60/40 contributed $-10.41$ pp in the sell-off and $+10.24$ pp in the rally.}
\end{center}
\begin{aitext}
\textbf{Choosing the proxy.} The BRC monitors three markets continuously. Notes in the US ladder can redeem annually and test a 60\% barrier at maturity. Match the underlying, barrier, observation dates and remaining term to the client's contract. Neither history measures a dealer's exit price.
\end{aitext}
''')
change('stage5_client.tex', 'Count shares retained', "The covered strategy's annual alpha", r'''Count covering shares and any shares retained after an accumulator fixing only once. In the sell-off the decumulator added 0.47 pp alone and cost 2.60 pp with cover. Cover raised its 2026 equity beta from $-0.297$ to $+0.529$. Factors explained about 48\% of standalone monthly variation, so check the client's fixing history.

The financed strategy splits USD 100 across twelve monthly accounts. Each rolls annually into three equal regional allocations. At $1\times$, two thirds buy shares and one third stays in cash. The tier sets base notional relative to cash. Shares cover twice the base notional. Failed issues stay in bills until the next roll.

The derivative settles in USD cash. Shares stay invested until the roll even after knock-out. We reinvest gross dividends locally and convert to USD daily. Only cash earns bill income. ''')

