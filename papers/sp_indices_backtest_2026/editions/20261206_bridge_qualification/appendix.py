"""Typeset the verified suite, six-date price comparison and fee-funded history results."""
import json

def render(evidence):
    q=json.loads((evidence/'qualification.json').read_bytes())
    if q['status']!='pass':raise ValueError('Qualification must pass before building the release')
    s=q['installed_suite'];p=q['pilot'];h=q['funded'];d=q['directional']
    tokens=dict(VERSION=q['wheel']['version'],CASES=f"{s['collected']:,}",PASSED=f"{s['passed']:,}",
        SKIP=str(s['skipped']),MODULE=str(s['module_skips']),PRIOR=f"{s['matched_prior_cases']:,}",
        NEW=str(len(s['new_passing_tests'])),BRC=str(p['brcs']),ACCR=str(p['accruals']),ROWS=str(p['records']),
        MC=str(p['mc_checks']),FLAGS=str(p['flag_rows']),Q=f"{h['prices']['quotes']['fresh']:,}",
        M=f"{h['prices']['marks']['fresh']:,}",HIST=f"{h['estimated_case_prices']['retained_marks']:,}", EFRESH=f"{h['estimated_case_prices']['fresh_marks']:,}",
        RUN=f"{h['sessions']:,}",MAIN=f"{h['main_rows']:,}",ALL=f"{h['all_variant_daily_rows']:,}",
        CHECKS=str(d['checks']),CONTRACTS=str(d['contracts']),FROZEN=f"{q['frozen']['files_verified']:,}")
    page=r"""\subsection*{Installed bridge wheel and reproduction of the main case}
\begin{aitext}
We qualified the bridge extension against the accepted pricing wheel and the published daily books. The main case uses estimated six-month Nikkei volatility, a 2\% embedded issuance fee and Treasury-bill income on eligible USD cash. BRCs retain their original barrier terms. Accumulators and decumulators retain their scheduled closing observations. The continuous accrual knock-outs on the preceding pages are a sensitivity.
\end{aitext}

\begin{center}\small
\textbf{Results from the installed candidate}\\[4pt]
\begin{tabular}{@{}lll@{}}\toprule
Check & Scope & Result\\\midrule
Installed test suite & @CASES@ collected cases & @PASSED@ passed, @SKIP@ skipped\\
Paired pricing on six dates & @BRC@ BRC and @ACCR@ accrual records & Exact match\\
Independent simulation & @MC@ price and strike checks & All within tolerance\\
Fee-adjusted accrual pricing & @Q@ strikes, @M@ endpoint marks & Exact match\\
Bridge monitoring pilot & @CONTRACTS@ contracts, @CHECKS@ numerical checks & Exact repeat\\
Treasury-bill-funded histories & @MAIN@ daily index observations & Exact match\\
\bottomrule\end{tabular}
\end{center}

\begin{aitext}
\textbf{Suite and pricing.} The installed candidate, version \texttt{@VERSION@}, reproduced the outcome of every one of the preceding wheel's @PRIOR@ collected cases. Its @NEW@ additional directional-bridge tests passed. The suite recorded zero failures and zero errors. Pytest also skipped @MODULE@ modules during discovery. The test archive identifies each skip. We ran both installed wheels on identical six-date fixtures, including the April 2014 carry input and March 2020 model estimate. The control also reproduced the archived prices. All @ROWS@ records matched on economic terms, valuation and pricing diagnostics. Resuming the pilot reused completed work and reproduced the fresh output. The two wheels have distinct checkpoint identifiers.

\textbf{Funded history.} We rebuilt the ten individually funded series at every one of the @RUN@ closes from 29 October 2010 through 24 November 2026. The ten include the maturity-only BRC control. Daily NAV, investor return, cash and the separate Nikkei-estimate and reconstruction flags matched the published ledgers. The broader estimated-six-month replay, including the other cash and issuance conventions, matched across @ALL@ rows.

\textbf{Scope of repricing.} The candidate supplied the freshly computed fee strikes and designated endpoint marks. In the estimated-six-month book, @EFRESH@ distinct live accrual marks were freshly repriced and @HIST@ came from the certified daily archive. The BRC ledger used its archived positions and settlements. Independent checks recovered the $-\$2$ issue value on six accruals and the \$98 issue value per \$100 face for the BRC on three dates. The repeated bridge pilot reproduced the continuous and close-only results in full. All @FROZEN@ frozen-file hashes matched.
\end{aitext}
"""
    for key,value in tokens.items():page=page.replace('@'+key+'@',value)
    return page

