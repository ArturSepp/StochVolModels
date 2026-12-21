"""Assemble the four-product paper from the archived, verified benchmark edition."""
from pathlib import Path
import sys, json, shutil, hashlib, subprocess
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
P,B,R=[Path(t).resolve() for t in sys.argv[1:]]
T=B/'paper'
A=P/'editions/20261221_benchmarks'
info=json.loads((A/'verification.json').read_bytes())
src=A/'paper' if (A/'paper').exists() else P/'paper'
assert not B.is_relative_to(P) and not B.is_relative_to(D)
T.mkdir(parents=True,exist_ok=False)
for k,h in info['sources'].items():
    assert hashlib.sha256((src/k).read_bytes()).hexdigest()==h,k
    (T/k).parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src/k,T/k)
def get(name):return (T/(name+'.tex')).read_text(encoding='utf8')
def put(name,t):(T/(name+'.tex')).write_text(t,encoding='utf8',newline='\n')
def template(name):return (D/(name+'.tex')).read_text(encoding='utf8')
def repl(t,s,r):
    assert t.count(s)==1,s
    return t.replace(s,r)
def para(t,key,r):
    j=t.index(key)
    return t[:j]+r+t[t.index('\n',j):]
def macro(t,key,rows):
    h='\\newcommand{\\'+key+'}{%'
    j=t.index(h)+len(h)
    return t[:j]+'\n'+'\n'.join(rows)+t[t.index('\n}',j):]
def read(n):return pd.read_csv(R/(n+'.csv'))
def sub(n):return read(n).query("admission==1 and model=='main'").dropna(subset=['point']).set_index(['point','universe']).sort_index()
M,W=sub('matched'),sub('weights')
asset=read('asset_inputs').set_index('asset')
g=asset.group
fit=read('annual')
hx=read('heldout_stats').set_index('span').loc[120]
boot=read('bootstrap').alpha.quantile([.025,.975]).values
assert fit.shape[0]==22 and len(read('monthly'))==193 and len(read('bootstrap'))==400
assert (fit['Rates Vol']<=0).all() and (fit['Private Equity']==0).all()
assert fit.iloc[:,-11:].abs().max().gt(1e-8).sum()==10
assert W.index.is_unique and M.index.is_unique and len(M)==21
points=['vol_7pct','vol_7.5pct','vol_8pct','policy_vol','S1_TE','S2_TE','S3_TE']
front=[];cap=[];choice=[];shock=[]
def pct(x,k=2):return f'{100*x:.{k}f}'
def row(*values):return ' & '.join(values)+r' \\'
for p in points:
    n,o,e=[M.loc[(p,u)] for u in ['none','original','expanded']]
    budget=pct(e.target)+r'\% '+('vol.' if e.measure=='vol' else 'TE')
    front.append(row(budget,pct(n.expected_return,3),pct(e.expected_return,3),f'{max(0,e.gain_bp):.2f}',pct(e.sp_weight)))
    def wt(gr,u):return pct(W.loc[(p,u),g[g==gr].index].sum())
    cap.append(row(budget,*[wt(k,'none')+r' $\to$ '+wt(k,'expanded') for k in ['Equities','Bonds','Money Market']],pct(e.sp_weight)))
    if p in points[3:]:
        choice.append(row(budget,pct(o.medium_70),pct(o.expected_return,4),pct(e.medium_70),pct(max(e.autocall,0),3),pct(e.expected_return,4),f'{max(0,e.increment_bp):.3f}'))
    if p in ['policy_vol','S3_TE']:
        shock.append(row(budget,pct(e.sp_weight),f'{e.gain_bp:.2f}',pct(n.selloff),pct(e.selloff),f'{10000*(n.selloff-e.selloff):.0f}'))
assert abs(e.increment_bp-.03283)<.00005 and abs(e.autocall-.0070535)<1e-6
assert abs(e.medium_70-.060553)<1e-6
put('autocall_choice',repl(template('autocall_choice'),'%ROWS%','\n'.join(choice)))
put('matf_autocall',template('matf_autocall'))
k='classic_frontier_tables'
put(k,macro(macro(get(k),'classicMainRows',front),'classicCapitalRows',cap))
k='advisor_tables'
put(k,macro(macro(get(k),'advisorFrontierRows',front),'advisorSaaStress',shock))
k='external_benchmarks'
put(k,para(get(k),'This US strategy enters',r'Sections~\ref{sec:classic} and~\ref{sec:matf} use the reconstructed ladder on common monthly closes.'))
k='sp_indices_backtest_2026'
t=get(k)
t=para(t,'In Classic USD Moderate, a',r'At policy volatility, Classic USD Moderate allocates 10\% to the BRC and zero to autocalls with full estimated alpha. At 1.50\% tracking error it holds 6.06\% BRC and 0.71\% autocalls. Adding the autocall choice gains just 0.033 basis points a year. With zero alpha neither budget selects structured products.')
t=para(t,r'\textbf{Classic USD Moderate.}',r'\textbf{Classic USD Moderate.} Allowing four structured products raises expected annual return by 10.84 basis points (bp) at 8.93\% policy volatility. The 70\% BRC takes the full 10\% allocation and deepens the 2020 loss by 91~bp. This portfolio has 1.68\% tracking error (TE) to policy. Under a separate 1.50\% TE limit, the optimizer holds 6.06\% BRC and 0.71\% US autocalls. Together these positions add 1.46~bp a year. Table~\ref{tab:autocallchoice} isolates the gain from allowing autocalls.')
t=para(t,'The 45\\% equity,',r'The reference policy holds 45\% equities, 50\% bonds and 5\% cash. We compare 16 conventional assets with the same assets plus the continuous 70\% BRC, $1\times$ accumulator, standalone $1\times$ decumulator and US autocall. The four share one 10\% capital limit. Both portfolios are long only with the same asset-class limits and cash floor. Under the Q3 2026 USD assumptions, the four expected returns including full signed alpha are 7.85\%, 4.89\%, 0.47\% and 7.80\%, respectively \cite{classicarchive}.')
t=para(t,r'{\footnotesize Each gain compares',r'{\footnotesize Gain uses unrounded returns. The 7.00\% portfolio holds the accumulator. The other volatility portfolios with SPs hold only the BRC. The TE portfolios combine the BRC and autocall.}')
t=repl(t,r'\textbf{Which holdings fund the BRC?}',r'\textbf{Which holdings fund the structured products?}')
t=repl(t,r'\clearpage'+'\n'+r'\begin{aitext}'+'\n'+r'\textbf{Which holdings',r'\clearpage'+'\n'+r'\input{autocall_choice}'+'\n'+r'\clearpage'+'\n'+r'\begin{aitext}'+'\n'+r'\textbf{Which holdings')
t=para(t,r'\caption{Holdings that fund',r'\caption{Classic USD Moderate allocations before and after admitting four structured products. Bars show changes in percentage points. EM denotes emerging markets and CH denotes Switzerland. Only holdings with a positive displayed weight appear.}\label{fig:brcfunding}')
t=para(t,'At 1.50\\% TE, emerging',r'At 1.50\% TE, US equities and emerging-market hard-currency bonds supply 2.82 and 2.83 percentage points of the 6.76\% combined SP weight. Expected annual return rises from 7.33\% to 7.34\%. Appendix~\ref{app:classicalpha} compares lower alpha assumptions.')
t=repl(t,'How does the BRC change portfolio risk?', 'How do the structured products change portfolio risk?')
t=repl(t,'from adding the BRC and funding it from other holdings','from adding SPs and funding them from other holdings')
t=para(t,r'\textbf{At 1.50\% tracking error, equity beta',r'\textbf{At 1.50\% tracking error, equity beta falls.} The BRC adds 0.0222 of equity beta and autocalls add 0.0057. The holdings sold remove about 0.0324. Overall equity beta falls from 0.418 to 0.414. Emerging-market credit beta falls from 0.098 to 0.074 while investment-grade credit beta rises from 0.127 to 0.148. Estimated volatility falls from 9.64\% to 9.47\%.')
t=repl(t,'before and after adding the BRC, with','before and after adding SPs, with')
t=para(t,r'\textbf{At 1.50\% tracking error}, emerging',r'\textbf{At 1.50\% tracking error}, emerging-market credit contributes 17.4~bp less and government rates contribute 13.0~bp more. Residual risk rises from 36.1 to 40.9~bp, or from 24.1\% to 27.3\% of tracking error. The BRC contributes 3.91~bp and the autocall 0.16~bp of residual risk.')
t=para(t,r"and the BRC's estimated",r'and estimated annual alpha of 1.16\% for the BRC and 1.21\% for the autocall. Both portfolios earn the same common cash base.')
t=para(t,r'The upper panels reconcile',r'The first five rows reconcile total return. The remaining rows break down factor premia. Bars show changes before rounding. Cash and other includes regional adjustments.}\label{fig:classicreturn}')
t=para(t,'At policy volatility the 10\\% BRC supplies',r'At policy volatility the BRC supplies 11.56~bp of annual alpha. At the TE limit, the BRC and autocall add 7.00 and 0.86~bp of alpha. Lower factor premia cost 5.51~bp and regional adjustments cost 0.89~bp. The resulting 1.46~bp gain measures the effect of all SPs relative to conventional assets.')
t=repl(t,'& BRC & Annual gain','& SP & Annual gain')
t=para(t,'The 10\\% allocation buys',r'At 1.50\% TE the extra stress loss is 14~bp. At both risk budgets the 95\% refit range for the annual return gain includes zero (Appendix~\ref{sec:frontierdecision}).')
t=para(t,'The portfolio case for the 70',r'At the 1.50\% tracking error limit, allowing autocalls changes the portfolio more than its expected return. The optimizer adds 0.71\% in autocalls, largely by selling equities and credit. The annual gain of 0.033~bp is small relative to estimation uncertainty. Without estimated alpha, the optimizer selects no SP at either policy volatility or the TE limit.'+'\n\n'+r'The BRC uses an estimated Nikkei smile, one six-month calibration row for a one-year note and an assumed correlation blend and issue margin. Fitting a second expiry for the US and European indices lowered the annual return to 7.16\% and 2026 alpha to 0.68\%. Including the Nikkei made the result depend on which dates passed the fit (Appendix~\ref{sec:brcmodelreturn}). One maturity-only dealer note priced within 16.3 coupon bp of the model. The public sample contained no matching continuous BRC. Retrying three missed rolls raised the annual return from 7.54\% to 7.74\% (Appendices~\ref{sec:dealerterms}--\ref{sec:retry}).')
t=repl(t,'For this analysis we use the estimated','For the ten multi-market indices we use the estimated')
t=repl(t,'Group membership follows the contract design.',r'The US ladder forms a one-index group. Its penalty acts separately on each factor deviation from the prior.')
t=para(t,'We repeat the analysis in Section',r'We repeat Section~\ref{sec:classic} with zero and half of each signed alpha. At half admission, expected returns move from 6.70\% to 7.27\% for the BRC, 3.79\% to 2.13\% for the decumulator and 6.58\% to 7.19\% for the autocall. Accumulator alpha is close to zero. All mandate limits and the shared 10\% SP cap stay fixed. Neither sensitivity selects autocalls anywhere on the grids.')
t=repl(t,'over the optimized original universe','over the optimized conventional universe')
t=repl(t,'The SP histories use estimated',r'The US ladder uses its own pricing and cash rules. The other three SPs use estimated')
t=repl(t,r'\emph{Classic USD Moderate efficient frontiers, matched portfolio weights and Q3 2026 eleven-factor inputs}. \path{replication/validation_candidates/20261205/classic_usd_mod_frontiers/}.',r'\emph{Classic USD Moderate frontiers and Q3 2026 inputs}. Four-product extension (21 December 2026), including annual autocall regressions and matched portfolios, \path{editions/20261221_autocall_cma/}.')
t=repl(t,r'These risk estimates use',r'\textbf{The incremental autocall trade.} Relative to the portfolio with three SPs eligible, adding the autocall raises equity beta by only 0.0008 at the TE limit. Investment-grade credit beta rises by 0.0055 and high-yield beta falls by 0.0066. The equity exposure sold to fund the position offsets most of the equity loading of the ladder.'+'\n\n'+r'These risk estimates use')
t=repl(t,r'of residual risk.'+'\n'+r'\end{aitext}'+'\n\n'+r'\clearpage'+'\n'+r'\begin{aitext}'+'\n'+r'\textbf{Where does',r'of residual risk.'+'\n\n'+r'\textbf{What changes relative to the three-product mix?} Holding the TE limit fixed, adding the autocall raises the investment-grade contribution by 1.44~bp and the equity contribution by 0.64~bp. High yield offsets 1.91~bp and government rates offset 0.82~bp. The contribution from residual risk rises by 0.89~bp across the portfolio. This includes changes to the active positions that finance the purchase.'+'\n'+r'\end{aitext}'+'\n\n'+r'\clearpage'+'\n'+r'\begin{aitext}'+'\n'+r'\textbf{Where does')
t=repl(t,'Table~\\ref{tab:autocallchoice} isolates',r'Weights are rounded independently. Table~\ref{tab:autocallchoice} isolates')
put(k,t)
k='matf_regressions'
t=get(k)
t=para(t,'The returns include',r'The ten multi-market indices include the 2\% issuance margin, Treasury-bill income and estimated Nikkei inputs. We use the reconstructed US ladder with its own cash and fee rules on the same 193 common monthly closes. Each December, we fit the indices within each family and label the estimates by the following holding year.')
t=para(t,'Global equity exposure separates',r'The US autocall has the highest mean global equity beta at 0.887, more than twice the BRC average. Accumulators have smaller positive loadings and decumulators have negative loadings. A negative rates volatility beta represents short exposure to a long interest-rate-volatility strategy. It measures a different risk from government rates or equity implied volatility.')
t=para(t,'With 120-month weights,',r'With 120-month weights, the model explains about 76\% of monthly return variation for the autocall, 73\% for BRCs and accumulators, and 48\% for decumulators. The shorter span improves mean in-sample \(R^2\) most for decumulators. A high \(R^2\) can coexist with low alpha. For example, accumulators have an annual factor-adjusted return close to zero.')
t=para(t,r'Figures~\ref{fig:matfbrc}',r'Figures~\ref{fig:matfbrc}--\ref{fig:matfauto} show every factor with a nonzero loading in either specification. We average the fits equally across four BRCs or three indices per accrual family. The autocall stands alone. Each beta measures sensitivity given the other factors. The prior uses the marginal equity slope. Correlated factors can exchange exposure as the span changes \cite{matfarchive,classicarchive}.')
t=repl(t,'in all three family figures','across the BRC and two accrual figures')
put(k,t+'\n'+r'\input{matf_autocall}'+'\n')
k='matf_table'
t=get(k)
rows=[]
for s,l in [(120,'US autocall'),(60,'')]:
    f=fit[fit.span==s].mean(numeric_only=True)
    rows.append(row(l,str(s),f'{f.Equity:.3f}',f"{f['Rates Vol']:.3f}",pct(f.r2),pct(f.alpha)))
put(k,t.rstrip()[:-1]+'\n'.join(rows)+'\n}\n')
f=fit.query("year==2026 and span==120").iloc[0]
k='stage5_tables'
t=get(k)
for macro_name,more in [('stageFiveAlphaRows',row('US autocall',f'{f.Equity:.3f}',pct(f.r2,1),pct(f.alpha),'['+pct(f.low)+', '+pct(f.high)+']','['+pct(boot[0])+', '+pct(boot[1])+']')),
                        ('stageFiveHoldRows',row('US autocall',pct(hx.realized),pct(hx.explained),pct(hx.rmse),pct(hx.oos_r2_zero,1)))]:
    i=t.index('\n}',t.index(macro_name))
    t=t[:i]+'\n'+more+t[i:]
t=para(t,r'1.50\% TE & 100\%',r'1.50\% TE & 100\% & 6.76 & 1.5 & [-13.2, 26.9] & -14 & -34 \\')
put(k,t)
k='stage5_factor'
t=repl(get(k),'Annual point estimates and pointwise 95','BRC and accrual strategies. Annual estimates and pointwise 95')
t=repl(t,'Each portfolio comparison reoptimizes the original eligible universe.',r'These BRC controls retain the three-product universe.')
put(k,t)
k='stage5_allocation'
t=get(k)
t=para(t,'The BRC\'s alpha interval',r'The BRC and autocall alpha intervals include zero. With zero alpha, both budgets retain the conventional portfolio. Full admission illustrates the effect of persistence. The upper table allows all four SPs. The lower table isolates the original accrual design choices without autocalls.')
t=para(t,'Original eligible universe versus',r'Four SPs eligible versus conventional assets only. Positive differences improve stress returns.')
t=para(t,'Positive stress differences',r'At full alpha and 1.50\% TE the total includes 6.06\% BRC and 0.71\% autocalls, rounded independently.}')
t=para(t,'The gain range holds',r'We hold both portfolios fixed and refit SP betas and signed alphas on 400 joint block samples. We reapply Q3 factor premia and the chosen admission. The gain range measures estimation risk at the chosen weights. Reoptimizing each draw would allow the optimizer to discard the SP.'+'\n\n'+r'Allowing residual correlations changes the mix. We shrink sample residual correlations halfway to zero and preserve the conventional covariance block. At 1.50\% TE and full alpha, BRC and autocall weights become 5.64\% and 2.25\%. The autocall choice adds 0.32~bp a year versus the corresponding three-product optimum. The gain stays small despite the larger weight.')
t=repl(t,r'and 2.25\%. The autocall',r'and 2.24\%. The autocall')
put(k,t)
k='release_record'
t=para(get(k),'For a replication audit,',r'The checks above cover the original release tagged \texttt{review-stage6-r16}. The four-product extension adds 22 annual autocall fits and 400 refits. Across 576 control comparisons the earlier frontier returns agreed to within 0.001~bp. A separate implementation confirmed all 21 matched four-product solutions within 0.001~bp of expected return. The extension archive records the input series, weights and risk contributions \cite{classicarchive}.')
put(k,t)
subprocess.run([sys.executable,'-IB',str(D/'render.py'),str(R),str(T)],check=True)

