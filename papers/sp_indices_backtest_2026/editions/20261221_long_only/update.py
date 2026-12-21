"""Assemble the four-product paper from the archived, verified four-product edition."""
from pathlib import Path
import sys, json, shutil, hashlib, subprocess
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
P,B,R=[Path(t).resolve() for t in sys.argv[1:]]
T=B/'paper'
A=P/'editions/20261221_autocall_cma'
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
        shock.append(row(budget,pct(e.sp_weight),f'{e.gain_bp:.2f}',pct(n.selloff),pct(e.selloff),f'{10000*(e.selloff-n.selloff):.0f}'))
assert abs(e.increment_bp-1.443602)<.00001 and abs(e.autocall-.045876)<1e-6
def block(t,start,end,data):
    i=t.index(start);j=t.index(end,i)
    return t[:i]+data+'\n'+t[j:]
m=read('matched').query("model=='main'").set_index(['point','admission','universe']).sort_index()
w=read('weights').query("model=='main'").dropna(subset=['point']).set_index(['point','admission','universe']).sort_index()
bounds=read('uncertainty').query("reference=='none'").set_index(['point','admission']).sort_index()
def number(v,d=2):
    return f'{v:.{d}f}' if abs(v)>=.5*10**-d else f'{0:.{d}f}'
sens=[];funding=[];decisions=[]
for p in points:
    for share in [0.,.5,1.]:
        e=m.loc[(p,share,'expanded')]
        n=m.loc[(p,share,'none')]
        label=pct(e.target)+r'\% '+('vol.' if e.measure=='vol' else 'TE')
        if share==0:line=[label]
        if share<1:
            sleeve=' + '.join(pct(e[k])+' '+s for k,s in [('medium_70','BRC'),('autocall','Auto.'),('decumulator_medium','Dec.'),('accumulator_medium','Acc.')] if e[k]>.00005)
            line.extend([r'$<0.01$' if 0.00001<e.gain_bp<0.005 else number(e.gain_bp),sleeve or '---'])
            if p in ['vol_7.5pct','policy_vol','S3_TE']:
                trade=w.loc[(p,share,'expanded'),g.index].astype(float)-w.loc[(p,share,'none'),g.index].astype(float)
                funding.append(row(label,pct(share,0)+r'\%',*['$'+number(100*trade[g[g==k].index].sum())+'$' for k in ['Equities','Bonds','Money Market','Structured products']]))
        if p in ['policy_vol','S3_TE']:
            u=bounds.loc[(p,share)]
            decisions.append(row(label,pct(share,0)+r'\%',pct(max(e.sp_weight,0)),number(e.gain_bp),
                '['+number(u.low_bp,1)+', '+number(u.high_bp,1)+']',number((e.selloff-n.selloff)*10000,0),number((e.rally-n.rally)*10000,0)))
    sens.append(row(*line))
k='classic_frontier_tables'
t=get(k)
for name,data in [('classicMainRows',front),('classicCapitalRows',cap),('classicSensitivityRows',sens),('classicFundingRows',funding)]:t=macro(t,name,data)
put(k,t)
k='advisor_tables'
put(k,macro(macro(get(k),'advisorFrontierRows',front),'advisorSaaStress',shock))
k='autocall_choice'
t=block(get(k),r'8.93\% vol.',r'\bottomrule','\n'.join(choice))
t=para(t,'At policy volatility,',r'At policy volatility the BRC retains the full 10\%. The autocall offers a higher expected return (8.32\% versus 7.99\%), but its forecast volatility is 15.26\%, versus 8.98\% for the BRC. At the 1.50\% tracking error limit, admitting autocalls cuts the BRC weight by 1.68 percentage points and US equities by 2.36 points. The optimizer also shifts 0.96 points from investment-grade bonds into emerging-market debt.')
t=para(t,r'\textbf{How much is',r'\textbf{How much is the extra choice worth?} At the TE limit the autocall adds 6.08~bp of expected alpha. Reducing the BRC costs 2.01~bp of alpha. Factor premia and other adjustments fall by 2.63~bp. The net gain is 1.44~bp a year before trading costs. The 2020 loss falls by 66~bp relative to the three-product portfolio.')
t=para(t,'Refitting betas',r'Across 400 joint block refits, the 95\% range for the incremental return at fixed weights is $-20.27$ to $+20.99$~bp. At half alpha, the autocall weight at the TE limit falls to 0.37\%. At zero alpha it falls to zero.')
put(k,t)
k='sp_indices_backtest_2026'
t=get(k)
t=para(t,'At policy volatility, Classic',r'With the production long-only factor constraints, Classic USD Moderate allocates 10\% to the BRC at policy volatility. At 1.50\% tracking error it holds 5.38\% BRC and 4.59\% US autocalls. The four structured products add 3.89 basis points a year at this limit if their estimated alpha persists.')
t=para(t,r'\textbf{Classic USD Moderate.}',r'\textbf{Classic USD Moderate.} With full estimated alpha, the 70\% BRC takes the 10\% allocation at 8.93\% volatility. Expected annual return rises by 12.45 basis points (bp) but the 2020 loss deepens by 92~bp. This portfolio has 1.68\% tracking error (TE) to policy. Under a separate 1.50\% TE limit the optimizer buys 5.38\% BRC and 4.59\% US autocalls. Together they add 3.89~bp a year. Table~\ref{tab:autocallchoice} isolates the gain from admitting autocalls.')
t=repl(t,r'7.85\%, 4.89\%, 0.47\% and 7.80\%',r'7.99\%, 4.89\%, 0.47\% and 8.32\%')
t=para(t,'The 7.00\\% portfolio holds',r'At 7.00\% the optimizer holds the accumulator. The BRC is the only SP selected at 8.00\% and 8.93\%. Autocalls enter at 9.46\% on the volatility grid.}')
t=para(t,r'\textbf{Which holdings fund',r'\textbf{Which holdings fund the structured products?} At policy volatility the 10\% BRC replaces USD-hedged investment-grade bonds (21.34\% to 13.33\%) and European equities outside the UK and Switzerland (12.05\% to 10.05\%). At the TE limit, US equities supply 5.40 percentage points and emerging-market debt supplies 1.92 points of the combined 9.97\% allocation.')
t=para(t,r'At 8.00\% volatility an',r'At 8.00\% volatility a 9.13\% BRC weight adds 5.24~bp.')
t=para(t,r'At 1.50\% TE, US equities',r'\textbf{How the production prior changes the decision.} The earlier fit allowed negative credit and FX carry betas. At the TE limit that fit gave 6.06\% to the BRC and 0.71\% to autocalls. Applying the production long-only constraints to both products raises their combined weight from 6.76\% to 9.97\%. The cap and conventional assets stay the same. Appendix~\ref{app:classicalpha} compares lower alpha assumptions.')
t=para(t,'A global equity beta of 0.362',r'A global equity beta of 0.363 implies a 0.363\% change in portfolio return for a 1\% move in the equity factor, holding the other factors fixed.')
t=para(t,r'\textbf{At 8.93\% volatility, equity',r'\textbf{At 8.93\% volatility, equity beta rises despite the sale of equities.} The BRC adds 0.0367 of global equity beta. The assets sold remove 0.0188, leaving a net increase of 0.0179. Government rates beta falls from 0.398 to 0.345. Investment-grade credit falls from 0.153 to 0.111 and high yield rises from 0.132 to 0.160. Tracking error increases from 1.53\% to 1.68\%.')
t=para(t,r'\textbf{At 1.50\% tracking error, equity',r'\textbf{At 1.50\% tracking error, equity beta falls.} The BRC adds 0.0198 of equity beta and autocalls add 0.0363. The funding trades more than offset these exposures. Equity beta falls from 0.418 to 0.412, emerging-market credit from 0.098 to 0.082 and investment-grade credit from 0.127 to 0.115. Total volatility falls from 9.64\% to 9.40\%.')
t=para(t,r'\textbf{The incremental autocall',r'\textbf{The incremental autocall trade.} At the TE limit, adding the autocall to the three-product universe raises the portfolio government rates beta by 0.0154. Rates volatility beta falls by 0.0142. These are different exposures. The former measures sensitivity to government bond returns. The latter measures sensitivity to a long rates volatility strategy.')
t=para(t,r'\textbf{At 8.93\% volatility},',r'\textbf{At 8.93\% volatility}, replacing bonds and equities with the BRC increases the equity contribution by 36.0~bp. Government rates and investment-grade credit contribute 21.3 and 16.0~bp less. High yield contributes 12.3~bp more. Residual risk falls from 24.7 to 21.7~bp.')
t=para(t,r'\textbf{At 1.50\% tracking error},',r'\textbf{At 1.50\% tracking error}, emerging-market credit contributes 15.4~bp less and government rates contribute 7.3~bp more. Residual risk rises from 36.1 to 54.1~bp, or from 24.1\% to 36.1\% of tracking error. The BRC contributes 2.99~bp and the autocall 7.44~bp of residual risk.')
t=para(t,r'\textbf{What changes relative',r'\textbf{What changes relative to the three-product mix?} Admitting autocalls adds 11.65~bp of residual contribution and 1.87~bp from rates volatility. The contribution of government rates drops 9.10~bp. A larger share of the fixed risk budget now comes from movements the eleven factors do not explain.')
t=repl(t,r'1.16\% for the BRC and 1.21\%',r'1.20\% for the BRC and 1.33\%')
t=para(t,'At policy volatility the BRC supplies',r'At policy volatility the BRC supplies 11.95~bp of annual alpha. At the TE limit, the BRC adds 6.43~bp of alpha and the autocall 6.08~bp. Lower factor premia cost 6.91~bp and regional adjustments cost 1.70~bp. Before rounding, this leaves 3.89~bp relative to the conventional portfolio.')
t=repl(t,'& Extra loss',r'& Change')
t=para(t,r'At 1.50\% TE the extra stress',r'A positive change means a smaller loss. At 1.50\% TE the loss narrows by 41~bp. The 95\% refit range for the return gain includes zero at both risk budgets (Appendix~\ref{sec:frontierdecision}).')
t=para(t,r'At the 1.50\% tracking error limit, allowing',r'At the 1.50\% tracking error limit, the production long-only specification allocates 5.38\% to the BRC and 4.59\% to autocalls with full alpha. The expected gain relative to the conventional portfolio is 3.89~bp a year. With zero alpha, neither enters at this limit. At policy volatility the BRC retains 10\% even with zero alpha, but the expected gain is just 0.50~bp and the 2020 loss increases by 92~bp. The choice depends on the risk measure as well as the return assumption.')
t=repl(t,r'2026 alpha to 0.68\%',r'2026 alpha to 0.73\%')
t=para(t,'The remaining factors follow',r'For all four BRCs and the US autocall, the production long-only setting additionally requires nonnegative global equity, government rates, investment-grade, high-yield and emerging-market credit, and FX carry loadings. The solver imposes these signs during estimation. The two accrual families retain their original rules. Unspecified signs follow the production screen, with FX exempt.')
t=para(t,r'We repeat Section~\ref{sec:classic}',r'We repeat Section~\ref{sec:classic} with zero and half of each signed alpha. Expected returns rise from 6.79\% to 7.39\% for the BRC and from 6.99\% to 7.66\% for the autocall. For the standalone decumulator they fall from 3.79\% to 2.13\%. Each portfolio retains the 10\% aggregate cap.')
t=repl(t,r'Dec.\ denotes the $1\times$ decumulator.',r'Dec.\ denotes the $1\times$ decumulator and Auto.\ the US autocall.')
t=para(t,r'At policy volatility, zero alpha produces',r'At policy volatility the BRC takes 10\% with either assumption, funded by 8.00 points of bonds and 2.00 points of equities. The gain rises from 0.50~bp with zero alpha to 6.48~bp at half alpha. Under the 1.50\% TE limit, half alpha gives the autocall a 0.37\% weight and a gain below 0.01~bp.')
t=para(t,r'\bibitem{classicarchive}',r'\bibitem{classicarchive} ISQ (21 December 2026). \emph{Classic USD Moderate with Q3 2026 inputs and production long-only constraints}. Annual MATF fits, uncertainty and matched portfolios in \path{editions/20261221_long_only/}.')
put(k,t)
latest=fit.query("year==2026 and span==120").set_index('series')
accrual=pd.read_csv(P/'editions/20261206_review_stage5/evidence/annual_estimates.csv').query("scenario=='main' and family in ['Accumulator','Decumulator']")
annual=pd.concat([fit,accrual],ignore_index=True)
assert len(annual)==242
means=annual.groupby(['family','span']).mean(numeric_only=True)
avg=[]
for fam in ['BRC','Accumulator','Decumulator','US autocall']:
    for span in [120,60]:
        r=means.loc[(fam,span)]
        avg.append(row(fam if span==120 else '',str(span),number(r.Equity,3),number(r.Rates,3),number(r['Rates Vol'],3),pct(r.r2),pct(r.alpha)))
put('matf_table',macro(get('matf_table'),'matfMeanRows',avg))
k='matf_regressions'
t=get(k)
t=para(t,'Global equity supplies',r'Global equity supplies the expert prior. For the four BRCs and the US autocall, the production long-only specification requires nonnegative equity, government rates, credit and FX carry betas. We keep private equity at zero and rates volatility nonpositive across all families. Appendix~\ref{sec:matfmethod} gives the specification.')
t=para(t,'The US autocall has',r'The autocall has the highest mean equity beta at 0.824, more than twice the BRC average. A positive rates beta measures exposure to the return on government bonds. A negative rates volatility beta means short exposure to a strategy that buys interest-rate volatility. These constraints can hold simultaneously.')
t=repl(t,'{lrrrrr}','{lrrrrrr}')
t=repl(t,r'Global equity & Rates volatility',r'Equity & Rates & Rates volatility')
t=repl(t,r'(months) & \(\beta\) & \(\beta\)',r'(months) & \(\beta\) & \(\beta\) & \(\beta\)')
t=para(t,'With 120-month weights,',r'At the 120-month span, the model explains about 74\% of monthly variation for the autocall, 73\% for BRCs and accumulators and 48\% for decumulators. The latter two families retain their original conditional sign rules, which allow the standalone decumulator to have negative equity exposure.')
t=para(t,'The family comprises',r'We fit the three continuous barriers and the maturity-only 70\% BRC jointly. The average equity beta fell from 0.474 for 2017 to 0.332 for 2026. In the latest fit the average government rates beta is 0.007 and the rates volatility loading is close to zero. For the continuous 70\% BRC, the production constraints lower investment-grade credit beta from 0.348 to 0.071 and raise high-yield beta from zero to 0.273. Its annual alpha rises from 1.16\% to 1.20\%.')
t=t.replace(r'width=\linewidth]{figures/matf_brc.pdf}',r'width=.90\linewidth]{figures/matf_brc.pdf}')
individual=[]
for key,label in [('low_60',r'60\% continuous'),('medium_70',r'70\% continuous'),('high_80',r'80\% continuous'),('maturity_70',r'70\% maturity'),('autocall','US autocall')]:
    r=latest.loc[key]
    individual.append(row(label,number(r.Equity,3),number(r.Rates,4),number(r['Rates Vol'],3),pct(r.r2,1),pct(r.alpha)))
table=r"""\begin{center}\small
\textbf{Long-only estimates for 2026, 120-month span}\par\smallskip
\begin{tabular}{@{}lrrrrr@{}}\toprule
Index & Equity & Rates & Rates vol. & $R^2$ (\%) & Alpha (\% p.a.)\\\midrule
"""+'\n'.join(individual)+r"""
\bottomrule\end{tabular}\par
{\footnotesize Factor columns report betas. Rates are nonnegative and rates volatility is nonpositive.}
\end{center}
"""
pos=t.index(r'\end{aitext}',t.index(r'\label{fig:matfbrc}'))
t=t[:pos]+table+t[pos:]
t=repl(t,'A factor uses the same beta scale across the BRC and two accrual figures.', 'The two accrual figures share a beta scale for each factor.')
t=para(t,'Both spans use the same training months.',r'Both spans use the same training months. Scales vary by factor.}\label{fig:matfbrc}')
put(k,t)
k='matf_autocall'
t=para(get(k),'We fit the reconstructed',r'The 2026 autocall fit has a government rates beta of $+0.539$ and a rates volatility beta of $-0.338$. The earlier specification produced offsetting credit exposures, with investment grade at $+1.038$ and high yield at $-0.933$. Under the production constraints these betas are $+0.021$ and close to zero. Global equity beta is 0.792, compared with 0.367 for the continuous 70\% BRC.')
t=para(t,'The main fit explains',r'In-sample $R^2$ falls from 74.41\% to 72.42\%. Annual alpha rises from 1.21\% to 1.33\%. At the 60-month span, $R^2$ is 73.23\% and annual alpha is 0.50\%.')
t=para(t,'The annual fits explain',r'Across 130 subsequent months the model reduces squared errors by 59.8\% relative to a zero excess return prediction, using realized factor returns. The overhedge was inferred from the December 2026 composition. The ladder is therefore retrospective even in the months reserved for testing the factor fit.')
put(k,t)
boot=read('bootstrap').groupby('series').alpha.quantile([.025,.975]).unstack()
h=read('heldout_stats').query('span==120').set_index('series')
def ci(r):return '['+pct(r.low)+', '+pct(r.high)+']'
def lines(t,key):return t.split('\\newcommand{\\'+key+'}{%\n')[1].split('\n}')[0].splitlines()
k='stage5_tables'
t=get(k)
alphas=lines(t,'stageFiveAlphaRows')
held=lines(t,'stageFiveHoldRows')
for i,name in [(0,'medium_70'),(-1,'autocall')]:
    r=latest.loc[name];b=boot.loc[name];z=h.loc[name];label=alphas[i].split(' &')[0]
    alphas[i]=row(label,number(r.Equity,3),pct(r.r2,1),pct(r.alpha),ci(r),'['+pct(b[.025])+', '+pct(b[.975])+']')
    held[i]=row(label,pct(z.realized),pct(z.explained),pct(z.rmse),pct(z.oos_r2_zero,1))
t=macro(macro(t,'stageFiveAlphaRows',alphas),'stageFiveHoldRows',held)
s=read('brc_sensitivity').set_index('scenario')
def cases():
    for text,name in zip(lines(t,'stageFiveCaseRows'),['main','baseline','substitution_90d','retry','two5_regional','two6_regional','zero_margin','margin_32','margin_35'],strict=True):
        r=s.loc[name]
        yield row(text.split(' &')[0],number(r.Equity,3),pct(r.r2,1),pct(r.alpha),ci(r),number(r.gain_bp,1))
t=macro(t,'stageFiveCaseRows',list(cases()))
t=macro(t,'stageFiveBudgetRows',decisions)
t=repl(t,'1.18, 1.22, 1.31 and 1.43','1.18, 1.24, 1.33 and 1.47')
put(k,t)
k='stage5_factor'
t=para(get(k),r'The 70\% BRC has',r'The 70\% BRC has annual alpha of 1.20\% and the US autocall 1.33\%. Both 95\% intervals include zero, whether we hold the loadings fixed or refit the production prior on six-month blocks. Standalone decumulator alpha remains negative across both intervals.')
t=repl(t,'BRC and accrual strategies. Annual estimates','BRC and autocall. Annual estimates')
t=repl(t,r'point estimate to 2.76\%',r'point estimate to 2.81\%')
t=para(t,'Keeping the original',r'Holding the 10\% BRC portfolio and its funding trades fixed changes the annual gain from $+12.45$~bp to $-2.50$~bp under the frozen Nikkei inputs, $-2.59$~bp under the 90-day substitution and $+0.33$~bp at a 3.50\% issue margin. The table instead allows both portfolios to rebalance to the same risk budget.')
put(k,t)
k='stage5_allocation'
t=para(get(k),'The BRC and autocall alpha',r'At 8.93\% volatility, the optimizer selects a 10\% BRC weight even at zero alpha. The gain is only 0.50~bp a year. A small change in factor premia or costs could reverse it. At 1.50\% TE, the zero-alpha case selects no SP. The lower table isolates the original accrual design choices without autocalls.')
t=para(t,r'At full alpha and 1.50\%',r'At full alpha and 1.50\% TE the total includes 5.38\% BRC and 4.59\% autocalls.}')
t=para(t,'Allowing residual correlations',r'We also shrink sample residual correlations halfway to zero and preserve the conventional covariance block. At the TE limit and full alpha, BRC and autocall weights become 4.52\% and 5.48\%. Autocall eligibility adds 2.53~bp a year versus the corresponding three-product optimum.')
put(k,t)
k='stage3_tables'
t=get(k)
j=t.index('Published one-expiry case')
l=t.index('\n}',j)
new=[]
for txt,case in zip(t[j:l].splitlines(),['main','two5_regional','two6_regional','two5_all','two6_all','tail10'],strict=True):
    new.append(txt.rsplit('&',1)[0]+'& '+pct(s.at[case,'alpha'])+r'\\')
t=t[:j]+'\n'.join(new)+t[l:]
t=repl(t,r'\stageTailAlpha}{65.3}',r'\stageTailAlpha}{'+number((s.at['tail10','alpha']-s.at['main','alpha'])*1e4,1)+'}')
put(k,t)
k='stage4_tables'
t=get(k)
root=read('break_even')
new=[]
for txt,value in zip(lines(t,'marginBrcRows'),[s.at['zero_margin','alpha'],root.alpha.iat[0],s.at['main','alpha'],s.at['margin_32','alpha'],s.at['margin_35','alpha']],strict=True):
    new.append(txt.rsplit('&',1)[0]+'& '+pct(value)+r'\\')
t=macro(t,'marginBrcRows',new)
t=repl(t,r'\marginRoot}{3.42}',r'\marginRoot}{'+pct(root.margin.iat[-1])+'}')
put(k,t)
k='stage4_section'
t=repl(get(k),r'from 2.76\% to 1.16\%',r'from 2.81\% to 1.20\%')
t=repl(t,'only 0.13 bp','only 0.21 bp')
put(k,t)
k='library_qualification'
old=get(k)
assert old.count('0.387')==2
put(k,old.replace('0.387',number(fit.query("series=='medium_70' and span==120 and year==2020").Equity.iat[0],3)))
k='release_record'
t=para(get(k),'The checks above cover',r'The table describes the original release tagged \texttt{review-stage6-r16}. For the long-only update we checked 110 annual fits, 400 joint bootstrap paths and 945 portfolio solutions. The conventional frontier agreed with the original on all 288 comparisons within 0.001~bp of annual return. A separate optimizer confirmed 21 matched four-product results to the same tolerance \cite{classicarchive}.')
put(k,t)
subprocess.run([sys.executable,'-IB',str(D/'render.py'),str(R),str(T)],check=True)

