"""Update the Section 3.2 monthly portfolio exhibit in a copy of revision 29."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

project, out = [Path(s).resolve() for s in sys.argv[1:]]
assert not out.is_relative_to(project)
os.environ['MPLCONFIGDIR'] = str(out/'mpl')
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

old = project/'editions/20261221_portfolio_history'
ref = json.loads((old/'verification.json').read_bytes())
base = old/'paper' if (old/'paper').is_dir() else project/'paper'
paper = out/'paper'
paper.mkdir(exist_ok=False, parents=True)
for file, expected in ref['sources'].items():
    assert hashlib.sha256((base/file).read_bytes()).hexdigest() == expected, file
    (paper/file).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base/file, paper/file)

series = pd.read_csv(out/'daily_portfolios.csv',parse_dates=['date'],index_col='date')
table = pd.read_csv(out/'qis_ra.csv',index_col=0)
summary = pd.read_csv(out/'daily_summary.csv',index_col=0)
assert list(table.index) == list(summary.index) == ['60/40','20% BRC','20% autocall']
assert len(series)==3748 and series.index.is_monotonic_increasing
ink, gray, teal, rust = '#163652', '#536778', '#00796F', '#AE4F29'
mpl.rcParams.update({'pdf.fonttype':42, 'font.size':10, 'text.color':ink,
                     'path.simplify':False, 'font.family':'DejaVu Sans'})
configs = [
    ('20% BRC','80% 60/40 + 20% BRC',rust,'-',1.15),
    ('20% autocall','80% 60/40 + 20% US autocall',teal,'-',1.15),
    ('60/40','60/40 benchmark',ink,(0,(3.6,2.2)),1.15),
]
fig, axes = plt.subplots(3,1,figsize=(8.15,5.53),sharex=True,
                         gridspec_kw={'height_ratios':[1.28,.78,1.05]})
fig.subplots_adjust(left=.089, right=.90, top=.91, bottom=.058, hspace=.18)
spec = [
    ('NAV (USD)',[100,150,200,250,300,350],(79,376)),
    ('Gap (USD)',[-10,0,10,20],(-14.2,21.0)),
    ('Drawdown (%)',[0,-5,-10,-15,-20,-25],(-26.6,1.7)),
]
ticks=pd.to_datetime([f'{y}-01-01' for y in range(2011,2027,2)]+['2026-11-24'])
for i, (ax,(label,yticks,ylims)) in enumerate(zip(axes,spec)):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=4,labelsize=9.8,colors=gray)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D8E1E7',lw=.65)
    ax.set_xlim(series.index[0],series.index[-1])
    ax.set_xticks(ticks,[str(t.year) for t in ticks[:-1]]+['Nov 2026'])
    ax.set_yticks(yticks)
    ax.set_ylim(ylims)
    ax.set_ylabel(label,labelpad=6,fontsize=10.2,color=ink)
    if i:
        ax.axhline(0,color='#7891A2',lw=.8)
    for name,_,color,ls,lw in configs:
        if i==0:
            y=series[name+'_nav']
        elif i==1:
            if name=='60/40': continue
            y=series[name+'_vs_6040_usd']
        else:
            y=100*series[name+'_drawdown']
        ax.plot(y.index,y,lw=lw,ls=ls,color=color)
        if i==2:
            ax.plot(y.idxmin(),y.min(),'o',color=color,ms=4.6,
                    markeredgecolor='white',markeredgewidth=.5,zorder=5)
        else:
            dy = {'60/40':-14, '20% autocall':11, '20% BRC':0}[name] if i==0 else 0
            text = (f'{y.iloc[-1]:.2f}' if i==0 else f'{y.iloc[-1]:+.2f}').replace('-','−')
            ax.annotate(text,xy=(y.index[-1],y.iloc[-1]),xytext=(12,dy),
                        textcoords='offset points',color=color,weight='bold',fontsize=9.7,
                        va='center',ha='left',arrowprops=dict(arrowstyle='-',color=color,lw=.7,
                                                             shrinkA=1.3,shrinkB=.3))
legend = [configs[2],configs[0],configs[1]]
fig.legend([Line2D([],[],color=c,ls=ls,lw=2) for _,_,c,ls,_ in legend],
           [label for _,label,_,_,_ in legend],ncol=3,loc='upper center',fontsize=10,
           frameon=False,borderaxespad=.1,handlelength=2.3,columnspacing=1.6,handletextpad=.5)
fig.savefig(paper/'figures/client_full_history.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)


def row(name):
    v=table.loc[name]
    labels={'60/40':'60/40', '20% BRC':r'20\% BRC', '20% autocall':r'20\% autocall'}
    vals=[f'{100*v.TOTAL_RETURN:.2f}',f'{100*v.PA_RETURN:.2f}',f'{100*v.VOL:.2f}',f'{v.SHARPE_EXCESS:.3f}',
          f'{100*v.MAX_DD:.2f}',f'{v.MAX_DD_VOL:.2f}',f'{v.SKEWNESS:.2f}',f'{100*v.ALPHA_AN:.2f}',
          f'{v.BETA:.2f}',f'{100*v.R2:.1f}',f'{v.ALPHA_PVALUE:.2f}']
    values=['$'+x+'$' for x in vals]
    if name=='60/40': values[-1]='---'
    return ' & '.join([labels[name],*values])+r'\\'


page=r'''\subsubsection*{Monthly rebalancing over the full common history}
\begin{aitext}
We track USD 100 from 29 October 2010 to 24 November 2026 across 3,748 common closes. Each portfolio starts with 80\% in 60/40 and 20\% in either the continuous 70\% BRC or the reconstructed US autocall ladder. We restore these weights at each month's last common close with no additional trading costs. The stress tests hold units fixed within each window.
\end{aitext}
\begin{center}
\includegraphics[width=\linewidth]{figures/client_full_history.pdf}\par
{\footnotesize The middle panel shows wealth above or below 60/40 per USD 100 invested. Dots mark the worst daily drawdowns. After 10 September 2026 we use the updated 60/40 closes from Section~\ref{sec:joint}.}
\end{center}
\textbf{QIS risk-adjusted performance and regression against 60/40}
\begin{center}
{\fontsize{8.2}{10.5}\selectfont\setlength{\tabcolsep}{1.9pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrrr@{}}\toprule
&\multicolumn{7}{c}{Performance and risk}&\multicolumn{4}{c}{Excess-return regression}\\
\cmidrule(lr){2-8}\cmidrule(l){9-12}
Portfolio & Total & Ann. & Vol. & Ex. Sharpe & DD & DD/vol. & Skew & $\alpha$ & $\beta$ & $R^2$ & $p_\alpha$\\
&(\%)&(\%)&(\%)&&(\%)&&&(\%)&&(\%)&\\\midrule
@ROWS@
\bottomrule\end{tabular*}}\par
{\footnotesize QIS uses both endpoints for returns and Wednesday closes for risk and regression, as in Table~\ref{tab:rafull}. The table reports weekly drawdowns including the final close. The charts use daily closes.}
\end{center}
\begin{aitext}
\textbf{What changed for the client?} The autocall portfolio earned @AUTO@ basis points more per year than 60/40. The BRC portfolio earned @BRC@ basis points more. The three excess Sharpe ratios were similar, and neither portfolio's alpha was statistically significant.

The BRC portfolio lost @BDD@\% from its peak to 23 March 2020, compared with @MDD@\% for 60/40. The autocall portfolio's worst daily drawdown was @ADD@\% on 14 October 2022. It finished USD @GAP@ ahead of 60/40 per USD 100 invested.
\end{aitext}
'''
b,a,m='20% BRC','20% autocall','60/40'
assert summary.loc[b,'trough_date']==summary.loc[m,'trough_date']=='2020-03-23'
assert summary.loc[a,'trough_date']=='2022-10-14'
assert table.loc[[a,b],'ALPHA_PVALUE'].min()>.05
assert table.SHARPE_EXCESS.max()-table.SHARPE_EXCESS.min()<.02
assert table.loc[a,'PA_RETURN']>table.loc[b,'PA_RETURN']>table.loc[m,'PA_RETURN']
assert summary.loc[[b,a],'subsequent_resets'].eq(192).all()
subs={'@ROWS@':'\n'.join(row(name) for name in table.index),
      '@AUTO@':f"{1e4*(table.loc[a,'PA_RETURN']-table.loc[m,'PA_RETURN']):.1f}",
      '@BRC@':f"{1e4*(table.loc[b,'PA_RETURN']-table.loc[m,'PA_RETURN']):.1f}",
      '@GAP@':f"{summary.loc[a,'ending_nav']-summary.loc[m,'ending_nav']:.2f}"}
for marker,name in [('@MDD@',m),('@BDD@',b),('@ADD@',a)]:
    subs[marker]=f"{-100*summary.loc[name,'max_dd_daily']:.2f}"
for marker,value in subs.items():
    assert page.count(marker)==1
    page=page.replace(marker,value)
(paper/'client_full_history.tex').write_text(page,encoding='utf8',newline='\n')
