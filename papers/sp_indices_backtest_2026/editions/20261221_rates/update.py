"""Add the interpretation of the unadjusted production estimates to the archived Rev 25 paper."""
import sys,os,shutil,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
P,B,R=[Path(v).resolve() for v in sys.argv[1:]]
E=Path(__file__).resolve().parent
A=P/'editions/20261221_long_only'
T=B/'paper'
prior=json.loads((A/'verification.json').read_bytes())
src=A/'paper' if (A/'paper').is_dir() else P/'paper'
assert not B.is_relative_to(P) and not B.is_relative_to(E)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for path,h in prior['edition_files'].items():assert sha(A/path)==h,path
for path,h in prior['sources'].items():
    assert sha(src/path)==h,path
    (T/path).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src/path,T/path)
def csv(path):return pd.read_csv(path,index_col=0,parse_dates=[0])
a=csv(R/'auto_curve.csv')
b=csv(R/'brcs.csv')
ann=pd.read_csv(A/'evidence/annual.csv')
fit=ann.query("year==2026 and span==120").set_index('series')
factors=fit.columns[-11:]
refits=pd.read_csv(R/'reruns.csv').set_index(['state','series']).sort_index()
assert refits.index.is_unique
np.testing.assert_allclose(refits.loc['production'].loc[fit.index,factors],fit[factors],atol=1e-6)
betas=pd.read_csv(A/'evidence/betas.csv',index_col=0)
for name in ['medium_70','autocall']:
    np.testing.assert_allclose(betas.loc[name,factors].to_numpy(float),fit.loc[name,factors].to_numpy(float),atol=1e-10)
x=refits.loc['remove_curve','autocall'].Rates
y=refits.loc['drop_2022','autocall'].Rates
assert round(x,3)==.328 and round(y,3)==.232
sel=a.loc['2016':'2025']
low=sel.loc[sel.below<.25,'duration']
high=sel.loc[sel.below>.75,'duration']
assert (round(low.mean(),2),round(high.mean(),2))==(.98,2.94)
assert np.isfinite(sel.to_numpy()).all()
h=pd.read_csv(A/'evidence/attribution.csv').query("model=='main' and admission==1 and point=='S3_TE' and quantity=='exposure'").set_index('universe')
m=pd.read_csv(A/'evidence/matched.csv').query("model=='main' and admission==1 and universe=='expanded'").set_index('point')
w=m.loc['S3_TE']
contrib=w.autocall*fit.loc['autocall','Rates']
d=h.loc['expanded','Rates']-h.loc['original','Rates']
assert round(contrib,4)==.0247 and round(d,4)==.0154
assert round(w.autocall*100,2)==4.59 and round(w.medium_70*100,2)==5.38
assert abs(m.at['policy_vol','autocall'])<1e-7 and abs(m.at['policy_vol','medium_70']-.1)<1e-7
names={'low_60':r'60\% continuous BRC','medium_70':r'70\% continuous BRC','high_80':r'80\% continuous BRC','maturity_70':r'70\% maturity BRC','autocall':'US autocall ladder'}
lines=[];records=[]
for k,title in names.items():
    frame=sel if k=='autocall' else b.loc['2016':'2025', [k+'_duration',k+'_plus100']].rename(columns=lambda c:c[len(k)+1:])
    duration=frame.duration.mean()
    pnl=frame.plus100.mean()
    assert len(frame)==(2514 if k=='autocall' else 2333)
    assert frame.duration.gt(0).all() and frame.plus100.lt(0).all()
    r=fit.at[k,'Rates'];v=fit.at[k,'Rates Vol']
    voltex=r'$\approx 0$' if abs(v)<.0005 else f'{v:.3f}'
    lines.append(' & '.join([title,f'{duration:.2f}',f'{100*pnl:.2f}'+r'\%',f'{r:.4f}',voltex])+r' \\')
    records.append(dict(series=k,closes=len(frame),mean_duration=duration,mean_nav_change_plus100bp=pnl,
                        rates=r,rates_vol=v,remove_curve=refits.at[('remove_curve',k),'Rates'],drop_2022=refits.at[('drop_2022',k),'Rates']))
pd.DataFrame(records).to_csv(B/'discount_summary.csv',index=False)
shutil.copyfile(E/'matf_autocall.tex',T/'matf_autocall.tex')
text=(E/'rates.tex').read_text(encoding='utf8').replace('%ROWS%','\n'.join(lines))
(T/'rates.tex').write_text(text,encoding='utf8',newline='\n')
p=T/'sp_indices_backtest_2026.tex'
t=p.read_text(encoding='utf8')
def once(key,replace):
    global t
    assert t.count(key)==1,key
    t=t.replace(key,replace)
once(next(i for i in t.splitlines() if i.startswith(r'\textbf{The incremental autocall trade.}')),
     r"""\textbf{The incremental autocall trade.} We use the 2026 MATF government rates beta of 0.539 for the US ladder in both the return and risk estimates. At the TE limit the 4.59\% autocall position contributes 0.0247 to portfolio rates beta. After the funding trades, the increase relative to the three-product portfolio is 0.0154. Rates volatility beta falls by 0.0142. Section~\ref{sec:autofit} explains how the timing of repayment affects these exposures.""")
once(r'\input{stage5_factor}',r'\input{stage5_factor}'+'\n'+r'\clearpage'+'\n'+r'\input{rates}')
once(r'Annual MATF fits, uncertainty and matched portfolios in \path{editions/20261221_long_only/}.',
     r'MATF fits and portfolios in \path{editions/20261221_long_only/}. Discount sensitivity in \path{editions/20261221_rates/}.')
p.write_text(t,encoding='utf8',newline='\n')
os.environ['MPLCONFIGDIR']=str(B/'mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
ink='#163652';gray='#536778'; teal='#00796F'; red='#AE4F29'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8.8,'text.color':ink})
fig,axs=plt.subplots(1,2,figsize=(8.2,2.95))
fig.subplots_adjust(left=.046,right=.932,bottom=.15,top=.745,wspace=.235)
for ax,title in zip(axs,['USD discount duration (years)','MATF government rates beta']):
    ax.set_title(title,fontsize=10.1,loc='left',pad=8,fontweight='bold',color=ink)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DAE3E9',lw=.6)
    ax.tick_params(length=0,pad=4,labelsize=8.5,colors=gray)
for k,col,ls,dat in [('autocall',teal,'-',sel.duration),('medium_70',red,'--',b.loc['2016':'2025'].medium_70_duration)]:
    series=dat.resample('ME').mean()
    axs[0].plot(series.index,series,color=col,lw=1.5,ls=ls)
    g=ann.loc[ann.series.eq(k)&ann.span.eq(120)].sort_values('year')
    dates=pd.to_datetime(g.cutoff)
    axs[1].plot(dates,g.Rates,color=col,lw=1.7,marker='o',markersize=3.6,ls=ls)
    axs[1].annotate(f'{g.Rates.iloc[-1]:.3f}',(dates.iloc[-1],g.Rates.iloc[-1]),xytext=(5,1),textcoords='offset points',fontsize=8.5,color=col,weight='bold',va='center')
assert round(g.Rates.iloc[-1],3)==.009
assert round(ann.query("series=='autocall' and year==2023 and span==120").Rates.iat[0],3)==.525
axs[0].set(ylim=(0,4.1),yticks=range(5),xlim=(pd.Timestamp('2015-11-30'),pd.Timestamp('2026-01-31')))
axs[0].xaxis.set_major_locator(mdates.YearLocator(2))
axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
axs[1].set(ylim=(-.025,.63),xlim=(pd.Timestamp('2015-08-01'),pd.Timestamp('2026-05-15')))
axs[1].set_xticks(pd.to_datetime([f'{v}-12-30' for v in range(2015,2026,2)]),labels=[str(v) for v in range(2015,2026,2)])
fig.legend([Line2D([],[],lw=2,color=teal),Line2D([],[],lw=2,color=red,ls='--')],['US autocall ladder','70% continuous BRC'],ncol=2,loc='upper center',frameon=False,borderaxespad=.1,fontsize=9.4)
fig.savefig(T/'figures/rates_diagnostic.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
print('All five rates estimates and the portfolio exposures reconcile with revision 25.')

