"""Create the three matched-date exhibits and refresh the risk tables from numerical evidence."""
from pathlib import Path
import os,argparse,re
p=argparse.ArgumentParser()
p.add_argument('--evidence',type=Path,required=True)
p.add_argument('--paper',type=Path,required=True)
p.add_argument('--cache',type=Path,required=True)
args=p.parse_args()
D=args.evidence.resolve()
P=args.paper.resolve()
os.environ['MPLCONFIGDIR']=str(args.cache.resolve())
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.7,'pdf.fonttype':42,'path.simplify':False,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.spines.right':False})
ink='#153952'
slate='#425C6D'
teal='#00786C'
orange='#BC561F'
violet='#67578D'
grey='#647782'
def read(n):return pd.read_csv(D/(n+'.csv'),index_col='date',parse_dates=True)
def draw(key,out):
    sol=key=='autocall'
    mix=key=='common'
    nav=read(key+'_nav')
    dd=read(key+'_drawdown')
    corr=100*read(key+'_rolling_26w')
    colors=[teal,ink,orange,violet] if not sol else ['#009C80',ink]
    ls=['-','-','-',(0,(4,2))] if not sol else [(0,(5,3)),'-']
    labels={'sspa':['ISQ 70% continuous BRC','SSPA BRC USD'],
        'autocall':['ISQ reconstruction','Solactive US autocalls'],
        'common':['ISQ 70% BRC','SSPA BRC','Solactive autocalls','USD 60/40']}[key]
    limits={'sspa':[(94,130),(-10.3,.5),(25,102)],'autocall':[(45,645),(-46,2),(99.54,100.025)],
            'common':[(80,133),(-20,1),(18,102)]}[key]
    ticks={'sspa':[[100,110,120,130],[-10,-5,0],[40,60,80,100]],
           'autocall':[[100,250,400,550],[-40,-20,0],[99.6,99.8,100]],
           'common':[[85,100,115,130],[-20,-10,0],[25,50,75,100]]}[key]
    fig,axes=plt.subplots(3,1,figsize=(7.5,5.35),gridspec_kw={'height_ratios':[1.35,1,1]})
    fig.subplots_adjust(left=.098,right=.98,bottom=.066,top=.86,hspace=.53)
    def style(i):
        return dict(color=colors[i],ls=ls[i],lw=(1.45 if i==0 else 1.1) if not sol else (1.5 if i==0 else 2.1))
    fig.legend([Line2D([],[],**style(i)) for i in range(len(labels))],labels,ncol=len(labels),frameon=False,
       loc='upper center',bbox_to_anchor=(.514,1.01),handlelength=2.25,columnspacing=1.4,fontsize=9.7,labelcolor=ink)
    titles=['USD wealth from 100','Drawdown from the previous high (%)',
            '26-week return correlation with USD 60/40 (%)' if mix else
            ('26-week return correlation (%)   /   expanded scale' if sol else '26-week return correlation (%)')]
    for j,(ax,data,lims,ys) in enumerate(zip(axes,[nav,dd,corr],limits,ticks)):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D9E2E6',lw=.65)
        ax.set_xlim(nav.index[0],nav.index[-1])
        ax.set_ylim(lims)
        assert data.to_numpy().min()>=lims[0] and data.to_numpy().max()<=lims[1]
        ax.set_yticks(ys)
        if j==2 and sol:ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.1f'))
        ax.set_title(titles[j],loc='left',fontsize=10.2,fontweight='bold',color=ink,pad=5)
        if sol:
            stamps=pd.to_datetime([str(y)+'-07-01' for y in range(2004,2027,3)])
            xl=stamps.strftime('%Y')
        else:
            stamps=pd.date_range('2024-10-01','2026-10-01',freq='4MS')
            xl=stamps.strftime('%b %y')
        ax.set_xticks(stamps,labels=xl)
        ax.tick_params(colors=slate,length=0,pad=4,labelsize=9.4,labelbottom=j==2)
        if j==2 and not sol:
            ax.axvspan(nav.index[0],corr.index[0],color='#F0F4F6')
            ax.text(.11,.45,'First 26 weeks',ha='center',transform=ax.transAxes,color=grey,fontsize=8.9)
        for i in reversed(range(data.shape[1])):
            if not mix and j==2:
                ax.plot(data.index,data.iloc[:,i],c=orange,lw=1.5 if not sol else 1.15)
            else:
                ax.plot(data.index,data.iloc[:,i],**style(i))
    fig.savefig(P/'figures'/(out+'.pdf'),metadata={'CreationDate':None,'ModDate':None,'Title':labels[0]+' and '+labels[1]})
    plt.close(fig)
def tables():
    q=pd.read_csv(D/'sspa_qis.csv',index_col=0)
    df=pd.read_csv(D/'sspa_terms.csv',index_col=0)
    ad=P/'advisor_tables.tex'
    text=ad.read_text(encoding='utf8')
    rows=[]
    for n,(_,r) in zip(['SSPA USD',r'70\% cont.']+[s+' $'+k+r'\times$' for s in ['Accumulator','Decumulator'] for k in ['0.5','1','1.5']],q.iterrows()):
        fm=[f'{v*scale:.{places}f}' for v,scale,places in zip(r,[100,100,100,1,100,1,1,100,1,100,1],[1,1,1,2,1,2,2,2,2,1,2])]
        if n=='SSPA USD':fm[-1]='---'
        rows.append(' & '.join([n]+fm)+r' \\')
    s=[]
    for key,name in [('medium_70',r'70\% continuous'),('maturity_70',r'70\% maturity-only')]:
        a,b=df.loc[key],df.loc[key+'_fee']
        s.append(' & '.join([name]+[f'{v:.2f}' for v in [a.total_pct,a.te_pct,a.dd_pct,b.total_pct,b.gap_pp]])+r' \\')
    for var,repl in [('advisorRaSspa',rows),('advisorMatchedSspa',s)]:
        k=r'\newcommand{\%s}{%%'%var
        begin=text.index('\n',text.index(k))
        end=text.index('\n}',begin)
        text=text[:begin]+'\n'+'\n'.join(repl)+text[end:]
    ad.write_text(text,encoding='utf8')
    stats=pd.read_csv(D/'summary.csv').iloc[0]
    values=dict(Brc=f'{stats.nav-100:.2f}',Market=f'{stats.benchmark_nav-100:.2f}',Gap=f'{stats.nav-stats.benchmark_nav:.2f}',
        TE=f'{stats.annual_te_pct:.2f}',Corr=f'{100*stats.corr_day:.2f}',Weekly=f'{100*stats.corr_week:.2f}',Pairs=stats.n_daily,
        Closes=stats.closes,AnnualFeeGap=f"{df.loc['medium_70_fee','gap_pp']:.2f}")
    (P/'sspa_continuous_stats.tex').write_text(''.join(r'\newcommand{\continuousSspa%s}{%s}'%(k,v)+'\n' for k,v in values.items()),encoding='utf8')
for key,file in [('sspa','sspa_continuous_70'),('autocall','solactive_autocall'),('common','comparison_6040')]:
    draw(key,file)
tables()

