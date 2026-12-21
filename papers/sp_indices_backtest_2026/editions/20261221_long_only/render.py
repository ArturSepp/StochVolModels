"""Plot the four-product opportunity set and isolate the marginal autocall decision."""
from pathlib import Path
import sys, os
import pandas as pd
import numpy as np
R,T=map(Path,sys.argv[1:])
os.environ['MPLCONFIGDIR']=str(T.parent/'mpl-cache')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
navy='#163652'; teal='#00796F'; rust='#AD5029'; slate='#54687C'; pale='#EDF4F7'
mpl.rcParams.update({'font.size':8.8,'text.color':navy,'axes.labelcolor':navy,
 'xtick.color':slate,'ytick.color':slate,'axes.edgecolor':'#CBD5DC',
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
 'axes.titleweight':'bold','axes.titlecolor':navy,'axes.titlesize':10})
def save(f,name):
    f.savefig(T/'figures'/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)
def read(n):
    return pd.read_csv(R/(n+'.csv'))
def main(n):
    return read(n).query("model=='main' and admission==1")
ann=read('annual')
fac=ann.columns[-11:].tolist()
fl=['Global equity','Government rates','IG credit','High yield','EM credit','FX carry','Inflation','Commodities','Private equity','Rates volatility','FX']
W=main('weights').dropna(subset=['point']).set_index(['point','universe']).sort_index()
assert W.index.is_unique
G=main('frontiers').query("sheet=='S1'")
A=main('attribution').set_index(['point','universe','quantity'])
assets=read('asset_inputs').asset.tolist()
names=['USD cash','US government','Global IG credit','Global high yield','Inflation-linked','EM hard currency','Swiss equities','Europe ex UK, CH','UK equities','US equities','Japan equities','EM equities','Hedge funds','Insurance-linked','Gold','Commodities','70% BRC','Accumulator','Decumulator','US autocall']
targets=['policy_vol','S3_TE']
titles=['8.93% volatility','1.50% tracking error']
def grid(ax):
    ax.grid(axis='y',color='#DEE7ED',lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=2,pad=3)
def legend(f,title1,title2):
    f.legend([Line2D([],[],color=c,ls=ls,lw=2) for c,ls in [(teal,'-'),(rust,'--')]],
         [title1,title2],loc='upper center',ncol=2,frameon=False,borderaxespad=0)
f,axs=plt.subplots(1,2,figsize=(8.6,2.92))
f.subplots_adjust(left=.065,right=.975,bottom=.165,top=.785,wspace=.21)
for i,(ax,m,y,ttl,x) in enumerate(zip(axs,['vol','te'],['expected_return','active_return'],
 ['Expected annual return (%)','Annual return above policy (%)'],['Volatility budget (%)','Tracking error budget (%)'])):
    for u,col,ls in [('expanded',teal,'-'),('none',rust,'--')]:
        q=G[(G.measure==m)&(G.universe==u)].sort_values('target')
        ax.plot(q.target*100,q[y]*100,color=col,lw=1.85,ls=ls)
    ax.set_title(ttl,loc='left');grid(ax);ax.set_xlabel(x)
    if i==0:ax.axvline(8.929017,ls=':',lw=1.25,color=navy)
legend(f,'Four structured products eligible','Conventional assets only')
save(f,'classic_frontier_main')
for family,filename in [('BRC','matf_brc'),('US autocall','matf_autocall')]:
    family_ann=ann[ann.family==family].groupby(['span','year'],as_index=False).mean(numeric_only=True)
    f,axs=plt.subplots(4,3,figsize=(7.9,7.0))
    f.subplots_adjust(left=.081,right=.99,bottom=.045,top=.91,hspace=.66,wspace=.37)
    legend(f,'120 months','60 months')
    for ax,key,label in zip(axs.flat,['r2','alpha']+[k for k in fac if k!='Private Equity'],
                            ['In-sample R² (%)','Statistical alpha (% p.a.)']+[l for l in fl if l!='Private equity']):
        for span,c,ls in [(120,teal,'-'),(60,rust,'--')]:
            d=family_ann[family_ann.span==span].sort_values('year')
            ax.plot(d.year,d[key]*(100 if key in ['r2','alpha'] else 1),color=c,ls=ls,
                    marker='o' if span==120 else None,ms=2.9,lw=1.55)
        grid(ax);ax.set_title(label,loc='left',pad=5)
        if key in ['Rates','Carry FX','Credit IG','Credit EM','Credit HY','Equity'] and ax.get_ylim()[0]<0:ax.set_ylim(bottom=0)
        if key=='Rates Vol':ax.set_ylim(top=0)
        ax.set_xticks([2016,2019,2022,2026])
        ax.tick_params(labelsize=8)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        if ax.get_ylim()[0]<0<ax.get_ylim()[1]:ax.axhline(0,color=slate,lw=.6)
    save(f,filename)
    
f,axs=plt.subplots(1,2,figsize=(8.4,2.92))
f.subplots_adjust(left=.065,right=.974,bottom=.174,top=.78,wspace=.22)
legend(f,'Zero alpha','Half alpha')
sens=read('frontiers').query("sheet=='S1' and model=='main' and universe=='expanded'")
for i,(ax,m,x) in enumerate(zip(axs,['vol','te'],['Volatility budget (%)','Tracking error budget (%)'])):
    for share,col,ls in [(0,teal,'-'),(.5,rust,'--')]:
        q=sens[(sens.measure==m)&(sens.admission==share)].sort_values('target')
        ax.plot(q.target*100,q.gain_bp.clip(lower=0),color=col,lw=1.85,ls=ls)
    ax.set_title('Annual gain vs conventional (bp)',loc='left');grid(ax);ax.set_xlabel(x)
    if i==0:ax.axvline(8.929017,ls=':',lw=1.25,color=navy)
    elif ax.get_ylim()[1]<.02:ax.set_ylim(-.001,.013)
save(f,'classic_frontier_sensitivities')
f,axs=plt.subplots(1,2,figsize=(8,2.7))
f.subplots_adjust(left=.068,right=.98,bottom=.17,top=.85,wspace=.22)
for ax,key,title in zip(axs,['medium_70','autocall'],['70% continuous BRC','US autocall']):
    q=ann[(ann.series==key)&(ann.span==120)].sort_values('year')
    ax.fill_between(q.year,q.low*100,q.high*100,color='#CBE3E2')
    ax.plot(q.year,q.alpha*100,color=teal,lw=1.55,marker='o',ms=3)
    ax.axhline(0,color=slate,lw=.8)
    ax.set_xticks([2016,2018,2020,2022,2024,2026])
    ax.set_title(title+'   •   annual alpha (%)',loc='left')
    grid(ax)
save(f,'stage5_rolling_alpha')
def clean(x,p=2):
    return 0 if abs(x)<.5*10**-p else x
def fmt(x,p=2,sign=False):
    x=clean(x,p)
    return (('+' if sign and x>0 else '')+f'{x:.{p}f}').replace('-','−')
def matrix(labels,values,unit,digits,file,h,emph=()):
    # Each panel compares the 16-asset control with all four SPs eligible.
    n=len(labels)
    f,ax=plt.subplots(figsize=(8.3,h));f.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(n+.55,-1.98));ax.axis('off')
    def label(x,y,s,bold=False,c=navy,ha='left',sz=8.55):
        ax.text(x,y,s,weight='bold' if bold else 'normal',color=c,ha=ha,va='center',fontsize=sz)
    label(.003,-.73,unit,True,slate)
    for j,l in enumerate(labels):
        if j in emph or j%2==0:ax.axhspan(j-.46,j+.46,color='#E0EDEB' if j in emph else '#F2F6F8',lw=0)
        label(.004,j,l,j in emph)
    limit=max(abs((v[1]-v[0])).max() for v in values)
    for i,(x,(a,b)) in enumerate(zip([.195,.604],values)):
        label(x+.195,-1.62,titles[i],True,navy,'center',10.25)
        ax.plot([x,x+.392],[-1.23]*2,color=navy,lw=.75)
        for e,text in zip([.073,.157,.388],['No SP','With SPs','Change']):
            label(x+e,-.72,text,True,slate,'right',8.25)
        mid=x+.241
        ax.plot([mid,mid],[-.45,n-.5],lw=.55,color='#95A7B4')
        for j,(u,v) in enumerate(zip(a,b)):
            dx=v-u
            color=(teal if dx>0 else rust) if clean(dx,digits) else slate
            if clean(dx,digits):ax.barh(j,dx*.072/limit,left=mid,height=.46,color=color)
            label(x+.073,j,fmt(u,digits),False,slate,'right')
            label(x+.157,j,fmt(v,digits),j in emph,navy,'right')
            label(x+.388,j,fmt(dx,digits,True),True,color,'right')
    save(f,file)
show=W.loc[targets,assets].max(axis=0)>.00005
def wt(p,u):return W.loc[(p,u),assets].astype(float)
matrix(np.array(names)[show],[[100*wt(p,u)[show].values for u in ['none','expanded']] for p in targets],
       'Weight (%)',2,'classic_brc_funding',3.89,[sum(show)-2,sum(show)-1])
def parts(i,u,kind):
    if kind=='risk':kind=['volatility','tracking_error'][i]
    z=A.loc[(targets[i],u,kind)].loc['Equity':].astype(float)
    x=z[fac].values
    if kind=='exposure':return x
    if kind=='return':return np.r_[z['Cash and other'],x.sum(),z['alpha_medium_70'],z['alpha_autocall'],z.sum(),x]*1e4
    return np.r_[x,z.Residual,z.sum()]*1e4
def pairs(kind):return [[parts(i,u,kind) for u in ['none','expanded']] for i in range(2)]
matrix(fl,pairs('exposure'),'Factor beta',3,'classic_matf_exposures',3.78)
matrix(fl+['Residual','Total risk'],pairs('risk'),'Risk (bp)',1,'classic_matf_risk_contributions',4.62,[11,12])
matrix(['Cash and other','Factor premia','BRC alpha','Autocall alpha','Total return']+fl,
       pairs('return'),'Return (bp)',2,'classic_matf_return_contributions',5.18,[1,4])
# Incremental reallocation at the TE limit and across the complete S1 TE grid.
f,(ax,bx)=plt.subplots(1,2,figsize=(8.1,3.35))
f.subplots_adjust(left=.058,right=.985,bottom=.158,top=.855,wspace=.56)
q=G.query("measure=='te' and universe=='expanded'").sort_values('target')
ax.plot(q.target*100,q.autocall*100,color=teal,lw=2)
for t in ['S1_TE','S2_TE','S3_TE']:
    w=W.loc[(t,'expanded')]
    ax.scatter(w.target*100,w.autocall*100,color=teal,s=25,zorder=3)
    ax.annotate(f'{w.autocall*100:.2f}%',(100*w.target,100*w.autocall),
                xytext=(-4,7),textcoords='offset points',ha='right',color=teal,weight='bold')
ax.set(xlim=(0,1.56),ylim=(-.10,5.45),xticks=[0,.5,1.,1.5],xlabel='Tracking error budget (%)')
ax.set_title('Optimal autocall weight (%)',loc='left',pad=10)
grid(ax)
delta=(wt('S3_TE','expanded')-wt('S3_TE','original'))*100
delta.index=names
delta=delta[delta.abs()>.0005].sort_values(ascending=False)
yy=np.arange(len(delta))
bx.barh(yy,delta,color=[teal if x>0 else rust for x in delta],height=.54)
bx.axvline(0,color=slate,lw=.6)
bx.set_yticks(yy,delta.index)
bx.set_xlim(-4.45,6.5);bx.invert_yaxis();bx.set_xticks([])
bx.tick_params(length=0,labelsize=8.8,pad=2)
bx.spines[['bottom','left']].set_visible(False)
bx.set_title('Weight changes at 1.50% TE (pp)',loc='center',pad=10)
for k,x in enumerate(delta):
    bx.text(x+np.sign(x)*.09,k,fmt(x,3,True),ha='left' if x>0 else 'right',va='center',fontsize=8.5,color=teal if x>0 else rust,weight='bold')
save(f,'autocall_decision')



