"""Rebuild the PDF exhibit from annual_estimates.csv in this directory."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,PercentFormatter
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'annual_estimates.csv',float_precision="round_trip")
F=['Equity','Rates Vol','Rates','Credit IG','Credit HY','Credit EM','Carry FX','Inflation','Commodities','Fx']
N={'low_60':'BRC 60% continuous','medium_70':'BRC 70% continuous','high_80':'BRC 80% continuous','maturity_70':'BRC 70% at maturity','accumulator_low':'Accumulator 0.5×','accumulator_medium':'Accumulator 1×','accumulator_high':'Accumulator 1.5×','decumulator_low':'Decumulator 0.5×','decumulator_medium':'Decumulator 1×','decumulator_high':'Decumulator 1.5×'}
PANEL=['train_r2','stat_alpha_60','stat_alpha_120']+F
L={'train_r2':'In-sample R²','stat_alpha_60':'Statistical alpha  ·  60 months','stat_alpha_120':'Statistical alpha  ·  120 months','Equity':'Global Equity','Rates':'Rates (duration)','Rates Vol':'Rates Vol','Fx':'FX'}
INK='#182f43'; GRAY='#526775'; BLUE='#136589'; ORANGE='#ad5127'; GRID='#d8e1e4'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,'pdf.fonttype':42,'axes.unicode_minus':True})
styles=[(120,'screened',BLUE,'--'),(120,'free',BLUE,'-'),(60,'screened',ORANGE,'--'),(60,'free',ORANGE,'-')]
handles=[Line2D([],[],color=c,ls=s,lw=1.8,label=f'{n}m beta · {r}') for n,r,c,s in styles]
def header(f,title,sub):
    f.text(.065,.958,'STRUCTURED-PRODUCT INDICES     /     ANNUAL MATF STUDY',size=8,color=BLUE,weight='bold')
    f.text(.065,.918,title,size=21,weight='bold')
    f.text(.065,.887,sub,size=9.5,color=GRAY)
def footer(f,page):
    f.text(.065,.026,'Estimated six-month Nikkei quotes   /   Cash-backed indices   /   2% issuance fee',size=8,color=GRAY)
    f.text(.935,.026,f'{page:02d}',size=8,color=GRAY,ha='right')
def para(f,x,y,title,lines):
    f.text(x,y,title,size=12.5,weight='bold')
    for i,line in enumerate(lines): f.text(x,y-.030-i*.023,line,size=10)
def table(f,axpos,header,rows,widths):
    ax=f.add_axes(axpos);ax.axis('off')
    t=ax.table(cellText=rows,colLabels=header,cellLoc='right',colLoc='right',colWidths=widths,bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(9)
    for (i,j),cell in t.get_celld().items():
        cell.set_linewidth(0);cell.set_facecolor(('#e3eff2' if i==0 else '#f4f7f8' if i%2 else 'white'))
        tx=cell.get_text();tx.set_color(INK);tx.set_weight('bold' if i==0 else 'normal')
        if j==0: tx.set_ha('left')
with PdfPages(P/'annual_matf_sensitivity.pdf') as pdf:
    f=plt.figure(figsize=(11,9))
    header(f,'What changes when Rates Vol can take either sign?','Annual December fits for holding years 2016–2026. Each index and each holding year receive equal weight within family.')
    f.text(.065,.83,'Average in-sample fit across index-years',size=14,weight='bold')
    q=D.groupby(['family','beta_span','rates_vol_rule']).mean(numeric_only=True)
    rows=[]
    for fam in ['BRC','Accumulator','Decumulator']:
        for span in [120,60]:
            a,b=q.loc[(fam,span,'screened')],q.loc[(fam,span,'free')]
            rows.append([fam,str(span),f'{a.train_r2:.2%}',f'{b.train_r2:.2%}',f'{100*(b.train_r2-a.train_r2):+.3f}',f"{a['Rates Vol']:+.4f}",f"{b['Rates Vol']:+.4f}"])
    table(f,[.065,.585,.87,.216],['Family','Beta span','Screened R²','Free R²','Change (pp)','Screened β RV','Free β RV'],rows,[.19,.11,.14,.13,.13,.15,.15])
    para(f,.065,.527,'Estimation settings',[
        'Ten cash-backed indices enter three group-lasso fits each December, one per product family.',
        'Both beta spans use identical trailing samples, starting at 62 observations and capped at 120 months.',
        'The free model removes the Rates Vol sign and zero screen. Its penalty and all other constraints stay in place.',
        'Global Equity is the named expert prior. Private Equity is fixed at zero. Other factor signs follow CMA settings.'])
    para(f,.065,.36,'Reading the results',[
        'R² compares the complete fitted model with the weighted training mean, using the selected beta span.',
        'Statistical alpha is the production EWMA of annualised monthly excess returns left after subtracting factor returns',
        'times fitted betas. Each beta fit is scored using both 60- and 120-month alpha spans. Alpha is descriptive.',
        'The following pages show all factors that load in either specification. Family lines average constituent estimates.'])
    f.text(.065,.178,'Pages 2–4    Family means',size=11,weight='bold')
    f.text(.065,.139,'Pages 5–14    Individual index estimates, grouped by product family',size=11,weight='bold')
    f.text(.065,.088,'All changes are in-sample. The six-month Nikkei estimates remain a sensitivity scenario.',size=9,color=GRAY)
    footer(f,1);pdf.savefig(f);plt.close(f)
    units=[(fam,D[D.family.eq(fam)],True) for fam in ['BRC','Accumulator','Decumulator']]+[(name,D[D.series.eq(key)],False) for key,name in N.items()]
    for page,(name,sub,agg) in enumerate(units,2):
        data=sub.groupby(['holding_year','beta_span','rates_vol_rule']).mean(numeric_only=True).reset_index()
        ks=[k for k in PANEL if k not in F or sub[k].ne(0).any()]
        f=plt.figure(figsize=(11,9))
        header(f,name+('  |  Family mean' if agg else ''), ('Equal-weight mean of '+str(sub.series.nunique())+' index estimates.' if agg else 'Annual estimates for an individual index.')+'   Beta spans share the same observations. Alpha panels report annual log return.')
        f.legend(handles=handles,loc='upper left',bbox_to_anchor=(.058,.87),ncol=4,frameon=False,handlelength=2.8,columnspacing=2)
        grid=f.add_gridspec(5,3,left=.08,right=.965,top=.79,bottom=.093,hspace=.94,wspace=.32)
        for j,k in enumerate(ks):
            a=f.add_subplot(grid[j//3,j%3])
            for span,r,col,sty in styles:
                d=data[data.beta_span.eq(span)&data.rates_vol_rule.eq(r)].sort_values('holding_year')
                # Free is drawn first at equal curves; dashed screened line is visible above it.
                a.plot(d.holding_year,d[k],color=col,ls=sty,lw=1.45 if r=='free' else 1.05,alpha=.95,zorder=3 if r=='screened' else 2)
            a.set_title(L.get(k,k),loc='left',fontsize=9.4,fontweight='bold',pad=4)
            a.axhline(0,lw=.55,color=GRAY,zorder=0)
            a.set_xlim(2015.8,2026.2);a.set_xticks([2016,2021,2026],['2016','2021','2026'])
            a.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2));a.tick_params(axis='both',labelsize=7.4,length=0,pad=2)
            if k in PANEL[:3]:a.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0 if k=='train_r2' else 1))
            else:a.ticklabel_format(axis='y',style='plain',useOffset=False)
            a.grid(axis='y',color=GRID,lw=.55);[sp.set_visible(False) for sp in a.spines.values()]
        f.text(.08,.058,'Horizontal axis shows holding year. Factor panels report partial beta. PE is zero in every fit.',size=8,color=GRAY)
        footer(f,page);pdf.savefig(f);plt.close(f)
