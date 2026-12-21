"""Rebuild and reconcile the advisor-edition exhibits from the qualified historical ledgers."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qis
from scipy.stats import linregress

FEE = Path("validation_candidates/20261203/embedded_fee_2pct")
GROSS = Path("validation_candidates/20261128/estimated_6m_replay/estimated_6m")
CLASSIC = Path("validation_candidates/20261205/classic_usd_mod_frontiers")
SSPA = Path("validation_candidates/20261205/sspa_usd/comparison.csv")
BRC = ["low_60", "medium_70", "high_80", "maturity_70"]
SIDES = ["accumulator", "decumulator"]
NAMES = dict(zip(BRC, [r"60\% continuous",r"70\% continuous",r"80\% continuous",r"70\% maturity-only"]))
for side in SIDES:
    for tier, size in zip(["low","medium","high"], ["0.5","1","1.5"]):
        NAMES[f"{side}_{tier}"] = side.capitalize() + r" $" + size + r"\times$"
SERIES = list(NAMES)
FULL = ("2010-10-29","2026-11-24")
STRESS = {"selloff":("2020-01-31","2020-03-31"),"rally":("2024-01-31","2025-01-31")}
CASES = ["baseline","substitution_90d","estimated_6m"]
CASE = "estimated_6m"
COLORS = ["#13596b","#a25232","#657d32","#6a5b88"]


def digest(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s,"sha256").hexdigest()


def growth(first, last, days):
    return (last / first) ** (365.25 / days) - 1


def close(a,b,atol=2e-9):
    np.testing.assert_allclose(a,b,rtol=0,atol=atol)


def rows(items):
    return "\n".join(" & ".join(map(str,row)) + r" \\" for row in items)


def pct(x, n=2):
    if not np.isfinite(x):
        return "---"
    value=round(100*x,n)
    return f"{value if value else 0:.{n}f}"


class Exhibits:
    def __init__(self, rep, out, paper):
        self.rep,self.out,self.paper = rep,out,paper
        self.out.mkdir(parents=True,exist_ok=True)
        self.inputs={}
        self.macros={}
        self.values={}

    def read(self, path):
        self.inputs[path.as_posix()] = digest(self.rep/path)
        if path.suffix==".parquet":
            return pd.read_parquet(self.rep/path)
        return pd.read_csv(self.rep/path,float_precision="round_trip")

    def save(self,name,frame):
        frame.to_csv(self.out/(name+".csv"),index=False,float_format="%.13g")

    def books(self):
        self.books_by_case={}
        for case in CASES:
            book=self.read(FEE/case/"daily.parquet").query("basis=='cash_backed' and composition=='individual'").copy()
            book["date"]=pd.to_datetime(book.date)
            book=book.sort_values(["series","date"]).reset_index(drop=True)
            assert book.groupby("series").size().reindex(SERIES).eq(3749).all() and not book.duplicated(["series","date"]).any()
            flags=book.groupby("series")
            for raw,derived in [("nav_reconstructed","return_uses_recovery"),("nky_estimated","return_endpoint_has_nky_estimate")]:
                prior=flags[raw].shift()
                expected=(prior.astype("boolean") | book[raw]).where(prior.notna())
                pd.testing.assert_series_equal(expected,book[derived].astype("boolean"),check_names=False)
            close(book.cash+book.position_value,book.nav)
            close(flags.nav.pct_change().dropna(),book.daily_return.dropna())
            self.books_by_case[case]=book
        self.book=self.books_by_case[CASE]
        self.nav=self.book.pivot(index="date",columns="series",values="nav")[SERIES]
        self.perf=self.read(FEE/"performance.csv").query("composition=='individual' and basis=='cash_backed'")
        stats=[]
        for case,book in self.books_by_case.items():
            for series,frame in book.groupby("series"):
                for window,(start,end) in {"full":FULL,**STRESS}.items():
                    data=frame.set_index("date").loc[start:end]
                    opening=100 if window=="full" else data.nav.iloc[0]
                    ret=data.nav.iloc[-1]/opening-1
                    dd=(data.nav/data.nav.cummax()-1).min()
                    cagr=growth(opening,data.nav.iloc[-1],(data.index[-1]-data.index[0]).days)
                    record=self.perf.query("scenario==@case and series==@series and window==@window").iloc[0]
                    close([ret,cagr],[record.net_total_return,record.net_cagr])
                    if window!="full":
                        close(dd,record.net_max_drawdown)
                    stats.append(dict(case=case,series=series,window=window,ret=ret,dd=dd,cagr=cagr,rec=int(data.nav_reconstructed.sum()),estimate=int(data.nky_estimated.sum()),start=start,end=end))
        totals=pd.DataFrame(stats)
        self.save("histories_and_stress",totals)
        main=totals.query("case==@CASE").set_index(["series","window"])
        table=[]
        for series in SERIES:
            a,b=(main.loc[series,key] for key in STRESS)
            table.append([NAMES[series],pct(a.ret),pct(a.dd),int(a.rec),pct(b.ret),pct(b.dd),int(b.rec)])
        self.macros["advisorStressRows"]=rows(table)
        clients=[]
        for series in ("medium_70","accumulator_medium","decumulator_medium"):
            vals=[main.loc[series,key].ret*.2 for key in STRESS]
            clients.append([NAMES[series],*(pct(v) for v in vals)])
        self.macros["advisorClientRows"]=rows(clients)
        self.save("client_contributions",pd.DataFrame([(s,k,.2,main.loc[s,k].ret,.2*main.loc[s,k].ret) for s in ("medium_70","accumulator_medium","decumulator_medium") for k in STRESS],columns=["series","window","opening_weight","index_return","portfolio_contribution"]))
        self.macros["advisorScenarioRows"]=rows([[NAMES[s]]+[pct(totals.query("case==@c and series==@s and window=='full'").iloc[0].cagr) for c in CASES] for s in SERIES])
        b=self.book.query("series=='medium_70'").set_index("date")
        first=b.index[b.funded_lines.eq(12)][0]
        assert first==pd.Timestamp("2011-09-30")
        invested=growth(b.loc[first,"nav"],b.nav.iloc[-1],(b.index[-1]-first).days)
        self.values["invested"]={"opening":str(first.date()),"first_return":str(b.index[b.index>first][0].date()),"cagr":invested,"cash_mean":(b.cash/b.nav).mean(),"fully_invested_closes":int(b.funded_lines.eq(12).sum())}
        self.values["main_three"]={s:main.loc[s,"full"].cagr for s in ("medium_70","accumulator_medium","decumulator_medium")}
        self.macros["advisorInvestedCagr"]=pct(invested)
        return main

    def outcomes(self):
        terms=self.read(FEE/CASE/"brc_issues.parquet").rename(columns={"day":"issue"})
        payments=self.read(GROSS/"brc_payments.parquet")
        pos=self.read(GROSS/"brc_positions.parquet")
        fixed=pos.query("status=='fixed'")[["label","issue","touch"]]
        notes=payments.merge(terms.loc[terms.issued,["label","issue","fee_coupon"]],on=["label","issue"],validate="1:1").merge(fixed,on=["label","issue"],validate="1:1")
        assert len(notes)==len(payments)==712
        close(notes.independent_payment,notes.units*(notes.observed_redemption+notes.coupon))
        notes["return_net"]=notes.observed_redemption-1+notes.fee_coupon
        notes["loss"]=notes.observed_redemption<1-1e-10
        notes["triggered"]=notes.touch.eq("hit")
        assert (notes.loc[notes.loss,"triggered"]).all()
        self.save("settled_brcs",notes)
        records=[]
        for s in BRC:
            t=terms.query("label==@s"); n=notes.query("label==@s"); losses=n[n.loss]
            records.append(dict(series=s,scheduled=len(t),funded=int(t.issued.sum()),settled=len(n),live=t.issued.sum()-len(n),triggered=n.triggered.sum(),losses=len(losses),frequency=n.loss.mean(),severity=(1-losses.observed_redemption).mean(),worst=n.observed_redemption.min(),coupon=n.fee_coupon.mean(),net_return=n.return_net.mean(),negative=(n.return_net<0).sum()))
        result=pd.DataFrame(records).set_index("series")
        assert result.losses.to_list()==[0,18,40,0] and result.settled.eq(178).all() and result.funded.eq(190).all()
        self.save("brc_outcomes",result.reset_index())
        self.macros["advisorBrcRows"]=rows([[NAMES[s],int(r.scheduled),int(r.funded),int(r.settled),int(r.live),int(r.triggered),int(r.losses),pct(r.frequency,1),int(r.negative)] for s,r in result.iterrows()])
        self.macros["advisorBrcEconomics"]=rows([[NAMES[s],pct(r.severity),pct(r.worst),pct(r.coupon),pct(r.net_return)] for s,r in result.iterrows()])
        # Count realized monitoring events only for the proxy over the SSPA history.
        pos["day"]=pd.to_datetime(pos.day)
        hit=pos.query("label=='medium_70' and touch=='hit'").groupby("issue").day.min()
        self.values["proxy_first_touches_in_sspa_window"]=int(hit.between("2024-08-30","2026-11-20").sum())
        self.values["proxy_hit_positions_in_sspa_window"]=int(pos.query("label=='medium_70' and touch=='hit'").loc[lambda x:x.day.between("2024-08-30","2026-11-20"),"issue"].nunique())
        issues=self.read(FEE/CASE/"accrual_issues.parquet").query("issued").copy()
        issues["maturity"]=pd.to_datetime(issues.maturity)
        matured=issues.loc[issues.maturity.le(pd.Timestamp(FULL[1]))].copy()
        events=self.read(GROSS/"accrual_events.parquet").query("event=='fixing'").merge(matured[["trade_id","side","spot","fee_strike","scheduled_fixings"]],on="trade_id",validate="m:1")
        events["fixed"]=events.status.eq("fixed")
        events["ko"]=events.status.eq("knock_out")
        sign=np.where(events.side.eq("accumulator"),1,-1)
        value=sign*(events.native_close/events.spot-events.fee_strike)
        events["double"]=events.fixed & value.lt(0)
        events["cashflow"]=(100/events.scheduled_fixings*(value+np.minimum(value,0))).where(events.fixed,0)
        sums=events.groupby("trade_id").agg(fixed=("fixed","sum"),ko=("ko","sum"),double=("double","sum"),pnl=("cashflow","sum"),scheduled=("status","size"))
        m=matured.merge(sums,on="trade_id",validate="1:1")
        pay=self.read(FEE/CASE/"accrual_payments.parquet").groupby("trade_id").fee_cash.sum()
        close(m.pnl,pay.reindex(m.trade_id).fillna(0),atol=1e-8)
        assert len(m)==len(matured) and (m.scheduled==m.scheduled_fixings).all() and m.ko.isin([0,1]).all()
        m["life_fraction"]=m.fixed/m.scheduled_fixings
        self.save("matured_accruals",m[["trade_id","issue","maturity","side","name","scheduled","fixed","ko","double","pnl","life_fraction"]])
        summary=[]
        for side,g in m.groupby("side",sort=False):
            summary.append({"side":side,"matured":len(g),"ko_share":g.ko.mean(),"median_life":g.life_fraction.median(),"double_share":g.double.sum()/g.fixed.sum(),"loss_share":g.pnl.lt(0).mean(),"p05":g.pnl.quantile(.05),"worst":g.pnl.min()})
        accrual=pd.DataFrame(summary)
        self.save("accrual_outcomes",accrual)
        self.macros["advisorAccRows"]=rows([[v.side.capitalize(),v.matured,pct(v.ko_share,1),pct(v.median_life,1),pct(v.double_share,1),pct(v.loss_share,1),f"{v.p05:.2f}",f"{v.worst:.2f}"] for v in accrual.itertuples()])
        worst=m.query("side=='decumulator'").nsmallest(6,"pnl")
        self.values["worst_decumulators"]=worst[["trade_id","pnl"]].to_dict("records")
        cohort=m[m.name.eq("NKY") & m.side.eq("decumulator") & pd.to_datetime(m.issue).between("2012-07-01","2012-11-30")]
        self.values["cohort"]={"notes":len(cohort),"worst_six":int(worst.trade_id.isin(cohort.trade_id).sum()),"min_pnl":cohort.pnl.min()}
        # Trace native unit cash into the funded 1x portfolio using actual roll sizes.
        self.rolls=self.read(FEE/CASE/"rolls.parquet")
        roll=self.rolls.query("series=='decumulator_medium' and basis=='cash_backed' and composition=='individual'")
        flows=events[events.trade_id.isin(cohort.trade_id)].merge(roll[["contract","issued_size"]],left_on="trade_id",right_on="contract",validate="m:1")
        flows["dollar_cash"]=flows.cashflow*flows.issued_size/100
        self.save("nikkei_2012_decumulator_cash",flows.groupby(["trade_id","payment_date"],as_index=False).dollar_cash.sum())
        early=flows[pd.to_datetime(flows.payment_date).between("2013-01-01","2013-03-31")]
        self.values["cohort"]["q1_2013_cash"]=early.dollar_cash.sum()
        return notes

    def bridge(self):
        v=self.read(GROSS/"brc_position_values.parquet")
        v=v.merge(self.read(FEE/CASE/"brc_issues.parquet").query("issued")[["day","label","fee_coupon"]].rename(columns={"day":"issue","label":"series"}),on=["issue","series"],validate="m:1")
        sizes=self.rolls.query("basis=='cash_backed' and composition=='individual' and series in @BRC").copy()
        sizes["issue"]=pd.to_datetime(sizes.contract)
        for c in ("date","payment","issue"):
            v[c]=pd.to_datetime(v[c])
        v=v.merge(sizes[["issue","series","issued_size"]],on=["issue","series"],validate="m:1")
        elapsed=(v.date-v.issue)/(v.payment-v.issue)
        v["report"]=v.issued_size*(v.unit_pv+elapsed*(v.fee_coupon-v.coupon))
        v["contractual"]=v.issued_size*(v.unit_redemption+v.discount*v.fee_coupon)
        good=v.contractual_pv.notna()
        close((v.unit_redemption+v.discount*v.coupon)[good],v.contractual_pv[good])
        portfolio=v.groupby(["series","date"])[["report","contractual"]].sum().join(self.book.set_index(["series","date"])[["cash","nav"]],validate="1:1")
        # Include any fully idle valuation day.
        portfolio=portfolio.reindex(self.book[self.book.series.isin(BRC)].set_index(["series","date"]).index)
        for col in ["cash","nav"]:
            portfolio[col]=self.book.set_index(["series","date"])[col].reindex(portfolio.index)
        portfolio[["report","contractual"]]=portfolio[["report","contractual"]].fillna(0)
        close(portfolio.report+portfolio.cash,portfolio.nav,atol=2e-9)
        portfolio["contractual_nav"]=portfolio.contractual+portfolio.cash
        portfolio["gap_bp"]=10000*(portfolio.contractual_nav/portfolio.nav-1)
        self.save("brc_mark_bridge_daily",portfolio.reset_index())
        summary=[]
        for s,f in portfolio.groupby(level="series"):
            f=f.droplevel("series")
            years=(f.index[-1]-f.index[0]).days/365.25
            d=dict(series=s,mean_gap=f.gap_bp.mean(),max_abs_gap=f.gap_bp.abs().max(),cagr_delta_bp=10000*((f.contractual_nav.iloc[-1]/100)**(1/years)-(f.nav.iloc[-1]/100)**(1/years)))
            for k,(start,end) in STRESS.items():
                g=f.loc[start:end]
                d[k+"_delta_bp"]=10000*((g.contractual_nav.iloc[-1]/g.contractual_nav.iloc[0])-(g.nav.iloc[-1]/g.nav.iloc[0]))
            summary.append(d)
        mf=pd.DataFrame(summary).set_index("series").reindex(BRC)
        self.save("brc_mark_bridge",mf.reset_index())
        self.macros["advisorMarkRows"]=rows([[NAMES[s],f"{r.mean_gap:.0f}",f"{r.max_abs_gap:.0f}",f"{r.cagr_delta_bp:.1f}",f"{r.selloff_delta_bp:.1f}",f"{r.rally_delta_bp:.1f}"] for s,r in mf.iterrows()])

    def benchmark(self):
        from qis.perfstats.perf_stats import _prices_at_freq_with_terminal_support
        rate=self.read(Path("rosaa_snapshot/resources/fx_hedging_data_domestic_rates.csv"))
        rates=rate.assign(date=pd.to_datetime(rate.date)).set_index("date").USD.dropna().sort_index()
        balanced=self.read(Path(".market_cache/SPTGGUT_Index_PX_LAST.csv"))
        market=self.read(Path(".market_cache/market.csv"))
        sets=[]
        for label,src,col,names in (("6040",balanced,"SPTGGUT Index",SERIES),("SSPA",market,"SSPA",["medium_70",*SERIES[4:]])):
            bm=src.assign(date=pd.to_datetime(src.date)).set_index("date")[col].dropna().rename(label)
            panel=bm.to_frame().join(self.nav[names],how="inner",validate="1:1")
            if label=="SSPA":
                sets.append(("Sspa",panel.loc["2024-08-30":"2026-11-20"],label))
            else:
                sets.extend([("Full",panel,label),("Recent",panel.loc[panel.index.asof(pd.Timestamp("2019-12-31")):],label)])
        all_tables=[]
        for title,panel,bm in sets:
            params=qis.fetch_default_report_kwargs(time_period=qis.TimePeriod(panel.index[0],panel.index[-1]),reporting_frequency=qis.ReportingFrequency.WEEKLY,add_rates_data=False)["perf_params"]
            params.rates_data=rates
            tab=qis.compute_ra_perf_table_with_benchmark(prices=panel,benchmark=bm,perf_params=params)
            names=["TOTAL_RETURN","PA_RETURN","VOL","SHARPE_EXCESS","MAX_DD","MAX_DD_VOL","SKEWNESS","ALPHA_AN","BETA","R2","ALPHA_PVALUE"]
            selected=tab.loc[panel.columns,[getattr(qis.PerfStat,n).to_str() for n in names]].copy()
            selected.columns=names
            assert np.isfinite(selected).all().all()
            close(selected.TOTAL_RETURN,panel.iloc[-1]/panel.iloc[0]-1)
            sampled=_prices_at_freq_with_terminal_support(prices=panel,freq=params.freq_reg)
            ri=sampled.pct_change()
            cash=rates.reindex(ri.index,method="ffill").shift(1)*ri.index.to_series().diff().dt.days/365
            ex=ri.sub(cash,axis=0).dropna()
            for s in panel.columns[1:]:
                reg=linregress(ex[bm],ex[s])
                close([reg.slope,reg.rvalue**2],[selected.at[s,"BETA"],selected.at[s,"R2"]],atol=1e-9)
                close(reg.intercept*qis.get_annualization_factor(params.freq_reg),selected.at[s,"ALPHA_AN"],atol=1e-9)
            self.save("qis_"+title,selected.rename_axis("series").reset_index())
            self.values["qis_"+title]={"start":str(panel.index[0].date()),"end":str(panel.index[-1].date()),"closes":len(panel),"regression_frequency":str(params.freq_reg),"vol_frequency":str(params.freq_vol),"drawdown_frequency":str(params.freq_drawdown),"rows":selected.to_dict("index")}
            table=[]
            for key,r in selected.iterrows():
                nm=NAMES.get(key,"USD 60/40" if key=="6040" else "SSPA USD")
                if key in BRC: nm=nm.replace(" continuous"," cont.").replace(" maturity-only"," mat.")
                table.append([nm,pct(r.TOTAL_RETURN,1),pct(r.PA_RETURN,1),pct(r.VOL,1),f"{r.SHARPE_EXCESS:.2f}",pct(r.MAX_DD,1),f"{r.MAX_DD_VOL:.2f}",f"{r.SKEWNESS:.2f}",pct(r.ALPHA_AN,2),f"{r.BETA:.2f}",pct(r.R2,1),"---" if key==bm else (r"$<$.01" if r.ALPHA_PVALUE<.01 else f"{r.ALPHA_PVALUE:.2f}")])
            self.macros["advisorRa"+title]=rows(table)

    def applications(self,notes):
        matched=self.read(CLASSIC/"matched_results.csv")
        allocated=self.read(CLASSIC/"portfolio_selection.csv")
        frontier=[]
        for point,policy,label in (("vol_7pct","S1","7.00"),("vol_7.5pct","S1","7.50"),("vol_8pct","S1","8.00"),("policy_vol","S1","8.93"),("S1_TE","S1","0.50"),("S2_TE","S2","1.00"),("S3_TE","S3","1.50")):
            pair=allocated.query("risk_model=='orthogonal' and point==@point and policy==@policy").set_index("case")
            a,b=pair.loc["No SP"],pair.loc["SP alpha 100%"]
            weights=b[["BRC 70% continuous weight (%)","Accumulator 1x weight (%)","Decumulator 1x weight (%)"]].astype(float)
            holding="---" if b.sp_weight_pct<.005 else f"{b.sp_weight_pct:.2f} "+["BRC","Acc.","Dec."][weights.to_numpy().argmax()]
            frontier.append([label+r"\% "+("vol." if policy=="S1" and point!="S1_TE" else "TE"),f"{a.expected_return_pct:.2f}",f"{b.expected_return_pct:.2f}",f"{b.gain_bp:.0f}",holding])
        self.macros["advisorFrontierRows"]=rows(frontier)
        stress=self.read(CLASSIC/"stress_windows.csv")
        st=stress[stress.start.eq("2020-01-31")].set_index(["point","case"])
        attribution=self.read(Path("exhibit_data/classic_matf_return_contributions.csv")).query("view=='summary'")
        summary=[]
        for point,policy,label in [("policy_vol","S1",r"8.93\% volatility"),("S3_TE","S3",r"1.50\% TE")]:
            a=matched.query("risk_model=='orthogonal' and point==@point and policy==@policy").set_index("case")
            x=a.loc["SP alpha 100%"]
            y=a.loc["No SP"]
            total=attribution.query("budget==@point").set_index("component").change_bp
            close(total["total"],x.gain_bp,atol=2e-6)
            close(total.drop("total").sum(),total["total"],atol=2e-6)
            close(10000*(x.expected_return-y.expected_return),x.gain_bp)
            if point=="policy_vol": assert a.loc["SP alpha 0%","sp_weight"]<1e-7
            vals=[st.loc[(point,k),"window_return"] for k in ("No SP","SP alpha 100%")]
            summary.append([label,pct(x.sp_weight,1),f"{x.gain_bp:.0f}",pct(vals[0]),pct(vals[1]),f"{(vals[0]-vals[1])*10000:.0f}"])
        self.macros["advisorSaaStress"]=rows(summary)
        sspa=self.read(SSPA).query("window=='paper' and scenario==@CASE and basis=='cash_backed' and composition=='individual'").set_index("series")
        x=sspa.loc[["medium_70","maturity_70"]]
        self.save("sspa_monitoring",x.reset_index())
        close(x.issue_gap_pp,100*(x.issue_total-x.sspa_total))
        self.macros["advisorMatchedSspa"]=rows([[NAMES[s],pct(r.issue_total),pct(r.issue_tracking_error),pct(r.issue_max_drawdown),pct(r.both_total),f"{r.both_gap_pp:.2f}"] for s,r in x.iterrows()])

    def figures(self):
        plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})
        fig,axes=plt.subplots(2,2,figsize=(9.1,5.4),layout="constrained")
        for ax,series,label in [(axes[0,0],BRC,"BRC wealth"),(axes[0,1],BRC,"BRC drawdown (%)"),(axes[1,0],SERIES[4:7],"Accumulator wealth"),(axes[1,1],SERIES[7:],"Decumulator wealth")]:
            for i,s in enumerate(series):
                levels=self.nav[s]
                values=100*(levels/levels.cummax()-1) if "drawdown" in label else levels
                key=NAMES[s].replace(r"\%","%").replace(" continuous"," cont.").replace(" maturity-only"," mat.").replace("Accumulator ","").replace("Decumulator ","")
                ax.plot(values.index,values,color=COLORS[i],ls="--" if s=="maturity_70" else "-",lw=1.1,label=key)
            ax.set_title(label,loc="left",weight="bold",color=COLORS[0])
            ax.grid(axis="y",alpha=.2)
            ax.legend(frameon=False,fontsize=7,ncol=2,loc="best")
        fig.savefig(self.paper/"figures/advisor_indices.pdf",metadata={"CreationDate":None});plt.close(fig)
        b=self.book.query("series=='medium_70'").set_index("date")
        fig,axes=plt.subplots(2,1,figsize=(7.8,2.6),sharex=True,layout="constrained")
        axes[0].step(b.index,b.funded_lines,where="post",color=COLORS[0],lw=1)
        axes[0].set_ylabel("Live notes");axes[0].set_yticks([0,6,12])
        axes[1].plot(b.index,100*b.cash/b.nav,color=COLORS[1],lw=1)
        axes[1].set_ylabel("Cash (% NAV)")
        for ax in axes:ax.grid(axis="y",alpha=.2)
        fig.savefig(self.paper/"figures/advisor_funding.pdf",metadata={"CreationDate":None});plt.close(fig)

    def run(self):
        self.books()
        notes=self.outcomes()
        self.bridge()
        self.benchmark()
        self.applications(notes)
        self.figures()
        (self.paper/"advisor_tables.tex").write_text("\n\n".join(r"\newcommand{\%s}{%%" % key + "\n"+value+"\n}" for key,value in self.macros.items())+"\n",encoding="utf-8")
        (self.out/"summary.json").write_text(json.dumps(self.values,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        (self.out/"source_hashes.json").write_text(json.dumps(self.inputs,indent=2)+"\n",encoding="utf-8")

