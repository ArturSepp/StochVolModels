"""Write the paired replay report after validation and checkpoint restarts."""
import pandas as pd
import numpy as np
from stage4_books import ROOT,BASE,ALT,REP,file_hash,read,write
from stage4_recovery import frame


def report():
    stats=pd.read_csv(ROOT/"performance_and_coverage.csv")
    diff=pd.read_csv(ROOT/"scenario_differences.csv").query("composition=='individual'")
    full=diff[diff.window=="full"].set_index("series").sort_index()
    b,a=[read(root/"ledger_audit.json") for root in (BASE,ALT)]
    assert (b["series"],b["sessions"],b["reconstructed_navs"],b["affected_returns"])==(10,3749,6402,9229)
    assert a["sessions"]==3749 and a["series"]==10
    decisions=[]; cert=[]; resumes=[]
    for root in (BASE,ALT):
        accr=frame(root,"accrual_issues"); brc=frame(root,"brc_issues")
        decisions.append((int(brc.issued.sum()),len(brc),int(accr.issued.sum()),len(accr)))
        for product,bound,limit in [("brc","width_bp",1.),("accrual","pv_change_bp",.25)]:
            marks=frame(root,product+"_recovery")
            good=marks.mark.notna()
            assert marks.loc[good,bound].between(0,limit).all()
            cert.append(dict(scenario=root.name,product=product,funded_missing_units=len(marks),certified=int(good.sum()),
                             matched_frozen_unit=int(marks.method.eq("matched_frozen_unit").sum()),
                             candidate_reprice=int(marks.method.eq("candidate_reprice").sum()),
                             unresolved=int((~good).sum()),max_error_bound_bp=marks.loc[good,bound].max()))
        resumed=[read(root/("resume_"+stage+".json")) for stage in ("brc","accrual","indices")]
        assert all(r["before"]==r["after"] for r in resumed)
        resumes.append(sum(r["matched"] for r in resumed))
    assert read(ALT/"resume_accrual.json")["resumed_receipt"]["solved"]==0
    pd.DataFrame(cert).to_csv(ROOT/"recovery_certification.csv",index=False)
    s=read(ALT/"fit_manifest.json"); attrib=read(ROOT/"attribution_audit.json")
    pilot=read(ROOT/"pilot_reconciliation.json")
    controls=read(ROOT/"source_and_calendar_audit.json")
    comparisons=read(ROOT/"comparison_resume.json")
    assert comparisons["before"]==comparisons["after"]
    state=read(REP/"validation_candidates/20261127/stage2/20261127_provenance_v1/independent_audit.json")
    assert state["conditional_replay_dates"]==0
    counterfactual=frame(ALT,"fixed_old_terms_accrual_marks")
    best=full.delta_cagr.idxmax();worst=full.delta_cagr.idxmin()
    main=stats[stats.composition.eq("individual")]
    lines=["# Stage 4 historical portfolio replay","",
           f"The frozen baseline reproduced all ten histories over {b['sessions']:,} joint closes from 29 October 2010 to 24 November 2026. The 90-day substitution changed annualized growth by {full.loc[worst,'delta_cagr']*10000:+.2f} to {full.loc[best,'delta_cagr']*10000:+.2f} basis points across those histories. Both portfolios retain the original funding and settlement rules. [Baseline daily histories](baseline/daily_indices.csv) · [90-day daily histories](substitution_90d/daily_indices.csv)","",
           f"The qualified six-month replay is pending. Stage 2 admits zero Nikkei issue or mark dates over the entire sample. Applying that source gate leaves zero dates for a paired qualified Nikkei comparison. The baseline uses the archived provisional six-month inputs. The substitution uses the five 90-day Nikkei IVs at the 180-day model maturity with the frozen 180-day forward. It changes effective inputs on {s['changed']:,} dates and reproduces them on {s['identical']:,}. [Qualification evidence](../../stage2/20261127_provenance_v1/REPORT.md) · [Dated input lineage](substitution_90d/smile_lineage.csv)","",
           "## Full history and stress windows","",
           "CAGR uses actual elapsed days and a 365.25-day year. Daily volatility uses sample standard deviation times √252. Drawdowns use each dated running peak. The two stress columns give the change in cumulative return in basis points for 31 January to 31 March 2020 and 31 January 2024 to 31 January 2025. [Performance, endpoints, peak and trough dates, and coverage](performance_and_coverage.csv) · [Paired differences](scenario_differences.csv)","",
           "| Series | Baseline CAGR | 90-day CAGR | Δ CAGR (bp) | Baseline max DD | 90-day max DD | Selloff Δ (bp) | Rally Δ (bp) |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for series,row in full.iterrows():
        g=diff[diff.series==series].set_index("window")
        lines.append(f"| {series} | {row.baseline_cagr:.2%} | {row.substitution_cagr:.2%} | {row.delta_cagr*1e4:+.2f} | {row.baseline_max_drawdown:.2%} | {row.substitution_max_drawdown:.2%} | {g.at['selloff','delta_endpoint_return']*1e4:+.2f} | {g.at['rally','delta_endpoint_return']*1e4:+.2f} |")
    c=main[(main.scenario==ALT.name)&(main.window=="full")]
    qualified_old=read(ALT/"resume_accrual.json")["initial_receipt"]
    lines+=["","## Holdings, cash and reconstructed marks","",
        f"The baseline funded {decisions[0][0]} of {decisions[0][1]} BRC opportunities and accepted {decisions[0][2]:,} of {decisions[0][3]:,} single-name accrual quotes. The substitution funded {decisions[1][0]} BRC issues and accepted {decisions[1][2]:,} accrual quotes. Its first accrual run solved {qualified_old['solved']:,} valuation requests and reused {qualified_old['hits']:,} identical full keys. Both scenarios reran the twelve-account roll, native contractual observations, knock-outs, settlement and reinvestment. The companion requires all three regional quotes at issuance. [Issue decisions, original terms, sizes and settlements](vintage_issues_and_cash.csv) · [Baseline companion](baseline/all_three_daily.csv) · [90-day companion](substitution_90d/all_three_daily.csv)","",
        f"The baseline reproduced {b['reconstructed_navs']:,} reconstructed NAVs and {b['affected_returns']:,} returns with a reconstructed endpoint. The substitution generated {a['reconstructed_navs']:,} and {a['affected_returns']:,}, respectively, with {a['missing_navs']:,} missing NAVs. Excluding reconstructed endpoints leaves {int(c.strict_adjacent_returns.sum()):,} of {int(c.adjacent_returns.sum()):,} substitution returns across the ten books. Strict-only volatility uses the surviving adjacent pairs. A strict-only compounded window requires every adjacent return in that window. [Flags by scenario, date and series](paired_reconstruction_flags.csv) · [Unit-mark certification](recovery_certification.csv)","",
        f"An independent calculation used native closes and locked strikes to reproduce {a['native_fixings']:,} substitution accrual fixings, including {a['cancelled_fixings']:,} observations cancelled after knock-out, and {a['accrual_payment_buckets']:,} payment buckets. It also verified {a['brc_native_payments']:,} BRC settlements. Positions plus independently accumulated cash matched strict substitution NAVs to {a['strict_nav_error']:.2g} index points. Window compounding reconciled to the independently funded endpoints. [Baseline cash audit](baseline/ledger_audit.json) · [Substitution cash audit](substitution_90d/ledger_audit.json)","",
        "## Attribution and reproducibility","",
        f"Daily attribution holds original units and terms fixed on common holdings to measure the effect of marking. It then changes terms at original units, changes units at the new mark, and adds the value of entries and exits and the cash difference. For NKY accruals, {len(counterfactual):,} overlapping live marks required explicit original-strike revaluation. Unchanged marginal inputs, identical strikes and stopped contracts permit direct matches on other dates. The largest reconciled attribution error was {max(r['max_error'] for r in attrib):.2g} index points. [Daily decomposition](daily_attribution.csv) · [Position-by-position comparison](daily_vintage_attribution.parquet) · [Attribution coverage](attribution_audit.json)","",
        f"Both replays agreed with the Stage 3 decisions on all {pilot[0]['attempts']} pricing attempts, including {pilot[0]['accepted']} accepted terms per scenario. Resuming the BRC ledger, accrual pricing and funding, mark recovery and daily assembly reproduced SHA-256 checksums for {resumes[0]} baseline and {resumes[1]} substitution outputs. Frozen input and code hashes and candidate artifact hashes are recorded in the manifest. [Pilot reconciliation](pilot_reconciliation.json) · [Release manifest](manifest.json) · [Replay commands](RUN.md)"]
    lines.extend(["",f"The regional control compared {controls['regional_controls']['marks']['full_key_matches']:,} SPX/SX5E stochastic mark keys across scenarios. Deterministic marks, quote decisions and native fixing and payment calendars were also checked. Rebuilding the fixed-old-terms prices and comparison reproduced {comparisons['matched']} further checksums. [Source and calendar checks](source_and_calendar_audit.json) · [Comparison restart](comparison_resume.json)"])
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    frozen=[".market_cache/market.csv",".market_cache/local_closes_lows.csv",".svm_work/replay.sqlite3",
            ".accumulator_work/valuations.sqlite3","svm_results/run_manifest.json","accumulator_results/run_manifest.json",
            "recovered_history/run_manifest.json","recovered_history/daily_indices.csv","recovered_history/recovery_marks.csv"]
    deliverables=[p for p in ROOT.rglob("*") if p.is_file() and not {"checkpoints","__pycache__"}.intersection(p.parts) and p!=ROOT/"manifest.json"]
    write(ROOT/"manifest.json",dict(scope="frozen baseline and 90-day research sensitivity",qualified_six_month="pending",
        first="2010-10-29",last="2026-11-24",qualified_nky_dates=0,frozen={f:file_hash(REP/f) for f in frozen},
        files={p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(deliverables)}))


if __name__=="__main__":
    report()
