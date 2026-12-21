"""Independent MC checks on the two original native-calendar pilot dates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from stage3_paired_pilot import PILOTS, NAMES, accrual_terms, fits_for, read, runtime, write
from run_accumulator_vintage import fixing_pnl, quote, surviving_fixings
from stochvolmodels.models.basket.simulation import monitoring_grid, simulate_block
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig

SEEDS = (1481,2481)
PATHS = 16384
BLOCK = 1024


def sample(terms,model,cfg,level):
    grid=monitoring_grid(model,terms.fixing_times,steps_per_year=252)
    levels=np.empty((PATHS,len(terms.fixing_times)))
    ids=np.empty(PATHS,dtype=int)
    for start in range(0,PATHS,BLOCK):
        paths=simulate_block(model,grid,cfg,block_id=start//BLOCK,size=BLOCK,
                             first_group_id=start//2,refinement=level)
        idx=np.searchsorted(paths.observation_times,terms.fixing_times)
        assert np.array_equal(paths.observation_times[idx],terms.fixing_times)
        levels[start:start+BLOCK]=paths.assets[:,idx,0]/terms.original_spot
        ids[start:start+BLOCK]=paths.provenance["independent_group_ids"]
    return levels,ids


def group_mean(x,ids):
    counts=np.bincount(ids)
    assert (counts==2).all()
    return np.bincount(ids,weights=x)/counts


def stderr(groups):
    return float(groups.std(ddof=1)/np.sqrt(len(groups)))


def job(args):
    out,d,n,leg,seed=args
    inp=read(out/"inputs"/(d+".json"))
    target=read(out/("accrual_"+leg)/(d+".json"))["values"]
    terms=accrual_terms(inp,fits_for(inp,leg),n)
    cfg=LSVMonteCarloConfig(seed=seed,paths=PATHS,steps_per_year=252,antithetic=True)
    rows=[]; coarse={}
    for level in (0,1):
        t,model,df=terms["accumulator"]
        prices,ids=sample(t,model,cfg,level)
        for side,(sign,bar) in {"accumulator":(1,1.05),"decumulator":(-1,.95)}.items():
            point=target[n+"_"+side]
            assert point["status"]=="ok"
            locked=point["strike"]
            disc=df[t.payment_indices]
            mc,se=quote(prices,disc,sign,bar,ids)
            weights=surviving_fixings(prices,sign,bar)*disc
            pv=group_mean((weights*fixing_pnl(prices,locked,sign)).mean(axis=1),ids)*1e4
            rootpv=group_mean((weights*fixing_pnl(prices,mc,sign)).mean(axis=1),ids)
            slope=(-sign*weights*(1+(sign*(prices-mc)<0).astype(float))).mean()
            root_influence=-1e4*rootpv/slope
            assert abs(stderr(root_influence)-1e4*se)<1e-9
            row=dict(day=d,name=n,side=side,leg=leg,seed=seed,paths=PATHS,groups=PATHS//2,refinement=level,
                     pde_strike=locked,mc_strike=mc,pde_minus_mc_strike_bp=(locked-mc)*1e4,mc_strike_se_bp=se*1e4,
                     mc_pv_at_pde_bp=pv.mean(),mc_pv_se_bp=stderr(pv),pde_pv_at_pde_bp=point["pv"]*100,
                     strike_within_mc_allowance=abs(locked-mc)*1e4<=3*se*1e4+.5,
                     pv_within_mc_allowance=abs(pv.mean()-point["pv"]*100)<=3*stderr(pv)+.25)
            if level==0:
                coarse[side]=mc,root_influence,pv
            else:
                old,old_influence,old_pv=coarse[side]
                row.update(refined_minus_base_strike_bp=(mc-old)*1e4,paired_grid_strike_se_bp=stderr(root_influence-old_influence),
                           refined_minus_base_pv_bp=(pv-old_pv).mean(),paired_grid_pv_se_bp=stderr(pv-old_pv))
            rows.append(row)
    write(out/"mc"/f"{d}_{n}_{leg}_{seed}.json",rows)
    return d,n,leg,seed


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rep",type=Path,default=Path("replication"))
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args(); runtime(a.rep.resolve(),"accrual")
    folder=a.out/"mc";folder.mkdir(exist_ok=True)
    jobs=[(a.out,d,n,leg,seed) for d in PILOTS for n in NAMES for seed in SEEDS for leg in
          (("baseline","substitution") if n=="NKY" else ("baseline",)) if not
          (folder/f"{d}_{n}_{leg}_{seed}.json").exists()]
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(job,j) for j in jobs]):
            print(*f.result(),flush=True)
    write(folder/"receipt.json",dict(wall_seconds=perf_counter()-start,workers=a.workers,paths=PATHS,seeds=SEEDS))
