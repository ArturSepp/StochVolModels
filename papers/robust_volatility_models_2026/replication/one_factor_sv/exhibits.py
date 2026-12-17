"""Rebuild the four equal-strike manuscript exhibits from saved fits, with no optimisation."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .report import write
from .study import LOCAL, digest, read, require, save


STEMS = {"SPXW": "spxw", "GLD": "gld", "TLT": "tlt", "TLT+": "tlt_positive"}


def records(source, market):
    stem = STEMS[market]
    root = source / "calibration_seven_chebyshev_20261216"
    prior = source / "calibration_chebyshev_fixed_kappa_20261216"
    files = [root / f"{stem}_quadratic.json", prior / f"{stem}_heston.json",
             prior / f"{stem}_chebyshev.json", root / f"{stem}_heston.json"]
    data = [read(path) for path in files]
    for r in data:
        require(r["market"] == market and r["physical"] == data[0]["physical"]
                and r["date"] == data[0]["date"] and r["input_hashes"] == data[0]["input_hashes"],
                f"Different archived dates, inputs or speeds for {market}")
    return data, files


def quotes(source):
    a = pd.read_csv(source / "calibration_seven_chebyshev_20261216/quotes.csv",
                    float_precision="round_trip")
    b = pd.read_csv(source / "calibration_chebyshev_fixed_kappa_20261216/quote_results.csv",
                    float_precision="round_trip")
    keys = ["market", "contract"]
    attrs = keys + ["expiry", "ttm", "strike", "forward_price", "discount", "optiontype",
                    "bid_iv", "ask_iv", "mid_iv"]
    pd.testing.assert_frame_equal(a[attrs].sort_values(keys, ignore_index=True),
                                  b[attrs].sort_values(keys, ignore_index=True), check_exact=True)
    q = a.merge(b[keys+["heston_iv"]], on=keys, validate="one_to_one")
    premium = pd.read_csv(source / "spx_physical_pricing_20261124/quote_fits.csv",
                          float_precision="round_trip")
    q = q.merge(premium[["contract", "premium_only_iv"]], how="left", on="contract",
                validate="one_to_one")
    require(len(q) == 393 and q.loc[q.market == "SPXW", "premium_only_iv"].notna().all(),
            "Missing manuscript quotes or one-premium series")
    return q


def plot(q, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (time, g) in zip(axes.flat, q[q.market == "SPXW"].groupby("ttm"), strict=True):
        g = g.sort_values("strike")
        x = 100*np.log(g.strike/g.forward_price)
        ax.fill_between(x, 100*g.bid_iv, 100*g.ask_iv, color="#d4dee6", label="Bid–ask")
        ax.plot(x, 100*g.mid_iv, "o", color="#172e46", ms=3, label="Midpoint")
        ax.plot(x, 100*g.heston_iv, "--", color="#7b3fa0", label="Heston")
        ax.plot(x, 100*g.Quadratic_iv, color="#1a7092", label="LogSV (Chebyshev)")
        ax.plot(x, 100*g.premium_only_iv, color="#b45526", label="LogSV, one premium")
        ax.set_title(f"{pd.Timestamp(g.expiry.iloc[0]):%d %b} ({365*time:.0f} days)", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Log strike / forward (%)")
    fig.supylabel("Implied volatility (%)")
    fig.savefig(out / "spxw_smiles.png", dpi=180)
    plt.close(fig)


def tables(source, out):
    q = quotes(source)
    comparison, expiry, params, hashes = [], [], [], {}
    for m in STEMS:
        (log, hes, alt_log, alt_hes), files = records(source, m)
        hashes.update({p.relative_to(source).as_posix(): digest(p) for p in files})
        z = q.loc[q.market == m].reset_index(drop=True)
        for name, col, r, other in (("Heston", "heston_iv", hes, alt_hes),
                                    ("LogSV (Chebyshev)", "Quadratic_iv", log, alt_log)):
            iv = np.array(r["final"]["ivols"], dtype=object)
            np.testing.assert_allclose(np.hstack(iv).astype(float), z[col], atol=1e-12, rtol=0)
            hit = z[col].between(z.bid_iv, z.ask_iv)
            error = 100*(z[col]-z.mid_iv)
            by_time = []
            for t, g in z.groupby("ttm"):
                np.testing.assert_allclose(g.weight, .25/len(g), atol=1e-14)
                by_time.append(np.sqrt(np.mean(error[g.index]**2)))
                expiry.append(dict(market=m, model=name, expiry=g.expiry.iloc[0], days=365*t,
                                   quotes=len(g), iv_rmse_pp=by_time[-1],
                                   within_bidask_percent=100*hit[g.index].mean()))
            require(len(by_time) == 4, m)
            score = np.sqrt(np.dot(z.weight, error**2))
            np.testing.assert_allclose(score, r["final"]["rmse_pp"], atol=1e-11, rtol=0)
            comparison.append(dict(
                market=m, model=name, quotes=len(z), iv_rmse_pp=score,
                shortest_iv_rmse_pp=by_time[0], within_bidask_percent=100*hit.mean(),
                optimizer_seconds=r["optimizer_seconds" if r is hes else "optimizer_s"],
                fitted_parameters=4,
            ))
            h, p = r["physical"], r["parameters"]
            names = ("v0", "theta", "rho", "volvol") if r is hes else (
                "sigma0", "theta", "beta", "volvol",
            )
            prototype, package = (r, other) if r is hes else (other, r)
            gaps = {k: 100*abs(package["parameters"][k]/prototype["parameters"][k]-1)
                    for k in names}
            rho = p["rho"] if r is hes else p["beta"]/np.hypot(p["beta"], p["volvol"])
            params.append(dict(
                market=m, model=name, date=r["date"], **p, beta_P=h["beta"],
                epsilon_P=h["epsilon"], correlation=rho,
                active=str(r.get("active", r.get("active_bounds"))),
                package_rmse_pp=package["final"]["rmse_pp"],
                prototype_rmse_pp=prototype["final"]["rmse_pp"],
                rmse_gap_pp=package["final"]["rmse_pp"]-prototype["final"]["rmse_pp"],
                worst_parameter=max(gaps, key=gaps.get), max_parameter_gap_pct=max(gaps.values()),
                **{k+"_gap_pct": v for k, v in gaps.items()},
            ))
    for rows, name in ((comparison, "comparison_table"), (expiry, "maturity_comparison"),
                       (params, "fitted_parameters")):
        write(pd.DataFrame(rows), out, name)
    plot(q, out)
    save(out / "input_hashes.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Offline replication root")
    parser.add_argument("--output", type=Path, default=LOCAL / "runs")
    args = parser.parse_args()
    target = args.output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"-uniform")
    target.mkdir(parents=True)
    print(target, flush=True)
    tables(args.source, target)
