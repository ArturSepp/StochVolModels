"""Evaluate the expansion at the earlier direct PDE optimum, holding parameters fixed."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .run_expansion import HERE, LABELS, MODEL, inputs, metadata, path, pilot, vector


def cross_price(label: str) -> None:
    s, _, _, direct = inputs(label)
    x = vector(direct)
    settings = pilot.fourier_settings(s.chain)
    result = metadata(label)
    result.update(
        parameters=direct["parameters"],
        settings=settings,
        pde_rmse_pp=direct["final"]["rmse_pp"],
    )
    try:
        # Same implementation as compute_model_ivols_for_chain. Retain the
        # premiums too, so failures of Black inversion can be located.
        model_prices, vols = pilot.PRICER.compute_chain_prices_with_vols(
            option_chain=s.chain,
            params=pilot.parameters(s, MODEL, x),
            expansion_order=pilot.ExpansionOrder.SECOND,
            **settings,
        )
        iv = pilot.flat(vols)
        prices = pilot.flat(model_prices)
        strike = pilot.flat(s.chain.strikes_ttms)
        signs = np.where(pilot.flat(s.chain.optiontypes_ttms) == "C", 1., -1.)
        discounts = np.repeat(s.chain.discfactors, direct["quote_counts"])
        lower = discounts * np.maximum(signs * (1 - strike), 0)
        upper = discounts * np.where(signs == 1, 1., strike)
        outside = (prices < lower - 1e-12) | (prices > upper + 1e-12)
        failed = ~np.isfinite(iv) | (iv <= 0)
        q = pd.concat(s.groups, ignore_index=True)[
            ["contract", "expiry", "optiontype", "strike", "forward_price", "bid_iv", "ask_iv"]
        ].copy()
        q["discounted_expansion_price_over_forward"] = prices
        q["discounted_pde_price_over_forward"] = pilot.flat(direct["final"]["prices"])
        q["price_below_lower_bound"] = prices < lower - 1e-12
        q["price_above_upper_bound"] = prices > upper + 1e-12
        q["price_nonfinite"] = ~np.isfinite(prices)
        q["invalid_expansion_iv"] = failed
        q["expansion_iv"] = iv
        q["pde_iv"] = pilot.flat(direct["final"]["ivols"])
        q.to_csv(HERE / f"{s.case.stem}_expansion_at_pde.csv", index=False)
        result.update(
            invalid_iv_count=int(failed.sum()),
            by_expiry=q.groupby("expiry", sort=True).invalid_expansion_iv.sum().to_dict(),
            nonfinite_premiums=int((~np.isfinite(prices)).sum()),
            outside_price_bounds=int(outside.sum()),
            negative_premiums=int((prices < -1e-12).sum()),
        )
        value = pilot.score(s, iv)
    except (ValueError, OverflowError, FloatingPointError) as exc:
        result.update(
            status="invalid",
            error=str(exc),
        )
    else:
        gap = 100 * (iv - pilot.flat(direct["final"]["ivols"]))
        result.update(
            status="completed",
            expansion=value,
            max_abs_gap_pp=np.max(np.abs(gap)),
            above_005_pp=int((np.abs(gap) > .05).sum()),
        )
    pilot.write(path(label, "expansion_at_pde"), result)
    print(label, result["status"], result.get("expansion", {}).get("rmse_pp"), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=len(LABELS)) as pool:
        list(pool.map(cross_price, LABELS))
