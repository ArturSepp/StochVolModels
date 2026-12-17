"""Test the local log-transform projection at the frozen TLT PDE parameters."""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from stochvolmodels.models.logsv import affine_expansion as afe
from stochvolmodels.pricers.logsv_pricer import _chain_transforms
from stochvolmodels.utils.mgf_pricer import get_phi_grid
from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification import (
    expansion_diagnostics as local,
)
from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification.fourier import (
    calls_from_transform, gaussian_grid,
)
from ..calibration_tlt_expansion_theta01_volvol5_20261216.run_expansion import (
    HERE as LAST, LABELS, inputs, pilot, vector,
)

HERE = Path(__file__).resolve().parent


def prices(s, p, phi, weights, values):
    """Discount the Lewis integral and use parity on the same unit-forward strikes."""
    out = []
    for i, (t, f) in enumerate(zip(s.chain.ttms, values, strict=True)):
        k = s.chain.strikes_ttms[i]
        np.testing.assert_equal(s.chain.forwards[i], 1.)
        call = calls_from_transform(f, phi, weights, t, p.sigma0, k)
        out.append(s.chain.discfactors[i] * np.where(
            s.chain.optiontypes_ttms[i] == "C", call, call + k - 1.,
        ))
    return out


def metrics(s, px, ref):
    """Require every quote, separately counting out-of-bounds prices and missing IVs."""
    chain = s.chain
    k = pilot.flat(chain.strikes_ttms)
    calls = pilot.flat(chain.optiontypes_ttms) == "C"
    d = np.repeat(chain.discfactors, [len(g) for g in s.groups])
    high = d * np.where(calls, 1., k)
    low = d * np.maximum(np.where(calls, 1. - k, k - 1.), 0.)
    f = pilot.flat(px)
    broken = ~np.isfinite(f) | (f < low - 1e-12) | (f > high + 1e-12)
    iv = pilot.invert(chain, px)
    failed = ~np.isfinite(iv) | (iv <= 0)
    good = ~(failed | broken)
    delta = 100 * (iv - pilot.flat(ref["ivols"]))
    result = dict(
        n=len(f), bad_premiums=int(broken.sum()), invalid_ivs=int(failed.sum()),
        above_005=int(np.sum(good & (abs(delta) > .05))),
        max_gap_pp=np.max(abs(delta)) if good.all() else np.nan,
        rms_gap_pp=np.linalg.norm(np.sqrt(s.weights) * delta) if good.all() else np.nan,
        market_rmse_pp=pilot.score(s, iv)["rmse_pp"] if good.all() else np.nan,
    )
    return result, iv


def original(s, p, direct):
    """Inspect the production exponent at all legacy nodes before exponentiation."""
    settings = pilot.fourier_settings(s.chain)
    phi = get_phi_grid(max_phi=settings["max_phi"], vol_scaler=settings["vol_scaler"])
    zeros = np.zeros_like(phi)
    y = p.sigma0 - p.theta
    terms = y**np.arange(5)
    table, nodes = [], []
    prev = pd.read_csv(LAST / f"{s.case.stem}_expansion_at_pde.csv")
    old = prev.groupby("expiry", sort=True)["invalid_expansion_iv"].sum().to_numpy()
    states = _chain_transforms(
        p, s.chain.ttms, phi, zeros, zeros, return_coefficients=True,
    )
    for i, a in enumerate(states):
        logs = a @ terms
        r = logs.real
        j = int(np.argmax(r))
        nodes.append(j)
        t = s.chain.ttms[i]
        table.append(dict(
            market=s.case.label, days=365*t, old_invalid=int(old[i]),
            sigma0_over_theta=p.sigma0 / p.theta,
            logvol_diffusive_scale=np.hypot(p.beta, p.volvol) * np.sqrt(t),
            cutoff=phi.imag[-1], n_phi=len(phi), max_real_log=r[j], u_peak=phi[j].imag,
            u_first_violation=phi[np.argmax(r > 1e-8)].imag if np.any(r > 1e-8) else np.nan,
            above_one=int((r > 1e-8).sum()),
            above_float_limit=int((r > np.log(np.finfo(float).max)).sum()),
            **{f"term_{k}": z.real for k, z in enumerate(a[j]*terms)},
        ))
    # Independent generator projection, tight tolerances, no package tensor tables.
    # Evaluate the very same frequencies and use terminal values for each maturity.
    z = np.ascontiguousarray(phi[nodes])
    args = (z, 4, p.theta, 0., p.theta, p.kappa1, p.kappa2, p.beta, p.volvol)
    init = np.zeros(5*len(z), complex)
    sol = solve_ivp(
        lambda t, a: local.polynomial_rhs(a, *args), (0., s.chain.ttms[-1]), init,
        method="DOP853",
        rtol=2e-12, atol=2e-15, t_eval=s.chain.ttms,
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    x = p.sigma0 / p.theta - 1
    for i, row in enumerate(table):
        coeff = sol.y[:, i].reshape((-1, 5))[i]
        row["tight_real_log_same_u"] = (coeff.real @ (x**np.arange(5)))
        row["tight_quartic"] = coeff[4].real*x**4
    rng = np.random.default_rng(42)
    errs = []
    for v in np.r_[z, -.5+1j*np.array([0, 10, 100, 400])]:
        a = rng.normal(size=5)+1j*rng.normal(size=5)
        m, lmat, h = afe.func_a_ode_quadratic_terms(
            p.theta, p.kappa1, p.kappa2, p.beta, p.volvol, v, 0j,
            expansion_order=afe.ExpansionOrder.SECOND,
        )
        scale = p.theta**np.arange(5)
        table_rhs = afe.func_rhs(0., a/scale, m, lmat, h)*scale
        proj = local.polynomial_rhs(a, np.array([v]), *args[1:])
        errs.append(np.max(abs(table_rhs-proj)/np.maximum(abs(proj), 1.)))
    assert max(errs) < 1e-11
    for row in table:
        row["rhs_relative_check"] = max(errs)
    np.testing.assert_equal(direct["parameters"]["theta"], p.theta)
    return table

def try_local(s, p, ref, degree, center, cut):
    """Use an independent solver and quadrature, leaving the stock engine unchanged."""
    row = dict(market=s.case.label, degree=degree, center=center, cutoff=cut)
    if cut <= 256:
        from scipy.special import roots_legendre
        x, w = roots_legendre(64)
        edges = [0., 1., 4., 16., 64., cut]
        phi = -.5 + 1j * np.concatenate([
            a + .5*(b-a)*(1+x) for a, b in zip(edges, edges[1:])
        ])
        weights = np.concatenate([.5*(b-a)*w for a, b in zip(edges, edges[1:])])
    else:
        phi, weights = gaussian_grid(64, cut)
    config = local.ExpansionConfig(
        degree=degree, center=center, rtol=2e-10, atol=1e-13, timeout_seconds=30.,
    )
    vs = []
    for t in s.chain.ttms:
        try:
            f, _ = local.solve_transform(p, t, phi, config)
            vs.append(f)
        except (FloatingPointError, TimeoutError, OverflowError) as exc:
            return dict(row, status=str(exc), failed_days=365*t)
    row["max_modulus"] = np.max(np.abs(vs))
    px = prices(s, p, phi, weights, vs)
    m, _ = metrics(s, px, ref)
    passed = row["max_modulus"] <= 1+1e-8 and m["max_gap_pp"] <= .05
    return dict(row, **m, status="pass" if passed else "fail")


class Locals(Enum):
    NODES = 1
    LOCAL = 2


def run_local(local=Locals.NODES):
    """Run diagnostics against the original frozen fixed-speed fits."""
    rows = []
    for label in LABELS:
        s, _, _, direct = inputs(label)
        p = pilot.parameters(s, "LogSV", vector(direct))
        if local is Locals.NODES:
            info = original(s, p, direct)
            rows.extend(info)
            print(pd.DataFrame(info).to_string(index=False), flush=True)
        elif local is Locals.LOCAL:
            cut = 5.6/pilot.fourier_settings(s.chain)["vol_scaler"]
            for center, degree in [
                ("theta", 4), ("theta", 2), ("theta", 6), ("sigma0", 4),
                ("characteristic", 4), ("sigma0", 6), ("characteristic", 6),
            ]:
                bound = cut if center == "theta" else 1600.
                result = try_local(s, p, direct["final"], degree, center, bound)
                print(result, flush=True)
                rows.append(result)
                pd.DataFrame(rows).to_csv(HERE / "local_tests.csv", index=False)
    if local is Locals.NODES:
        pd.DataFrame(rows).to_csv(HERE / "node_diagnostics.csv", index=False)


if __name__ == "__main__":
    run_local(Locals.NODES)
    run_local(Locals.LOCAL)
