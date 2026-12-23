"""Plot the transform bound and the sensitivity to the choice of basis."""
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stochvolmodels.pricers.logsv_pricer import _chain_transforms
from papers.logsv_model_with_quadratic_drift_ijtaf_2023.replication.verification.logvol_pde import (
    logvol_transform,
)
from .diagnose import HERE, pilot
from .spectral import transform
from .stress import LABELS, load, vector


def trace(label):
    """Compare the actual installed expansion with the PDE at the same nodes."""
    s, direct = load(label)
    p = pilot.parameters(s, "LogSV", vector(direct))
    u = np.arange(0., 100.01, .5)
    phi = -.5 + 1j*u
    zeros = np.zeros_like(phi)
    gs = list(_chain_transforms(p, s.chain.ttms, phi, zeros, zeros))
    t = s.chain.ttms[-1]
    ref = logvol_transform(p, t, phi, pilot.GRID)
    f, _ = transform(p, [t], phi, 80, 4.)
    return pd.DataFrame(dict(
        market=label, days=t*365, u=u, original=gs[-1].real,
        spectral=np.log(abs(f[0])), reference=np.log(abs(ref)),
        abs_transform_gap=abs(ref-f[0]),
    ))


class Locals(Enum):
    TRACE = 1


def run_local(local: Locals = Locals.TRACE):
    """Save the frequency trace and build a two-panel figure."""
    if local != Locals.TRACE:
        raise ValueError(local)
    df = pd.concat([trace(label) for label in LABELS], ignore_index=True)
    df.to_csv(HERE / "transform_trace.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (label, g) in zip(axes, df.groupby("market"), strict=True):
        ax.set_title(f"{label}   ·   {g.days.iloc[0]:.0f} days", loc="left", fontsize=11)
        ax.plot(g.u, g.original, lw=1.7, color="#bf5923", label="Original quartic")
        ax.plot(g.u, g.spectral, lw=2.3, color="#137091", label="Log-volatility Chebyshev")
        ax.scatter(g.u.iloc[::10], g.reference.iloc[::10], s=20, facecolors="white",
                   edgecolors="#182d4f", zorder=4, label="Finite-difference PDE")
        ax.set_xlim(0, 100)
        if label == "TLT+":
            ax.set_yscale("symlog", linthresh=1., linscale=1.)
            ax.set_ylim(-12, 1e6)
            ax.set_yticks([-10, -1, 0, 1, 10, 100, 1000, 1e4, 1e5, 1e6],
                          ["−10", "−1", "0", "1", "10", "100", "1k", "10k", "100k", "1M"])
            ax.set_ylabel("Log modulus (symmetric log scale)")
        else:
            ax.set_ylim(-3, 11)
            ax.set_ylabel("Log modulus")
        ax.axhspan(0., ax.get_ylim()[1], color="#fff2e6", zorder=-2)
        ax.axhline(0, lw=.8, color="#815a46", zorder=-1)
        ax.grid(axis="y", color="#857a6b", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Fourier frequency u")
        ax.text(.035, .91, "Above the bound", color="#98431b", fontsize=9,
                transform=ax.transAxes)
    fig.suptitle("The log modulus must stay at or below zero on the Lewis contour",
                 fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=3, fontsize=9,
               loc="outside lower center", frameon=False)
    fig.savefig(HERE / "transform_bound.png", dpi=180)
    plt.close(fig)
    print(df.groupby("market").abs_transform_gap.max())


if __name__ == '__main__':
    run_local(local=Locals.TRACE)

