"""Repeat the two original fine-grid Monte Carlo checks on each flagged fit."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum
from dataclasses import replace
import pandas as pd

if __package__:
    from .revalidate import BASE, HERE, SIM, core, design, mc
else:
    from revalidate import BASE, HERE, SIM, core, design, mc

OUT = HERE / "monte_carlo"


def repeat(key, seed, fit):
    file = OUT / (key.replace("/", "_") + f"_{seed}.csv")
    if not file.exists():
        settings = replace(SIM, refinement=SIM.refinement + 2, seed=seed)
        row, q = mc.compare(design.HERE, fit, settings, reprice=False)
        q.to_csv(file, index=False)
    q = pd.read_csv(file, float_precision="round_trip")
    assert len(q) == fit["quotes"] and (q.cheb_price == fit["prices"]).all()
    return dict(
        key=key,
        seed=seed,
        contracts=len(q),
        outside=int(q.outside_3se.sum()),
        max_abs_z=(q.error.abs() / q.mc_se).max(),
    )


class Locals(Enum):
    REFINE = "refine"


def run_local(local=Locals.REFINE):
    if local != Locals.REFINE:
        raise ValueError(local)
    OUT.mkdir(exist_ok=True)
    fits = core.read(BASE / "fits.json")["fits"]
    keys = [
        k
        for k in fits
        if core.read(HERE / "validation" / (k.replace("/", "_") + ".json"))["row"]["outside_3se"]
    ]
    print(keys, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [
            pool.submit(repeat, key, seed, fits[key])
            for key in keys
            for seed in [SIM.seed, SIM.seed + 1]
        ]
        for task in as_completed(jobs):
            rows.append(task.result())
            print(rows[-1], flush=True)
    pd.DataFrame(rows).sort_values(["key", "seed"]).to_csv(OUT / "reruns.csv", index=False)


if __name__ == "__main__":
    run_local()
