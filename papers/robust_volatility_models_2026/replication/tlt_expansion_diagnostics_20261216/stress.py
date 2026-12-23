"""Independent finite-difference references with fixed historical speeds."""
from concurrent.futures import ProcessPoolExecutor
from enum import Enum
from functools import lru_cache

import numpy as np

from ..calibration_tlt_expansion_theta01_volvol5_20261216.run_expansion import (
    BOUNDS, FIELDS, LABELS, inputs, pilot, reference, vector,
)
from .diagnose import HERE


def changes(base):
    """One-coordinate changes and a combined high-volatility case within the box."""
    s, _, b, v = base
    return {
        "sigma_down": {"sigma0": .9*s},
        "sigma_up": {"sigma0": 1.1*s},
        "theta_025": {"theta": .025},
        "beta_down": {"beta": b-.2},
        "beta_up": {"beta": b+.2},
        "volvol_down": {"volvol": v-.5},
        "volvol_up": {"volvol": v+.5},
        "volvol_cap": {"volvol": 5.},
        "combined": {"sigma0": 1.1*s, "beta": b+np.sign(b)*.2, "volvol": 5.},
    }


@lru_cache(maxsize=2)
def load(label):
    """Use immutable calibration inputs for all stress points."""
    s, _, _, direct = inputs(label)
    return s, direct


def target(label, name):
    """Return the original quotes, perturbed vector and reference filename."""
    s, fit = load(label)
    x = vector(fit)
    for k, value in changes(x)[name].items():
        x[FIELDS.index(k)] = value
    assert np.all(x >= BOUNDS[0]) and np.all(x <= BOUNDS[1])
    return s, x, HERE / f"{s.case.stem}_pde_{name}.json"


def one(job):
    """Value a whole chain on the exact same fine PDE grid as the original study."""
    label, name = job
    s, x, output = target(label, name)
    ref = reference.evaluate(s, x, pilot.GRID)
    pilot.write(output, dict(
        snapshot=label, name=name, parameters=dict(zip(FIELDS, x, strict=True)),
        physical=s.hist, input_hashes=s.hashes, final=ref,
    ))
    print(label, name, ref["rmse_pp"], ref["seconds"], flush=True)


class Locals(Enum):
    STRESS = 1


def run_local(local: Locals = Locals.STRESS):
    """Revalue the neighbourhood without calibrating against it."""
    if local is Locals.STRESS:
        cases = [(label, name) for label in LABELS for name in changes(vector(load(label)[1]))]
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(pool.map(one, cases))


if __name__ == '__main__':
    run_local(local=Locals.STRESS)

