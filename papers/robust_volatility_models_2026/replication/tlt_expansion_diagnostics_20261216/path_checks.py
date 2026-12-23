"""Additional independent PDE points on the segment between the two solutions."""
from concurrent.futures import ProcessPoolExecutor
from enum import Enum

import numpy as np

from .diagnose import HERE, LAST
from .stress import LABELS, load, pilot, reference, vector


def segment(label, percent):
    """Interpolate from the PDE fit towards the earlier fitted expansion parameters."""
    s, direct = load(label)
    other = pilot.read(LAST / f"{s.case.stem}_expansion_fit.json")
    assert other["physical"] == s.hist and other["input_hashes"] == s.hashes
    x = vector(direct) + (percent/100)*(vector(other) - vector(direct))
    return s, x, HERE / f"{s.case.stem}_path_{percent}.json"


def one(job):
    """Apply the original fine-grid reference without changing the fit."""
    label, pc = job
    s, x, output = segment(label, pc)
    ref = reference.evaluate(s, x, pilot.GRID)
    pilot.write(output, dict(
        snapshot=label, fraction=pc/100, x=x,
        physical=s.hist, input_hashes=s.hashes, final=ref,
    ))
    print(label, pc, ref["rmse_pp"], flush=True)


def checks(label):
    """Validate all inputs on readback."""
    for pc in (25, 50, 75):
        s, x, output = segment(label, pc)
        data = pilot.read(output)
        assert data["physical"] == s.hist and data["input_hashes"] == s.hashes
        np.testing.assert_equal(data["x"], x)
        yield f"path_{pc}", x, data["final"]


class Locals(Enum):
    PATH = 1


def run_local(local: Locals = Locals.PATH):
    """Generate a separate check set before assessing the degree rule."""
    if local is Locals.PATH:
        jobs = [(label, pc) for label in LABELS for pc in (25, 50, 75)]
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(one, jobs))


if __name__ == '__main__':
    run_local(local=Locals.PATH)

