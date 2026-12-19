"""Check the start-policy effect on the five previously reused July SPX fits."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum, auto

from ..calibration_panel_20261217 import design, select, study
from ..one_factor_sv import study as core
from .calibrate import HERE, inputs, run_one


class Locals(Enum):
    CONTROL = auto()


def run_local(local: Locals = Locals.CONTROL) -> None:
    """Hold the Oxford-Man history fixed and apply the current panel starts."""
    if local != Locals.CONTROL:
        raise ValueError(local)
    _, baseline, hashes = inputs()
    old = baseline["fits"]
    case = study.cases()["SPXW"]
    keys = [k for k, r in old.items() if r["market"] == "SPXW" and r["reused"]]
    core.require(len(keys) == 5, "Previously reused SPX fits")
    env = study.environment()
    core.require(set(env["threads"].values()) == {"1"}, "Set library thread counts to one")
    data = dict(environment=env, fingerprint=hashes, fits={}, reference={})
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(run_one, k, case, old[k]): k for k in keys}
        for task in as_completed(jobs):
            key = jobs[task]
            r = task.result()
            core.require(r["status"] == "validated" and r["physical"] == old[key]["physical"], key)
            data["fits"][key] = r
            print(key, r["rmse_pp"], r["rmse_pp"]-old[key]["rmse_pp"], flush=True)
    select.annotate(data)
    design.write_json(HERE / "july_control.json", data)


if __name__ == "__main__":
    run_local()
