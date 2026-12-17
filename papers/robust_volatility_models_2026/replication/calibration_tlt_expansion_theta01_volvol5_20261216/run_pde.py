"""Start the 0.01 / 5 PDE optimiser from the archived or newly fitted expansion."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .run_expansion import (
    BOUNDS, FIELDS, LABELS, MODEL, active_bounds, inputs, metadata, path, pilot,
    reference, vector,
)


def fit(label: str, source: str) -> None:
    """Use the same PDE search, refinement and fine scoring as the original A/B fit."""
    surface, _, archived, direct = inputs(label)
    if source == "saved":
        seed = archived
        seed_path = pilot.fit_path(surface.case, MODEL)
    else:
        seed_path = path(label, "expansion_fit")
        seed = pilot.read(seed_path)
        np.testing.assert_equal(seed["bounds"], direct["bounds"])
    if seed["input_hashes"] != surface.hashes or seed["physical"] != surface.hist:
        raise ValueError(f"Stale expansion record for {label}")
    x0 = vector(seed)
    if np.any((x0 < BOUNDS[0]) | (x0 > BOUNDS[1])):
        raise ValueError(f"Expansion seed outside bounds for {label}")
    for k in ("kappa1", "kappa2"):
        np.testing.assert_equal(seed["parameters"][k], surface.hist[k])
    np.testing.assert_equal(seed["pde"]["grid"], direct["final"]["grid"])
    record = metadata(label)
    record.update(
        source=source,
        seed_sha256=pilot.digest(seed_path),
        seed_parameters=seed["parameters"],
        seed_expansion_pp=seed["final"]["rmse_pp"],
        seed_fine_pde_pp=seed["pde"]["rmse_pp"],
        solver=reference.SOLVER,
        pricer=direct["pricer"],
        status="optimising",
    )
    destination = path(label, "pde_from_" + source)
    pilot.write(destination, record)
    run = reference.optimize(label, "expansion_" + source, x0)
    record.update(
        coarse=run,
        status="refining",
    )
    pilot.write(destination, record)
    refinement = reference.optimize(label, "refine", run["x"])
    x = refinement["x"]
    record.update(
        refinement=refinement,
        parameters=refinement["parameters"],
        active_bounds=active_bounds(x),
        runtime_seconds=run["seconds"] + refinement["seconds"],
        status="validating",
    )
    pilot.write(destination, record)
    medium = reference.evaluate(surface, x, reference.MEDIUM)
    final = reference.evaluate(surface, x, pilot.GRID)
    np.testing.assert_allclose(
        medium["rmse_pp"], refinement["rmse_pp"],
        rtol=0,
        atol=1e-10,
    )
    base = vector(direct)
    iv = pilot.flat(final["ivols"])
    err = 100 * (iv - pilot.flat(direct["final"]["ivols"]))
    shift = final["rmse_pp"] - direct["final"]["rmse_pp"]
    rel = abs(x - base) / np.maximum(abs(base), np.finfo(float).eps)
    record.update(
        medium=medium,
        final=final,
        rmse_vs_direct_pp=shift,
        rmse_vs_repriced_seed_pp=final["rmse_pp"] - seed["pde"]["rmse_pp"],
        max_abs_iv_vs_direct_pp=np.max(abs(err)),
        max_abs_iv_medium_fine_pp=100 * np.max(abs(iv - pilot.flat(medium["ivols"]))),
        relative_distance_to_direct=dict(zip(FIELDS, rel, strict=True)),
        agrees_with_direct=bool(abs(shift) <= .002 and max(rel) <= .01),
        status="completed" if run["success"] and refinement["success"] else "check convergence",
    )
    pilot.write(destination, record)
    print(label, source, "PDE final", final["rmse_pp"], "change vs A/B", shift, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=LABELS)
    parser.add_argument(
        "--source",
        choices=("saved", "matched"),
        required=True,
    )
    args = parser.parse_args()
    labels = [args.snapshot] if args.snapshot else list(LABELS)
    checks = pilot.validated_checks()
    for label in labels:
        if not checks["K3"][label]["passed"]:
            raise ArithmeticError(f"PDE regression failed for {label}")
        if inputs(label)[-1]["environment"] != checks["environment"]:
            raise ValueError("Check the benchmark revision and environment")
    with ProcessPoolExecutor(max_workers=len(labels)) as pool:
        jobs = [pool.submit(fit, label, args.source) for label in labels]
        for job in as_completed(jobs):
            job.result()


if __name__ == "__main__":
    main()
