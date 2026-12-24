"""Compare unchanged numerical tests on one hosted VM and one locked installation.

Run the complete control and the existing split selectors in both orders with
separate caches. Preserve per-ID pytest, coverage and hardware evidence. The
last experiment changes only OpenBLAS threads on the complete unsplit selection.
It cannot override the strict comparison of the original and split selections.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import ctypes
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import ci_profiles


class Locals(Enum):
    COMPARE = "compare"


def store(path: Path, item: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(item, stream, indent=2)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def blas(package: str, module: str) -> dict:
    """Read the wheel's actual OpenBLAS runtime, including ILP64 and LP64 variants."""
    location = Path(module).resolve().parents[1] / (package + ".libs")
    (path,) = [p for p in location.glob("*openblas*") if p.suffix == ".dll" or ".so" in p.name]
    dll = ctypes.CDLL(str(path))
    for prefix in ("scipy_openblas_", "openblas_"):
        for suffix in ("", "64_", "_64_"):
            if not hasattr(dll, prefix + "get_corename" + suffix):
                continue
            core = getattr(dll, prefix + "get_corename" + suffix)
            config = getattr(dll, prefix + "get_config" + suffix)
            core.restype = config.restype = ctypes.c_char_p
            count = getattr(dll, prefix + "get_num_threads" + suffix)
            return dict(
                kernel=core().decode(),
                config=config().decode(),
                threads=count(),
                binary=path.name,
                sha256=digest(path),
            )
    raise RuntimeError(f"Cannot identify loaded BLAS for {package}")


def model_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return next(
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )


def runtime() -> dict:
    """Only capture numerical metadata and a hashed machine ID. Never dump the environment."""
    from llvmlite import binding
    import numba
    import numpy as np
    import scipy.linalg

    return dict(
        cpu=model_name(),
        cpus=os.cpu_count(),
        machine=platform.machine(),
        host=hashlib.sha256(socket.gethostname().encode()).hexdigest(),
        image=os.getenv("ImageVersion"),
        os=platform.system(),
        python=platform.python_version(),
        llvm=binding.get_host_cpu_name(),
        features=sorted(k for k, v in binding.get_host_cpu_features().items() if v),
        numpy_dispatch=sorted(
            k for k, v in np._core._multiarray_umath.__cpu_features__.items() if v
        ),
        numba_threads=numba.get_num_threads(),
        settings={
            k: os.getenv(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "PYTHONHASHSEED",
                "OPENBLAS_CORETYPE",
                "NPY_DISABLE_CPU_FEATURES",
            )
        },
        svml=bool(numba.config.USING_SVML),
        blas={"numpy": blas("numpy", np.__file__), "scipy": blas("scipy", scipy.__file__)},
    )


def pytest_sessionfinish() -> None:
    """Inspect the libraries in the worker after test execution, outside collection."""
    ids = Path(os.environ["SVM_SOURCE_IDS"])
    store(ids.with_name(ids.stem + "-runtime.json"), runtime())


def inputs() -> dict:
    """Fingerprint the actual numerical inputs and installed distributions before and after."""
    paths = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--",
            "src",
            "validation",
            "examples",
            "scripts",
            "pyproject.toml",
            "uv.lock",
        ]
    )
    files = {name: digest(Path(name)) for name in paths.decode().split("\0") if name}
    return dict(
        files=files,
        packages=ci_profiles.installed(),
        uv=subprocess.check_output(["uv", "--version"], text=True).strip(),
        revision=os.environ["GITHUB_SHA"],
        run=os.environ["GITHUB_RUN_ID"],
        attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        profile=os.environ["SVM_PROFILE"],
    )


def verify_selection(ids: list[str], parts: dict[str, list[str]], *, slow: bool) -> None:
    import ci_partition
    import ci_source

    if not slow:
        ci_source.verify_ids(ids, parts)
        return
    expected = {
        g: [node for node in ids if ci_partition.owner(node) == g] for g in ci_partition.GROUPS
    }
    if not all(expected.values()) or len(set(ids)) != len(ids) or parts != expected:
        raise ValueError("Missing, duplicate or reordered regression cases")


def compare(first: dict, other: dict, *, split: bool, probe: bool = False) -> list[str]:
    """Require exact agreement. Only the separate sensitivity probe records unequal properties."""
    expected = deepcopy(first["runtime"])
    if probe:
        for lib in expected["blas"].values():
            lib["threads"] = 4
    if expected != other["runtime"]:
        raise ValueError("Measured runtimes differ")
    for key in ("ids", "skips", "coverage"):
        if first[key] != other[key]:
            raise ValueError(f"Different {key}")
    ci_profiles.compare_warnings(first["warnings"], other["warnings"], split)
    before, after = first["results"], other["results"]
    if set(first["ids"]) != before.keys() or before.keys() != after.keys():
        raise ValueError("Incomplete results")
    changed = []
    for node in first["ids"]:
        a, b = before[node], after[node]
        if a == b:
            continue
        if (
            not probe
            or {**a, "properties": b["properties"]} != b
            or [k for k, _ in a["properties"]] != [k for k, _ in b["properties"]]
        ):
            raise ValueError(f"Different outcome or numerical record for {node}")
        changed.append(node)
    return changed


def read_worker(folder: Path, group: str, threads: int) -> dict:
    import ci_source

    read = ci_profiles.read_json
    ids = read(folder / f"{group}.json")
    info = read(folder / f"{group}-runtime.json")
    report = read(folder / f"{group}-report.json")
    if (
        set(info["blas"]) != {"numpy", "scipy"}
        or info["numba_threads"] != 1
        or any(lib["threads"] != threads for lib in info["blas"].values())
    ):
        raise ValueError(f"Unexpected thread counts for {group}: {info['blas']}")
    if any(
        report[key] != os.environ[var]
        for key, var in [
            ("revision", "GITHUB_SHA"),
            ("run", "GITHUB_RUN_ID"),
            ("attempt", "GITHUB_RUN_ATTEMPT"),
        ]
    ):
        raise ValueError(f"Wrong run for {group}")
    rows = report["results"]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or list(rows) != ids
        or any("teardown" not in row or "properties" not in row for row in rows.values())
    ):
        raise ValueError(f"Incomplete {group} report")
    ci_source.check_xml(folder / f"{group}.xml", len(ids))
    return dict(
        ids=ids,
        runtime=info,
        results=rows,
        skips=report["collection_skips"],
        warnings=report["warnings"],
        coverage=None,
    )


def worker(
    folder: Path,
    work: Path,
    group: str,
    selection: list[str],
    *,
    threads: int = 1,
    coverage: bool = False,
) -> None:
    """Use the same reporting plugin, filters and fresh cache directories in each process."""
    work.mkdir(parents=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=str(threads),
        SVM_SOURCE_IDS=str(folder / f"{group}.json"),
        TEMP=str(work),
        TMP=str(work),
        TMPDIR=str(work),
        NUMBA_CACHE_DIR=str(work / "numba"),
        MPLCONFIGDIR=str(work / "mpl"),
        COVERAGE_FILE=str(work / ".coverage"),
    )
    cmd = [sys.executable, "-m"]
    if coverage:
        cmd += ["coverage", "run", "--source=stochvolmodels", "-m"]
    cmd += [
        "pytest",
        "-p",
        "ci_source",
        *selection,
        "--durations=30",
        "-o",
        "junit_family=xunit1",
        "-o",
        f"cache_dir={work}/pytest",
        f"--junitxml={folder}/{group}.xml",
    ]
    start = time.monotonic()
    result = subprocess.run(cmd, env=env)
    store(
        folder / f"{group}-time.json",
        dict(seconds=time.monotonic() - start, exit=result.returncode),
    )
    result.check_returncode()
    if coverage:
        subprocess.run(
            [sys.executable, "-m", "coverage", "json", "-o", folder / "coverage.json"],
            env=env,
            check=True,
        )


def execute(
    folder: Path,
    *,
    slow: bool,
    split: bool,
    coverage: bool,
    expected: list[str] | None,
    threads: int = 1,
) -> dict:
    """Run each selection from the checkout root. Isolate scratch space between orders."""
    import ci_partition
    import ci_source

    if split and threads != 1:
        raise ValueError("The thread probe requires the complete control")
    groups = ci_partition.GROUPS if slow else ci_source.GROUPS
    report = folder / "coverage.json" if coverage else None
    with TemporaryDirectory() as tmp:
        cache = Path(tmp)
        if split and not slow:
            ci_source.run_split(folder, cache, report)
        else:
            folder.mkdir()
            selection = (
                [
                    "-m",
                    "slow",
                    "--ignore=" + ci_source.DOCS,
                    "-k",
                    "not test_bitcoin_calibration_cost_comparison",
                ]
                if slow
                else ci_source.selection("control")
            )
            if split:

                def part(name: str) -> None:
                    worker(
                        folder,
                        cache / name,
                        name,
                        [*selection, "-p", "ci_partition", "--svm-group=" + name],
                    )

                with ThreadPoolExecutor(max_workers=len(groups)) as pool:
                    list(pool.map(part, groups))
            else:
                worker(folder, cache / "all", "all", selection, threads=threads, coverage=coverage)

    if split:
        parts = {g: read_worker(folder, g, 1) for g in groups}
        if not expected:
            raise ValueError("Missing unsplit control")
        verify_selection(expected, {g: row["ids"] for g, row in parts.items()}, slow=slow)
        if not slow and ci_profiles.read_json(folder / "control.json") != expected:
            raise ValueError("Collection inventory changed")
        data = next(iter(parts.values()))
        if any(p["runtime"] != data["runtime"] for p in parts.values()):
            raise ValueError("Split worker runtimes differ")
        skipped = {}
        for p in parts.values():
            for name, reason in p["skips"].items():
                if skipped.setdefault(name, reason) != reason:
                    raise ValueError(f"Conflicting skip for {name}")
        data = dict(
            ids=expected,
            runtime=data["runtime"],
            skips=skipped,
            coverage=None,
            results={k: v for p in parts.values() for k, v in p["results"].items()},
            warnings=[w for p in parts.values() for w in p["warnings"]],
        )
    else:
        data = read_worker(folder, "all", threads)
    if report:
        subprocess.run([sys.executable, "scripts/check_coverage_scopes.py", report], check=True)
        data["coverage"] = {
            k: [sorted(v[f]) for f in ("executed_lines", "missing_lines", "excluded_lines")]
            for k, v in ci_profiles.read_json(report)["files"].items()
        }
    return data


def run_local(local: Locals) -> None:
    if local is not Locals.COMPARE:
        raise ValueError(local)
    output = Path(os.environ["RUNNER_TEMP"]).resolve() / "svm-paired"
    output.mkdir()
    initial = inputs()
    store(output / "inputs.json", initial)
    profile = initial["profile"]
    slow = profile == "windows-regressions"
    if profile not in ("windows-source", "linux-source", "windows-regressions"):
        raise ValueError(profile)
    os.environ.update(
        PYTHONPATH=str(Path(__file__).resolve().parent),
        PYTEST_ADDOPTS="-p ci_numerics",
        # Repeated imports must report the same compile-time warnings as the first pass.
        PYTHONDONTWRITEBYTECODE="1",
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    first = None
    elapsed = {}
    failures = {}
    for label in ("control-1", "split-1", "split-2", "control-2"):
        start = time.monotonic()
        split = label.startswith("split")
        data = execute(
            output / label,
            slow=slow,
            split=split,
            coverage=profile == "linux-source",
            expected=first["ids"] if first else None,
        )
        elapsed[label] = time.monotonic() - start
        if first is None:
            first = data
            print(json.dumps(first["runtime"]), flush=True)
        else:
            try:
                compare(first, data, split=split and not slow)
            except ValueError as exc:
                # Retain both orders even on drift. The job fails after writing the summary.
                failures[label] = str(exc)
                print(label, exc, flush=True)
        print(f"{label}: {len(data['ids'])} cases in {elapsed[label]:.2f}s", flush=True)
    selected = [k for k, v in first["results"].items() if v["properties"]]
    if not selected:
        raise ValueError("Missing numerical properties")
    # Filtering to property-bearing IDs can change compilation and import order.
    # Reuse the complete control as baseline and vary only the OpenBLAS thread count.
    start = time.monotonic()
    four = execute(
        output / "four-threads",
        slow=slow,
        split=False,
        coverage=profile == "linux-source",
        expected=first["ids"],
        threads=4,
    )
    elapsed["four-threads"] = time.monotonic() - start
    changed = compare(first, four, split=False, probe=True)
    if inputs() != initial:
        raise ValueError("Numerical inputs or installed dependencies changed")
    summary = dict(
        profile=profile,
        elapsed=elapsed,
        selected=len(first["ids"]),
        property_ids=selected,
        properties=sum(len(v["properties"]) for v in first["results"].values()),
        changed_with_blas_threads=changed,
        failures=failures,
    )
    store(output / "comparison.json", summary)
    print(json.dumps(summary), flush=True)
    if failures:
        raise ValueError(f"Comparison failed: {failures}")


if __name__ == "__main__":
    run_local(local=Locals.COMPARE)
