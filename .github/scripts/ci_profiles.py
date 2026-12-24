"""Select Linux CI profiles and report the installed environments for SVM.

Required checks and standalone CI share one source matrix. Daily runs retain the
original live lanes and the locked 3.12 research lane. The weekly backstop adds
the three locked versions too. No prior run or uploaded artifact can skip a job.
Live and lowest-direct resolution may update uv.lock only during the sync.
Measure each dependency floor separately. A standalone research pilot can split
the non-slow selection after a single install and root-import check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from xml.etree import ElementTree as ET


FLOOR = Path("floor-timings")
DAILY = "37 3 * * 1-6"
SUPPORTED = ("3.11", "3.12", "3.13", "3.14")
UPGRADE = ("3.11", "3.13", "3.14")


def append(variable: str, message: str) -> None:
    with Path(os.environ[variable]).open("a", encoding="utf-8") as stream:
        print(message, file=stream)


def plan(event: str, payload: dict, inputs: dict) -> None:
    """Validate typed inputs and emit only fixed matrix entries for GitHub Actions."""
    scheduled = event == "schedule"
    daily = scheduled and payload.get("schedule") == DAILY
    locked = scheduled or inputs["locked_verification"]
    live = scheduled or inputs["live_dependencies"]
    floors = scheduled or inputs["lowest_direct"]
    split = inputs.get("split_research_floor", False)
    if not all(type(flag) is bool for flag in (locked, live, floors, split)):
        raise ValueError("Expected boolean CI profile inputs")
    if split and (event != "workflow_dispatch" or not floors):
        raise ValueError("The research floor pilot requires a manual floor run")
    if not (locked or live or floors):
        raise ValueError("Select at least one CI profile")
    if not locked and any(
        inputs.get(key)
        for key in ("macos_quickstart", "split_windows_regressions", "split_source_tests")
    ):
        raise ValueError("Quickstart and split pilots require locked verification")
    if event == "pull_request" and (not locked or live or floors):
        raise ValueError("Pull requests require the locked matrix without live or floor jobs")

    # Only the known daily cron uses the historical mix. Unknown schedules run everything.
    versions = ("3.12",) if daily else SUPPORTED
    rows = []
    if locked:
        rows.extend({"python-version": version, "profile": "locked"} for version in versions)
    if live:
        rows.extend({"python-version": version, "profile": "live"} for version in UPGRADE)
    if rows:
        append("GITHUB_OUTPUT", "sources=" + json.dumps({"include": rows}))

    selected = [f"{row['profile']} {row['python-version']}" for row in rows]
    if locked:
        selected += ["locked platform and numerical checks", "fresh pip wheel"]
    if floors:
        pilot = " (split)" if split else ""
        selected += ["lowest-direct 3.11 core", "lowest-direct 3.11 research" + pilot]
    mode = "daily" if daily else "full backstop" if scheduled else event
    append(
        "GITHUB_STEP_SUMMARY",
        f"### CI profiles ({mode})\n\n"
        + "\n".join(f"- {item}" for item in selected)
        + "\n\nPrior evidence reuse disabled (maximum age 0 h). All selected jobs execute.",
    )


def resolve(args: list[str]) -> None:
    """Run a disposable compatibility install and restore the input lock even on failure."""
    target = Path(os.environ["UV_PROJECT_ENVIRONMENT"]).resolve()
    if Path(os.environ["RUNNER_TEMP"]).resolve() != target.parent:
        raise ValueError("Compatibility installs require a disposable runner environment")
    lock = Path("uv.lock")
    original = lock.read_bytes()
    try:
        subprocess.run(["uv", "sync", "--group", "test", *args], check=True)
    finally:
        if not lock.exists() or lock.read_bytes() != original:
            lock.write_bytes(original)


def timed(name: str, operation: Callable[[], None]) -> None:
    """Keep elapsed time on failure and refuse to overwrite an earlier attempt."""
    with (FLOOR / f"{name}.json").open("x", encoding="utf-8") as stream:
        stamp = datetime.now(timezone.utc).isoformat()
        start = time.monotonic()
        passed = False
        try:
            operation()
            passed = True
        finally:
            elapsed = time.monotonic() - start
            json.dump(dict(start=stamp, seconds=elapsed, passed=passed), stream)
            print(f"{name} took {elapsed:.2f}s", flush=True)


def installed() -> list[str]:
    """Use distribution names and versions only. Exclude installation paths and URLs."""
    packages = sorted(f"{d.name}=={d.version}" for d in metadata.distributions())
    if not packages or any(not re.fullmatch(r"[\w.-]+==[\w.+!-]+", p) for p in packages):
        raise ValueError("Invalid dependency name or version")
    return packages


def check_extras(profile: str, packages: list[str]) -> None:
    research = {"mpmath", "option-chain-analytics", "qis"}
    expected = {"lowest-direct-core": set(), "lowest-direct-research": research}
    names = {re.sub(r"[-_.]+", "-", p.split("==")[0]).lower() for p in packages}
    if names & research != expected.get(profile):
        raise ValueError(f"Unexpected research dependencies for {profile}: {names & research}")


def write_environment(profile: str, packages: list[str], installer: str, lock: str) -> None:
    check_extras(profile, packages)
    data = dict(
        profile=profile,
        packages=packages,
        installer=installer,
        lock=lock,
        python=platform.python_version(),
        system=platform.system(),
        arch=platform.machine(),
        image=os.getenv("ImageVersion"),
        cpus=os.cpu_count(),
        numerical_threads=1,
        event=os.getenv("GITHUB_EVENT_NAME"),
        sha=os.environ["GITHUB_SHA"],
        run=os.environ["GITHUB_RUN_ID"],
        attempt=os.environ["GITHUB_RUN_ATTEMPT"],
    )
    with (FLOOR / "environment.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def junit_seconds(elements: Iterable[ET.Element]) -> float:
    """Reproduce the Python 3.11 runner's addition order when reading its artifacts."""
    total = 0.0
    for element in elements:
        total += float(element.attrib["time"])
    return total


def floor_results(folder: Path, split: bool) -> tuple[dict, dict]:
    """Validate each group and count documentation seconds using the exact JUnit module."""
    import ci_source

    env = read_json(folder / "environment.json")
    identity = ":".join(env[k] for k in ("sha", "run", "attempt"))
    tests = folder / "tests"
    phases = {}
    for phase in ("resolution", "probe", "pytest"):
        timing = read_json(folder / f"{phase}.json")
        if not timing["passed"]:
            raise ValueError(f"Failed floor {phase}")
        phases[phase] = timing["seconds"]
    names = ("control", *ci_source.GROUPS) if split else ("all",)
    selection = {}
    results = {}
    skips = {}
    warnings = []
    groups = {}
    docs_count = 0
    suite_seconds = docs_seconds = 0.0
    for group in names:
        timing = read_json(tests / f"{group}-time.json")
        if timing["revision"] != identity or timing["exit"] != 0:
            raise ValueError(f"Stale or failed {group} evidence")
        report = read_json(tests / f"{group}-report.json")
        ids = json.loads((tests / f"{group}.json").read_text(encoding="utf-8"))
        selection[group] = ids
        groups[group] = dict(
            seconds=timing["seconds"],
            collection=report["collection_seconds"],
            tests=report["test_seconds"],
            count=len(ids),
        )
        if group == "control":
            continue
        if list(report["results"]) != ids or any(
            "teardown" not in v for v in report["results"].values()
        ):
            raise ValueError(f"Incomplete results for {group}")
        results.update(report["results"])
        for node, reason in report["collection_skips"].items():
            if skips.setdefault(node, reason) != reason:
                raise ValueError(f"Conflicting collection skips for {node}")
        warnings.extend(report["warnings"])
        xml = tests / f"{group}.xml"
        ci_source.check_xml(xml, len(ids))
        suites = ET.parse(xml)
        suite_seconds += junit_seconds(suites.iter("testsuite"))
        docs = [
            c
            for c in suites.iter("testcase")
            if c.get("file", "").replace("\\", "/") == ci_source.DOCS
        ]
        docs_count += len(docs)
        docs_seconds += junit_seconds(docs)
    control = selection.pop("control" if split else "all")
    if split:
        ci_source.verify_ids(control, selection)
        if skips != read_json(tests / "control-report.json")["collection_skips"]:
            raise ValueError("Collection skips differ from the control")
    expected = sum(node.partition("::")[0] == ci_source.DOCS for node in control)
    if not 0 < expected == docs_count < len(control) or suite_seconds <= 0:
        raise ValueError("Missing documentation or source results")
    summary = dict(
        split=split,
        groups=groups,
        phases=phases,
        selected=len(control),
        docs_count=docs_count,
        docs_seconds=docs_seconds,
        suite_seconds=suite_seconds,
        docs_share=docs_seconds / suite_seconds,
    )
    return summary, dict(ids=control, results=results, skips=skips, warnings=sorted(warnings))


def compare_warnings(control: list, candidate: list, split: bool) -> None:
    """Preserve per-ID warnings and report repeated compiler or plotting initialization."""
    from ci_source import DOCS

    previous = Counter(map(tuple, control))
    current = Counter(map(tuple, candidate))
    extra = current - previous
    if previous - current or (extra and not split):
        raise ValueError("Floor warnings differ")
    # Compiling the same Numba code again in source or initializing matplotlib
    # again in docs may repeat warnings emitted once by the unsplit interpreter.
    repeats = Counter()
    for node, category, message in control:
        if category == "NumbaPendingDeprecationWarning" and node.startswith(DOCS + "::"):
            repeats["source", category, message] += 1
        elif category == "PyparsingDeprecationWarning" and not node:
            repeats["docs", category, message] += 1
    for (node, category, message), count in extra.items():
        group = "docs" if node.startswith(DOCS + "::") else "source"
        key = (group, category, message)
        if not node or repeats[key] < count:
            raise ValueError(f"Floor warnings differ at {node}")
        repeats[key] -= count
        print(f"{node} repeated {count} {category} warning(s): {message}")


def compare_floors(before: Path, after: Path) -> None:
    """Compare downloaded runs only within the same profile, revision and resolved stack."""

    left, right = (read_json(folder / "environment.json") for folder in (before, after))
    if (left["run"], left["attempt"]) == (right["run"], right["attempt"]):
        raise ValueError("Repeated floor evidence")
    check_extras(left["profile"], left["packages"])
    if {**right, "run": left["run"], "attempt": left["attempt"]} != left:
        raise ValueError("Floor environments differ")

    def evidence(folder: Path, split: bool) -> dict:
        summary, results = floor_results(folder, split)
        if summary != read_json(folder / "summary.json"):
            raise ValueError("Inconsistent timing evidence")
        return results

    control = evidence(before, False)
    split = left["profile"] == "lowest-direct-research"
    candidate = evidence(after, split)
    compare_warnings(control.pop("warnings"), candidate.pop("warnings"), split)
    for key in control:
        if control[key] != candidate[key]:
            raise ValueError(f"Floor {key} differ")


def run_floor(flag: str) -> None:
    """Use the recorded environment for every pytest process. Never install here."""
    import ci_source

    env = read_json(FLOOR / "environment.json")
    split = flag == "true"
    if flag not in ("true", "false") or (split and env["profile"] != "lowest-direct-research"):
        raise ValueError("Invalid research floor selection")
    for phase in ("resolution", "probe"):
        if not read_json(FLOOR / f"{phase}.json")["passed"]:
            raise ValueError(f"Failed floor {phase}")
    cache = Path(os.environ["RUNNER_TEMP"]) / "floor-cache"
    timed(
        "pytest",
        lambda: ci_source.run_source(FLOOR / "tests", cache, None, split=split),
    )
    if (
        installed() != env["packages"]
        or hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest() != env["lock"]
    ):
        raise ValueError("Dependencies or input lock changed during floor verification")
    summary, _ = floor_results(FLOOR, split)
    (FLOOR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append(
        "GITHUB_STEP_SUMMARY",
        f"### {env['profile']} timings\n\n{summary['docs_count']} documentation cases "
        f"({summary['docs_share']:.1%} of summed suite time).\n\n"
        f"~~~json\n{json.dumps(summary, indent=2)}\n~~~",
    )


def record(profile: str) -> None:
    """Report actual interpreter and installed versions, without paths or package URLs."""
    root = Path(os.environ["GITHUB_WORKSPACE"])
    subprocess.run(
        ["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "uv.lock"], cwd=root, check=True
    )
    lock = hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()
    installer = (
        f"pip {metadata.version('pip')}"
        if profile.startswith("fresh-pip")
        else subprocess.check_output(["uv", "--version"], text=True).strip()
    )
    packages = installed()
    if profile.startswith("lowest-direct-"):
        write_environment(profile, packages, installer, lock)
    details = [
        f"### {profile} · {platform.python_implementation()} {platform.python_version()}",
        f"{platform.system()} {platform.release()} / {platform.machine()} · {installer}",
        f"Revision `{os.environ['GITHUB_SHA']}` · run {os.environ['GITHUB_RUN_ID']} "
        f"attempt {os.environ['GITHUB_RUN_ATTEMPT']}",
        f"Input uv.lock SHA-256 `{lock}`",
        "<details><summary>Installed distributions</summary>",
        "```text\n" + "\n".join(packages) + "\n```",
        "</details>",
    ]
    append("GITHUB_STEP_SUMMARY", "\n\n".join(details))


def main() -> None:
    if sys.argv[1] == "plan":
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        plan(
            os.environ["GITHUB_EVENT_NAME"],
            payload,
            json.loads(os.environ.get("PROFILE_INPUTS") or "{}") or {},
        )
    elif sys.argv[1] == "resolve":
        args = sys.argv[2:]
        if "lowest-direct" in args:
            FLOOR.mkdir()
            timed("resolution", lambda: resolve(args))
        else:
            resolve(args)
    elif sys.argv[1] == "--check-root":
        timed(
            "probe",
            lambda: subprocess.run(
                [sys.executable, ".github/scripts/check_stack_imports.py", "--check-root"],
                check=True,
            ),
        )
    elif sys.argv[1] == "floor":
        if Path(sys.prefix).resolve() != Path(
            os.environ["UV_PROJECT_ENVIRONMENT"]
        ).resolve() or sys.version_info[:2] != (3, 11):
            raise ValueError("Expected the isolated Python 3.11 floor")
        run_floor(os.environ["SPLIT_RESEARCH_FLOOR"])
    elif sys.argv[1] == "compare-floors":
        compare_floors(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        raise ValueError("Unknown CI profile command")


if __name__ == "__main__":
    main()
