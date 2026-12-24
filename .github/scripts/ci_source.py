"""Run non-slow source tests and record pytest evidence for source and numerical jobs.

Each floor uses its existing interpreter. An unsplit floor runs pytest just once.
The reporting plugin separates collection skips from outcomes indexed by full node ID.

Collect an unsplit control before starting two isolated pytest processes. Record
post-filter node IDs via the plugin hook below and keep a JUnit file per group.
Linux measures coverage with the same checkout and configuration in each process.
Only the combined report is eligible for the project's coverage thresholds.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import TYPE_CHECKING
from warnings import WarningMessage
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    import pytest


DOCS = "src/stochvolmodels/tests/test_docs_examples.py"
GROUPS = ("docs", "source")


class Locals(Enum):
    SPLIT_SOURCE = "split-source"


def selection(group: str) -> list[str]:
    """Keep the marker selection identical across the control and both groups."""
    targets = {"control": [], "docs": [DOCS], "source": [f"--ignore={DOCS}"]}
    return ["-m", "not slow", *targets[group]]


def check_inventory(root: Path) -> None:
    """Missing example mappings would also shrink the unsplit control."""
    inventory = json.loads((root / "scripts/docs_inventory.json").read_text(encoding="utf-8"))
    mapped = {page.get("example") for page in inventory["pages"].values()}
    expected = {p.relative_to(root).as_posix() for p in (root / "examples/docs").glob("*.py")}
    expected.add("examples/getting_started/quickstart.py")
    if missing := expected - mapped:
        raise ValueError(f"Missing from the documentation inventory: {sorted(missing)}")


class PytestReport:
    """Capture collection and test phases separately, including skips before selection."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.results: dict[str, dict] = {}
        self.skips: dict[str, str] = {}
        self.warnings: list[tuple[str, str, str]] = []

    def pytest_sessionstart(self) -> None:
        self.started = time.monotonic()

    @staticmethod
    def skip_reason(report: pytest.CollectReport | pytest.TestReport) -> str:
        """Node IDs identify the source. Exclude the checkout path from pytest's skip tuple."""
        detail = report.longrepr
        return str(detail[2]) if isinstance(detail, tuple) else str(detail)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skips[report.nodeid] = self.skip_reason(report)

    def pytest_collection_finish(self) -> None:
        self.collected = time.monotonic()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        case = self.results.setdefault(report.nodeid, {})
        if report.when in case:
            raise ValueError(f"Repeated result for {report.nodeid}")
        phase = {"outcome": report.outcome}
        if report.skipped:
            phase["reason"] = self.skip_reason(report)
        if hasattr(report, "wasxfail"):
            phase["xfail"] = report.wasxfail
        case[report.when] = phase
        if report.when == "teardown":
            case["properties"] = [(name, str(value)) for name, value in report.user_properties]

    def pytest_warning_recorded(self, warning_message: WarningMessage, nodeid: str) -> None:
        self.warnings.append(
            (nodeid, warning_message.category.__name__, str(warning_message.message))
        )

    def pytest_sessionfinish(self) -> None:
        end = time.monotonic()
        collected = getattr(self, "collected", end)
        data = dict(
            revision=os.getenv("GITHUB_SHA"),
            run=os.getenv("GITHUB_RUN_ID"),
            attempt=os.getenv("GITHUB_RUN_ATTEMPT"),
            python=sys.version.split()[0],
            collection_seconds=collected - self.started,
            test_seconds=end - collected,
            results=self.results,
            collection_skips=self.skips,
            warnings=self.warnings,
        )
        with self.path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream)


def pytest_configure(config: pytest.Config) -> None:
    """Keep each process's outcome report alongside its selected-ID manifest."""
    ids = Path(os.environ["SVM_SOURCE_IDS"]).resolve()
    stem = ids.stem.removesuffix("-ids")
    config.pluginmanager.register(PytestReport(ids.with_name(f"{stem}-report.json")))


def pytest_collection_finish(session: pytest.Session) -> None:
    """Record the IDs pytest selected, including parameters, before test execution."""
    with Path(os.environ["SVM_SOURCE_IDS"]).open("x", encoding="utf-8") as stream:
        json.dump([item.nodeid for item in session.items], stream)


def verify_ids(control: list[str], parts: dict[str, list[str]]) -> None:
    """A parameter can contain slashes or another module name. Use its owning file."""
    expected: dict[str, list[str]] = {name: [] for name in GROUPS}
    for node in control:
        group = "docs" if node.partition("::")[0] == DOCS else "source"
        expected[group].append(node)
    if len(set(control)) != len(control) or not all(expected.values()) or parts != expected:
        raise ValueError("Missing, repeated, misplaced or reordered source tests")


def check_xml(path: Path, selected: int) -> None:
    """JUnit can also contain collection skips outside the selected node IDs."""
    root = ET.parse(path).getroot()
    cases = root.findall(".//testcase")
    reported = sum(int(suite.attrib["tests"]) for suite in root.iter("testsuite"))
    if (
        not selected
        or len(cases) < selected
        or reported != len(cases)
        or root.findall(".//error")
        or root.findall(".//failure")
    ):
        raise ValueError(f"Invalid pytest evidence in {path}")


def check_coverage(path: Path, context: str) -> None:
    """Reject absent, empty or foreign coverage before combining the two inputs."""
    from coverage import CoverageData

    if not path.is_file():
        raise FileNotFoundError(path)
    data = CoverageData(basename=str(path))
    data.read()
    if data.measured_contexts() != {context} or not data.measured_files():
        raise ValueError(f"Incorrect coverage context for {path}")


def run_groups(worker: Callable[[str], None]) -> None:
    """Wait for both processes even if one fails immediately."""
    with ThreadPoolExecutor(max_workers=len(GROUPS)) as pool:
        list(pool.map(worker, GROUPS))


def run_split(output: Path, cache: Path, coverage_report: Path | None) -> None:
    """Keep the locked 3.12 pilot and coverage independent of the floor profiles."""
    run_source(output, cache, coverage_report, split=True)


def run_source(output: Path, cache: Path, coverage_report: Path | None, *, split: bool) -> None:
    """Create fresh evidence for this invocation. Only the compiler caches may be warm."""
    if coverage_report and not split:
        raise ValueError("The coverage pilot requires both groups")
    check_inventory(Path.cwd())
    output = output.resolve()
    output.mkdir(exist_ok=False)
    identity = ":".join(
        os.environ.get(key, "local")
        for key in ("GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")
    )
    started = time.monotonic()
    print(
        f"Source tests {identity}, {os.cpu_count()} CPUs, one thread per numerical library",
        flush=True,
    )

    def run(group: str) -> None:
        work = (cache / group).resolve()
        work.mkdir(parents=True, exist_ok=True)
        ids = output / f"{group}.json"
        xml = output / f"{group}.xml"
        args = [sys.executable, "-m"]
        raw = output / f".coverage.{group}"
        if coverage_report and group != "control":
            args += [
                "coverage",
                "run",
                "--source=stochvolmodels",
                f"--context={identity}:{group}",
                "--data-file",
                str(raw),
                "-m",
            ]
        args += ["pytest", "-p", "ci_source", *selection("control" if group == "all" else group)]
        if group == "control":
            args += ["--collect-only", "-q"]
        else:
            args += ["--durations=30", "-o", "junit_family=xunit1", f"--junitxml={xml}"]
        with TemporaryDirectory(dir=work) as tmp:
            env = dict(
                os.environ,
                TEMP=tmp,
                TMP=tmp,
                TMPDIR=tmp,
                SVM_SOURCE_IDS=str(ids),
                PYTHONPATH=os.pathsep.join(
                    filter(
                        None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")]
                    )
                ),
                MPLCONFIGDIR=str(work / "mpl"),
                NUMBA_CACHE_DIR=str(work / "numba"),
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                NUMBA_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1",
                COVERAGE_FILE=str(raw),
            )
            args += ["-o", f"cache_dir={tmp}/pytest"]
            begin = time.monotonic()
            print(f"Starting {group} after {begin - started:.2f}s", flush=True)
            result = subprocess.run(args, env=env)
            timing = dict(
                start=begin - started,
                seconds=time.monotonic() - begin,
                exit=result.returncode,
                revision=identity,
            )
            (output / f"{group}-time.json").write_text(json.dumps(timing), encoding="utf-8")
            print(group, timing, flush=True)
            result.check_returncode()

    def nodes(group: str) -> list[str]:
        return json.loads((output / f"{group}.json").read_text(encoding="utf-8"))

    if not split:
        run("all")
        selected = nodes("all")
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate source tests")
        check_xml(output / "all.xml", len(selected))
        return

    run("control")
    run_groups(run)
    parts = {group: nodes(group) for group in GROUPS}
    verify_ids(nodes("control"), parts)
    for group, selected in parts.items():
        check_xml(output / f"{group}.xml", len(selected))
    if coverage_report:
        raw = [output / f".coverage.{group}" for group in GROUPS]
        for group, path in zip(GROUPS, raw, strict=True):
            check_coverage(path, f"{identity}:{group}")
        # The processes use identical absolute source paths in the same checkout.
        env = dict(os.environ, COVERAGE_FILE=str(output / "combined"))
        command = [sys.executable, "-m", "coverage"]
        subprocess.run([*command, "combine", "--keep", *raw], env=env, check=True)
        subprocess.run([*command, "json", "-o", coverage_report], env=env, check=True)
        subprocess.run([*command, "report", "--show-missing"], env=env, check=True)


def run_local(local: Locals) -> None:
    if local is not Locals.SPLIT_SOURCE:
        raise ValueError(local)
    report = Path("coverage.json") if sys.platform == "linux" else None
    with TemporaryDirectory() as cache:
        run_split(Path("source-timings"), Path(cache), report)


if __name__ == "__main__":
    run_local(local=Locals.SPLIT_SOURCE)
