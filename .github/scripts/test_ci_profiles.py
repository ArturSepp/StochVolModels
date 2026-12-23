"""Test SVM event selection, offline compatibility installs and publication prerequisites.

Use the actual workflow inputs and matrix producer. Simulated prior run records
never authorize skipping work. Resolver and release tests make no network requests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
from types import SimpleNamespace

import pytest

import ci_profiles as profiles
from ci_routes import COMPONENTS


ROOT = Path(__file__).resolve().parents[2]
LOCKED = {"3.11", "3.12", "3.13", "3.14"}
LIVE = LOCKED - {"3.12"}
DAILY = "37 3 * * 1-6"
WEEKLY = "37 3 * * 0"
PLATFORMS = {
    "linux-pde-reference",
    "windows-source",
    "windows-numerical",
    "linux-slow-doc-examples",
    "macos-source-smoke",
    "wheel",
}


def workflow(name: str) -> dict:
    import yaml

    path = ROOT / ".github/workflows" / f"{name}.yml"
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def defaults(trigger: str) -> dict:
    options = workflow("ci")["on"][trigger]["inputs"]
    assert all(o["type"] == "boolean" for o in options.values())
    return {k: v["default"] == "true" for k, v in options.items()}


@pytest.fixture
def outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    matrix, summary = tmp_path / "outputs", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(matrix))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    return matrix, summary


def selected(output: Path) -> set[tuple[str, str]]:
    if not output.exists():
        return set()
    name, data = output.read_text(encoding="utf-8").strip().split("=", 1)
    assert name == "sources"
    rows = json.loads(data)["include"]
    pairs = {(r["profile"], r["python-version"]) for r in rows}
    assert len(rows) == len(pairs)
    return pairs


@pytest.mark.parametrize(
    ("locked", "live", "floors"),
    [
        (True, False, False),
        (True, False, True),
        (False, True, False),
        (False, False, True),
        (False, True, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_manual_profiles(
    outputs: tuple[Path, Path], locked: bool, live: bool, floors: bool
) -> None:
    options = defaults("workflow_dispatch")
    assert options == dict(
        locked_verification=True,
        live_dependencies=False,
        lowest_direct=True,
        split_windows_regressions=False,
    )
    options.update(locked_verification=locked, live_dependencies=live, lowest_direct=floors)
    profiles.plan("workflow_dispatch", {}, options)
    matrix, summary = outputs
    expected = {("locked", v) for v in LOCKED if locked} | {("live", v) for v in LIVE if live}
    assert selected(matrix) == expected
    report = summary.read_text(encoding="utf-8")
    assert ("fresh pip wheel" in report) == locked
    assert report.count("lowest-direct 3.11") == (2 if floors else 0)


@pytest.mark.parametrize(
    ("event", "full"),
    [
        ("pull_request", False),
        ("workflow_dispatch", False),
        ("workflow_dispatch", True),
    ],
)
def test_required_profiles(outputs: tuple[Path, Path], event: str, full: bool) -> None:
    caller = workflow("required")
    assert caller["on"]["workflow_dispatch"]["inputs"]["full_profile"]["default"] == "false"
    assert caller["jobs"]["ci"]["with"] == {
        "locked_verification": "true",
        "macos_quickstart": "true",
        "live_dependencies": (
            "${{ github.event_name == 'workflow_dispatch' && inputs.full_profile }}"
        ),
        "lowest_direct": "${{ github.event_name == 'workflow_dispatch' }}",
    }
    assert "ci" in caller["jobs"]["required"]["needs"]
    assert "audit" in caller["jobs"]["required"]["needs"]
    options = defaults("workflow_call")
    assert options["locked_verification"] and not options["live_dependencies"]
    options.update(
        macos_quickstart=True, live_dependencies=full, lowest_direct=event == "workflow_dispatch"
    )
    profiles.plan(event, {}, options)
    assert selected(outputs[0]) == (
        {("locked", v) for v in LOCKED} | {("live", v) for v in LIVE if full}
    )
    assert ("lowest-direct" in outputs[1].read_text()) == (event == "workflow_dispatch")


@pytest.mark.parametrize(
    ("event", "flags"),
    [
        ("workflow_dispatch", {}),
        ("workflow_dispatch", {"live_dependencies": "false"}),
        ("workflow_dispatch", {"lowest_direct": True, "split_windows_regressions": True}),
        ("workflow_dispatch", {"live_dependencies": True, "macos_quickstart": True}),
        ("pull_request", {"locked_verification": True, "live_dependencies": True}),
        ("pull_request", {"locked_verification": True, "lowest_direct": True}),
        ("pull_request", {"live_dependencies": True}),
    ],
)
def test_invalid_requests(outputs: tuple[Path, Path], event: str, flags: dict) -> None:
    options = dict(locked_verification=False, live_dependencies=False, lowest_direct=False)
    with pytest.raises(ValueError):
        profiles.plan(event, {}, options | flags)
    assert not outputs[0].exists()


@pytest.fixture
def prior() -> dict:
    return dict(
        source_run=100,
        status="success",
        sha="a" * 40,
        platform="Linux",
        architecture="x86_64",
        python="3.12.14",
        lock="b" * 64,
        extras="research",
        installer="uv 0.14.0",
        workflow="ci.yml",
        definition="c" * 64,
        fixtures="d" * 64,
        coverage="full",
        age_hours=1,
        trusted=True,
    )


@pytest.mark.parametrize(
    "difference",
    [
        None,
        {},
        {"age_hours": 72},
        {"status": "failure"},
        {"trusted": False},
        {"sha": "e" * 40},
        {"architecture": "arm64"},
        {"platform": "macOS"},
        {"lock": "f" * 64},
        {"python": "3.13"},
        {"installer": "uv 0.12.0"},
        {"extras": "core"},
        {"definition": "e" * 64},
        {"fixtures": "f" * 64},
        {"coverage": "partial"},
        {"source_run": None},
        {"workflow": "pull_request"},
    ],
)
def test_schedule_never_trusts_prior_evidence(
    outputs: tuple[Path, Path], prior: dict, difference: dict | None
) -> None:
    # Even a matching prior run is advisory while the reuse window is zero.
    payload = {"schedule": DAILY}
    if difference is not None:
        payload["evidence"] = prior | difference
    profiles.plan("schedule", payload, {})
    assert selected(outputs[0]) == {("locked", "3.12")} | {("live", v) for v in LIVE}
    summary = outputs[1].read_text()
    assert "maximum age 0 h" in summary and "fresh pip wheel" in summary
    assert "lowest-direct 3.11 core" in summary and "lowest-direct 3.11 research" in summary


@pytest.mark.parametrize("cron", [WEEKLY, "unknown"])
def test_unconditional_backstop(outputs: tuple[Path, Path], cron: str) -> None:
    profiles.plan("schedule", {"schedule": cron}, {})
    assert selected(outputs[0]) == ({("locked", v) for v in LOCKED} | {("live", v) for v in LIVE})
    assert "full backstop" in outputs[1].read_text()


def test_scheduler_and_profiles_are_wired_to_the_gate() -> None:
    ci = workflow("ci")
    assert ci["on"]["schedule"] == [{"cron": DAILY}, {"cron": WEEKLY}]
    assert "concurrency" not in ci
    jobs = ci["jobs"]
    assert (
        set(jobs)
        == COMPONENTS["ci"]
        == PLATFORMS | {"linux-source", "stack-policy", "lowest-dependencies"}
    )
    for job in PLATFORMS:
        assert jobs[job]["if"] == "github.event_name == 'schedule' || inputs.locked_verification"
    stack = jobs["stack-policy"]
    assert stack["outputs"]["sources"] == "${{ steps.profiles.outputs.sources }}"
    step = next(s for s in stack["steps"] if s.get("id") == "profiles")
    assert step["env"]["PROFILE_INPUTS"] == "${{ toJSON(inputs) }}"
    assert step["run"].endswith("ci_profiles.py plan")
    source = jobs["linux-source"]
    assert source["needs"] == "stack-policy"
    assert source["if"] == (
        "${{ !cancelled() && (github.event_name == 'schedule' || "
        "inputs.locked_verification || inputs.live_dependencies) }}"
    )
    assert source["strategy"]["matrix"] == "${{ fromJSON(needs.stack-policy.outputs.sources) }}"
    assert source["strategy"]["fail-fast"] == "false"
    steps = {s.get("name"): s for s in source["steps"]}
    primary = steps["Sync locked primary environment"]
    assert primary["if"] == "matrix.python-version == '3.12'"
    assert "--group test --extra research --locked" in primary["run"]
    assert "matrix.profile" in steps["Retain pytest timings"]["with"]["name"]
    for label in (
        "Run authoritative source tests with coverage",
        "Verify portable PDE fixtures and Black prices",
        "Enforce stable coverage scope",
    ):
        assert steps[label]["if"] == "matrix.python-version == '3.12'"
    other = steps["Sync the selected Linux test environment"]
    assert other["if"] == "matrix.python-version != '3.12'"
    assert "matrix.profile" in other["run"] and "env.LIVE_UPGRADE_ARGS" in other["run"]
    assert "uv sync --group test --locked" in other["run"]
    assert "RUNNER_TEMP" in steps["Isolate live resolution"]["run"]
    floor = jobs["lowest-dependencies"]
    assert floor["if"] == "github.event_name == 'schedule' || inputs.lowest_direct"
    assert floor["strategy"]["matrix"]["extras"] == ["", "--extra research"]
    scripts = "\n".join(s.get("run", "") for s in floor["steps"])
    for command in (
        "--python 3.11 --resolution lowest-direct",
        "env.LIVE_UPGRADE_ARGS",
        "matrix.extras",
        "uv pip freeze",
        "--check-root",
        'pytest -m "not slow"',
    ):
        assert command in scripts
    wheel = "\n".join(s.get("run", "") for s in jobs["wheel"]["steps"])
    for command in (
        "uv build --sdist",
        "pip install dist/*.whl",
        "pip check",
        "record fresh-pip-core",
        "--pyargs stochvolmodels",
        "check_sdist_contents.py",
        "check_wheel_contents.py",
    ):
        assert command in wheel


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("extra", [None, "", "--extra research"])
def test_resolver_preserves_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: str | None, fail: bool
) -> None:
    args = shlex.split(workflow("ci")["env"]["LIVE_UPGRADE_ARGS"])
    assert args == ["--upgrade", "--upgrade-package", "fonttools!=4.69.0"]
    if extra is not None:
        args += ["--python", "3.11", "--resolution", "lowest-direct", *shlex.split(extra)]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "simulated"))
    lock = tmp_path / "uv.lock"
    original = b"original\r\n"
    lock.write_bytes(original)
    calls = []

    def fake_sync(cmd: list[str], *, check: bool) -> None:
        calls.append(cmd)
        assert check
        lock.write_bytes(b"experimental")
        if fail:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fake_sync)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            profiles.resolve(args)
    else:
        profiles.resolve(args)
    assert calls == [["uv", "sync", "--group", "test", *args]]
    assert lock.read_bytes() == original
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path.parent))
    with pytest.raises(ValueError):
        profiles.resolve(args)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "profile", ["locked-test-research", "lowest-direct-core", "live-test", "fresh-pip-core"]
)
def test_version_report(
    outputs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    root = outputs[0].parent
    (root / "uv.lock").write_bytes(b"original")
    for name, value in dict(
        GITHUB_WORKSPACE=str(root), GITHUB_RUN_ATTEMPT="1", GITHUB_RUN_ID="123", GITHUB_SHA="a" * 40
    ).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "uv 0.14.0")
    monkeypatch.setattr(profiles.metadata, "version", lambda _: "26.2.1")
    package = SimpleNamespace(name="numpy", version="2.0.0", origin="sensitive")
    monkeypatch.setattr(profiles.metadata, "distributions", lambda: [package])
    profiles.record(profile)
    report = outputs[1].read_text(encoding="utf-8")
    installer = "pip 26.2.1" if profile == "fresh-pip-core" else "uv 0.14.0"
    for token in [
        profile,
        platform.machine(),
        platform.system(),
        platform.python_version(),
        hashlib.sha256(b"original").hexdigest(),
        installer,
        "numpy==2.0.0",
        "a" * 40,
    ]:
        assert token in report
    assert "sensitive" not in report and str(root) not in report


@pytest.mark.parametrize("trigger", ["push", "workflow_dispatch"])
def test_release_remains_independent(trigger: str) -> None:
    release = workflow("release")
    if trigger == "push":
        assert release["on"][trigger]["tags"] == ["v*"]
    else:
        assert release["on"][trigger]["inputs"]["tag"]["required"] == "true"
    jobs = release["jobs"]
    assert not any(job.get("uses") == "./.github/workflows/ci.yml" for job in jobs.values())
    validation = jobs["validate"]
    scripts = "\n".join(step.get("run", "") for step in validation["steps"])
    for command in (
        "checkout --tag",
        "uv sync --locked --group test",
        "uv sync --locked --extra docs",
        "import stochvolmodels",
        "artifacts --tag",
    ):
        assert command in scripts
    assert scripts.count("uv build --sdist") == scripts.count("uv build --wheel") == 1
    windows = jobs["windows-numerical"]
    assert windows["needs"] == "validate" and windows["with"] == {
        "revision": "${{ needs.validate.outputs.sha }}"
    }
    assert windows["uses"] == "./.github/workflows/windows-numerical.yml"
    publish = jobs["publish"]
    assert publish["environment"]["name"] == "pypi"
    assert publish["if"] == "needs.validate.outputs.publish == 'true'"
    assert set(publish["needs"]) == {"validate", "windows-numerical"}
    for dep in publish["needs"]:
        assert "continue-on-error" not in jobs[dep]
    groups = workflow("windows-numerical")["jobs"]["numerical"]
    assert "continue-on-error" not in groups
    cases = groups["strategy"]["matrix"]["case"]
    assert len(cases) == 6
    for failed in ("validate", *cases, None):
        results = {"validate": failed != "validate", "windows-numerical": failed not in cases}
        assert all(results[job] for job in publish["needs"]) == (failed is None)
