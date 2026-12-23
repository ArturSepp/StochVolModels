"""Select Linux CI profiles and report the installed environments for SVM.

Required checks and standalone CI share one source matrix. Daily runs retain the
original live lanes and the locked 3.12 research lane. The weekly backstop adds
the three locked versions too. No prior run or uploaded artifact can skip a job.
Live and lowest-direct resolution may update uv.lock only during the sync.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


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
    if not all(type(flag) is bool for flag in (locked, live, floors)):
        raise ValueError("Expected boolean CI profile inputs")
    if not (locked or live or floors):
        raise ValueError("Select at least one CI profile")
    if not locked and (inputs.get("macos_quickstart") or inputs.get("split_windows_regressions")):
        raise ValueError("Quickstart and Windows regressions require locked verification")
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
        selected += ["lowest-direct 3.11 core", "lowest-direct 3.11 research"]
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
    packages = sorted(f"{d.name}=={d.version}" for d in metadata.distributions())
    if not packages or any(not re.fullmatch(r"[\w.-]+==[\w.+!-]+", p) for p in packages):
        raise ValueError("Invalid dependency name or version")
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
        resolve(sys.argv[2:])
    elif sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        raise ValueError("Expected plan, resolve or record")


if __name__ == "__main__":
    main()
