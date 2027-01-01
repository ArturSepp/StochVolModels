"""Run pip-audit with a temporary exception for one unpatched Pillow finding."""

import json
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REVIEWED_VERSION = "13.0.0"
CVE = "CVE-2026-137940"


def pillow_only(report):
    """Recognise only a complete scan with the single reviewed, unpatched finding."""
    findings = 0
    for package in report["dependencies"]:
        if "skip_reason" in package:
            return False
        for vuln in package["vulns"]:
            findings += 1
            if not (
                package["name"].lower() == "pillow"
                and package["version"] == REVIEWED_VERSION
                and vuln["id"] == CVE
                and vuln["fix_versions"] == []
            ):
                return False
    return findings == 1


def review_still_applies():
    """Recheck the lock and the absence of ImageMath references on every audit."""
    with (ROOT / "uv.lock").open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    if [p["version"] for p in packages if p["name"] == "pillow"] != [REVIEWED_VERSION]:
        return False
    result = subprocess.run(
        ["git", "grep", "-ilE", "ImageMath|_imagingmath", "--",
         "*.py", "*.pyi", "*.pyx", "*.ipynb",
         ":(exclude).github/scripts/dependency_audit.py",
         ":(exclude).github/scripts/test_dependency_audit.py"],
        cwd=ROOT, stderr=subprocess.PIPE, text=True, check=False,
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    # git grep returns 1 for no match. A match or a search error requires review.
    return result.returncode == 1 and not result.stderr


def main(requirements):
    """Keep all findings visible and return a failure for scanner errors."""
    result = subprocess.run(
        [sys.executable, "-m", "pip_audit", "--strict", "--format", "json",
         "--desc", "off", "-r", requirements],
        stdout=subprocess.PIPE, text=True, check=False,
    )
    if result.returncode not in (0, 1):
        return result.returncode
    report = json.loads(result.stdout)
    if not report["dependencies"]:
        raise ValueError("Empty dependency audit")
    issues = [p for p in report["dependencies"] if "skip_reason" in p or p["vulns"]]
    for package in issues:
        print(json.dumps(package))
    if result.returncode == 0:
        return int(bool(issues))
    if pillow_only(report) and review_still_applies():
        today = datetime.now(timezone.utc).date()
        print(f"::warning::{today} UTC Pillow {REVIEWED_VERSION} {CVE} remains unpatched. "
              "No ImageMath reference found. A listed fix or changed exposure ends the exception.")
        return 0
    return result.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
