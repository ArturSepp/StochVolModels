"""Observe SVM pull-request routes without reducing the work required for a green check.

Preflight and the final gate independently inspect Git objects from the event. Both
use the checked-out merge and the complete PR range. Only fixed labels and booleans
go to GitHub outputs. A proposal never controls whether a required job runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess


PROSE_FILES = {"README.md", "docs/index.md", "CONTRIBUTING.md"}
QUICKSTART = {
    "examples/getting_started/quickstart.py",
    "examples/getting_started/quickstart_colab.ipynb",
}
AUDIT_FILES = {"pyproject.toml", "uv.lock", ".github/workflows/audit.yml"}
# Required checks receives result summaries for both multi-job workflows.
# Keep single-job workflows and the dependency audit under the shared OSS gate.
COMPONENTS = {
    "ci": {
        "linux-source",
        "linux-pde-reference",
        "windows-source",
        "windows-numerical",
        "linux-slow-doc-examples",
        "macos-source-smoke",
        "wheel",
        "stack-policy",
        "lowest-dependencies",
    },
    "examples": {"quickstart", "oca-synthetic"},
}
COMMON = ["preflight", "references", "static", "docs"]
PROPOSALS = {
    "prose": [*COMMON, "repository, documentation and citation contracts"],
    "quickstart": [
        *COMMON,
        "repository, documentation and citation contracts",
        "three OS quickstarts and pricing assertions",
    ],
    "full": [*COMMON, "ci", "examples", "replication"],
}


@dataclass(frozen=True)
class Decision:
    """The proposed class and independent dependency-audit requirement."""

    proposed: str
    paths: tuple[str, ...]
    audit: bool
    reason: str


def git(*args: str) -> bytes:
    """Read only verified revisions and blob IDs, without shell path interpolation."""
    return subprocess.check_output(["git", *args])


def changes(base: str, head: str) -> dict[str, str]:
    """Use delete/add pairs for renames so both owners and all paths are visible."""
    raw = git(
        "diff",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        "--no-ext-diff",
        "--no-textconv",
        "-z",
        base,
        head,
        "--",
    )
    fields = raw.split(b"\0")
    if fields.pop() or len(fields) % 2:
        raise ValueError("Truncated Git diff")
    return {
        name.decode("utf-8"): meta.decode("ascii") for meta, name in zip(fields[::2], fields[1::2])
    }


def prose_edit(old: str, new: str) -> bool:
    """Accept only simple line replacements outside code, front matter and directives.

    Preserve the line structure. A changed delimiter, number, indentation, inline
    code or ambiguous block sends the entire change to the full profile.
    """
    if "\0" in old or "\0" in new:
        return False
    before, after = old.splitlines(), new.splitlines()
    if len(before) != len(after) or before == after:
        return False
    block = ""
    for number, (left, right) in enumerate(zip(before, after)):
        if left != right:
            if block:
                return False
            for line in (left, right):
                plain = re.sub(r"\[[A-Za-z .-]+\]\(https?://[\w./?&=%#~+-]+\)", "link", line)
                if not re.fullmatch(r"[A-Za-z][A-Za-z ,.'!?-]*", plain):
                    return False
        elif block:
            if left.strip() == block:
                block = ""
        elif number == 0 and left == "---":
            block = "---"
        elif fence := re.match(r"^ *(`{3,}|~{3,}|:{3,}|\$\$)", left):
            block = fence[1]
        elif left.count("`") % 2 or left.count("$") % 2:
            # A multiline inline literal or formula can contain prose-looking lines.
            return False
        elif left.lstrip().startswith(("<", ">", ".. ")) and not (
            left.startswith("<!--") and left.endswith("-->")
        ):
            return False
    return not block


def propose(diff: dict[str, str]) -> str:
    """Only existing regular files with one unambiguous owner qualify."""
    if not diff or any(
        not (m.startswith(":100644 100644 ") and m.endswith(" M")) for m in diff.values()
    ):
        return "full"
    if diff.keys() <= QUICKSTART:
        return "quickstart"
    if diff.keys() <= PROSE_FILES:
        for meta in diff.values():
            old, new = meta.split()[2:4]
            try:
                if not prose_edit(
                    git("cat-file", "blob", old).decode(), git("cat-file", "blob", new).decode()
                ):
                    return "full"
            except UnicodeDecodeError:
                return "full"
        return "prose"
    return "full"


def classify(event: str, payload: dict, sha: str) -> Decision:
    """Verify parent identities and compare the PR diff with the tested merge."""
    uncertain = Decision("full", (), True, "unverified revision range, require audit")
    if not re.fullmatch("[0-9a-f]{40}", sha) or git("rev-parse", "HEAD").decode().strip() != sha:
        return uncertain
    parents = git("show", "-s", "--format=%P", sha).decode().split()
    if event != "pull_request":
        # Keep the existing audit comparison for dispatch. It cannot narrow the route.
        if not parents:
            return uncertain
        diff = changes(parents[0], sha)
        return Decision("full", tuple(diff), bool(AUDIT_FILES.intersection(diff)), event)

    pr = payload.get("pull_request") or {}
    base = (pr.get("base") or {}).get("sha")
    head = (pr.get("head") or {}).get("sha")
    if parents != [base, head]:
        return uncertain
    origins = git("merge-base", "--all", base, head).decode().split()
    if len(origins) != 1:
        return uncertain
    branch = changes(origins[0], head)
    merged = changes(base, sha)
    paths = tuple(sorted(branch.keys() | merged.keys()))
    audit = bool(AUDIT_FILES.intersection(paths))
    if branch != merged:
        return Decision("full", paths, audit, "PR and tested merge differ")
    proposed = propose(merged)
    reason = "empty or outside allowlist" if proposed == "full" else "verified changes"
    return Decision(proposed, paths, audit, reason)


def check_component(name: str, jobs: dict, event: str, *, macos: bool = True) -> None:
    """Require explicit results even for the conditional floor and macOS jobs."""
    if jobs.keys() != COMPONENTS[name]:
        raise ValueError(f"Unexpected or missing jobs for {name}: {sorted(jobs)}")
    for job, status in jobs.items():
        floor_skipped = job == "lowest-dependencies" and event == "pull_request"
        macos_skipped = job == "macos-source-smoke" and not macos
        expected = "skipped" if floor_skipped or macos_skipped else "success"
        if status.get("result") != expected:
            raise ValueError(f"{name}/{job} must be {expected}")
        if floor_skipped:
            print("lowest-dependencies is inapplicable to pull requests")


def verify(decision: Decision, needs: dict, event: str) -> None:
    """Supplement the shared gate with independent route and nested job checks."""
    outputs = needs["preflight"]["outputs"]
    if outputs["proposed"] != decision.proposed:
        raise ValueError("Preflight proposal disagrees with the verified diff")
    if outputs["dependencies"] != str(decision.audit).lower():
        raise ValueError("Dependency audit decision disagrees with the verified diff")
    for component in COMPONENTS:
        results = needs[component]["outputs"]
        full = results.get("job_results")
        reduced = results.get("job_results_without_macos") if component == "ci" else None
        if full and reduced:
            raise ValueError("Conflicting macOS profiles for ci")
        if not (full or reduced):
            raise ValueError(f"Missing results for {component}")
        check_component(component, json.loads(full or reduced), event, macos=bool(full))


def main() -> None:
    """Record a proposal, or compare it to the gate's independently derived decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("observe", "verify"))
    args = parser.parse_args()
    event = os.environ["GITHUB_EVENT_NAME"]
    payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    decision = classify(event, payload, os.environ["GITHUB_SHA"])
    audit = ["audit"] if decision.audit else []
    print(
        json.dumps(
            {
                "proposed": decision.proposed,
                "reason": decision.reason,
                "paths": decision.paths,
                "proposed_checks": PROPOSALS[decision.proposed] + audit,
                "executing": PROPOSALS["full"] + audit,
                "execution_mode": "observe",
                "sha": os.environ["GITHUB_SHA"],
                "audit": "required" if decision.audit else "no dependency or audit workflow change",
            }
        )
    )
    if args.phase == "observe":
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
            print(f"proposed={decision.proposed}", file=output)
            print(f"dependencies={str(decision.audit).lower()}", file=output)
    else:
        verify(decision, json.loads(os.environ["OSS_NEEDS"]), event)


if __name__ == "__main__":
    main()
