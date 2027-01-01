"""Boundary checks for the temporary ImageMath audit exception."""

import io
import json
import subprocess
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

import dependency_audit as audit
from dependency_audit import pillow_only


class PillowExceptionTest(unittest.TestCase):
    """Ensure other advisories and incomplete scans remain blocking."""

    def setUp(self):
        self.finding = {"id": "CVE-2026-137940", "fix_versions": []}
        self.package = {"name": "pillow", "version": "13.0.0", "vulns": [self.finding]}
        self.report = {"dependencies": [self.package]}

    def test_unpatched_exception_requires_one_exact_finding(self):
        self.assertTrue(pillow_only(self.report))
        self.package["vulns"].append(self.finding)
        self.assertFalse(pillow_only(self.report))

    def test_fix_available(self):
        self.finding["fix_versions"] = ["13.0.1"]
        self.assertFalse(pillow_only(self.report))

    def test_wrong_package_or_version(self):
        for change in ({"name": "another"}, {"version": "12.0.0"}):
            self.assertFalse(pillow_only({"dependencies": [self.package | change]}))

    def test_other_findings(self):
        self.package["vulns"].append({"id": "another", "fix_versions": []})
        self.assertFalse(pillow_only(self.report))

    def test_failed_or_incomplete_audit(self):
        self.assertFalse(pillow_only({"dependencies": []}))
        self.report["dependencies"].append({"name": "another", "skip_reason": "missing"})
        self.assertFalse(pillow_only(self.report))

    def run_audit(self, status=1):
        """Drive the real exit-code policy with a deterministic scanner response."""
        scanner = subprocess.CompletedProcess([], status, stdout=json.dumps(self.report))
        output = io.StringIO()
        with patch.object(audit.subprocess, "run", return_value=scanner), redirect_stdout(output):
            code = audit.main("locked.txt")
        return code, output.getvalue()

    def test_calendar_alone_never_blocks_an_unpatched_finding(self):
        for day in (4, 5, 6):
            with self.subTest(day=day), patch.object(audit, "datetime") as clock, patch.object(
                audit, "review_still_applies", return_value=True
            ):
                clock.now.return_value = datetime(2027, 1, day, tzinfo=timezone.utc)
                code, log = self.run_audit()
                self.assertEqual(code, 0)
                self.assertIn("::warning::", log)
                self.assertIn(f"2027-01-0{day}", log)

    def test_fix_blocks_old_lock_and_clean_upgrade_passes(self):
        self.finding["fix_versions"] = ["13.0.1"]
        with patch.object(audit, "review_still_applies") as review:
            self.assertEqual(self.run_audit()[0], 1)
            self.package.update(version="13.0.1", vulns=[])
            code, log = self.run_audit(status=0)
            self.assertEqual(code, 0)
            self.assertNotIn("::warning::", log)
            review.assert_not_called()

    def test_changed_exposure_and_scanner_errors_block(self):
        with patch.object(audit, "review_still_applies", return_value=False):
            self.assertEqual(self.run_audit()[0], 1)
        self.assertEqual(self.run_audit(status=2)[0], 2)
        self.assertEqual(self.run_audit(status=0)[0], 1)

    def test_review_ends_on_upgrade_or_imagemath_reference_or_git_error(self):
        for version, git_code, accepted in (
            ("13.0.0", 1, True), ("13.0.1", 1, False), ("13.0.0", 0, False),
            ("13.0.0", 128, False),
        ):
            lock = {"package": [{"name": "pillow", "version": version}]}
            result = subprocess.CompletedProcess([], git_code, stderr="")
            with (
                self.subTest(version=version, git_code=git_code),
                patch.object(audit.tomllib, "load", return_value=lock),
                patch.object(audit.subprocess, "run", return_value=result),
            ):
                self.assertEqual(audit.review_still_applies(), accepted)


if __name__ == "__main__":
    unittest.main()
