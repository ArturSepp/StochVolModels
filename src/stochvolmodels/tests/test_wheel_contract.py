"""The wheel test inventory follows source files rather than a fixed module count."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.fixture
def checker(tmp_path, monkeypatch):
    """Load the repository-only checker against a controlled source inventory."""
    script = Path(__file__).resolve().parents[3] / "scripts/check_wheel_contents.py"
    if not script.is_file():
        pytest.skip("Repository wheel builder is not part of an installed wheel")
    spec = spec_from_file_location("wheel_checker", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "source_tests"
    source.mkdir()
    for index in range(34):
        (source / f"test_feature_{index}.py").write_text("# source inventory\n")
    monkeypatch.setattr(module, "SOURCE_TEST_ROOT", source, raising=False)
    return module


def test_wheel_skip_report_distinguishes_optional_and_core_cases(tmp_path, checker, capsys):
    """Repeated checkout skips are counted, but a skipped pricing check fails the job."""
    report = tmp_path / "wheel.xml"
    case = '<testcase classname="tests.test_docs_examples"><skipped message="no docs"/></testcase>'
    report.write_text(f"<testsuite>{case}{case}<testcase/></testsuite>", encoding="utf-8")
    checker.report_skips(report)
    assert "2: no docs" in capsys.readouterr().out

    module = '<testcase><skipped message="collection skipped">{}</skipped></testcase>'
    first = module.format("('a.py', 6, 'Skipped: needs optional data')")
    second = module.format("('b.py', 9, 'Skipped: needs optional data')")
    unknown = module.format("unrecognised pytest output")
    report.write_text(f"<testsuite>{first}{second}{unknown}</testsuite>", encoding="utf-8")
    checker.report_skips(report)
    summary = capsys.readouterr().out
    assert "2: needs optional data" in summary
    assert "1: collection skipped" in summary

    core = case.replace("test_docs_examples", "test_logsv_characterization")
    collection = '<testcase name="pkg/tests/test_logsv_paths.py"><skipped/></testcase>'
    for skipped in (core, collection):
        report.write_text(f"<testsuite>{skipped}</testsuite>", encoding="utf-8")
        with pytest.raises(SystemExit, match="Unexpected core wheel skips"):
            checker.report_skips(report)


def make_wheel(tmp_path, checker, *, omit=False, extra=False):
    """Create a minimal archive containing the independently enumerated files."""
    names = set(checker.REQUIRED_RUNTIME_FILES)
    names.add("stochvolmodels/settings.yaml.example")
    names.update(f"stochvolmodels/tests/test_feature_{index}.py" for index in range(34))
    names.add(
        "stochvolmodels/tests/test_rough_logsv_pricer_regression/"
        "test_rough_logsv_pricer_pricing_regression.npz"
    )
    if omit:
        names.remove("stochvolmodels/tests/test_feature_0.py")
    if extra:
        names.add("stochvolmodels/tests/test_untracked_feature.py")
    wheel = tmp_path / "stochvolmodels-0.0.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for name in names:
            archive.writestr(name, b"")
    return wheel


def test_new_source_test_does_not_require_updating_a_magic_count(tmp_path, checker):
    checker.check_wheel(make_wheel(tmp_path, checker))


def test_missing_source_test_is_rejected_even_at_the_old_count(tmp_path, checker):
    with pytest.raises(AssertionError, match="test module inventory"):
        checker.check_wheel(make_wheel(tmp_path, checker, omit=True))


def test_unexpected_test_module_is_rejected(tmp_path, checker):
    with pytest.raises(AssertionError, match="test module inventory"):
        checker.check_wheel(make_wheel(tmp_path, checker, extra=True))


@pytest.mark.parametrize("name, message", [
    ("validation/pde_reference/fixture.json", "unexpected wheel roots"),
    ("stochvolmodels/README.md", "checkout documentation entered"),
    ("stochvolmodels/fitters/adapters/README.md", "checkout documentation entered"),
    ("stochvolmodels/pde_solvers/research.py", "PDE file inventory differs"),
    ("stochvolmodels/data/options.parquet", "package data inventory differs"),
    ("stochvolmodels/settings.yaml", "package data inventory differs"),
    ("stochvolmodels/fitters/run_fit.py", "checkout-only files entered"),
    ("stochvolmodels/validation/reference.py", "checkout-only files entered"),
    ("stochvolmodels/models/lsv_simulation.py", "retired forwarding modules"),
])
def test_repository_only_files_are_rejected(tmp_path, checker, name, message):
    wheel = make_wheel(tmp_path, checker)
    with ZipFile(wheel, "a") as archive:
        archive.writestr(name, b"")
    with pytest.raises(AssertionError, match=message):
        checker.check_wheel(wheel)
