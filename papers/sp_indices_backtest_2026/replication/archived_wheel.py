"""Run a paper stage against a verified SVM wheel, without installing into the shared interpreter."""
import hashlib
import io
import os
import runpy
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(sys.prefix)
REP = Path(__file__).resolve().parent
RUNTIME = ROOT / "paper-runtime"
PINS = RUNTIME / "sp_indices_pinned_deps"
STAGE6 = REP / "validation_candidates/20261127/stage6/wheel_qualification"
WHEELS = {
    "dev5": ("2.21.0.dev5", "7001dfc404fdeb720a72f6485df6953b5a047879ad7d3dd723133f19e76c3cbb"),
    "dev6": ("2.21.0.dev6", "ddc4a5894caed2507f43d93f05f63acb89fbcf9a1af9d9878dc712f2e5294b81"),
    "prepared": ("2.21.0.dev6+stage6.1", "310e6424710c2a2691d8240ff84f0b111a762b4a8c4bbe2069356cd0c1bf6203"),
    "candidate": ("2.21.0.dev7", "04c02dca6b0527a8512fda68b59caefd729d8fc31e85f570754a3d2671084558"),
}


def check_pins():
    requirements = REP.parent / "desktop_handoff/replay-requirements.txt"
    data = requirements.read_bytes()
    if hashlib.sha256(data).hexdigest() != "ab7cec81b9ed75a37605fab0215d7c6f761afd656ba7cefda23bb7d505f779fe":
        raise ValueError("Changed paper requirements")
    for line in data.decode("utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#"):
            name, expected = line.split("==")
            dist = metadata.distribution(name)
            if dist.version != expected or not PINS.samefile(dist.locate_file("")):
                raise RuntimeError(f"Expected {line} in {PINS}")
    if metadata.version("pyarrow") != "25.0.1":
        raise RuntimeError("This paper requires PyArrow 25.0.1")


def main(role, stage, *args):
    if (sys.version_info[:2] != (3, 12) or not sys.flags.isolated or not __debug__
            or ROOT != Path(os.environ["SystemDrive"] + os.sep, "Python", "StochVolModels312")
            or RUNTIME.resolve() != RUNTIME or PINS.resolve() != PINS):
        raise RuntimeError("Use the registered StochVolModels312 interpreter with -I -B and assertions enabled")
    version, expected = WHEELS[role]
    folder = STAGE6 / "dist" if role == "candidate" else REP / "wheels"
    wheel = folder / f"stochvolmodels-{version}-py3-none-any.whl"
    content = wheel.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Unexpected archive digest for {wheel}")

    # The paper checks actual files against the wheel and requires them under sys.prefix.
    # Only the pure-Python wheel is unpacked. No pip, new environment or editable install.
    with TemporaryDirectory(prefix="svm-replay-", dir=RUNTIME) as tmp:
        with ZipFile(io.BytesIO(content)) as archive:
            archive.extractall(tmp)
        sys.path[:0] = [tmp, str(PINS)]
        check_pins()
        import stochvolmodels
        if (metadata.version("stochvolmodels") != version or
                not Path(stochvolmodels.__file__).samefile(Path(tmp) / "stochvolmodels/__init__.py")):
            raise RuntimeError(f"Wrong SVM import for {role}")
        print(f"Verified {wheel.name} sha256={expected} Python={sys.version.split()[0]}", flush=True)
        if stage == "-m" and args[0] == "pytest":
            os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
            sys.argv = list(args)
            runpy.run_module("pytest", run_name="__main__", alter_sys=True)
        else:
            script = Path(stage).resolve(strict=True)
            sys.path.append(str(script.parent))
            if script.parent == REP / "validation_candidates/20261203/embedded_fee_2pct/code":
                books = REP / "validation_candidates/20261127/stage5/paired_exhibits/code"
                sys.path.extend([str(REP), str(books)])
            sys.argv = [str(script), *args]
            runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main(*sys.argv[1:])
