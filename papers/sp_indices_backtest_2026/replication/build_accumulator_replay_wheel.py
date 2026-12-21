"""Build the local replay wheel from the verified dev6 source and the prepared solver files."""

from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
SVM = HERE.parents[2]
VERSION = "2.21.0.dev6"
REPLAY_VERSION = VERSION + "+stage6.1"
CHANGED = ("pricers/accumulator.py", "pde_solvers/_prepared_forward.py")
REPLAY_SHA256 = "310e6424710c2a2691d8240ff84f0b111a762b4a8c4bbe2069356cd0c1bf6203"


def build():
    original = SVM / "agents" / "accumulator_dev6_dist" / f"stochvolmodels-{VERSION}.tar.gz"
    wheels = HERE / "wheels"
    with TemporaryDirectory() as tmp:
        with tarfile.open(original) as archive:
            archive.extractall(tmp, filter="data")
        src = Path(tmp) / f"stochvolmodels-{VERSION}"
        project = src / "pyproject.toml"
        project.write_text(
            project.read_text().replace(f'version = "{VERSION}"', f'version = "{REPLAY_VERSION}"'),
            encoding="utf-8",
        )
        for name in CHANGED:
            shutil.copyfile(
                SVM / "src" / "stochvolmodels" / name, src / "src" / "stochvolmodels" / name
            )
        env = dict(os.environ, SOURCE_DATE_EPOCH="1795651200", PIP_DISABLE_PIP_VERSION_CHECK="1")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--no-index",
                "--wheel-dir",
                tmp,
                str(src),
            ],
            check=True,
            env=env,
        )
        name = f"stochvolmodels-{REPLAY_VERSION}-py3-none-any.whl"
        built = Path(tmp) / name
        validate(wheels / f"stochvolmodels-{VERSION}-py3-none-any.whl", built)
        with built.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != REPLAY_SHA256:
                raise ValueError("The build differs from the archived Stage 6 wheel")
        destination = wheels / name
        if destination.exists():
            with destination.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != REPLAY_SHA256:
                    raise ValueError(f"An existing file has a different identity: {destination}")
        else:
            with TemporaryDirectory(dir=wheels) as staging:
                candidate = Path(staging) / name
                shutil.copyfile(built, candidate)
                candidate.rename(destination)
        print(destination)


def validate(base, built):
    with ZipFile(base) as old, ZipFile(built) as new:
        members = {
            n
            for n in old.namelist() + new.namelist()
            if n.startswith("stochvolmodels/") and n.endswith(".py")
        }
        diffs = {
            n
            for n in members
            if n not in old.namelist()
            or n not in new.namelist()
            or old.read(n).splitlines() != new.read(n).splitlines()
        }
        if diffs != {"stochvolmodels/" + n for n in CHANGED}:
            raise ValueError(f"Unexpected source differences: {diffs}")


if __name__ == "__main__":
    build()
