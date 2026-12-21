"""Execute one study script with only its pinned Rosaa source and installed numerical libraries."""
import importlib.util
import os
from pathlib import Path
import runpy
import sys


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        raise SystemExit("Start this worker with -IBS.")
    snapshot, library, script = (Path(arg).resolve() for arg in sys.argv[1:4])
    script_args = sys.argv[4:]
    # Python 3.12 sets sys.prefix to the base interpreter under -S.
    site = Path(sys.executable).resolve().parents[1] / "Lib/site-packages"
    sys.path.extend([str(site)])
    sys.path[:0] = [str(snapshot / "src"), str(script.parent)]

    def block_checkout(event, args):
        if event in {"open", "os.listdir", "os.scandir", "os.chdir"} and args and isinstance(args[0], (str, bytes)):
            parts = os.fsdecode(args[0]).lower().replace("\\", "/").split("/")
            if "rosaa" in parts and not Path(os.fsdecode(args[0])).resolve().is_relative_to(snapshot):
                raise PermissionError(f"External Rosaa checkout access during {event}: {args[0]}")

    sys.addaudithook(block_checkout)
    for hook in sys.meta_path:
        if "editable" in str(hook).lower():
            raise RuntimeError(f"Unexpected editable import hook {hook}")
    spec = importlib.util.find_spec("ramen")
    if spec is None or not Path(spec.origin).resolve().is_relative_to(snapshot / "src"):
        raise RuntimeError("The packaged ramen sources must be first on the import path.")
    # Some historical solver environments have no parquet engine. Import only pyarrow
    # from the paper environment before pandas initialises its optional backends.
    if importlib.util.find_spec("pyarrow") is None:
        sys.path.append(str(library))
        try:
            import pyarrow.parquet
        finally:
            sys.path.pop()
    sys.argv = [str(script), *script_args]
    runpy.run_path(str(script), run_name="__main__")
    for name, module in sys.modules.items():
        if name == "ramen" or name.startswith("ramen.") or name == "pme_weight_floor":
            if not Path(module.__file__).resolve().is_relative_to(snapshot / "src"):
                raise RuntimeError(f"Unpackaged Rosaa import: {name}")


if __name__ == "__main__":
    main()

