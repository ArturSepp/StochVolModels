"""Run the versioned pricing engine and export stable tables from fresh or cached results."""
import argparse
import csv
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.append(str(Path(__file__).resolve().parent))
import pilot_engine_v1 as engine
from pilot_engine_v1 import read, sha


def canonical_prices(path):
    lead = ["date","engine","scenario","kind","contract","input_sha256","checkpoint"]
    with path.open(encoding="utf-8", newline="") as stream:
        table = csv.DictReader(stream)
        columns = lead + sorted(set(table.fieldnames) - set(lead))
        rows = sorted(table, key=lambda row: tuple(row[k] for k in lead[:5]))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def validate(out):
    manifest = engine.validate(out)
    engine.demand(manifest.get("exporter_sha256") == sha(Path(__file__)), "Unknown export version")
    engine.demand((out/"prices.csv").read_bytes() == canonical_prices(out/"prices.csv"),
                  "Noncanonical price table")
    return manifest


def run(args):
    destination = args.results.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp)/"staging"
        engine.run(argparse.Namespace(**{**vars(args), "results":staging}))
        manifest = engine.validate(staging)
        if destination.is_dir() and any(destination.iterdir()):
            engine.demand((destination/"manifest.json").is_file() and
                          read(destination/"manifest.json")["spec"] == manifest["spec"],
                          "Existing results have a different pricing identity")
        engine.save(destination/"prices.csv", canonical_prices(staging/"prices.csv"))
        engine.save(destination/"history_flags.csv", (staging/"history_flags.csv").read_bytes())
        manifest.update(exporter_sha256=sha(Path(__file__)), outputs={
            name:sha(destination/name) for name in ("prices.csv","history_flags.csv")})
        engine.save(destination/"manifest.json",engine.pack(manifest))
    validate(destination)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rep",type=Path,required=True)
    p.add_argument("--wheel",type=Path)
    p.add_argument("--work",type=Path)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--date",action="append")
    p.add_argument("--engine",choices=("both","brc","accrual"),default="both")
    p.add_argument("--leg",choices=("both","baseline","substitution"),default="both")
    p.add_argument("--validate",action="store_true")
    args=p.parse_args()
    if args.validate:
        validate(args.results)
        print("Canonical tables and checkpoint hashes verified.")
    else:
        run(args)
