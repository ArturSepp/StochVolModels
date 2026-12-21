"""Stage manuscript figures and calculate historical and stress tables from both USD replays."""

import argparse
from collections import Counter
import csv
import json
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
LABELS = {
    "low_60": "60\\% continuous",
    "medium_70": "70\\% continuous",
    "high_80": "80\\% continuous",
    "maturity_70": "70\\% maturity-only",
}
SIDES = ("accumulator", "decumulator")
TIERS = ("low", "medium", "high")


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Manuscript evidence differs from the recovery manifest: {path}")


def stage_exhibits(
    results: Path, paper: Path = HERE.parent / "paper", recovery: Path = HERE / "recovered_history"
) -> None:
    """Stage audited charts and typeset statistics on the full recovered panel."""
    manifest = json.loads((recovery / "run_manifest.json").read_text(encoding="utf-8"))
    for filename in ("daily_indices.csv", "issuance_coupons.csv"):
        verify(results / filename, manifest["inputs"]["svm_results/" + filename])
    verify(
        HERE / "accumulator_results/indices.csv",
        manifest["inputs"]["accumulator_results/indices.csv"],
    )
    for name in (
        "performance.csv",
        "recovery_fits.csv",
        "daily_indices.csv",
        "proxy_history.png",
        "accumulator_indices.png",
        "sspa_levels.png",
    ):
        verify(recovery / name, manifest["outputs"][name])
    with (recovery / "performance.csv").open(newline="") as stream:
        stats = {(v["window"], v["series"]): v for v in csv.DictReader(stream)}
    names = {k: "BRC, " + s for k, s in LABELS.items()}
    names.update({f"{d}_{t}": f"{d.capitalize()}, {t}" for d in SIDES for t in TIERS})
    history = []
    stress = []
    for series, label in names.items():
        if series in ("accumulator_low", "decumulator_low"):
            history.append(r"\midrule")
            stress.append(r"\midrule")
        h = stats["history", series]
        row = [label, f"{float(h['end_nav']):.2f}"]
        row.extend(f"{100 * float(h[col]):.2f}" for col in ("cagr", "annual_vol", "worst_drawdown"))
        row.extend(f"{int(h[col]):,}" for col in ("reconstructed_navs", "flagged_returns"))
        history.append(" & ".join(row) + r" \\")
        row = [label]
        for window in ("selloff", "rally"):
            s = stats[window, series]
            row.extend(f"{100 * float(s[col]):.2f}" for col in ("total_return", "worst_drawdown"))
            row.append(s["reconstructed_navs"])
        stress.append(" & ".join(row) + r" \\")
    metrics = manifest["benchmark"]
    macros = {
        "totalRecovered": f"{manifest['reconstructed_navs']:,}",
        "totalFlagged": f"{manifest['flagged_returns']:,}",
        "sspaPairs": metrics["priced_one_session_intervals_including_cash"],
        "sspaFlagged": metrics["flagged_single_sessions"],
        "sspaTE": f"{100 * metrics['tracking_error_including_uninvested_cash']:.2f}",
        "sspaGross": f"{100 * metrics['gross_return']:.2f}",
        "sspaMarket": f"{100 * metrics['benchmark_return']:.2f}",
    }
    (paper / "replay_table.tex").write_text(
        "\n".join([r"\newcommand{\replayrows}{%", *history, "}", ""]), encoding="utf-8"
    )
    content = [r"\newcommand{\stressrows}{%", *stress, "}"]
    with (recovery / "recovery_fits.csv").open(newline="") as stream:
        counts = Counter((row["name"], row["method"]) for row in csv.DictReader(stream))
    content.append(r"\newcommand{\recoveryFitRows}{%")
    for name in ("SPX", "SX5E", "NKY"):
        row = [name, *(str(counts[name, m]) for m in manifest["smile_candidates"])]
        content.append(" & ".join(row) + r" \\")
    content.append("}")
    content.extend(r"\newcommand{" + "\\" + k + "}{" + str(v) + "}" for k, v in macros.items())
    (paper / "product_tables.tex").write_text("\n".join(content) + "\n", encoding="utf-8")
    figures = paper / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name in ("proxy_history.png", "accumulator_indices.png"):
        copyfile(recovery / name, figures / name)
    print(f"Staged the recovered paper exhibits for {manifest['sessions']:,} closes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "svm_results")
    args = parser.parse_args()
    stage_exhibits(args.results.resolve())
