"""Table of the historical filter estimates of the seven specifications at the four example dates.

Reads the stored history records of ``historical_filter_all_models_20261220`` (Appendix C filter,
one record per specification and example) and writes the tabular body of
``tab:filter-estimates`` to ``tables/filter_estimates.tex``. Parameters are the physical
coefficients in the notation of Section 3 of the manuscript: speeds are annual, theta is a variance
for Heston and the GARCH diffusion and a volatility otherwise, and m is the mean of log sigma.

Entry point: ``run_local(local=Locals.TABLE)``. The script formats stored estimates only; it runs
no estimation and changes no input.
"""
# packages
import json
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "historical_filter_all_models_20261220"
OUTPUT = HERE / "tables" / "filter_estimates.tex"
RECORD = HERE / "run_record.json"

EXAMPLES: List[Tuple[str, str]] = [("SPXW", "spx/2026-07-15"),
                                   ("GLD", "gld/2024-03-28"),
                                   ("TLT", "tlt_positive/2024-08-02"),
                                   ("BTC", "btc/2024-03-04")]
SPECIFICATIONS: List[Tuple[str, str, List[Tuple[str, str]]]] = [
    ("Heston", "Heston", [(r"\theta", "theta"), (r"\kappa", "kappa"), (r"\nu", "nu"), (r"\rho", "rho")]),
    ("Signed Gaussian", "Gaussian", [(r"\theta", "theta"), (r"\kappa", "kappa"), (r"\nu", "nu"), (r"\rho", "rho")]),
    ("Exponential OU", "ExpOU", [("m", "m"), (r"\kappa", "kappa"), (r"\nu", "nu"), (r"\rho", "rho")]),
    ("Linear LogSV", "Linear", [(r"\theta", "theta"), (r"\kappa", "kappa"), (r"\beta", "beta"), (r"\varepsilon", "epsilon")]),
    ("Quadratic LogSV", "Quadratic", [(r"\theta", "theta"), (r"\kappa_1", "kappa1"), (r"\kappa_2", "kappa2"),
                                      (r"\beta", "beta"), (r"\varepsilon", "epsilon")]),
    ("GARCH diffusion", "GARCH", [(r"\theta", "theta"), (r"\kappa", "kappa"), (r"\nu", "nu"), (r"\rho", "rho")]),
    ("3/2", "ThreeHalves", [("a", "a"), ("c", "c"), (r"\nu", "nu"), (r"\rho", "rho")]),
]
LEFT_BLOCK = 4  # specifications in the left half of the table
DEPENDENCE = ("rho", "beta", "epsilon")  # always three decimals


class Locals(Enum):
    TABLE = "table"


def format_value(value: float, decimals: int) -> str:
    text = f"{abs(value):.{decimals}f}"
    return f"$-{text}$" if value < 0 else text


def specification_rows(name: str, key: str, parameters: List[Tuple[str, str]],
                       hashes: Dict[str, str]) -> List[List[str]]:
    records = []
    for _, folder in EXAMPLES:
        path = SOURCE / folder / key / "history.json"
        raw = path.read_bytes()
        hashes[path.relative_to(HERE.parent).as_posix()] = sha256(raw).hexdigest()
        record = json.loads(raw)
        if record["model"] != key:
            raise ValueError(f"model mismatch in {path}: got {record['model']!r}")
        records.append(record["parameters"])
    rows = []
    for i, (symbol, field) in enumerate(parameters):
        values = [r[field] for r in records]
        decimals = 3 if field in DEPENDENCE or max(abs(v) for v in values) < 1.0 else 2
        rows.append([name if i == 0 else "", f"${symbol}$"] + [format_value(v, decimals) for v in values])
    return rows


def run_local(local: Locals = Locals.TABLE) -> None:
    if local != Locals.TABLE:
        raise ValueError(f"unknown local: got {local!r}")
    hashes: Dict[str, str] = {}
    blocks = [specification_rows(name, key, pars, hashes) for name, key, pars in SPECIFICATIONS]
    empty = [""] * 6
    def stack(group: List[List[List[str]]]) -> List[List[str]]:
        rows: List[List[str]] = []
        for j, block in enumerate(group):
            rows += block + ([empty] if j < len(group) - 1 else [])
        return rows
    left, right = stack(blocks[:LEFT_BLOCK]), stack(blocks[LEFT_BLOCK:])
    right += [empty] * (len(left) - len(right))
    header = " & ".join(["Specification", ""] + [e for e, _ in EXAMPLES])
    lines = [r"\begin{tabular}{@{}llrrrr@{\hspace{10pt}}llrrrr@{}}\toprule",
             header + " & " + header + r"\\\midrule"]
    lines += [" & ".join(l + r) + r" \\" for l, r in zip(left, right)]
    lines += [r"\bottomrule\end{tabular}"]
    text = "\n".join(lines) + "\n"
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(text, encoding="utf8", newline="\n")
    record = dict(script=sha256(Path(__file__).read_bytes()).hexdigest(), inputs=hashes,
                  output={OUTPUT.relative_to(HERE).as_posix(): sha256(text.encode("utf8")).hexdigest()})
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    run_local(local=Locals.TABLE)
