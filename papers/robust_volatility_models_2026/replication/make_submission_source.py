"""Write the LaTeX source for the journal: the manuscript without comments and without unused numeric macros.

The working file ``paper/robust_volatility_models.tex`` keeps its source comments, which trace every number, and the
complete macro block, which ``direct_c/exhibits.py`` reads. The journal needs neither. The text, the figures and the
bibliography do not change, and the manuscript itself is not written.

Run from papers/robust_volatility_models_2026: python replication/make_submission_source.py OUTPUT.tex
"""
# packages
import re
import sys
from pathlib import Path
from typing import List, Tuple

MANUSCRIPT = Path(__file__).resolve().parent.parent / "paper" / "robust_volatility_models.tex"
COMMENT = re.compile(r"(?<!\\)((?:\\\\)*)%.*")
MACRO = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{.*\}\n", re.MULTILINE)


def submission_source(text: str) -> Tuple[str, List[str]]:
    """Return the stripped source and the names of the macros that were removed."""
    if re.search(r"\\begin\{(verbatim|lstlisting)", text) or re.search(r"\\(verb|url|path|href)\b[^\n]*(?<!\\)%", text):
        raise ValueError("a percent sign in verbatim text or in a link is not a comment")
    lines = []
    for line in text.splitlines():
        kept = COMMENT.sub(r"\1", line)
        if kept.strip() or not line.strip():  # drop a line that held only a comment
            lines.append(kept if kept == line else kept.rstrip() + ("%" if kept.strip() else ""))
    source = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)) + "\n"
    unused = [name for name in MACRO.findall(source) if len(re.findall(rf"\\{name}(?![A-Za-z])", source)) == 1]
    source = MACRO.sub(lambda match: "" if match[1] in unused else match[0], source)
    return source, unused


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    output = Path(sys.argv[1]).resolve()
    if output == MANUSCRIPT:
        raise ValueError(f"the output must not replace the manuscript, got {output}")
    source, unused = submission_source(MANUSCRIPT.read_text(encoding="utf-8"))
    output.write_text(source, encoding="utf-8", newline="\n")
    sys.stdout.write(f"{output.name}: {source.count(chr(10))} lines, {len(unused)} unused macros removed\n")


if __name__ == "__main__":
    main()
