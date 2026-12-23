"""Compile the current manuscript in isolation and optionally verify every rendered page."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(source: Path, main: str, ref: dict, dest: Path, compare=True, exhibits=None):
    """Run three LaTeX passes and check text and rendered pages against the supplied receipt."""
    job = ref["edition"]
    if dest.is_relative_to(source):
        raise ValueError("Use a separate build folder.")
    dest.mkdir(parents=True, exist_ok=True)
    paper = dest / "paper"
    shutil.copytree(
        source,
        paper,
        ignore=shutil.ignore_patterns(
            "*.log", "*.aux", "*.fls", "*.toc", "*.out", "*.synctex*", "*.fdb_latexmk"
        ),
    )
    if exhibits:
        for exhibit in exhibits:
            target = paper / "figures" / exhibit.name
            if not target.is_file():
                raise ValueError(exhibit.name)
            shutil.copyfile(exhibit, target)
    for i in range(3):
        with (dest / f"pass-{i + 1}.log").open("wb") as log:
            subprocess.run(
                [
                    "pdflatex",
                    "--disable-installer",
                    "-no-shell-escape",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "-recorder",
                    "-jobname=" + job,
                    main,
                ],
                check=True,
                cwd=paper,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    log = (paper / (job + ".log")).read_text(encoding="utf8", errors="replace")
    for marker in [
        "Overfull",
        "undefined references",
        "multiply defined",
        "Rerun to get",
        "LaTeX Warning: Reference",
        "LaTeX Warning: Citation",
    ]:
        if marker in log:
            raise ValueError(marker)
    fls = (paper / (job + ".fls")).read_text(encoding="utf8", errors="replace").replace("\\", "/")
    for f in source.rglob("*"):
        if f.is_file() and (f.suffix in {".sty", ".tex"} or f.parent.name == "figures"):
            if f.relative_to(source).as_posix() not in fls:
                raise ValueError(f"Unused manuscript source {f}")
    pdf = paper / (job + ".pdf")
    receipt = {"file": pdf.name, "sha256": digest(pdf)}
    if compare:
        raw = subprocess.check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"])
        pages = [p for p in raw.decode("utf8").split("\f") if p.strip()]
        if len(pages) != ref["pages"] or any("??" in p for p in pages):
            raise ValueError("Page count or cross-references changed")
        receipt["document_text_sha256"] = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            subprocess.run(["pdftoppm", "-r", "120", str(pdf), str(Path(tmp) / "page")], check=True)
            renders = [
                digest(p)
                for p in sorted(
                    Path(tmp).glob("page-*.ppm"), key=lambda f: int(f.stem.split("-")[-1])
                )
            ]
        diff = [
            k
            for k, (a, b) in enumerate(zip(renders, ref["page_hashes_120dpi"], strict=True), 1)
            if a != b
        ]
        if diff or receipt["document_text_sha256"] != ref["document_text_sha256"]:
            raise ValueError(f"Reference text or rendered pages differ. Changed pages {diff}")
        receipt["matched_pages_120dpi"] = len(renders)
        print("Matched all", len(renders), "rendered pages and complete PDF text.")
    print(pdf)
    return pdf, receipt
