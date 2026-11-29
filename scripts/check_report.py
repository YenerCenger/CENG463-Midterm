"""Pre-submission check for the LaTeX report.

Usage: uv run python scripts/check_report.py

Reports: remaining drafting markers (\\studentwrites, llmdraft), \\inputtable / \\fig / \\input targets that do
not exist, generated tables or figures that the report never uses, and whether the test evaluation table
exists. Exit code 1 while anything blocking remains.
"""

import re
import sys

from takehome.config import FIGURES, ROOT, TABLES

REPORT = ROOT / "report"


def main() -> int:
    def body(p):
        # drop comments and the marker/macro definitions themselves
        keep = [l for l in p.read_text().splitlines()
                if not l.lstrip().startswith("%") and "\\newcommand" not in l and "\\newenvironment" not in l]
        return "\n".join(keep)
    tex = {p: body(p) for p in [REPORT / "main.tex", *sorted((REPORT / "sections").glob("*.tex"))]}
    allt = "\n".join(tex.values())
    blocking = []

    for p, t in tex.items():
        n_student = len(re.findall(r"\\studentwrites\{", t))
        n_draft = len(re.findall(r"\\begin\{llmdraft\}", t))
        if n_student > 0 or n_draft > 0:
            blocking.append(f"{p.relative_to(ROOT)}: {n_student} \\studentwrites, {n_draft} llmdraft")

    used_tables = set(re.findall(r"\\inputtable\{([^}]+)\}", allt)) | set(re.findall(r"\\input\{\.\./tables/([^}.]+)\.tex\}", allt))
    used_figs = set(re.findall(r"\\fig(?:\[[^\]]*\])?\{([^}]+)\}", allt))
    for t in sorted(used_tables):
        if not (TABLES / f"{t}.tex").exists():
            blocking.append(f"missing table: tables/{t}.tex")
    for f in sorted(used_figs):
        if not (FIGURES / f"{f}.pdf").exists():
            blocking.append(f"missing figure: figures/{f}.pdf")

    unused_t = sorted({p.stem for p in TABLES.glob("*.tex")} - used_tables)
    unused_f = sorted({p.stem for p in FIGURES.glob("*.pdf")} - used_figs)

    print("Blocking items:" if blocking else "No blocking items.")
    for b in blocking:
        print("  -", b)
    print("Generated but not in the report (fine if intentional):")
    print("  tables:", ", ".join(unused_t) or "none")
    print("  figures:", ", ".join(unused_f) or "none")
    print("Test evaluation table present:", (TABLES / "q5e_test_results.tex").exists())
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
