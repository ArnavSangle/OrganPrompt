"""Punctuation density per 1,000 words of manuscript prose, by revision round.

The house rule for this paper is that the densities of a new round must not
exceed the R1 targets, and that newly written prose should not be the thing that
pushes them up. This script measures that. It is a relative instrument: it
recomputes R1 with the same ruler it applies to the round under review, so no
target number has to be remembered or trusted from a previous session.

    python scripts/punctuation_density.py \
        paper/revision/R1/BSPC-D-26-16296_R1_source/main_bspc.tex \
        paper/revision/R2/BSPC-D-26-16296_R2_source/main_bspc.tex \
        paper/revision/R3/BSPC-D-26-16296_R3_source/main_bspc.tex

Given two or more files it also diffs the last two by line and reports the new
and changed prose separately from the prose carried over, which is the number
that says whether this round's writing is the cause of any drift.

Provenance. `prose()` is the LaTeX-stripping routine used in the R2 session,
recovered verbatim from that session's transcript. PATTERNS is reconstructed
from the key list of the companion script used then, whose own pattern
definitions were not recovered, so absolute values here need not match any
figure quoted in the R2 session. Every comparison this script prints is between
columns it computed itself, so that does not affect its conclusions.
"""
import difflib
import re
import sys

PATTERNS = {
    "semicolon": r";",
    "parenthesis": r"\(",
    "rather than": r"\brather than\b",
    "em dash (---)": r"---",
    "en dash in prose ( -- )": r"(?<= )--(?= )",
    "colon (prose)": r":",
    "which": r"\bwhich\b",
    "we/our/us": r"\b(?:we|our|us)\b",
}
KEYS = list(PATTERNS)
WORD = r"[A-Za-z][A-Za-z'-]*"


def prose(path):
    """The body text, with math, tables, comments and LaTeX markup removed."""
    t = open(path, encoding="utf-8").read()
    t = t.split(r"\begin{document}")[1]
    t = re.sub(r"(?m)%.*$", "", t)
    t = re.sub(r"\\begin\{(tabular|tikzpicture|equation)\}.*?\\end\{\1\}", "", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", "X", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    return t


def dens(text):
    w = len(re.findall(WORD, text)) or 1
    return w, {k: 1000 * len(re.findall(PATTERNS[k], text)) / w for k in KEYS}


def _header():
    return f"{'':30s}{'words':>7s} " + " ".join(f"{k[:11]:>11s}" for k in KEYS)


def _row(name, wd):
    w, d = wd
    return f"{name:30s}{w:7d} " + " ".join(f"{d[k]:11.2f}" for k in KEYS)


def main(paths):
    if not paths:
        sys.exit(__doc__.strip().splitlines()[0])
    print(_header())
    for p in paths:
        m = re.search(r"_R(\d)_source", p.replace("\\", "/"))
        print(_row(f"R{m.group(1)} (whole paper)" if m else p[-28:], dens(prose(p))))

    if len(paths) < 2:
        return
    a = [" ".join(l.split()) for l in prose(paths[-2]).splitlines() if l.split()]
    b = [" ".join(l.split()) for l in prose(paths[-1]).splitlines() if l.split()]
    same, changed = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        (same if tag == "equal" else changed).extend(b[j1:j2])
    print()
    print(_header())
    print(_row("latest: carried over", dens("\n".join(same))))
    print(_row("latest: new/changed", dens("\n".join(changed))))
    nw = len(re.findall(WORD, "\n".join(changed)))
    tot = len(re.findall(WORD, "\n".join(same + changed))) or 1
    print(f"\nshare of the latest round's prose that is new or changed: {nw / tot:.1%}")


if __name__ == "__main__":
    main(sys.argv[1:])
