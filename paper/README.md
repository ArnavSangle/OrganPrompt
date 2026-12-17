# Which manuscript file is live

This directory has held several forked copies of the paper at once, and picking the wrong one has
cost real work before. Read this before editing anything here.

## The live document

```
paper/revision/R2/BSPC-D-26-16296_R2_source/main_bspc.tex
```

That is the BSPC submission (BSPC-D-26-16296), revision 2, submitted 2026-12-05 and awaiting the
editor's decision. It is a single self-contained `.tex` — no `\input`, figures alongside it — and
**all manuscript edits go there.** If another round comes back, copy the `R2/` tree to `R3/` and
work in the copy; each round is a self-contained snapshot.

> `paper/revision/` is **gitignored**. The revision rounds are local-only, because peer-review
> material is confidential. They are not in the repository and will not survive a fresh clone.

Rebuild the whole R2 package — clean PDF, flat source zip, marked-changes PDF, response letter —
with:

```bash
bash paper/revision/R2/marked_changes_build/build_r2.sh
```

That script **overwrites the submitted artifacts in place.** Copy them aside first if you want to
keep the record of exactly what was sent.

## The other files here, and what they are

| file | status |
|---|---|
| `main_bspc.tex` | **R1-era snapshot. Do not edit.** Superseded by the `revision/R2/` copy. Kept as history. |
| `main_short.tex` | The condensed arXiv/Overleaf copy. **Still live, but not yet synced to v3** — it carries pre-orientation-fix numbers. Package it with `python scripts/build_overleaf.py`. |
| `references.bib` | Shared bibliography. |
| `highlights.txt` | Journal highlights, kept current with the submission. |
| `figures_for_upload/` | Figures staged for Editorial Manager. **Untracked** — regenerate from `figures/paper/` rather than treating this as a source. |
| `supplementary/` | Patient splits and other supplementary tables. |
| `main_short.*`, `main_bspc.*` aux/log/pdf | Build droppings. Not sources. |

## Removed on 2026-12-16

`paper/main.tex` and `paper/sections/*.tex` — the modular draft. Commit `4eb40ad` (2026-08-24)
superseded it by flattening it into a single-file draft, and nothing had referenced it since except
its own build scripts. Removed together with `scripts/build_paper.py`, which built only that
document, and the `"full"` variant of `scripts/build_overleaf.py`. `scripts/make_prompt_appendix.py`
now writes to `paper/generated/` instead of `paper/sections/`.

Everything removed is recoverable from git history at `4eb40ad` or any later commit before this one.
