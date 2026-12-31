#!/usr/bin/env python3
"""
Standalone structural integrity audit for the publication manuscript, BibTeX
bibliography, machine-readable CSV/JSON datasets, Markdown tables, relative
links, sequential figure numbering, and compiled engine versions.

Author: Cameron Buccellato (2026)

Usage:
    make integrity
    # or:
    PYTHONPATH=engines python3 scripts/check_publication_integrity.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "engines"))

EXPECTED_CSVS = 60
EXPECTED_CSV_ROWS = 2172
EXPECTED_ERRATA = 16
EXPECTED_INVARIANT_BLOCKS = 47
EXPECTED_FIGURES = 22
EXPECTED_BIB_ENTRIES = 149


def split_gfm_cells(line: str) -> list[str]:
    """Split a GitHub Flavored Markdown table row honoring inline code spans and escaped pipes."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells: list[str] = []
    cur: list[str] = []
    in_code = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "`":
            in_code = not in_code
            cur.append(ch)
        elif ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append(r"\|")
            i += 1
        elif ch == "|" and not in_code:
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur))
    return cells


def github_slug(heading: str) -> str:
    s = re.sub(r"^#+\s*", "", heading.strip())
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = s.lower()
    s = re.sub(r"[^\w\s-]", "", s)
    return s.replace(" ", "-")


def check_csv_atlases() -> str:
    csv_paths = sorted((REPO_ROOT / "data").glob("*.csv"))
    assert len(csv_paths) == EXPECTED_CSVS, f"Expected {EXPECTED_CSVS} CSVs, found {len(csv_paths)}"
    total_rows = 0
    names: list[str] = []
    for cp in csv_paths:
        raw = cp.read_bytes()
        assert b"\r\n" not in raw, f"CRLF line endings in {cp.name}"
        text = raw.decode("utf-8")
        rows = list(csv.reader(text.splitlines()))
        assert len(rows) >= 2, f"Empty or header-only CSV: {cp.name}"
        ncols = len(rows[0])
        for r_idx, row in enumerate(rows[1:], start=2):
            assert len(row) == ncols, f"Ragged row {r_idx} in {cp.name}: {len(row)} != {ncols}"
        total_rows += len(rows) - 1
        names.append(cp.name)
    assert total_rows == EXPECTED_CSV_ROWS, f"Expected {EXPECTED_CSV_ROWS} total CSV rows, got {total_rows}"

    # Verify every CSV is cross-referenced in README.md, data/README.md, and the manuscript
    for rel in ("README.md", "data/README.md", "paper/automorphic_physics_and_arithmetic_geometry.md"):
        doc = (REPO_ROOT / rel).read_text(encoding="utf-8")
        missing = [n for n in names if n not in doc]
        assert not missing, f"CSVs missing from {rel}: {missing}"
    return f"{len(csv_paths)} UTF-8/LF CSVs, {total_rows:,} certified rows, 100% cross-listed across 3 docs"


def check_json_catalog() -> str:
    jpath = REPO_ROOT / "data" / "published_errata_and_atlases.json"
    data = json.loads(jpath.read_text(encoding="utf-8"))
    errata = data.get("published_errata_and_refutations", [])
    assert len(errata) == EXPECTED_ERRATA, f"Expected {EXPECTED_ERRATA} errata, got {len(errata)}"
    expected_keys = {"id", "authors", "arxiv", "location", "defect", "correction", "verification_metric"}
    for idx, item in enumerate(errata, start=1):
        assert set(item.keys()) == expected_keys, f"Erratum #{idx} schema mismatch: {set(item.keys())}"
        assert item["id"] == f"ERR-{idx:02d}", f"Unexpected erratum id {item['id']} at index {idx}"
    inv = data.get("headline_spectral_invariants", {})
    assert len(inv) == EXPECTED_INVARIANT_BLOCKS, f"Expected {EXPECTED_INVARIANT_BLOCKS} invariant blocks, got {len(inv)}"
    empty_blocks = [k for k, v in inv.items() if not v]
    assert not empty_blocks, f"Empty invariant blocks: {empty_blocks}"
    return f"{len(errata)}/{EXPECTED_ERRATA} uniform 7-key errata & {len(inv)}/{EXPECTED_INVARIANT_BLOCKS} non-empty invariant blocks"


def check_markdown_tables_and_links() -> str:
    md_paths = sorted(REPO_ROOT.rglob("*.md"))
    table_rows_checked = 0
    links_checked = 0
    for mp in md_paths:
        rel = mp.relative_to(REPO_ROOT)
        lines = mp.read_text(encoding="utf-8").splitlines()
        in_table = False
        expected_cols = 0
        for idx, line in enumerate(lines, start=1):
            if line.lstrip().startswith("|") and line.rstrip().endswith("|"):
                cols = len(split_gfm_cells(line))
                if not in_table:
                    in_table = True
                    expected_cols = cols
                else:
                    assert cols == expected_cols, (
                        f"Broken GFM table in {rel}:{idx} (expected {expected_cols} cols, got {cols})"
                    )
                table_rows_checked += 1
            else:
                in_table = False
                expected_cols = 0

        text = "\n".join(lines)
        for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#")[0]
            if not path_part:
                continue
            resolved = (mp.parent / path_part).resolve()
            assert resolved.exists(), f"Broken relative link in {rel}: {target}"
            links_checked += 1
    return f"{len(md_paths)} Markdown files, {table_rows_checked} GFM table rows balanced, {links_checked} relative links resolved"


def check_manuscript_math_toc_and_figures() -> str:
    paper_path = REPO_ROOT / "paper" / "automorphic_physics_and_arithmetic_geometry.md"
    paper = paper_path.read_text(encoding="utf-8")
    lines = paper.splitlines()

    # 1. KaTeX inline $ and display $$ balance
    in_code = False
    disp_open = False
    for idx, line in enumerate(lines, start=1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.count("$$") == 1:
            disp_open = not disp_open
        clean = re.sub(r"`[^`]*`", "", line).replace(r"\$", "").replace("$$", "")
        assert clean.count("$") % 2 == 0, f"Odd unescaped '$' on manuscript line {idx}"
        for m in re.finditer(r"(?<!\\)\$(?!\$)([^$]+?)(?<!\\)\$", clean):
            inner = m.group(1)
            assert not (inner.startswith(" ") or inner.endswith(" ")), (
                f"Inline KaTeX span with leading/trailing space at line {idx}: {m.group(0)}"
            )
    assert not disp_open, "Unclosed '$$' display math block in manuscript"

    # 2. TOC anchor slugs match H2 headings
    h2_slugs = {github_slug(l) for l in lines if l.startswith("## ")}
    toc_start = next(i for i, l in enumerate(lines) if l.strip() == "### Contents")
    toc_end = next(i for i in range(toc_start + 1, len(lines)) if l_is_rule(lines[i]))
    toc_count = 0
    for idx in range(toc_start + 1, toc_end):
        m = re.search(r"\(#([^)]+)\)", lines[idx])
        if m:
            slug = m.group(1)
            assert slug in h2_slugs, f"TOC anchor '#{slug}' (line {idx+1}) does not match any H2 heading"
            toc_count += 1
    assert toc_count >= 12, f"Expected >= 12 TOC entries, found {toc_count}"

    # 3. Strict sequential [1..EXPECTED_FIGURES] figure ordering & disk parity
    embeds = re.findall(r"!\[[^\]]*\]\((figures/fig(\d+)_[^)]+)\)", paper)
    nums = [int(n) for _, n in embeds]
    assert nums == list(range(1, EXPECTED_FIGURES + 1)), f"Non-sequential figure embeds: {nums}"
    disk_pngs = sorted(p.name for p in (REPO_ROOT / "paper" / "figures").glob("*.png"))
    embed_names = sorted(Path(path).name for path, _ in embeds)
    assert disk_pngs == embed_names, f"Disk PNG mismatch: {set(disk_pngs) ^ set(embed_names)}"

    # 4. Appendix & Section word cross-references resolve
    sec_heads = set(re.findall(r"^#{2,4}\s+(?:Appendix\s+)?(A\.\d+|\d+(?:\.\d+)?)", paper, re.M))
    missing_sec = sorted(set(re.findall(r"\bSection\s+(\d+(?:\.\d+)?)\b", paper)) - sec_heads)
    missing_app = sorted(set(re.findall(r"\bAppendix\s+(A\.\d+)\b", paper)) - sec_heads)
    assert not missing_sec, f"Broken Section references: {missing_sec}"
    assert not missing_app, f"Broken Appendix references: {missing_app}"

    return f"KaTeX balanced ({len(lines)} lines), {toc_count}/{toc_count} TOC anchors valid, {len(nums)}/{EXPECTED_FIGURES} sequential figures exact"


def l_is_rule(line: str) -> bool:
    return line.strip() == "---"


def check_bibtex_and_references() -> str:
    bib_path = REPO_ROOT / "paper" / "references.bib"
    bib = bib_path.read_text(encoding="utf-8")
    raw_entries = [e.strip() for e in re.split(r"\n(?=@)", bib) if e.strip().startswith("@")]
    assert len(raw_entries) == EXPECTED_BIB_ENTRIES, (
        f"Expected {EXPECTED_BIB_ENTRIES} BibTeX entries, got {len(raw_entries)}"
    )
    keys: set[str] = set()
    arxiv_to_keys: dict[str, list[str]] = {}
    for ent in raw_entries:
        m = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,", ent)
        assert m, f"Malformed BibTeX entry: {ent[:60]}"
        key = m.group(1)
        assert key not in keys, f"Duplicate BibTeX key: {key}"
        keys.add(key)
        depth = 0
        for ch in ent:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            assert depth >= 0, f"Unbalanced closing brace in BibTeX key {key}"
        assert depth == 0, f"Unbalanced braces in BibTeX key {key} (depth={depth})"
        for ax in set(re.findall(r"(?:arXiv:|eprint\s*=\s*\{)(\d{4}\.\d{4,5})", ent)):
            arxiv_to_keys.setdefault(ax, []).append(key)
    dups = {k: v for k, v in arxiv_to_keys.items() if len(v) > 1}
    assert not dups, f"Duplicate arXiv IDs in references.bib: {dups}"

    paper = (REPO_ROOT / "paper" / "automorphic_physics_and_arithmetic_geometry.md").read_text(encoding="utf-8")
    sel_idx = paper.index("## Selected References")
    body_arxivs = set(re.findall(r"(?:arXiv:|`|/)(\d{4}\.\d{4,5})(?:v\d+)?", paper[:sel_idx]))
    sel_arxivs = set(re.findall(r"(\d{4}\.\d{4,5})(?:v\d+)?", paper[sel_idx:]))
    bib_arxivs = set(re.findall(r"(\d{4}\.\d{4,5})(?:v\d+)?", bib))
    missing_bib = sorted(body_arxivs - bib_arxivs)
    missing_sel = sorted(body_arxivs - sel_arxivs)
    assert not missing_bib, f"Paper arXiv IDs missing from references.bib: {missing_bib}"
    assert not missing_sel, f"Paper arXiv IDs missing from Selected References: {missing_sel}"
    return f"{len(raw_entries)} unique brace-balanced BibTeX entries, 0 duplicate arXiv IDs, 100% ({len(body_arxivs)}) body arXiv coverage"


def check_engine_packages() -> str:
    import gln_adelic_spectral_engine as e_adelic
    import gln_automorphic_engine as e_auto
    import gln_frontier_engine as e_front
    import gln_higher_rank_engine as e_hr
    import gln_langlands_gravity_engine as e_lg
    import gln_quantum_bootstrap_engine as e_qb
    import gln_spectral_arithmetic_engine as e_sa

    expected = [
        (e_auto, "1.0.2"),
        (e_hr, "1.0.2"),
        (e_front, "1.0.2"),
        (e_sa, "1.0.2"),
        (e_adelic, "1.0.2"),
        (e_lg, "1.0.1"),
        (e_qb, "1.0.1"),
    ]
    for pkg, ver in expected:
        got = getattr(pkg, "__version__", None)
        assert got == ver, f"Unexpected version for {pkg.__name__}: {got!r} != {ver!r}"

    # Verify every documented gln_*_engine.<submodule> reference resolves to a real .py module
    sub_refs: set[str] = set()
    for rel in ("README.md", "engines/README.md", "paper/automorphic_physics_and_arithmetic_geometry.md"):
        doc = (REPO_ROOT / rel).read_text(encoding="utf-8")
        sub_refs.update(re.findall(r"gln_[a-z_]+_engine\.[a-z0-9_]+", doc))
    missing_mods = []
    for ref in sorted(sub_refs):
        pkg_name, sub_name = ref.split(".", 1)
        if not (REPO_ROOT / "engines" / pkg_name / f"{sub_name}.py").exists():
            missing_mods.append(ref)
    assert not missing_mods, f"Documented engine submodules missing on disk: {missing_mods}"
    return f"7/7 engine packages import cleanly (5x v1.0.2 + 2x v1.0.1) & {len(sub_refs)}/{len(sub_refs)} documented submodules verified"


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Automorphic Physics & Arithmetic Geometry — Publication Integrity Audit")
    print("=" * 78)
    checks = [
        ("1. CSV Atlases & Cross-Listing", check_csv_atlases),
        ("2. Master JSON Errata & Invariants", check_json_catalog),
        ("3. GFM Markdown Tables & Relative Links", check_markdown_tables_and_links),
        ("4. Manuscript KaTeX, TOC, & Figures", check_manuscript_math_toc_and_figures),
        ("5. BibTeX & Selected References Coverage", check_bibtex_and_references),
        ("6. Packaged C11/Python Engine Versions", check_engine_packages),
    ]
    for label, fn in checks:
        tc = time.perf_counter()
        detail = fn()
        print(f"  [PASS] {label:<42s} ({time.perf_counter() - tc:4.2f}s) | {detail}")
    print("=" * 78)
    print(f"ALL {len(checks)}/{len(checks)} PUBLICATION INTEGRITY CHECKS PASSED IN {time.perf_counter() - t0:.2f}s.")
    print("=" * 78)


if __name__ == "__main__":
    main()
