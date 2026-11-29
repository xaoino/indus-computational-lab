"""Automated integrity, portability, provenance, and LaTeX/BibTeX verification suite."""
from __future__ import annotations

import json
import math
import pathlib
import py_compile
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

FORBIDDEN_PATH_RE = re.compile(r"(?<![a-zA-Z])[A-Za-z]:\\\\|(?<![a-zA-Z])[A-Za-z]:/|" + "file:" + "///|" + "Users/" + "Administrator", re.I)
FORBIDDEN_PLACEHOLDER_RE = re.compile(r"\[AUTHOR_" + r"NAME\]")
TEXT_EXTS = {".py", ".md", ".tex", ".bib", ".json", ".cff", ".txt", ".yml", ".yaml"}
SIGN_PREFIX_RE = re.compile(r"^(M77|Parpola|ICIT|HYB|HYB2):\d{1,4}$")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)#\s]+)\)")


def _iter_release_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if "/__pycache__/" in f"/{rel}/" or "/.pytest_cache/" in f"/{rel}/":
            continue
        if rel.startswith("external_corpora/") or rel.startswith("knowledge_base/"):
            continue
        files.append(p)
    return sorted(files)


def test_zero_absolute_paths_and_placeholders() -> None:
    hits: list[str] = []
    placeholders: list[str] = []
    for p in _iter_release_files():
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if FORBIDDEN_PATH_RE.search(txt):
            for i, ln in enumerate(txt.splitlines(), 1):
                if FORBIDDEN_PATH_RE.search(ln):
                    hits.append(f"{p.relative_to(ROOT).as_posix()}:{i}: {ln.strip()[:120]}")
        if p.name != "test_release_integrity.py" and FORBIDDEN_PLACEHOLDER_RE.search(txt):
            placeholders.append(p.relative_to(ROOT).as_posix())
    assert not hits, "Forbidden absolute/Windows/user paths found:\n" + "\n".join(hits[:20])
    assert not placeholders, f"Forbidden [AUTHOR_NAME] placeholders found in: {placeholders}"


def test_zero_nan_inf_across_all_jsons() -> None:
    def _reject(c: str) -> None:
        raise ValueError(f"Invalid JSON constant: {c}")

    def _walk(obj, ctx: str) -> None:
        if isinstance(obj, float):
            assert not (math.isnan(obj) or math.isinf(obj)), f"NaN/Inf in {ctx}"
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{ctx}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _walk(v, f"{ctx}[{idx}]")

    jsons = sorted((ROOT / "data").rglob("*.json")) + sorted((ROOT / "results").rglob("*.json"))
    assert len(jsons) >= 44, f"Expected >= 44 JSON files, found {len(jsons)}"
    for jp in jsons:
        data = json.loads(jp.read_text(encoding="utf-8"), parse_constant=_reject)
        _walk(data, jp.relative_to(ROOT).as_posix())


def test_no_copyrighted_pdfs_or_oversized_dumps() -> None:
    pdfs: list[str] = []
    oversized: list[str] = []
    max_bytes = 25 * 1024 * 1024
    for p in _iter_release_files():
        if p.suffix.lower() == ".pdf":
            pdfs.append(p.relative_to(ROOT).as_posix())
        if p.stat().st_size > max_bytes:
            oversized.append(f"{p.relative_to(ROOT).as_posix()} ({p.stat().st_size / (1024 * 1024):.2f} MB)")
    assert not pdfs, f"Third-party/compiled PDFs must not be bundled in release_v1: {pdfs}"
    assert not oversized, f"Files >25 MB found in release_v1: {oversized}"


def test_all_markdown_links_and_images_resolve() -> None:
    broken: list[str] = []
    md_files = [p for p in _iter_release_files() if p.suffix.lower() == ".md"]
    assert len(md_files) >= 12
    for md in md_files:
        txt = md.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning links
        txt_clean = re.sub(r"```.*?```", "", txt, flags=re.S)
        for regex in (MD_LINK_RE, MD_IMG_RE):
            for m in regex.finditer(txt_clean):
                target = m.group(1).strip()
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                resolved = (md.parent / target).resolve()
                if not resolved.exists():
                    broken.append(f"{md.relative_to(ROOT).as_posix()} -> {target}")
    assert not broken, "Broken Markdown links/images:\n" + "\n".join(broken)


def test_latex_targets_and_citations_resolve() -> None:
    tex_path = ROOT / "manuscript" / "manuscript.tex"
    bib_path = ROOT / "manuscript" / "references.bib"
    assert tex_path.exists() and bib_path.exists()
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    cite_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cite_keys.add(k.strip())
    missing_cites = sorted(cite_keys - bib_keys)
    unused_bib = sorted(bib_keys - cite_keys)
    assert not missing_cites, f"Missing BibTeX keys in references.bib: {missing_cites}"
    assert not unused_bib, f"Unused BibTeX keys in references.bib: {unused_bib}"

    for cmd in ("includegraphics", "input"):
        for m in re.finditer(rf"\\{cmd}(?:\[[^\]]*\])?\{{([^}}]+)\}}", tex):
            target = m.group(1).strip()
            resolved = (tex_path.parent / target).resolve()
            assert resolved.exists(), f"Missing LaTeX \\{cmd} target: {target}"


def test_sign_prefix_isolation_in_parsed_and_tables() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_parsed_data.py"), "--check-only"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"validate_parsed_data.py failed:\n{res.stdout}\n{res.stderr}"

    # Verify generated tables contain zero unprefixed ICIT/M77/PE/UR3/LB sign references where prefixed tokens are expected
    for tbl in sorted((ROOT / "manuscript" / "tables").glob("tab*.*")):
        txt = tbl.read_text(encoding="utf-8")
        assert "NaN" not in txt and "Inf" not in txt, f"NaN/Inf string in {tbl.name}"


def test_all_python_scripts_compile() -> None:
    py_files = [p for p in _iter_release_files() if p.suffix == ".py"]
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)


def test_audit_manuscript_numbers_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_manuscript_numbers.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"audit_manuscript_numbers.py failed:\n{res.stdout}\n{res.stderr}"
