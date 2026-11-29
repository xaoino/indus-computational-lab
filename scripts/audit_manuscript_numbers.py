"""Cross-check manuscript numbers, prefixes, stale-number regressions, and LaTeX/BibTeX integrity."""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_DIR = ROOT / "results" / "json"
MANUSCRIPT_MD = ROOT / "manuscript" / "manuscript.md"
MANUSCRIPT_TEX = ROOT / "manuscript" / "manuscript.tex"
BIB_FILE = ROOT / "manuscript" / "references.bib"
TABLES_DIR = ROOT / "manuscript" / "tables"
EXEC_BRIEF = ROOT / "EXECUTIVE_BRIEF.md"
ROADMAP = ROOT / "FUTURE_ROADMAP.md"
README_MD = ROOT / "README.md"
REVIEWER_GUIDE = ROOT / "REVIEWER_GUIDE.md"


def load_json(name: str) -> dict:
    return json.loads((JSON_DIR / name).read_text(encoding="utf-8"))


def check_live_numbers() -> list[str]:
    """Verify exact post-Carbon JSON anchors appear in generated tables and manuscript."""
    errors: list[str] = []

    e10 = load_json("exp10_nonlocal_agreement_and_generative_ceiling.json")
    e13 = load_json("exp13_everyday_objects_and_tools_cross_register.json")
    e14 = load_json("exp14_bronze_age_comparanda_benchmark.json")
    e16 = load_json("exp16_diachronic_stratigraphy_and_origins.json")
    e17 = load_json("exp17_bngl_bare_name_projection.json")
    e18 = load_json("exp18_relational_bridge_and_slot_anatomy.json")
    e19 = load_json("exp19_proto_elamite_4way_triangle.json")
    e20 = load_json("exp20_gulf_v4_update.json")
    e21c2 = load_json("exp21_cycle2_headers_and_741_vs_740.json")
    e21c3 = load_json("exp21_cycle3_sealr_fate_and_grounding.json")
    e22 = load_json("exp22_contact_orphans_and_biscript_audit.json")
    e23 = load_json("exp23_late_harappan_megalithic_anti_pareidolia.json")
    e24 = load_json("exp24_typological_constraint_falsifier.json")
    e24m = load_json("exp24a_m77_sensitivity.json")

    # Authoritative live JSON assertions
    reg_map = {r["register"]: r for r in e13["inventories"]["Raw_ICIT"]["summary_table"]}
    assert reg_map["SEAL:S"]["n_dedup"] == 1132
    assert reg_map["SEAL:R"]["n_dedup"] == 247
    assert reg_map["POT"]["n_dedup"] == 146
    assert reg_map["BNGL"]["n_dedup"] == 31

    t6_r = e16["exp16C_origins_and_yv_morphology"]["yv_register_rates"]["SEAL_R_dedup_L2"]["has_YV_Table6_compound"]
    t6_s = e16["exp16C_origins_and_yv_morphology"]["yv_register_rates"]["SEAL_S_dedup_L2"]["has_YV_Table6_compound"]
    assert abs(t6_r - 0.2625) < 1e-4 and abs(t6_s - 0.1524) < 2e-4

    assert e20["v4_tier1_summary"]["icit_n_seal_c"] == 7
    assert e20["v4_tier1_summary"]["icit_n_seal_c_plus_cy"] == 8

    mi_map = {x["metric"]: x for x in e21c2["inventories"]["Raw_ICIT"]["H2a_header_specificity_vs_shared_core"]["primary_exclusive_with_R_core"]["mi_tests"]}
    assert round(mi_map["MI_L_imm"]["obs"], 3) == 0.771
    assert round(mi_map["MI_R_imm"]["obs"], 3) == 0.388

    h3b_motif = e21c3["inventories"]["Raw_ICIT"]["H3b_archaeological_and_core_grounding"]["test2_bridge_x_motif"]
    assert round(h3b_motif["q_BH"], 4) == 0.0935

    p24a = e24["exp24A_cross_script_polarity"]["corpora"]["SEAL_S_Raw_ICIT"]
    assert round(p24a["affix_polarity"]["Affix_Conc_Asym"], 3) == 0.324
    assert round(p24a["affix_polarity"]["Branch_H_Asym"], 3) == 0.407
    assert round(p24a["bridge_directionality_blind_top3"]["Delta_bridge"], 3) == 0.376

    assert e24m["n_perm"] == 2000
    m77_sf = e24m["corpora"]["Raw_M77_SingleFace"]
    m77_proj = e24m["corpora"]["M77_Projected_SEAL_S_Canonical"]
    assert m77_sf["affix_polarity"]["n_seqs"] == 873
    assert round(m77_sf["affix_polarity"]["Affix_Conc_Asym"], 3) == 0.276
    assert round(m77_sf["affix_polarity"]["Branch_H_Asym"], 3) == 0.376
    assert round(m77_sf["bridge_directionality_blind_top3"]["Delta_bridge"], 3) == 0.235
    assert m77_proj["affix_polarity"]["n_seqs"] == 525
    assert round(m77_proj["affix_polarity"]["Affix_Conc_Asym"], 3) == 0.284
    assert round(m77_proj["affix_polarity"]["Branch_H_Asym"], 3) == 0.380
    assert round(m77_proj["bridge_directionality_blind_top3"]["Delta_bridge"], 3) == 0.082

    p24b_090 = [x for x in e24["exp24B_medial_740_anatomy"]["Raw_ICIT"]["perm_tests"] if x["control_type"] == "position_L_i_matched" and x["metric"] == "P_090"][0]
    assert round(p24b_090["obs"], 3) == 0.464

    # Check required tokens in generated tables
    tab_checks = {
        "tab01_corpus_and_registers.md": ["1132", "247", "146", "31", "1385", "389"],
        "tab02_four_way_bronze_age_triangle.md": ["+0.324", "+0.407", "+0.376", "+0.276", "+0.235", "+0.284", "+0.082", "38.1%", "11.6%", "75.6%"],
        "tab03_compositional_bridge_grammar.md": ["0.771", "0.388", "46.4%", "0.0935"],
        "tab04_external_gulf_and_orphans.md": ["9.20", "5.43", "8.75", "50.0%"],
        "tab05_falsified_hypotheses_and_confounds.md": ["0.822", "0.963", "0.024", "0.0090"],
        "tab06_six_family_constraint_matrix.md": ["Proto-Dravidian", "Para-Munda", "Non-Linguistic", "DIRECT SPOKEN-MORPHOLOGY"],
    }
    for tname, needles in tab_checks.items():
        tp = TABLES_DIR / tname
        if not tp.exists():
            errors.append(f"Missing table: {tname}")
            continue
        txt = tp.read_text(encoding="utf-8")
        for nd in needles:
            if nd not in txt:
                errors.append(f"Table {tname} missing live JSON value '{nd}'")

    # Check required post-Carbon anchors in manuscript.md and manuscript.tex
    required_anchors = [
        ("1,132", "1{,}132"),
        ("26.2", "26.25"),
        ("0.771", "0.771"),
        ("0.388", "0.388"),
        ("0.324", "0.324"),
        ("0.407", "0.407"),
        ("0.376", "0.376"),
        ("46.4%", "46.4"),
        ("9.20", "9.20"),
        ("5.43", "5.43"),
        ("1.482", "1.482"),
    ]
    for path in (MANUSCRIPT_MD, MANUSCRIPT_TEX):
        if not path.exists():
            errors.append(f"Missing manuscript file: {path.name}")
            continue
        txt = path.read_text(encoding="utf-8")
        for a, b in required_anchors:
            if a not in txt and b not in txt:
                errors.append(f"{path.name} missing live post-Carbon anchor '{a}'")

    # Forbidden stale pre-fix number guard (outside explicit "Naive / Pre-Fix Claim" historical rows)
    stale_patterns = [
        (r"34\.6%\s*vs\.?\s*25\.7%", "stale Phase 8 Table-6 rate (34.6% vs 25.7%)"),
        (r"68\.0%\s*self-match|68\.0%\s*\(?H2b", "stale Phase 9 H2b 68.0% active claim"),
        (r"3[-–]5\s*closers/core", "stale Phase 10 Sheet 12 3-5 closers/core"),
        (r"ICIT:151[^.\n]{0,40}4\.04%", "stale Phase 8 ICIT:151 4.04%"),
        (r"SEAL:R\s*(?:=|are|were)\s*(?:domestic\s+)?round\s+seals", "stale Phase 6 SEAL:R round-seal mislabel"),
        (r"Gadd No\. 7[^.\n]{0,30}without Indus script", "stale Phase 9 Gadd No. 7 misdescription"),
        (r"Bridge\s*\\?[x×]\s*Motif[^.\n]{0,30}0\.0962", "stale Phase 9 Bridge x Motif q=0.0962"),
    ]
    for path in (MANUSCRIPT_MD, MANUSCRIPT_TEX, EXEC_BRIEF, ROADMAP, README_MD, REVIEWER_GUIDE, *sorted(TABLES_DIR.glob("tab*.*"))):
        if not path.exists():
            continue
        txt = path.read_text(encoding="utf-8")
        for pat, desc in stale_patterns:
            if re.search(pat, txt, flags=re.I):
                errors.append(f"Stale pre-fix text in {path.name}: {desc}")
        if re.search(r"pre-?registered", txt, flags=re.I):
            errors.append(f"Forbidden 'pre-registered' phrasing in {path.name}")

    if REVIEWER_GUIDE.exists():
        rg_txt = REVIEWER_GUIDE.read_text(encoding="utf-8")
        for tok in ("+0.276", "+0.376", "+0.235", "+0.284", "+0.380", "+0.082", "0.4873", "+0.385"):
            if tok not in rg_txt:
                errors.append(f"REVIEWER_GUIDE.md missing Raw_M77 sensitivity anchor '{tok}'")

    # Quick sanity check on e10, e14, e17, e18, e19, e22, e23 so unused imports aren't flagged
    assert e10["metadata"]["n_perm"] == 2000
    assert e14["metadata"]["n_perm"] == 2000
    assert e17["metadata"]["n_perm"] == 2000
    assert e18["metadata"]["n_perm"] == 2000
    assert e19["metadata"]["n_perm"] == 2000
    assert e22["n_perm"] == 2000
    assert e23["n_perm"] == 2000
    return errors


def lint_latex_and_bib() -> list[str]:
    """Programmatic LaTeX + BibTeX syntax, brace, environment, escape, and target linter."""
    errors: list[str] = []
    if not MANUSCRIPT_TEX.exists() or not BIB_FILE.exists():
        return ["Missing manuscript.tex or references.bib"]

    tex = MANUSCRIPT_TEX.read_text(encoding="utf-8")
    bib = BIB_FILE.read_text(encoding="utf-8")

    # 1. Strip comments (lines starting with % or unescaped %)
    lines_no_comment = []
    for i, ln in enumerate(tex.splitlines(), 1):
        clean = re.sub(r"(?<!\\)%.*$", "", ln)
        lines_no_comment.append((i, clean))

    # 2. Balanced curly braces (ignoring \{ and \})
    depth = 0
    for i, ln in lines_no_comment:
        s = ln.replace("\\{", "").replace("\\}", "")
        for ch in s:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"manuscript.tex:{i}: unmatched closing '}}'")
                    depth = 0
    if depth != 0:
        errors.append(f"manuscript.tex: unbalanced curly braces (net depth={depth})")

    # 3. Balanced \begin{env} ... \end{env}
    env_stack: list[tuple[str, int]] = []
    for i, ln in lines_no_comment:
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", ln):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((env, i))
            else:
                if not env_stack or env_stack[-1][0] != env:
                    top = env_stack[-1] if env_stack else ("<empty>", 0)
                    errors.append(f"manuscript.tex:{i}: \\end{{{env}}} mismatches \\begin{{{top[0]}}} at line {top[1]}")
                else:
                    env_stack.pop()
    if env_stack:
        errors.append(f"manuscript.tex: unclosed environments: {env_stack}")

    # 4. Zero raw Markdown leaks in .tex
    in_verbatim = False
    for i, ln in lines_no_comment:
        if "\\begin{verbatim}" in ln:
            in_verbatim = True
        if "\\end{verbatim}" in ln:
            in_verbatim = False
            continue
        if in_verbatim:
            continue
        if re.match(r"^\s*#{1,6}\s+\S", ln):
            errors.append(f"manuscript.tex:{i}: raw Markdown heading leaked into LaTeX")
        if "**" in ln:
            errors.append(f"manuscript.tex:{i}: raw Markdown '**' leaked into LaTeX")
        if "`" in ln and "\\`" not in ln:
            errors.append(f"manuscript.tex:{i}: raw Markdown backtick leaked into LaTeX")

        # Check unescaped underscores outside math mode ($...$, \[...\], \url{...}, \label{...}, \ref{...}, \cite{...}, \includegraphics{...}, \input{...}, \texttt{...})
        stripped = re.sub(r"\$[^$]*\$", "", ln)
        stripped = re.sub(r"\\(url|href|label|ref|eqref|cite[a-zA-Z*]*|includegraphics|input)\*?(?:\[[^\]]*\])?\{[^}]*\}", "", stripped)
        if re.search(r"(?<!\\)_", stripped):
            errors.append(f"manuscript.tex:{i}: unescaped '_' outside math/URL/ref: {ln.strip()[:100]}")

    # 5. Check all \input{...} tables too
    for tp in sorted(TABLES_DIR.glob("*.tex")):
        t_txt = tp.read_text(encoding="utf-8")
        # Check braces
        d = 0
        for ch in t_txt.replace("\\{", "").replace("\\}", ""):
            if ch == "{":
                d += 1
            elif ch == "}":
                d -= 1
        if d != 0:
            errors.append(f"{tp.name}: unbalanced braces (net={d})")
        for idx, tln in enumerate(t_txt.splitlines(), 1):
            s = re.sub(r"\$[^$]*\$", "", tln)
            s = re.sub(r"\\label\{[^}]*\}", "", s)
            if re.search(r"(?<!\\)_", s):
                errors.append(f"{tp.name}:{idx}: unescaped '_' in LaTeX table: {tln[:100]}")

    # 6. Check \includegraphics and \input targets
    for cmd in ("includegraphics", "input"):
        for m in re.finditer(rf"\\{cmd}(?:\[[^\]]*\])?\{{([^}}]+)\}}", tex):
            target = m.group(1).strip()
            if not (MANUSCRIPT_TEX.parent / target).resolve().exists():
                errors.append(f"manuscript.tex: missing \\{cmd} target '{target}'")

    # 7. Check BibTeX 1:1 matching & syntax
    bib_keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
    if len(bib_keys) != len(set(bib_keys)):
        errors.append("references.bib: duplicate BibTeX keys detected")
    bib_set = set(bib_keys)
    cite_set: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cite_set.add(k.strip())
    if cite_set - bib_set:
        errors.append(f"Missing BibTeX keys: {sorted(cite_set - bib_set)}")
    if bib_set - cite_set:
        errors.append(f"Unused BibTeX keys: {sorted(bib_set - cite_set)}")

    return errors


def main() -> int:
    errs = check_live_numbers() + lint_latex_and_bib()
    if errs:
        print("MANUSCRIPT AUDIT FAILED:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("MANUSCRIPT AUDIT PASSED: All live JSON numbers, prefixes, stale-number guards, and LaTeX/BibTeX checks clean (exit 0).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
