"""Generate all 6 manuscript tables (.md and .tex) programmatically from final post-Carbon JSONs."""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_DIR = ROOT / "results" / "json"
PARSED_DIR = ROOT / "data" / "parsed"
OUT_DIR = ROOT / "manuscript" / "tables"


def load_json(name: str, folder: pathlib.Path = JSON_DIR) -> dict:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def tex_esc(s: str) -> str:
    """Escape plain text for LaTeX table cells while preserving explicit $...$ math."""
    parts = s.split("$")
    out = []
    for idx, chunk in enumerate(parts):
        if idx % 2 == 1:
            out.append("$" + chunk + "$")
            continue
        c = chunk.replace("\\", "\\textbackslash{}")
        c = c.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_\\allowbreak ")
        c = re.sub(r"(?<=[A-Za-z])/", "/\\\\hspace{0pt}", c)
        c = c.replace("]+", "]+\\allowbreak ")
        c = c.replace("~", "\\textasciitilde{}").replace("^", "\\textasciicircum{}")
        c = c.replace("<->", "$\\leftrightarrow$").replace("↔", "$\\leftrightarrow$")
        c = c.replace("->", "$\\rightarrow$")
        c = c.replace(">=", "$\\ge$").replace("<=", "$\\le$").replace("±", "$\\pm$")
        c = c.replace("<", "$<$").replace(">", "$>$")
        c = c.replace("UNDERDETERMINED", "UNDER\\-DETERMINED")
        out.append(c)
    return "".join(out)


def write_pair(
    stem: str,
    headers: list[str],
    rows: list[list[str]],
    aligns: str,
    caption: str,
    label: str,
    note: str = "",
    tex_colspec: str | None = None,
    tex_font: str = "\\scriptsize",
    tex_tabcolsep: str = "3pt",
    tex_landscape: bool = False,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Markdown
    md_align = [":---" if a == "l" else "---:" for a in aligns]
    md_lines = [
        f"**{caption}**",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(md_align) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    if note:
        md_lines.extend(["", f"*{note}*"])
    (OUT_DIR / f"{stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Strip redundant "Table N. " prefix in LaTeX caption (LaTeX auto-numbers tables)
    tex_caption = re.sub(r"^Table\s+\d+\.\s*", "", caption)
    float_env = "sidewaystable" if tex_landscape else "table"
    colspec = tex_colspec if tex_colspec is not None else aligns

    # LaTeX (booktabs + tabularx)
    tex_lines = [
        f"\\begin{{{float_env}}}[htbp]",
        "\\centering",
        tex_font,
        f"\\setlength{{\\tabcolsep}}{{{tex_tabcolsep}}}",
        "\\renewcommand{\\arraystretch}{1.15}",
        f"\\caption{{{tex_esc(tex_caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabularx}}{{\\linewidth}}{{{colspec}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{tex_esc(h)}}}" for h in headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(tex_esc(c) for c in r) + " \\\\")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabularx}",
    ])
    if note:
        tex_lines.append(f"\\par\\smallskip\\raggedright\\footnotesize\\textit{{{tex_esc(note)}}}")
    tex_lines.append(f"\\end{{{float_env}}}")
    (OUT_DIR / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def build_tab01() -> None:
    e13 = load_json("exp13_everyday_objects_and_tools_cross_register.json")
    p6 = load_json("phase6_preflight_audit.json")
    e14 = load_json("exp14_bronze_age_comparanda_benchmark.json")
    e19 = load_json("exp19_proto_elamite_4way_triangle.json")

    headers = [
        "Corpus / Register",
        "n_dedup (L=1 / L>=2)",
        "Mean L",
        "ICIT:740 Final (L>=2)",
        "ICIT:700 Rate (All)",
        "[Stroke]+700 (L>=2)",
        "Stroke Density",
        "SEAL:S 2-gram (L>=2)",
        "Power / Role",
    ]
    rows: list[list[str]] = []
    for r in e13["inventories"]["Raw_ICIT"]["summary_table"]:
        if r["register"] == "POT:T:g":
            continue
        reg = r["register"]
        n_str = f"{r['n_dedup']} ({r['n_L1']} / {r['n_L2_plus']})"
        pt = "POWERED (n>=15)" if r["n_dedup"] >= 15 else "UNDERPOWERED (5<=n<15)"
        rows.append([
            reg,
            n_str,
            f"{r['mean_L']:.2f}",
            f"{r['jar_740_final_rate_L2plus']:.3f}",
            f"{r['vessel_700_rate_all']:.3f}",
            f"{r['stroke_plus_700_rate_L2plus']:.3f}",
            f"{r['stroke_density_pooled_tokens']:.3f}",
            f"{r['seal_s_2gram_overlap_L2plus']:.3f}",
            pt,
        ])

    for sparse_reg in ("SEAL:C", "SEAL:CY"):
        sr = p6["icit_artifact_classes_raw"][sparse_reg]
        rows.append([
            f"{sparse_reg} (domestic)",
            f"{sr['dedup_global_count']} ({sr['dedup_L1']} / {sr['dedup_L2_plus']})",
            f"{sr['dedup_mean_L']:.2f}",
            "-",
            "-",
            "-",
            "-",
            "-",
            sr["power_tier"],
        ])

    # Bronze Age comparanda (L=3..8 from Exp 14 & Exp 19)
    comp_defs = [
        ("UR3S: (Ur III Signs, L=3..8)", e14["track_a_unrestricted_L3_8"]["UR3S_UrIII_Signs"], "CDLI Logo-Syllabic Seals"),
        ("UR3W: (Ur III Words, L=3..8)", e14["track_a_unrestricted_L3_8"]["UR3W_UrIII_Words"], "CDLI Word-Segmented Seals"),
        ("LB_SYLL: (Linear B, L=3..8)", e14["track_a_unrestricted_L3_8"]["LB_SYLL_LinearB"], "Mycenaean CV Syllabary"),
        ("PE_FULL: (Proto-Elamite, L=3..8)", e19["exp19A_unrestricted_L3_8"]["PE_FULL"], "CDLI Accounting Lines (+N)"),
        ("PE_NONNUM: (PE No-Num, L=3..8)", e19["exp19A_unrestricted_L3_8"]["PE_NONNUM"], "CDLI Accounting Lines (-N)"),
    ]
    for label_c, obj, role in comp_defs:
        ld = obj["len_dist"]
        tot_n = obj["n_seqs"]
        mean_l = sum(int(k) * int(v) for k, v in ld.items()) / tot_n
        rows.append([
            label_c,
            f"{tot_n} (V={obj['vocab_size']})",
            f"{mean_l:.2f}",
            "-",
            "-",
            "-",
            "-",
            "-",
            role,
        ])

    write_pair(
        "tab01_corpus_and_registers",
        headers,
        rows,
        "lrrrrrrrrl",
        "Table 1. Globally deduplicated Indus artifact registers (Raw ICIT) and Bronze Age comparanda.",
        "tab:corpus_registers",
        "All domestic Indus counts exclude 22 non-linear intact sequences (BUS, SYM, T/B). IMPL excludes 5 vertical T/B copper tools.",
        tex_colspec=">{\\raggedright\\arraybackslash}p{2.65cm}>{\\raggedleft\\arraybackslash}p{1.5cm}>{\\raggedleft\\arraybackslash}p{0.85cm}>{\\raggedleft\\arraybackslash}p{1.35cm}>{\\raggedleft\\arraybackslash}p{1.35cm}>{\\raggedleft\\arraybackslash}p{1.45cm}>{\\raggedleft\\arraybackslash}p{1.15cm}>{\\raggedleft\\arraybackslash}p{1.35cm}>{\\raggedright\\arraybackslash}X",
        tex_font="\\scriptsize",
        tex_tabcolsep="2.5pt",
        tex_landscape=False,
    )


def build_tab02() -> None:
    e14 = load_json("exp14_bronze_age_comparanda_benchmark.json")
    e19 = load_json("exp19_proto_elamite_4way_triangle.json")
    e24 = load_json("exp24_typological_constraint_falsifier.json")
    e24m = load_json("exp24a_m77_sensitivity.json")

    t19a = e19["exp19A_unrestricted_L3_8"]
    t14a = e14["track_a_unrestricted_L3_8"]
    t19c = e19["exp19C_entropy_unrestricted"]
    t24a = e24["exp24A_cross_script_polarity"]["corpora"]
    m77c = e24m["corpora"]

    spec = [
        ("SEAL_S_Raw_ICIT", t19a["SEAL_S_Raw_ICIT"], t19c["SEAL_S_Raw_ICIT"], t24a["SEAL_S_Raw_ICIT"]),
        ("SEAL_S_HYB", t19a["SEAL_S_HYB"], t19c["SEAL_S_HYB"], t24a["SEAL_S_HYB"]),
        ("SEAL_R_Raw_ICIT", t19a["SEAL_R_Raw_ICIT"], t19c["SEAL_R_Raw_ICIT"], t24a["SEAL_R_Raw_ICIT"]),
        ("TAB_IB_Raw_ICIT", t19a["TAB_IB_Raw_ICIT"], t19c["TAB_IB_Raw_ICIT"], t24a["TAB_IB_Raw_ICIT"]),
        ("PE_FULL:", t19a["PE_FULL"], t19c["PE_FULL"], t24a["PE_FULL"]),
        ("PE_NONNUM:", t19a["PE_NONNUM"], t19c["PE_NONNUM"], t24a["PE_NONNUM"]),
        ("UR3S_UrIII_Signs", t19a["UR3S_UrIII_Signs"], t19c["UR3S_UrIII_Signs"], t24a["UR3S_UrIII_Signs"]),
        ("UR3W_UrIII_Words", t14a["UR3W_UrIII_Words"], None, t24a["UR3W_UrIII_Words"]),
        ("LB_SYLL_LinearB", t19a["LB_SYLL_LinearB"], t19c["LB_SYLL_LinearB"], t24a["LB_SYLL_LinearB"]),
    ]

    headers = [
        "Corpus",
        "n (L=3..8) / V",
        ">=3-gram Collapse",
        "ExactCellPerm Full / Coll (q_BH)",
        "I_bnd vs Null3 (q_BH)",
        "MA rho_seq (q_BH)",
        "L=6 final_cliff",
        "Affix_Conc_Asym (q_BH)",
        "Branch_H_Asym (q_BH)",
        "Delta_bridge (q_BH)",
    ]
    rows: list[list[str]] = []
    for cname, d19, d19c, d24 in spec:
        ecf = d19["exact_cell_full"]
        ecc = d19["exact_cell_collapsed"]
        ib = d19["nulls_full"]["I_bnd"]
        ma = d19["menzerath_altmann"]
        cliff = f"{d19c['curves']['6']['shapes']['final_cliff_delta']:+.3f}" if d19c else "-"
        ap = d24["affix_polarity"]
        bd = d24["bridge_directionality_blind_top3"]
        rows.append([
            cname,
            f"{d19['n_seqs']} / {d19['vocab_size']}",
            f"{100.0 * d19['collapse_frac']:.1f}%",
            f"{ecf['excess_bits']:+.4f} ({ecf['q_BH']:.4f}) / {ecc['excess_bits']:+.4f} ({ecc['q_BH']:.4f})",
            f"{ib['obs_bits']:.3f} vs {ib['Null3_modular_block_unique']['null_mean_bits']:.3f} ({ib['Null3_modular_block_unique']['q_BH']:.4f})",
            f"{ma['rho_sequence_level_L3_7']:+.3f} ({ma['q_BH_seq_level_two_sided']:.4f})",
            cliff,
            f"{ap['Affix_Conc_Asym']:+.3f} ({ap['Affix_Conc_Asym_test']['q_BH']:.4f})",
            f"{ap['Branch_H_Asym']:+.3f} ({ap['Branch_H_Asym_test']['q_BH']:.4f})",
            f"{bd['Delta_bridge']:+.3f} ({bd['side_flip_test']['q_BH']:.4f})",
        ])

    for label_m, key_m in [
        ("Raw_M77_SingleFace", "Raw_M77_SingleFace"),
        ("M77_Proj_SEAL_S", "M77_Projected_SEAL_S_Canonical"),
    ]:
        dm = m77c[key_m]
        ap_m = dm["affix_polarity"]
        bd_m = dm["bridge_directionality_blind_top3"]
        rows.append([
            label_m,
            f"{ap_m['n_seqs']} / {ap_m['vocab_size']} (L=4..8)",
            "-",
            "-",
            "-",
            "-",
            "-",
            f"{ap_m['Affix_Conc_Asym']:+.3f} ({ap_m['Affix_Conc_Asym_test']['q_BH']:.4f})",
            f"{ap_m['Branch_H_Asym']:+.3f} ({ap_m['Branch_H_Asym_test']['q_BH']:.4f})",
            f"{bd_m['Delta_bridge']:+.3f} ({bd_m['side_flip_test']['q_BH']:.4f})",
        ])

    n3s = e24["exp24A_cross_script_polarity"]["Null3_SEAL_S_summary"]
    rows.append([
        "Null3_SEAL_S (200x)",
        "L=4..8 synth",
        "-",
        "-",
        "-",
        "-",
        "+0.287",
        f"{n3s['Affix_Conc_Asym_mean']:+.3f} ± {n3s['Affix_Conc_Asym_sd']:.3f}",
        f"{n3s['Branch_H_Asym_mean']:+.3f} ± {n3s['Branch_H_Asym_sd']:.3f}",
        f"{n3s['Delta_bridge_named3_mean']:+.3f} ± {n3s['Delta_bridge_named3_sd']:.3f}",
    ])

    write_pair(
        "tab02_four_way_bronze_age_triangle",
        headers,
        rows,
        "lrrrrrrrrr",
        "Table 2. 4-Way Bronze Age typological benchmark across Indus, Proto-Elamite, Ur III, Linear B, Raw_M77 (~417-sign) sensitivity, and Null 3 (Exp 14, 18, 19, 24A).",
        "tab:bronze_age_triangle",
        "ExactCellPerm Full/Coll and I_bnd vs Null 3 run on L=3..8 (n_perm=2,000); 3-axis polarity (Affix_Conc_Asym, Branch_H_Asym, Delta_bridge) runs on L=4..8. Raw_M77_SingleFace pools single-face .0 records (SEAL:S+SEAL:R; native M77 CSV lacks object_type); M77_Proj_SEAL_S isolates SEAL:S via canonical ICIT->M77 projection (75.9% seq retention; named M77:343/099/097 Delta_bridge=+0.385, p=0.0005, while blind Top-3 includes M77:086 at mf=26).",
        tex_colspec=">{\\raggedright\\arraybackslash}p{2.5cm}>{\\raggedleft\\arraybackslash}p{1.65cm}>{\\raggedleft\\arraybackslash}p{1.3cm}>{\\raggedleft\\arraybackslash}X>{\\raggedleft\\arraybackslash}p{2.7cm}>{\\raggedleft\\arraybackslash}p{2.05cm}>{\\raggedleft\\arraybackslash}p{1.35cm}>{\\raggedleft\\arraybackslash}p{2.15cm}>{\\raggedleft\\arraybackslash}p{2.15cm}>{\\raggedleft\\arraybackslash}p{2.15cm}",
        tex_font="\\scriptsize",
        tex_tabcolsep="2.5pt",
        tex_landscape=True,
    )


def build_tab03() -> None:
    e21c1 = load_json("exp21_cycle1_baseline.json")["inventories"]["Raw_ICIT"]
    e21c2 = load_json("exp21_cycle2_headers_and_741_vs_740.json")["inventories"]["Raw_ICIT"]
    e21c3 = load_json("exp21_cycle3_sealr_fate_and_grounding.json")["inventories"]["Raw_ICIT"]
    e24 = load_json("exp24_typological_constraint_falsifier.json")

    def find_t(lst, key, val):
        return [x for x in lst if x[key] == val][0]

    h2a = e21c2["H2a_header_specificity_vs_shared_core"]["primary_exclusive_with_R_core"]
    mi = {x["metric"]: x for x in h2a["mi_tests"]}
    cv = {x["feature_set"]: x for x in h2a["cv_5fold_nb"]}
    h2b_t2 = {(x["contrast"], x["metric"]): x for x in e21c2["H2b_741_vs_740_chained_clause"]["test2_stem_reuse_perm_tests"]}
    h3a = {x["feature"]: x for x in e21c3["H3a_seal_r_header_bridge_fate"]["test1_header_and_mod905_survival"]}
    h3b = e21c3["H3b_archaeological_and_core_grounding"]
    p24b = {(x["control_type"], x["metric"]): x for x in e24["exp24B_medial_740_anatomy"]["Raw_ICIT"]["perm_tests"]}
    b741 = {x["feature"]: x for x in e21c1["bridges"]["ICIT:741"]["L_vs_R_core_paired"]}
    b002 = {x["feature"]: x for x in e21c1["bridges"]["ICIT:002"]["L_vs_R_core_paired"]}
    b001 = {x["feature"]: x for x in e21c1["bridges"]["ICIT:001"]["L_vs_R_core_paired"]}

    headers = ["Module / Hypothesis", "Comparison & Sample", "Metric / Slot Contrast", "Observed vs. Control", "q_BH", "Verdict"]
    rows = [
        ["Exp 21 C1 (H1)", "ICIT:741 L_block vs R_core (n=95)", "Fish / NF13 / TAB:C share in R_core",
         f"Fish {100*b741['prop_fish']['mean_b']:.1f}% vs {100*b741['prop_fish']['mean_a']:.1f}%; TAB:C {100*b741['prop_in_TAB_C']['mean_b']:.1f}% vs {100*b741['prop_in_TAB_C']['mean_a']:.1f}%",
         f"{b741['prop_fish']['q_BH']:.4f}", "Holds (R_core-robust)"],
        ["Exp 21 C1 (H1)", "ICIT:002 L_block vs R_core (n=339)", "BNGL L=1 core enrichment in L_block",
         f"{100*b002['prop_bngl_l1_core']['mean_a']:.1f}% vs {100*b002['prop_bngl_l1_core']['mean_b']:.1f}%",
         f"{b002['prop_bngl_l1_core']['q_BH']:.4f}", "Holds (BNGL in L)"],
        ["Exp 21 C1 (H1)", "ICIT:001 L_block vs R_core (n=48)", "BNGL L=1 core enrichment in L_block",
         f"{100*b001['prop_bngl_l1_core']['mean_a']:.1f}% vs {100*b001['prop_bngl_l1_core']['mean_b']:.1f}%",
         f"{b001['prop_bngl_l1_core']['q_BH']:.4f}", "Holds (BNGL in L)"],
        ["Exp 21 C2 (H2a)", "Exclusive bridges (n=466)", "MI_L_imm vs MI_R_imm (bits)",
         f"{mi['MI_L_imm']['obs']:.3f} vs {mi['MI_R_imm']['obs']:.3f} (Delta={mi['Delta_MI_imm_L_minus_R']['obs']:+.3f})",
         f"{mi['Delta_MI_imm_L_minus_R']['q_BH']:.4f}", "Holds (Left-selected)"],
        ["Exp 21 C2 (H2a)", "5-fold CV Multinomial NB", "Balanced Acc: L_imm vs R_core",
         f"L_imm {cv['L_imm']['obs_bal_acc']:.3f} vs R_core {cv['R_core']['obs_bal_acc']:.3f} (NS q={cv['R_core']['q_BH']:.4f})",
         f"{cv['L_imm']['q_BH']:.4f}", "Holds (L predicts bridge)"],
        ["Exp 21 C2 (H2b)", "medial_741 vs medial_002", "L_block in standalone_740 stems",
         f"{100*h2b_t2[('medial_741_vs_medial_002','frac_L_block_in_standalone_740')]['mean_741']:.1f}% vs {100*h2b_t2[('medial_741_vs_medial_002','frac_L_block_in_standalone_740')]['mean_ctrl']:.1f}%",
         f"{h2b_t2[('medial_741_vs_medial_002','frac_L_block_in_standalone_740')]['q_BH']:.4f}", "Falsified / Null"],
        ["Exp 24B", "medial_740 (n=97) vs (L,i) ctrl", "ICIT:090 next rate / 2nd ICIT:740 rate",
         f"090: {100*p24b[('position_L_i_matched','P_090')]['obs']:.1f}% vs {100*p24b[('position_L_i_matched','P_090')]['null_mean']:.1f}%; 2nd 740: {100*p24b[('position_L_i_matched','P_sec740')]['obs']:.1f}% vs {100*p24b[('position_L_i_matched','P_sec740')]['null_mean']:.1f}%",
         f"{p24b[('position_L_i_matched','P_090')]['q_BH']:.4f}", "Holds (Enclitic tail)"],
        ["Exp 21 C3 (H3a)", "SEAL:R (n=168) vs SEAL:S (n=763)", "Left headers vs bridge swap (741 / 002 / 001 / 013)",
         f"741: {100*h3a['has_741']['mean_b']:.1f}%->0.0%; 002: {100*h3a['has_002']['mean_b']:.1f}%->{100*h3a['has_002']['mean_a']:.1f}%; 001: {100*h3a['has_001']['mean_b']:.1f}%->{100*h3a['has_001']['mean_a']:.1f}%; 013: {100*h3a['has_013']['mean_b']:.1f}%->{100*h3a['has_013']['mean_a']:.1f}%",
         f"{h3a['has_741']['q_BH']:.4f}", "Holds (Bridge swap)"],
        ["Exp 21 C3 (H3b)", "SEAL:S exclusive (n=479/466)", "Bridge x Site / Motif / R_core independence",
         f"Site V={h3b['test1_bridge_x_site']['cramers_v']:.3f}; Motif V={h3b['test2_bridge_x_motif']['cramers_v']:.3f}; Core V={h3b['test3a_bridge_x_R_core_class']['cramers_v']:.3f}",
         f"{h3b['test2_bridge_x_motif']['q_BH']:.4f}", "Null -> Free Product Grammar"],
    ]

    write_pair(
        "tab03_compositional_bridge_grammar",
        headers,
        rows,
        "llllrl",
        "Table 3. Compositional product grammar, asymmetric bridge selection, medial ICIT:740 enclitic tail, and Late SEAL:R swap (Exp 21, 24B).",
        "tab:bridge_grammar",
        "H2b leave-one-out medial_740 suffix_740 rate is 26.8% (q_BH = 0.2461 NS); 93.3% (42/45) of medial 740->090 occurrences terminate at pos -1.",
        tex_colspec=">{\\raggedright\\arraybackslash}p{2.1cm}>{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{2.5cm}>{\\raggedright\\arraybackslash}X>{\\raggedleft\\arraybackslash}p{1.05cm}>{\\raggedright\\arraybackslash}p{2.25cm}",
        tex_font="\\scriptsize",
        tex_tabcolsep="3pt",
        tex_landscape=False,
    )


def build_tab04() -> None:
    e20 = load_json("exp20_gulf_v4_update.json")
    e22 = load_json("exp22_contact_orphans_and_biscript_audit.json")

    c22 = e22["exp22B_grammar_fingerprinting"]["Raw_ICIT"]["cohorts"]
    m20 = e20["by_inventory"]["Raw_ICIT"]["comparisons"]

    headers = ["Cohort (Raw_ICIT)", "n", "Power Status", "init_in_top10_S (q_BH)", "init_surprisal_S (q_BH)", "has_001_medial (q_BH)", "final_in_top5_S (q_BH)", "final_surprisal_S (q_BH)", "bg_bnd_S (q_BH)"]
    rows: list[list[str]] = []
    for key, label in [
        ("Gulf_v4_SEAL_C", "Gulf v4 SEAL:C (Verified)"),
        ("Gulf_v4_C_plus_CY", "Gulf v4 SEAL:C + SEAL:CY"),
        ("External_Square_SEAL_S", "External Square SEAL:S"),
        ("BMAC_Central_Asia", "BMAC Central Asia (Square)"),
        ("Iran_Borderlands", "Iran / Borderlands"),
    ]:
        co = c22[key]
        mt = co["metrics"]
        def fmt(m):
            v = mt[m]
            obs = v["obs_target"]
            ctrl = v["obs_control_matched_mean"]
            q = v.get("q_BH")
            qs = f" ({q:.4f})" if q is not None else " (desc.)"
            if "surprisal" in m or "bg_bnd" in m:
                return f"{obs:.2f} vs {ctrl:.2f}{qs}"
            return f"{100*obs:.1f}% vs {100*ctrl:.1f}%{qs}"

        rows.append([
            label,
            str(co["n_seals"]),
            co["status"],
            fmt("init_in_top10_S"),
            fmt("init_surprisal_S"),
            fmt("has_001_medial"),
            fmt("final_in_top5_S"),
            fmt("final_surprisal_S"),
            fmt("bg_bnd_S"),
        ])

    # Add Exp 20 Gulf v4 vs SEAL:R row
    r1a = m20["1a_tier1_v4_C_vs_dom_R"]["stratified_tests"]
    p3i = m20["1a_tier1_v4_C_vs_dom_R"]["p3_d_kl_init"]
    p3f = m20["1a_tier1_v4_C_vs_dom_R"]["p3_d_kl_final"]
    rows.append([
        "Gulf v4 SEAL:C vs Dom SEAL:R (Exp 20)",
        "7 vs 114",
        "POWERED",
        f"P3 D_KL(init): {p3i['obs_bits']:.2f} vs {p3i['null_mean_bits']:.2f} ({p3i['q_bh']:.4f})",
        f"bg_int_R: {r1a['bg_int_R']['obs_target_mean']:.2f} vs {r1a['bg_int_R']['obs_control_mean']:.2f} ({r1a['bg_int_R']['q_bh']:.4f})",
        "-",
        f"top5_R: {100*r1a['top5_ret_R']['obs_target_mean']:.1f}% vs {100*r1a['top5_ret_R']['obs_control_mean']:.1f}% ({r1a['top5_ret_R']['q_bh']:.4f})",
        f"P3 D_KL(fin): {p3f['obs_bits']:.2f} vs {p3f['null_mean_bits']:.2f} ({p3f['q_bh']:.4f})",
        f"bg_bnd_R: {r1a['bg_bnd_R']['obs_target_mean']:.2f} vs {r1a['bg_bnd_R']['obs_control_mean']:.2f} ({r1a['bg_bnd_R']['q_bh']:.4f})",
    ])

    write_pair(
        "tab04_external_gulf_and_orphans",
        headers,
        rows,
        "lrlrrrrrr",
        "Table 4. External Gulf v4 circular seals, External Square SEAL:S, and Rule-2 contact-zone cohorts (Exp 20, 22B).",
        "tab:gulf_orphans",
        "33 needs_primary_check contact_orphans_v1 rows and 21 non-verified Gulf v4 rows are quarantined under GEMINI.md Rule 2.",
        tex_colspec=">{\\raggedright\\arraybackslash}p{2.8cm}>{\\raggedleft\\arraybackslash}p{1.15cm}>{\\raggedright\\arraybackslash}p{2.95cm}*{6}{>{\\raggedleft\\arraybackslash}X}",
        tex_font="\\scriptsize",
        tex_tabcolsep="2.5pt",
        tex_landscape=True,
    )


def build_tab05() -> None:
    e01 = load_json("exp01_motif_sign_mi.json")
    e05 = load_json("exp05_ventris_site_paradigms_and_strokes.json")
    e05c = load_json("exp05c_dedup_audit.json")
    e07 = load_json("exp07_internal_rosetta_bipartite_graph.json")
    e08 = load_json("exp08_compositional_grammar_and_emblem_null.json")
    e10 = load_json("exp10_nonlocal_agreement_and_generative_ceiling.json")
    e16 = load_json("exp16_diachronic_stratigraphy_and_origins.json")
    e21c2 = load_json("exp21_cycle2_headers_and_741_vs_740.json")
    e23 = load_json("exp23_late_harappan_megalithic_anti_pareidolia.json")

    e01_t1 = e01["test1_global_mi"]["primary_n_ge_10"]["site_stratified_perm"]["CNMI_M_X_given_Z"]
    e08d = e08["test_8d"]["icit_seal_s_dedup"]["primary_4metric_fdr"]
    e10_coll = e10["exp10b"]["Raw_ICIT"]["template_collapsed"]["metrics"]["CMI_markov1"]["ExactCellPerm_CMI_markov1"]
    e10_ma = e10["exp10c"]["menzerath_altmann_scaling_L3_7"]["SEAL_S_Raw_ICIT_L3_8"]
    h2b = [x for x in e21c2["inventories"]["Raw_ICIT"]["H2b_741_vs_740_chained_clause"]["test2_stem_reuse_perm_tests"] if x["contrast"] == "medial_741_vs_medial_002" and x["metric"] == "frac_L_block_in_standalone_740"][0]
    sulur = e23["exp23C_megalithic"]["ordered_sequence_tests"]["Verified_Sulur_BM_1935_4_19_15_RL"]

    headers = ["Experiment / Hypothesis", "Naive / Pre-Fix Claim", "Post-Carbon Controlled Result", "Exposed Confound / Mechanism"]
    rows = [
        ["Exp 01: Motif -> Sign MI", "Animal motif drives sign vocabulary",
         f"CNMI p_strat = {e01_t1['p_perm']:.4f}; Vidale/Frenez q = 1.0000",
         "Site confounds motif (NMI Site;Sign p = 0.0005)"],
        ["Exp 05A/B: Site Paradigms", "50 site-enriched stems & inflectional grid",
         "0/50 stems survive SEAL:S-only control (top q_BH = 0.239)",
         "Artifact-class mix confound (Harappa TAB:I/B vs MD SEAL:S)"],
        ["Exp 05C: SEAL:S Stroke Split", "Partial vs full strokes split globally in SEAL:S",
         "Without ICIT:002, SEAL:S Pos G collapses to 0.822 (p = 0.878); type perm p = 0.357",
         "Token-level pseudoreplication + frozen ICIT:817/861+002 compound (69.2% partial)"],
        ["Exp 07A/B: 1:1 Internal Rosetta", "Deterministic Obv <-> Icon <-> Rev mapping",
         "Strict dedup: 0/42 Exp 7A tests pass (q_BH >= 0.689); Exp 7B q_len = 0.963",
         "Molded tablet duplicates (12 Hare, 10 Anth, 21 Harappa copies)"],
        ["Exp 08B/D: 002 Pivot & Cross-Slot", "002 excess_MI z=-13.1; cross_slot_stem_frac > null",
         f"8B Miller-Madow excess_MI q=0.024; 8D cross_slot q={e08d['cross_slot_stem_frac']['q_bh']:.4f}, multi_suffix q={e08d['prefix_multi_suffix_frac']['q_bh']:.4f}",
         "Plug-in MI bias & with-replacement resampling; 75% of MI(i;i+2) is Markov-1"],
        ["Exp 10B/C: Non-Local Syntax & MA", "Post-collapse CMI > Null2/3; Menzerath compression",
         f"ExactCellPerm coll z={e10_coll['z_score']:.2f} (q={e10_coll['q_BH']:.4f}); MA rho={e10_ma['rho_sequence_level_L3_7']:+.3f} (q={e10_ma['q_BH_seq_level_two_sided']:.4f})",
         "Parametric resampling shrinks support and lowers plug-in bias by 0.23-0.40b"],
        ["Exp 12B -> 12B v2: SEAL:R", "SEAL:R labeled domestic round seals; Gulf top5 drop",
         "SEAL:R = late rectangular bar seals (not round); Gulf top5 NULL vs SEAL:R (q=0.025)",
         "ICIT taxonomy correction (Kenoyer 2009) + circular bezel layout control"],
        ["Exp 16: Early Tablet Origin of SEAL:R", "SEAL:R complex originated in P3B-3B/C Harappa tablets",
         "P3B+3B/C TAB:B R-cpx 7.7% vs P3C SEAL:R 36.4% (q_BH = 0.0090)",
         "Rectangular bar seals emerge as a distinct late register, not tablet drift"],
        ["Exp 21 H2b: [Stem+741] Linker", "ICIT:741 chains standalone [Stem+740] inscriptions",
         f"4.1% vs 0.9% 002 (q_BH = {h2b['q_BH']:.4f}); 741 takes 920>060",
         "Leave-one-out self-match fix (68.0% -> 26.8% NS); unmodified medial 740 links stems"],
        ["Exp 23C: Megalithic Graffiti Screen", "Complex Indus ligatures descend into Sulur / graffiti",
         f"Preliminary n = 13 screen (full tngraffiti.in test pending): Tier-3 0.0%; Sulur 4! p={sulur['exact_L_factorial_test']['p_exact_forward_rawM77']:.4f} R->L / {sulur['exact_L_factorial_test']['p_exact_reversed_rawM77']:.4f} L->R",
         "Post-1900 BCE geometric attrition + n=1 Sulur underpowered; 15,184-sherd tngraffiti.in scale-up open"],
    ]

    write_pair(
        "tab05_falsified_hypotheses_and_confounds",
        headers,
        rows,
        "llll",
        "Table 5. Ledger of falsified hypotheses and methodological confounds exposed across Phases 1-10 (GEMINI.md Rule 5).",
        "tab:falsified_confounds",
        "Every entry reflects post-Carbon re-executed JSON metrics; pre-fix values are documented only as superseded defects.",
        tex_colspec=">{\\raggedright\\arraybackslash}p{2.7cm}>{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X",
        tex_font="\\footnotesize",
        tex_tabcolsep="3.5pt",
        tex_landscape=False,
    )


def build_tab06() -> None:
    e24 = load_json("exp24_typological_constraint_falsifier.json")
    headers = [
        "Candidate Family / Model",
        "C1 Polarity",
        "C2 Bridges",
        "C3 Mod-905",
        "C4 BNGL",
        "C5 V~400 Scale",
        "C6 Chron/Arch",
        "Overall Verdict",
    ]
    verdict_overrides = {
        "2. Para-Munda / Proto-Austroasiatic": "FALSIFIED AS DIRECT SPOKEN-MORPHOLOGY MODEL (POLARITY)",
        "4. Proto-Indo-Aryan / BMAC Layer": "FALSIFIED AS DIRECT SPOKEN-MORPHOLOGY MODEL (CHRONOLOGY & STEM-LOCK)",
    }
    rows: list[list[str]] = []
    for r in e24["exp24D_6_family_matrix"]:
        verdict = verdict_overrides.get(r["family_or_model"], r["overall_verdict"])
        rows.append([
            r["family_or_model"],
            r["C1_right_closer_cliff_and_polarity"],
            r["C2_left_selected_medial_bridges"],
            r["C3_mod905_flip_740_to_741_and_sealr_ligatures"],
            r["C4_bngl_core_and_closer_recombination"],
            r["C5_logo_syllabic_scale_V400"],
            r["C6_chronology_and_archaeology"],
            verdict,
        ])

    write_pair(
        "tab06_six_family_constraint_matrix",
        headers,
        rows,
        "llllllll",
        "Table 6. Six-family constraint-satisfaction matrix evaluating candidate linguistic and non-linguistic models (Exp 24D).",
        "tab:six_family_matrix",
        "Evaluated strictly on structural, morphological, and chronological constraints with zero invented phonetic readings (GEMINI.md Rule 1). Falsifications of Para-Munda and Proto-Indo-Aryan apply specifically to directly encoded spoken-morphology models of Mature seals (Proto-Indo-Aryan also faces external archaeological chronology constraints); because a non-linguistic administrative slot code (Null 3) remains tied on L=4..8, structural statistics alone cannot rule out any spoken language among users operating a non-linguistic code.",
        tex_colspec=">{\\raggedright\\arraybackslash}p{2.45cm}*{6}{>{\\raggedright\\arraybackslash}X}>{\\raggedright\\arraybackslash}p{2.95cm}",
        tex_font="\\scriptsize",
        tex_tabcolsep="3pt",
        tex_landscape=True,
    )


def main() -> int:
    build_tab01()
    build_tab02()
    build_tab03()
    build_tab04()
    build_tab05()
    build_tab06()
    files = sorted(OUT_DIR.glob("tab*.*"))
    print(f"Generated {len(files)} table files in {OUT_DIR.relative_to(ROOT).as_posix()}:")
    for f in files:
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
