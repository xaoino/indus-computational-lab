#!/usr/bin/env python3
"""
Render Sheet 11 for Phase 9:
  reports/visuals/sheet_11_proto_elamite_and_bridge_anatomy.png

Reuses rendering primitives from `render_phase6_visual_sheets.py` & `render_phase8_visual_sheet.py`:
- Panel A: 4-Way Bronze Age Normalized Slot-Entropy Curves (L=6) & Typological Scatter
           (final_cliff_delta vs medial_trough_depth) + Exp 19 & Exp 20 live KPI cards.
- Panel B: Visual glyph anatomy of ICIT:741 (M77:343 = 342+Mod905) vs ICIT:740 (M77:342),
           002, 001 + 5 real R->L inscription strips (including SEAL:R 742 replacement) +
           Exp 21 Cycles 1-3 summary card.
- Zero literal backticks, zero overlapping labels, live JSON stats, MULTI* tags.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402
import render_phase6_visual_sheets as r6  # noqa: E402

EXP19_JSON = ROOT / "reports" / "exp19_proto_elamite_4way_triangle.json"
EXP20_JSON = ROOT / "reports" / "exp20_gulf_v4_update.json"
EXP21_C1_JSON = ROOT / "reports" / "exp21_cycle1_baseline.json"
EXP21_C2_JSON = ROOT / "reports" / "exp21_cycle2_headers_and_741_vs_740.json"
EXP21_C3_JSON = ROOT / "reports" / "exp21_cycle3_sealr_fate_and_grounding.json"
OUT_PNG = ROOT / "reports" / "visuals" / "sheet_11_proto_elamite_and_bridge_anatomy.png"

W, H = 1920, 1680
BG = (248, 249, 251)
CARD_BG = (255, 255, 255)
BORDER = (205, 212, 222)
INK = (26, 32, 44)
MUTED = (90, 102, 120)
BLUE = (37, 99, 235)
TEAL = (13, 148, 136)
RED = (185, 28, 28)
PURPLE = (126, 34, 206)
AMBER = (180, 83, 9)
SLATE = (71, 85, 105)
GREEN = (21, 128, 61)


def load_fonts() -> tuple[Any, Any, Any, Any]:
    candidates = [
        ("", ""),
        ("", ""),
    ]
    for reg_p, bold_p in candidates:
        if Path(reg_p).exists() and Path(bold_p).exists():
            return (
                ImageFont.truetype(bold_p, 23),
                ImageFont.truetype(bold_p, 16),
                ImageFont.truetype(reg_p, 13),
                ImageFont.truetype(reg_p, 11),
            )
    d = ImageFont.load_default()
    return d, d, d, d


def draw_card(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    subtitle: str,
    f_head: Any,
    f_body: Any,
    accent: tuple[int, int, int],
) -> None:
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    draw.rectangle([x, y, x + 8, y + h], fill=accent)
    draw.text((x + 22, y + 10), title, fill=INK, font=f_head)
    draw.text((x + 22, y + 34), subtitle, fill=MUTED, font=f_body)
    draw.line([(x + 20, y + 54), (x + w - 20, y + 54)], fill=(230, 234, 240), width=1)


def make_slot_entropy_chart(e19: dict[str, Any], target_w: int, target_h: int) -> Image.Image:
    curves_u = e19["exp19C_entropy_unrestricted"]
    n3_6 = e19["exp19B_null3_benchmarks"]["SEAL_S_Raw_ICIT"]["null3_slot_entropy_L4_7"]["6"]["mean"]

    fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=200)
    slots = [0, 1, 2, 3, 4, 5]
    specs = [
        ("SEAL_S_Raw_ICIT", "SEAL:S (n=160)", "#1d4ed8", "-", "o", 2.6),
        ("SEAL_R_Raw_ICIT", "SEAL:R (n=31)", "#0d9488", "--", "s", 2.1),
        ("TAB_IB_Raw_ICIT", "TAB:I/B (n=27)", "#15803d", "-.", "^", 2.1),
        ("PE_FULL", "PE_FULL: (n=75)", "#d97706", "-", "D", 2.6),
        ("PE_NONNUM", "PE_NONNUM: (n=19)", "#f59e0b", ":", "v", 2.2),
        ("UR3S_UrIII_Signs", "UR3S: (n=158)", "#dc2626", "-", "X", 2.6),
        ("LB_SYLL_LinearB", "LB_SYLL: (n=58)", "#7e22ce", "-.", "P", 2.0),
    ]
    for cname, lbl, col, ls, mk, lw in specs:
        y = curves_u[cname]["curves"]["6"]["h_norm_VL"]
        ax.plot(slots, y, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
    ax.plot(slots, n3_6, label="Null 3 (SEAL:S)", color="#64748b", linestyle="--", linewidth=1.8, alpha=0.85)

    ax.set_title("Normalized Positional Slot-Entropy Curves (L = 6, h_norm_VL)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xticks(slots)
    ax.set_xticklabels(["Slot 0\n(Init)", "Slot 1", "Slot 2", "Slot 3", "Slot 4", "Slot 5\n(Final)"], fontsize=8.5)
    ax.set_ylabel("H(X_p | L=6) / log2(V_6)", fontsize=9)
    ax.set_ylim(0.32, 0.87)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.5, ncol=2, frameon=True, framealpha=0.92)
    fig.tight_layout(pad=0.8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)


def make_typological_scatter(e19: dict[str, Any], target_w: int, target_h: int) -> Image.Image:
    curves_u = e19["exp19C_entropy_unrestricted"]
    fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=200)

    pts = [
        ("SEAL_S_Raw_ICIT", "SEAL:S", "#1d4ed8", "o", (-22, 22), True),
        ("SEAL_R_Raw_ICIT", "SEAL:R", "#0d9488", "s", (14, 6), True),
        ("TAB_IB_Raw_ICIT", "TAB:I/B", "#15803d", "^", (9, -5), False),
        ("PE_FULL", "PE_FULL:", "#d97706", "D", (-36, 12), False),
        ("PE_NONNUM", "PE_NONNUM:\n(cliff drops!)", "#f59e0b", "v", (9, -4), False),
        ("UR3S_UrIII_Signs", "UR3S:\n(patronymic tail)", "#dc2626", "X", (10, -6), False),
        ("LB_SYLL_LinearB", "LB_SYLL:", "#7e22ce", "P", (8, 6), False),
    ]
    for cname, lbl, col, mk, (dx, dy), use_arrow in pts:
        sh = curves_u[cname]["curves"]["6"]["shapes"]
        xv = sh["final_cliff_delta"]
        yv = sh["medial_trough_depth"]
        ax.scatter([xv], [yv], color=col, marker=mk, s=95, zorder=4, edgecolors="white", linewidths=0.8)
        ann_kw: dict[str, Any] = {
            "xytext": (dx, dy),
            "textcoords": "offset points",
            "fontsize": 8.2,
            "fontweight": "bold",
            "color": col,
        }
        if use_arrow:
            ann_kw["arrowprops"] = {"arrowstyle": "-", "color": col, "lw": 0.8}
        ax.annotate(lbl, (xv, yv), **ann_kw)

    ax.axvline(0.0, color="#94a3b8", linestyle="--", linewidth=1.3, zorder=1)
    ax.text(-0.148, 0.132, "End-Rising\n(Patronymics)", fontsize=7.5, color="#b91c1c", ha="left")
    ax.text(0.165, 0.178, "End-Dropping\n(Closers / Numerals)", fontsize=7.5, color="#1d4ed8", ha="left")
    ax.set_title("4-Way Bronze Age Typological Space (L = 6 Shape Indices)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("final_cliff_delta = mean(medial) - H(final)", fontsize=9)
    ax.set_ylabel("medial_trough_depth = mean(medial) - min(medial)", fontsize=9)
    ax.set_xlim(-0.16, 0.385)
    ax.set_ylim(0.008, 0.215)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout(pad=0.8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)


def draw_kpi_box(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    lines: list[str],
    accent: tuple[int, int, int],
    f_body: Any,
    f_small: Any,
) -> None:
    draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=(248, 250, 252), outline=BORDER, width=1)
    draw.rectangle([x, y, x + 5, y + h], fill=accent)
    draw.text((x + 14, y + 8), title, fill=accent, font=f_body)
    yy = y + 30
    for ln in lines:
        draw.text((x + 14, yy), ln, fill=INK, font=f_small)
        yy += 18


def main() -> None:
    sl = cc.load_signlist()
    dom_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    seals_ded = cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "SEAL:S"])
    sealr_ded = cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "SEAL:R"])
    by_id_s = {r["id"]: r for r in seals_ded}
    by_id_r = {r["id"]: r for r in sealr_ded}

    e19 = json.loads(EXP19_JSON.read_text(encoding="utf-8"))
    e20 = json.loads(EXP20_JSON.read_text(encoding="utf-8"))
    c1 = json.loads(EXP21_C1_JSON.read_text(encoding="utf-8"))
    c2 = json.loads(EXP21_C2_JSON.read_text(encoding="utf-8"))
    c3 = json.loads(EXP21_C3_JSON.read_text(encoding="utf-8"))

    f_title, f_head, f_body, f_small = load_fonts()
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Banner
    draw.rectangle([0, 0, W, 74], fill=(20, 30, 48))
    draw.text(
        (28, 11),
        "Sheet 11 - Phase 9: 4-Way Bronze Age Typological Triangle (Proto-Elamite) & Bridge Anatomy (ICIT:741 / 002 / 001)",
        fill=(255, 255, 255),
        font=f_title,
    )
    draw.text(
        (28, 42),
        "Indus strips plotted R->L (pos 0 on right) | Colors: Blue=Logical-Left (vis R), Red=Bridge, Teal=Logical-Right (vis L) | Amber MULTI* = multi-M77 | n=2,000 perms, q_BH<=0.01",
        fill=(195, 208, 228),
        font=f_body,
    )

    # ------------------------------------------------------------------
    # PANEL A: 4-Way Bronze Age Typological Triangle (Exp 19) + Gulf v4 (Exp 20)
    # ------------------------------------------------------------------
    draw_card(
        draw,
        24,
        88,
        W - 48,
        792,
        "A. 4-Way Bronze Age Typological Triangle (Exp 19A/B/C) & Gadd (1932) Gulf v4 Update (Exp 20)",
        "Proto-Elamite PE_FULL: shares Indus's right-edge cliff (r=+0.935 vs TAB:I/B, q=0.0084), but stripping numerals (PE_NONNUM:) collapses its cliff (q=0.0092); Indus ends in non-numerical closers.",
        f_head,
        f_body,
        AMBER,
    )

    chart_l = make_slot_entropy_chart(e19, 895, 545)
    chart_r = make_typological_scatter(e19, 895, 545)
    canvas.paste(chart_l, (44, 154))
    canvas.paste(chart_r, (978, 154))

    # Extract live stats for KPI boxes
    sh_pe_s = [r for r in e19["exp19C_shape_index_perm_tests"] if r["pair"] == "SEAL_S_Raw_ICIT_vs_PE_NONNUM" and r["metric"] == "final_cliff_delta"][0]
    sh_pe_fn = [r for r in e19["exp19C_shape_index_perm_tests"] if r["pair"] == "PE_FULL_vs_PE_NONNUM" and r["metric"] == "final_cliff_delta"][0]
    sh_pe_u = [r for r in e19["exp19C_shape_index_perm_tests"] if r["pair"] == "PE_FULL_vs_UR3S_UrIII_Signs" and r["metric"] == "final_cliff_delta"][0]
    pm_tab_pe = [r for r in e19["exp19C_pairwise_matrix_max_powered_L"] if r["node_1"] == "TAB_IB_Raw_ICIT" and r["node_2"] == "PE_FULL"][0]

    pe_b1 = e19["exp19B_bridges_by_corpus"]["PE_FULL"]["top_20_by_S_bridge"][0]
    pe_b2 = e19["exp19B_bridges_by_corpus"]["PE_FULL"]["top_20_by_S_bridge"][1]
    n3_pe = [t for t in e19["exp19B_null3_benchmarks"]["PE_FULL"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_B"][0]
    n3_s = [t for t in e19["exp19B_null3_benchmarks"]["SEAL_S_Raw_ICIT"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_B"][0]
    n3_tab = [t for t in e19["exp19B_null3_benchmarks"]["TAB_IB_Raw_ICIT"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_B"][0]

    e20_raw = e20["by_inventory"]["Raw_ICIT"]
    e20_1a = e20_raw["comparisons"]["1a_tier1_v4_C_vs_dom_R"]["stratified_tests"]
    e20_1b = e20_raw["comparisons"]["1b_tier1_v4_C_vs_dom_S"]["stratified_tests"]
    e20_kl = e20_raw["comparisons"]["1a_tier1_v4_C_vs_dom_R"]["p3_d_kl_init"]

    draw_kpi_box(
        draw, 44, 714, 588, 150,
        "1. Exp 19A/C: Numeral Cliff vs. Closer Cliff",
        [
            f"PE_FULL (n=1,385): 11.6% collapse, CMI_mk1=-0.010 (q=0.99), I_bnd z=+8.38 (q=0.0011).",
            f"PE_FULL vs PE_NONNUM final_cliff: {sh_pe_fn['obs_c1_mean']:+.3f} vs {sh_pe_fn['obs_c2_mean']:+.3f} (q={sh_pe_fn['q_BH']:.4f}).",
            f"SEAL:S vs PE_NONNUM final_cliff: {sh_pe_s['obs_c1_mean']:+.3f} vs {sh_pe_s['obs_c2_mean']:+.3f} (q={sh_pe_s['q_BH']:.4f}).",
            f"TAB:I/B vs PE_FULL concat r={pm_tab_pe['obs_pearson_r']:+.3f} (q={pm_tab_pe['q_BH']:.4f}); PE vs UR3S z={sh_pe_u['z_score']:+.2f}.",
            "Indus strokes (002/001) sit medially; institutional closers (740/520) sit at pos -1.",
        ],
        BLUE, f_body, f_small,
    )
    draw_kpi_box(
        draw, 656, 714, 588, 150,
        "2. Exp 19B: Blind PE Person/Commodity Dividers",
        [
            f"PE_FULL Rank #1 = M388 (S={pe_b1['S_bridge']:.3f}, D={pe_b1['D_disjoint']:.3f}, mf={pe_b1['medial_freq']}).",
            f"PE_FULL Rank #2 = M288 (S={pe_b2['S_bridge']:.3f}, D={pe_b2['D_disjoint']:.3f}, mf={pe_b2['medial_freq']}).",
            f"PE_FULL beats Null 3: top3_mean_B {n3_pe['obs']:.3f} vs {n3_pe['null3_mean']:.3f} (q={n3_pe['q_BH']:.4f}).",
            f"SEAL:S beats Null 3 (q={n3_s['q_BH']:.4f}); TAB:I/B does NOT (q={n3_tab['q_BH']:.4f}, null).",
            "Both PE and SEAL:S deploy high-openness medial dividers (0 fallback seqs).",
        ],
        AMBER, f_body, f_small,
    )
    draw_kpi_box(
        draw, 1268, 714, 604, 150,
        "3. Exp 20: Gadd (1932) Plates & Gulf v4 (n=7 / 8)",
        [
            "Gadd Pl. I/2 promotes Gadd No. 2 (BM 122187) = ICIT:3897.1 -> Tier-1 SEAL:C n=7 (C+CY n=8).",
            "Gadd Pl. III/16 proves ICIT:6000.1 (Dilmun) = ICIT:3898.1 (U.17649 Ur) duplicate seal.",
            f"v4 C (n=7) vs SEAL:R: bg_int_R {e20_1a['bg_int_R']['obs_target_mean']:.2f} vs {e20_1a['bg_int_R']['obs_control_mean']:.2f} (q={e20_1a['bg_int_R']['q_bh']:.4f}), D_KL(init) q={e20_kl['q_bh']:.4f}.",
            f"v4 C (n=7) vs SEAL:S: bg_int_S {e20_1b['bg_int_S']['obs_target_mean']:.2f} vs {e20_1b['bg_int_S']['obs_control_mean']:.2f} (q={e20_1b['bg_int_S']['q_bh']:.4f}).",
            "Invariant across Raw_ICIT, HYB, HYB2, 3863.1 plate order, and 3898.1 reading variant.",
        ],
        TEAL, f_body, f_small,
    )

    # ------------------------------------------------------------------
    # PANEL B: Bridge Glyph Anatomy & Exp 21 Autonomous Cycles 1-3
    # ------------------------------------------------------------------
    draw_card(
        draw,
        24,
        896,
        W - 48,
        760,
        "B. Visual Anatomy of Medial Bridges ICIT:741 (M77:343), ICIT:002, ICIT:001 vs. ICIT:740 (M77:342) (Exp 21 Cycles 1-3, R->L)",
        "741 is NOT a verbatim chained-[Stem+740] linker (H2b NULL, q=0.079); it is paired with its own dedicated 920>060 header (23x) while sharing the Right Core pool with 002/001 (H2a CONFIRMED).",
        f_head,
        f_body,
        PURPLE,
    )

    # Row 1: Glyph Signature Key (4 key signs)
    draw.text((44, 958), "KEY BRIDGE & MORPHOLOGICAL GLYPHS (M77 PNG PLATES):", fill=INK, font=f_body)
    sig_glyphs = [
        ("ICIT:740", BLUE, "740 (M77:342)", "Final 69.6%; Med n=97"),
        ("ICIT:741", RED, "741 (M77:343)", "342+Mod905; SEAL:S n=100"),
        ("ICIT:742", PURPLE, "742 (M77:344)", "342+2xMod905; SEAL:R"),
        ("ICIT:002", RED, "002 (2-stroke)*", "Medial n=346 (861/817/820)"),
        ("ICIT:001", RED, "001 (1-stroke)*", "Medial n=53 (820/740)"),
    ]
    gx = 44
    for tok, col, l1, l2 in sig_glyphs:
        m77, cap, multi = r6.resolve_m77_for_render(tok, sl)
        r6.draw_glyph_box(canvas, draw, gx, 980, 44, m77, cap, col, cap, f_small, is_multi_m77=multi, border_width=2)
        draw.text((gx + 52, 984), l1, fill=col, font=f_small)
        draw.text((gx + 52, 1002), l2, fill=MUTED, font=f_small)
        gx += 226

    # Pick 5 concrete R->L strips dynamically from dedup SEAL:S / SEAL:R
    ex_741 = by_id_s.get("2640.1") or next(
        r for r in seals_ded
        if len(r["seq"]) in (5, 6, 7)
        and tuple(r["seq"][:3]) == ("ICIT:920", "ICIT:060", "ICIT:741")
        and r["seq"][-1] == "ICIT:740"
    )
    ex_r_742 = by_id_r.get("2883.1") or next(
        r for r in sealr_ded if any(a == "ICIT:920" and b == "ICIT:060" and c == "ICIT:742" for a, b, c in zip(r["seq"], r["seq"][1:], r["seq"][2:])) and len(r["seq"]) <= 8
    )
    ex_002 = next(
        r for r in seals_ded if 5 <= len(r["seq"]) <= 7 and r["seq"][0] == "ICIT:861" and r["seq"][1] == "ICIT:002" and r["seq"][-1] == "ICIT:740"
    )
    ex_001 = by_id_s.get("2784.1") or next(
        r for r in seals_ded if 4 <= len(r["seq"]) <= 6 and "ICIT:001" in r["seq"][1:-1] and "ICIT:820" in r["seq"][:r["seq"].index("ICIT:001")]
    )
    ex_m740 = next(
        r for r in seals_ded if 5 <= len(r["seq"]) <= 7 and "ICIT:740" in r["seq"][2:-1] and r["seq"][r["seq"].index("ICIT:740") + 1] == "ICIT:090"
    )

    strip_specs = [
        ("1. SEAL:S [920 060] | <741> | [Core + Closer]", ex_741, "ICIT:741", BLUE),
        ("2. SEAL:R [920 060] | <742> | [Core] (741 replaced in SEAL:R!)", ex_r_742, "ICIT:742", PURPLE),
        ("3. SEAL:S [861] | <002> | [Shared Core + Closer]", ex_002, "ICIT:002", BLUE),
        ("4. SEAL:S [Left] | <001> | [Shared Core + Closer]", ex_001, "ICIT:001", BLUE),
        ("5. SEAL:S [Stem + Core] | <740> | [090 ...] (Medial 740, pos=0.682)", ex_m740, "ICIT:740", TEAL),
    ]

    sy = 1054
    for lbl, rec, br_tok, bcol in strip_specs:
        seq = rec["seq"]
        bpos = next(idx for idx in range(1, len(seq) - 1) if seq[idx] == br_tok)
        r6.draw_badge(draw, 44, sy, lbl, bcol, f_small)
        draw.text((460, sy + 2), f"{rec['artifact_class']} {rec['id']} ({rec['site']}, {rec['symbol']}, L={len(seq)})", fill=MUTED, font=f_small)
        r6.draw_strip_rtl(
            canvas, draw, 44, sy + 24, seq, sl, 42, 8, f_small,
            highlight_fn=lambda _t, log_i, _m, bp=bpos: RED if log_i == bp else (BLUE if log_i < bp else TEAL),
        )
        sy += 118

    # Right column: Exp 21 Cycles 1-3 Verdict Card
    draw.line([(1192, 958), (1192, 1638)], fill=(225, 230, 238), width=2)
    draw.text((1214, 958), "EXP 21: 3-CYCLE AUTONOMOUS EXPLORER VERDICTS", fill=PURPLE, font=f_head)

    c1_741 = c1["inventories"]["Raw_ICIT"]["bridges"]["ICIT:741"]["L_vs_R_core_paired"]
    c1_002 = c1["inventories"]["Raw_ICIT"]["bridges"]["ICIT:002"]["L_vs_R_core_paired"]
    def gf(rows: list[dict[str, Any]], fn: str) -> dict[str, Any]:
        return [r for r in rows if r["feature"] == fn][0]

    h2a_p = c2["inventories"]["Raw_ICIT"]["H2a_header_specificity_vs_shared_core"]["primary_exclusive_with_R_core"]
    mi_d = [r for r in h2a_p["mi_tests"] if r["metric"] == "Delta_MI_imm_L_minus_R"][0]
    cv_l = [r for r in h2a_p["cv_5fold_nb"] if r["feature_set"] == "L_imm"][0]
    cv_r = [r for r in h2a_p["cv_5fold_nb"] if r["feature_set"] == "R_core"][0]
    jsd_741_002 = [r for r in h2a_p["jsd_L_vs_R_core"] if "741" in r["pair"] and "002" in r["pair"]][0]

    h2b_t2 = c2["inventories"]["Raw_ICIT"]["H2b_741_vs_740_chained_clause"]["test2_stem_reuse_summary"]
    h2b_p = [r for r in c2["inventories"]["Raw_ICIT"]["H2b_741_vs_740_chained_clause"]["test2_stem_reuse_perm_tests"] if r["contrast"] == "medial_741_vs_medial_002" and r["metric"] == "frac_L_block_in_standalone_740"][0]
    h2b_pm = [r for r in c2["inventories"]["Raw_ICIT"]["H2b_741_vs_740_chained_clause"]["test2_stem_reuse_perm_tests"] if r["contrast"] == "medial_741_vs_medial_740" and r["metric"] == "frac_L_block_in_standalone_740"][0]

    h3a = c3["inventories"]["Raw_ICIT"]["H3a_seal_r_header_bridge_fate"]
    h3b = c3["inventories"]["Raw_ICIT"]["H3b_archaeological_and_core_grounding"]
    t1_920 = [r for r in h3a["test1_header_and_mod905_survival"] if r["feature"] == "has_920_060_bigram"][0]
    t1_742 = [r for r in h3a["test1_header_and_mod905_survival"] if r["feature"] == "has_742"][0]
    t2_920_742 = [r for r in h3a["test2_right_successor_shift"] if r["test"] == "920_060_next_is_other_mod905_jar"][0]
    t2_h2_013 = [r for r in h3a["test2_right_successor_shift"] if r["test"] == "861_817_820_next_is_013"][0]

    cards_c = [
        ("Cycle 1 (H1): Left vs. Right-Core Partition", "CONFIRMED", GREEN, [
            f"741 R_core: Fish {100*gf(c1_741,'prop_fish')['mean_b']:.1f}% vs {100*gf(c1_741,'prop_fish')['mean_a']:.1f}% (q={gf(c1_741,'prop_fish')['q_BH']:.4f}), TAB:C {100*gf(c1_741,'prop_in_TAB_C')['mean_b']:.1f}% vs {100*gf(c1_741,'prop_in_TAB_C')['mean_a']:.1f}%.",
            f"002 R_core: NF13 {100*gf(c1_002,'prop_nonfish13')['mean_b']:.1f}% vs {100*gf(c1_002,'prop_nonfish13')['mean_a']:.1f}% (q={gf(c1_002,'prop_nonfish13')['q_BH']:.4f}), strokes {100*gf(c1_002,'prop_stroke_all')['mean_b']:.1f}% vs {100*gf(c1_002,'prop_stroke_all')['mean_a']:.1f}%.",
            f"BNGL L=1 cores sit in L_block of 002 (15.6% vs 7.4%, q=0.0008) & 001 (22.4% vs 2.8%), NOT 741.",
        ]),
        ("Cycle 2 (H2a): Header Exclusivity x Shared Core", "CONFIRMED", GREEN, [
            f"MI_L_imm = {mi_d['obs'] + [r for r in h2a_p['mi_tests'] if r['metric']=='MI_R_imm'][0]['obs']:.3f} vs MI_R_imm = {[r for r in h2a_p['mi_tests'] if r['metric']=='MI_R_imm'][0]['obs']:.3f} bits (Delta={mi_d['obs']:+.3f}, z={mi_d['z_score']:+.2f}, q={mi_d['q_BH']:.4f}).",
            f"5-fold CV NB: L_imm bal_acc={cv_l['obs_bal_acc']:.3f} (q={cv_l['q_BH']:.4f}) vs R_core={cv_r['obs_bal_acc']:.3f} (NS q={cv_r['q_BH']:.4f}).",
            f"JSD(741 vs 002): L_block={jsd_741_002['JSD_L_block']:.3f} vs R_core={jsd_741_002['JSD_R_core']:.3f} (z={jsd_741_002['z_score']:+.2f}, q={jsd_741_002['q_BH']:.4f}).",
        ]),
        ("Cycle 2 (H2b): [Stem+741] Chained-[Stem+740] Linker", "FALSIFIED / NULL", RED, [
            f"standalone_740 reuse: 741={100*h2b_t2['medial_741']['frac_L_block_in_standalone_740']:.1f}% vs 002={100*h2b_t2['medial_002']['frac_L_block_in_standalone_740']:.1f}% (q={h2b_p['q_BH']:.4f} NS).",
            f"741 uses dedicated header 920>060 (23/100; 0/428 standalone_740!).",
            f"True 740-stem linker is medial_740 (n=97, pos=0.682): {100*h2b_t2['medial_740']['frac_L_block_in_standalone_740']:.1f}% standalone (q={h2b_pm['q_BH']:.4f}).",
        ]),
        ("Cycle 3 (H3a/H3b): SEAL:R Fate & Grounding", "SUMMARY", BLUE, [
            f"SEAL:R keeps 920>060 ({100*t1_920['mean_a']:.1f}% vs {100*t1_920['mean_b']:.1f}%, q={t1_920['q_BH']:.4f}) & shifts to 742 ({100*t1_742['mean_a']:.1f}% vs {100*t1_742['mean_b']:.1f}%, q={t1_742['q_BH']:.4f} NS).",
            f"920>060->Mod905_jar: {100*t2_920_742['mean_a']:.1f}% vs {100*t2_920_742['mean_b']:.1f}% (q={t2_920_742['q_BH']:.4f}, n=4 sparse NS); 861/817/820->013: {100*t2_h2_013['mean_a']:.1f}% vs {100*t2_h2_013['mean_b']:.1f}% (q={t2_h2_013['q_BH']:.4f}).",
            f"Bridge x Site: V={h3b['test1_bridge_x_site']['cramers_v']:.3f} (q={h3b['test1_bridge_x_site']['q_BH']:.4f}) | x Motif: V={h3b['test2_bridge_x_motif']['cramers_v']:.3f} (q={h3b['test2_bridge_x_motif']['q_BH']:.4f}).",
            f"Bridge x R_core class: V={h3b['test3a_bridge_x_R_core_class']['cramers_v']:.3f} (q={h3b['test3a_bridge_x_R_core_class']['q_BH']:.4f}) | Header x R_core: q={h3b['test3b_header_family_x_R_core_class']['q_BH']:.4f}.",
        ]),
    ]

    cy = 990
    for ctitle, badge_txt, bcol, clines in cards_c:
        box_h = 34 + 19 * len(clines) + 10
        draw.rounded_rectangle([1214, cy, 1874, cy + box_h], radius=8, fill=(248, 250, 252), outline=BORDER, width=1)
        draw.rectangle([1214, cy, 1219, cy + box_h], fill=bcol)
        draw.text((1228, cy + 8), ctitle, fill=INK, font=f_body)
        r6.draw_badge(draw, 1740 if badge_txt != "FALSIFIED / NULL" else 1720, cy + 6, badge_txt, bcol, f_small)
        ly = cy + 32
        for ln in clines:
            draw.text((1228, ly), ln, fill=MUTED, font=f_small)
            ly += 19
        cy += box_h + 12

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PNG, optimize=True)
    print(f"Rendered {OUT_PNG} ({W}x{H})", flush=True)


if __name__ == "__main__":
    main()
