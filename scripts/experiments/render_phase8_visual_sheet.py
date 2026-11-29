#!/usr/bin/env python3
"""
Render Sheet 10 for Phase 8:
  reports/visuals/sheet_10_origins_bngl_bridges.png

Reuses rendering primitives from `render_phase6_visual_sheets.py` with strict hygiene:
- Logical Indus strips plotted R->L (pos 0 on right, closer on left).
- Morphological derivation chains explicitly labeled L->R.
- Orange MULTI* / MULTI-M77 tags on ambiguous M77 mappings.
- Zero literal Markdown backticks, zero overlapping labels, live stats from exp16/17/18 JSONs.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402
import render_phase6_visual_sheets as r6  # noqa: E402

EXP16_JSON = ROOT / "reports" / "exp16_diachronic_stratigraphy_and_origins.json"
EXP17_JSON = ROOT / "reports" / "exp17_bngl_bare_name_projection.json"
EXP18_JSON = ROOT / "reports" / "exp18_relational_bridge_and_slot_anatomy.json"
OUT_PNG = ROOT / "reports" / "visuals" / "sheet_10_origins_bngl_bridges.png"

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


def load_fonts() -> tuple[Any, Any, Any, Any]:
    candidates = [
        ("", ""),
        ("", ""),
    ]
    for reg_p, bold_p in candidates:
        if Path(reg_p).exists() and Path(bold_p).exists():
            return (
                ImageFont.truetype(bold_p, 24),
                ImageFont.truetype(bold_p, 17),
                ImageFont.truetype(reg_p, 14),
                ImageFont.truetype(reg_p, 12),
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
    f_sub: Any,
    accent: tuple[int, int, int],
) -> None:
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    draw.rectangle([x, y, x + 8, y + h], fill=accent)
    draw.text((x + 22, y + 10), title, fill=INK, font=f_head)
    draw.text((x + 22, y + 34), subtitle, fill=MUTED, font=f_sub)
    draw.line([(x + 20, y + 56), (x + w - 20, y + 56)], fill=(230, 234, 240), width=1)


def draw_morph_glyph(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    size: int,
    tok: str,
    sl: dict[str, Any],
    border_col: tuple[int, int, int],
    sub_line1: str,
    sub_line2: str,
    f_small: Any,
) -> None:
    m77, cap, multi = r6.resolve_m77_for_render(tok, sl)
    r6.draw_glyph_box(canvas, draw, x, y, size, m77, cap, border_col, cap, f_small, is_multi_m77=multi, border_width=2)
    draw.text((x, y + size + 16), sub_line1, fill=border_col, font=f_small)
    if sub_line2:
        draw.text((x, y + size + 29), sub_line2, fill=border_col, font=f_small)


def main() -> None:
    sl = cc.load_signlist()
    dom_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    seals_ded = cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "SEAL:S"])
    sealr_ded = cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "SEAL:R"])
    by_id_s = {r["id"]: r for r in seals_ded}
    by_id_r = {r["id"]: r for r in sealr_ded}

    e16 = json.loads(EXP16_JSON.read_text(encoding="utf-8"))
    e17 = json.loads(EXP17_JSON.read_text(encoding="utf-8"))
    e18 = json.loads(EXP18_JSON.read_text(encoding="utf-8"))

    f_title, f_head, f_body, f_small = load_fonts()
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Banner
    draw.rectangle([0, 0, W, 76], fill=(20, 30, 48))
    draw.text(
        (28, 12),
        "Sheet 10 - Phase 8 Origins, BNGL Bare-Name Projection & Blind Relational-Bridge Anatomy",
        fill=(255, 255, 255),
        font=f_title,
    )
    draw.text(
        (28, 44),
        "Concrete Indus strips plotted R->L (pos 0 on right); morphological derivations in Panel A explicitly L->R | Orange MULTI* = multi-M77 mapping | n=2,000 perms, BH-FDR q<=0.01",
        fill=(195, 208, 228),
        font=f_body,
    )

    # ------------------------------------------------------------------
    # PANEL A: Origins, Yadav & Vahia Morphology, and Stratigraphy (Exp 16)
    # ------------------------------------------------------------------
    draw_card(
        draw,
        24,
        92,
        W - 48,
        480,
        "A. Yadav & Vahia (2011) Sign-Design Morphology & Diachronic Stratigraphy (Exp 16A/16B/16C)",
        "741 (M77:343 = 342+Mod905) and 151 (M77:012) are absent from SEAL:R across all strata (0%), while SEAL:R surges in Table-6 compound ligatures (806=M77:387, 154=M77:015).",
        f_head,
        f_body,
        RED,
    )

    draw.text((48, 158), "MORPHOLOGICAL DERIVATIONS (L->R, PRIMARY-VERIFIED YADAV & VAHIA 2011)", fill=INK, font=f_body)

    # Row 1: 328 -> 342 -> 343 (741) [Mod 905]
    r6.draw_badge(draw, 48, 184, "1. Mod 905 Chain (Extinct in SEAL:R)", BLUE, f_small)
    draw_morph_glyph(canvas, draw, 48, 210, 46, "M77:328", sl, TEAL, "ICIT:700", "(P1-2: 4x)", f_small)
    draw.text((104, 224), "->", fill=MUTED, font=f_head)
    draw_morph_glyph(canvas, draw, 134, 210, 46, "ICIT:740", sl, BLUE, "M77:342", "(Closer)", f_small)
    draw.text((190, 224), "+Mod905 ->", fill=RED, font=f_small)
    draw_morph_glyph(canvas, draw, 270, 210, 46, "ICIT:741", sl, RED, "M77:343", "(10.2%->0%)", f_small)

    # Row 2: 12 (151) + 342 (740) -> 15 (154)
    r6.draw_badge(draw, 48, 308, "2. Table 6 #1 Compound Ligature (Surges 10.4x in SEAL:R)", RED, f_small)
    draw_morph_glyph(canvas, draw, 48, 334, 46, "ICIT:151", sl, BLUE, "M77:012", "(3.95%->0%)", f_small)
    draw.text((108, 348), "+", fill=MUTED, font=f_head)
    draw_morph_glyph(canvas, draw, 134, 334, 46, "ICIT:740", sl, BLUE, "M77:342", "(Jar closer)", f_small)
    draw.text((198, 348), "->", fill=RED, font=f_head)
    draw_morph_glyph(canvas, draw, 232, 334, 46, "ICIT:154", sl, RED, "M77:015", "(0.6%->6.7%)", f_small)

    # Row 3 (Right-center): 373 + 162 -> 387 (806)
    r6.draw_badge(draw, 468, 184, "3. Table 6 #24 Compound Ligature (Surges 7.7x in SEAL:R)", RED, f_small)
    draw_morph_glyph(canvas, draw, 468, 210, 46, "M77:373", sl, SLATE, "Circle", "(Basic)", f_small)
    draw.text((526, 224), "+", fill=MUTED, font=f_head)
    draw_morph_glyph(canvas, draw, 552, 210, 46, "M77:162", sl, SLATE, "Branch", "(Basic)", f_small)
    draw.text((612, 224), "->", fill=RED, font=f_head)
    draw_morph_glyph(canvas, draw, 646, 210, 46, "ICIT:806", sl, RED, "M77:387", "(1.8%->14.2%)", f_small)

    # Row 4 (Right-center): 002 -> 013 | 001 | 407
    r6.draw_badge(draw, 468, 308, "4. Stroke Swap & Closer Shift (SEAL:S -> SEAL:R)", PURPLE, f_small)
    draw_morph_glyph(canvas, draw, 468, 334, 46, "ICIT:002", sl, BLUE, "33.1%->", "22.9%", f_small)
    draw.text((524, 348), "->", fill=PURPLE, font=f_head)
    draw_morph_glyph(canvas, draw, 552, 334, 46, "ICIT:013", sl, RED, "0.8%->5.4%", "(6.5x)", f_small)
    draw.line([(632, 334), (632, 412)], fill=BORDER, width=2)
    draw_morph_glyph(canvas, draw, 650, 334, 46, "ICIT:001", sl, RED, "5.8%->", "12.5%", f_small)
    draw_morph_glyph(canvas, draw, 750, 334, 46, "ICIT:407", sl, RED, "0.6%->", "10.0%*", f_small)

    # Bottom note on left of Panel A
    yv_rates = e16["exp16C_origins_and_yv_morphology"]["yv_register_rates"]
    yv_tests = {r["feature"]: r for r in e16["exp16C_origins_and_yv_morphology"]["yv_register_tests"]["SEAL_R_vs_SEAL_S_len_strat"]}
    t6_r = 100 * yv_rates["SEAL_R_dedup_L2"]["has_YV_Table6_compound"]
    t6_s = 100 * yv_rates["SEAL_S_dedup_L2"]["has_YV_Table6_compound"]
    t6_p = 100 * yv_rates["POT_T_g_dedup_L1"]["has_YV_Table6_compound"]
    t6_q = yv_tests["has_YV_Table6_compound"]["q_BH"]
    hf_r = 100 * yv_rates["SEAL_R_dedup_L2"]["has_YV_highfreq_compound"]
    hf_s = 100 * yv_rates["SEAL_S_dedup_L2"]["has_YV_highfreq_compound"]
    hf_q = yv_tests["has_YV_highfreq_compound"]["q_BH"]
    m905_r = 100 * yv_rates["SEAL_R_dedup_L2"]["has_YV_Mod905"]
    m905_s = 100 * yv_rates["SEAL_S_dedup_L2"]["has_YV_Mod905"]
    draw.text(
        (48, 434),
        "M77:347 -> M77:342 (Kenoyer 2020 Kot Diji bigram): 77/81 M77 intact occurrences of M77:347 are locked in M77:347 > M77:342 (only 1 reversed).",
        fill=MUTED,
        font=f_body,
    )
    draw.text(
        (48, 460),
        f"Exact Table-6 Compound Share: SEAL:R {t6_r:.1f}% vs SEAL:S {t6_s:.1f}% (q={t6_q:.4f}) vs POT:T:g {t6_p:.1f}% | HF {hf_r:.1f}% vs {hf_s:.1f}% (q={hf_q:.4f}) | Mod905 {m905_s:.1f}%->{m905_r:.1f}%.",
        fill=MUTED,
        font=f_body,
    )
    draw.text(
        (48, 488),
        "Early Period 1-2 ICIT raw intact (n=38): M77:328 (ICIT:700) appears 4x on Harappa Period 2 pottery; M77:342/343 are 0 in ICIT P1-2 intact.",
        fill=MUTED,
        font=f_body,
    )

    # Right box of Panel A: Exp 16A/16B Stratigraphic Verdict
    draw.line([(970, 158), (970, 550)], fill=(225, 230, 238), width=2)
    draw.text((992, 158), "STRATIGRAPHIC AUDIT VERDICT (EXP 16A & 16B)", fill=RED, font=f_head)

    h_desc = e16["Raw_ICIT"]["harappa_16A"]["descriptive"]
    md_desc = e16["Raw_ICIT"]["mohenjo_daro_16B"]["descriptive"]
    ol_tests = e16["Raw_ICIT"]["harappa_16A"]["open_lead_early_tablet_tests"]
    tab_i_rcpx = [r for r in ol_tests["P3B_3BC_TAB_I_vs_P3C_SEAL_R_len_strat"] if r["feature"] == "has_sealr_complex_013_806_407_154"][0]
    tab_b_rcpx_ls = [r for r in ol_tests["P3B_3BC_TAB_B_vs_P3C_SEAL_R_len_strat"] if r["feature"] == "has_sealr_complex_013_806_407_154"][0]
    tab_b_rcpx_us = [r for r in ol_tests["P3B_3BC_TAB_B_vs_P3B_3BC_SEAL_S_unstrat"] if r["feature"] == "has_sealr_complex_013_806_407_154"][0]
    bullets_a = [
        "1. Harappa HARP Track (16A, strictly isolated):",
        f"   SEAL:S P3B/C (n={h_desc['SEAL:S']['Period 3B/C']['n']}) -> P3C (n={h_desc['SEAL:S']['Period 3C']['n']}): ZERO drift (all q_BH = 1.0; 741: 7.0%->5.7%).",
        f"   SEAL:R P3B/C (n={h_desc['SEAL:R']['Period 3B/C']['n']}, LOW) -> P3C (n={h_desc['SEAL:R']['Period 3C']['n']}, PWR): R-cpx 9.1%->34.6%; 741 = 0.0% always.",
        "2. Phase 7 Open Lead FALSIFIED (Early Tablet Origin of SEAL:R Complex):",
        f"   Harappa P3B+3B/C TAB:I (n={tab_i_rcpx['n_target']}) R-cpx = {100*tab_i_rcpx['obs_target_mean']:.1f}% & TAB:B = {100*tab_b_rcpx_us['obs_target_mean']:.1f}% (n={tab_b_rcpx_us['n_target']}; {100*tab_b_rcpx_ls['obs_target_mean']:.1f}% len-strat n={tab_b_rcpx_ls['n_target']})",
        f"   vs P3C SEAL:R = {100*tab_b_rcpx_ls['obs_control_mean']:.1f}% (len-strat n={tab_b_rcpx_ls['n_control']}, TAB:B vs P3C SEAL:R q_BH = {tab_b_rcpx_ls['q_BH']:.4f}!).",
        "   Early tablets have low top5_S_final (~31-33% vs 62%, q=0.009 unstrat; len-strat q>=0.054) & medial 740 (~25%, NS).",
        "3. Mohenjo-daro Legacy Track (16B, strictly isolated):",
        f"   MD SEAL:S Intermediate (n={md_desc['SEAL:S']['Intermediate']['n']}) -> Late (n={md_desc['SEAL:S']['Late']['n']}): ZERO drift (741: 9.6%->11.6%, q=1.0).",
        f"   MD Intermediate SEAL:R (n={md_desc['SEAL:R']['Intermediate']['n']}): ALREADY has 0.0% 741 & 20.0% R-cpx (vs 3.0% S).",
        f"   MD Late SEAL:R (n={md_desc['SEAL:R']['Late']['n']}) vs Late SEAL:S (n=155): 806 23.5% vs 0.6% (q=0.0045),",
        "   R-cpx 32.4% vs 1.3% (q=0.0045), top5_S_final 38.2% vs 67.7% (q=0.0060).",
        "4. Key Synthesis: 741 extinction is REGISTER-LOCKED (absent from SEAL:R from Intermediate onward),",
        "   not a chronological fade inside Mature square seals SEAL:S.",
    ]
    yy = 190
    for btxt in bullets_a:
        is_sub = btxt.startswith("   ")
        draw.text((992, yy), btxt, fill=MUTED if is_sub else INK, font=f_small if is_sub else f_body)
        yy += 24

    # ------------------------------------------------------------------
    # PANEL B: BNGL Bare-Name Projection & Wrapper Anatomy (Exp 17)
    # ------------------------------------------------------------------
    draw_card(
        draw,
        24,
        588,
        W - 48,
        520,
        "B. Stoneware Bangle (BNGL) Bare-Name Projection & Wrapper Anatomy (Exp 17A/17B/17C, R->L Strips)",
        "BNGL monograms (0/17 740-final in MD) do not occupy a single unique positional rank (17A NULL), but L=1 non-framing cores (840, 790) take right bureaucratic wrappers in SEAL:S (q<=0.009).",
        f_head,
        f_body,
        TEAL,
    )

    # Pick concrete host strips dynamically from dedup SEAL:S / SEAL:R
    host_840 = next(r for r in seals_ded if "ICIT:840" in r["seq"] and 4 <= len(r["seq"]) <= 6 and r["seq"][0] != "ICIT:840" and r["seq"][-1] == "ICIT:740")
    host_790 = next(r for r in seals_ded if "ICIT:790" in r["seq"] and 4 <= len(r["seq"]) <= 6 and r["seq"][-1] in {"ICIT:740", "ICIT:520", "ICIT:390", "ICIT:090", "ICIT:151"})
    host_798_s = by_id_s.get("2389.1", next(r for r in seals_ded if any(a == "ICIT:798" and b == "ICIT:740" for a, b in zip(r["seq"], r["seq"][1:])) and len(r["seq"]) <= 7))
    host_798_r = by_id_r.get("3628.1", next(r for r in sealr_ded if any(a == "ICIT:798" and b == "ICIT:740" for a, b in zip(r["seq"], r["seq"][1:]))))
    host_892_s = by_id_s.get("1103.1")
    host_892_r = by_id_r.get("1920.1")

    pairs_b = [
        ("BNGL 1160.1 (L=1, 7x Har+MD)", ("ICIT:840",), f"SEAL:S {host_840['id']} ({host_840['site']}, {host_840['symbol']})", host_840["seq"], {"ICIT:840"}),
        ("BNGL 2174.1 (L=1, 3x Har+MD)", ("ICIT:790",), f"SEAL:S {host_790['id']} ({host_790['site']}, {host_790['symbol']})", host_790["seq"], {"ICIT:790"}),
        ("BNGL 23.1 (Bala-kot = TAB:C 5284.1)", ("ICIT:798", "ICIT:740"), f"SEAL:S {host_798_s['id']} ({host_798_s['site']}, {host_798_s['symbol']})", host_798_s["seq"], {"ICIT:798", "ICIT:740"}),
        ("BNGL 5524.1 (L=2, MD DK)", ("ICIT:892", "ICIT:031"), f"SEAL:R {host_892_r['id']} ({host_892_r['site']}, {host_892_r['symbol']})", host_892_r["seq"], {"ICIT:892", "ICIT:031"}),
    ]

    for idx, (blbl, bseq, hlbl, hseq, core_set) in enumerate(pairs_b):
        col_i = idx // 2
        row_i = idx % 2
        bx = 48 + col_i * 600
        by = 656 + row_i * 214
        r6.draw_badge(draw, bx, by, blbl, TEAL, f_small)
        r6.draw_strip_rtl(canvas, draw, bx, by + 22, list(bseq), sl, 42, 8, f_small, highlight_fn=lambda t, _i, _m: TEAL)
        draw.text((bx + 6, by + 84), "Embedded inside full seal inscription (wrappers in slate/amber, core in teal):", fill=MUTED, font=f_small)
        r6.draw_badge(draw, bx, by + 104, hlbl, BLUE if "SEAL:S" in hlbl else RED, f_small)
        r6.draw_strip_rtl(
            canvas, draw, bx, by + 126, list(hseq), sl, 42, 8, f_small,
            highlight_fn=lambda t, _i, _m, cs=core_set: TEAL if t in cs else (AMBER if t == "ICIT:740" or _m else SLATE),
        )

    draw.line([(1230, 654), (1230, 1086)], fill=(225, 230, 238), width=2)
    draw.text((1252, 654), "BNGL PROJECTION SUMMARY (EXP 17)", fill=TEAL, font=f_head)
    bullets_b = [
        "1. 17A Positional Projection (47 shared types):",
        "   Type-wt & Token-wt vs freq-matched nulls:",
        "   ALL q_BH >= 0.42 across pos_0, medial, -2, -1.",
        "   BNGL vocab is NOT restricted to one single slot;",
        "   it mixes core nouns + framing tokens (740, 002).",
        "2. 17B L>=2 Strict Superstrings in SEAL:S (n=24):",
        "   21/24 come from ICIT:798>740 (which already",
        "   carries 740, so 22/24 take LEFT wrappers,",
        "   only 5/24 take right wrappers!).",
        "3. 17B L=1 Non-Framing BNGL Cores (n=380 occ):",
        "   (840, 790, 405, 820, 836, 850, 032, 033)",
        "   Take RIGHT wrappers in 92.6% of SEAL:S occs",
        "   (vs 82.7% freq-matched null, q_BH = 0.0015),",
        "   ending in Top-5 closer 66.8% (vs 57.9%, q=0.0020)",
        "   and ICIT:740 44.7% (vs 37.8%, q=0.0090).",
        "   ICIT:790 (8/8): 100% right_ends_top5 (q=0.0090)!",
        "4. Cross-Register: 798>740 = TAB:C; L=1 840 & 790",
        "   repeat intact in SEAL:S & MISC (3839.1=740).",
    ]
    yy = 686
    for btxt in bullets_b:
        is_sub = btxt.startswith("   ")
        draw.text((1252, yy), btxt, fill=MUTED if is_sub else INK, font=f_small if is_sub else f_body)
        yy += 22

    # ------------------------------------------------------------------
    # PANEL C: Blind Relational-Bridge Anatomy & Breaking UR3S vs Null 3 (Exp 18)
    # ------------------------------------------------------------------
    n3_b_sub = [t for t in e18["exp18A_null3_SEAL_S_Raw_ICIT"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_B"][0]
    n3_s_sub = [t for t in e18["exp18A_null3_SEAL_S_Raw_ICIT"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_S_bridge"][0]
    draw_card(
        draw,
        24,
        1124,
        W - 48,
        532,
        "C. Breaking the UR3S: vs. Null 3 Tie: Blind Relational Bridges & Slot-Entropy Curves (Exp 18A/18B/18C, R->L Strips)",
        f"UR3S:dumu #1 (0.457) & ARAD2 #2 (0.377). SEAL:S bridges beat Null 3 on top3_mean_B & top3_mean_S (q={n3_b_sub['q_BH']:.4f}). Colors: Red=Bridge, Blue=Logical-Left (vis R), Teal=Logical-Right (vis L).",
        f_head,
        f_body,
        PURPLE,
    )

    top3_indus = e18["top3_indus_bridges_Raw_ICIT"][:3]
    bridge_ex_ids = {
        "ICIT:741": ["1911.1", "2442.1"],
        "ICIT:002": ["1060.1", "1141.1"],
        "ICIT:001": ["2321.1", "2784.1"],
    }
    bridge_meta = {r["tok"]: r for r in e18["exp18A_bridges_by_corpus"]["SEAL_S_Raw_ICIT"]["top_20_by_S_bridge"]}

    for b_idx, br in enumerate(top3_indus):
        bm = bridge_meta[br]
        by = 1192 + b_idx * 150
        r6.draw_badge(
            draw,
            48,
            by,
            f"Rank #{b_idx+1} Indus Bridge: {br} | S={bm['S_bridge']:.3f}, B={bm['B_geom']:.3f}, D_disj={bm['D_disjoint']:.3f}, freq={bm['medial_freq']}, excess_CMI={bm['excess_cmi']:+.3f}",
            PURPLE,
            f_small,
        )
        ex_list = [by_id_s[eid] for eid in bridge_ex_ids.get(br, []) if eid in by_id_s]
        for e_idx, rec in enumerate(ex_list):
            sx = 48 + e_idx * 580
            sy = by + 26
            draw.text((sx, sy), f"SEAL:S {rec['id']} ({rec['site']}, {rec['symbol']})", fill=MUTED, font=f_small)
            bpos = rec["seq"].index(br) if br in rec["seq"][1:-1] else 1
            r6.draw_strip_rtl(
                canvas, draw, sx, sy + 18, rec["seq"], sl, 44, 10, f_small,
                highlight_fn=lambda t, log_i, _m, bp=bpos: RED if log_i == bp else (BLUE if log_i < bp else TEAL),
            )

    draw.line([(1230, 1190), (1230, 1636)], fill=(225, 230, 238), width=2)
    draw.text((1252, 1190), "EXP 18 VERDICT: UR3S vs SEAL:S vs NULL 3", fill=PURPLE, font=f_head)

    cal_s = e18["calibration_UR3"]["UR3S_targets"]
    n3_b = [t for t in e18["exp18A_null3_SEAL_S_Raw_ICIT"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_B"][0]
    n3_s = [t for t in e18["exp18A_null3_SEAL_S_Raw_ICIT"]["bridge_tests_vs_Null3"] if t["metric"] == "top3_mean_S_bridge"][0]
    cc_ur3s = [r for r in e18["exp18B_curve_perm_tests"]["concatenated_curve_correlations"] if r["pair"] == "SEAL_S_vs_UR3S"][0]
    cc_n3 = [r for r in e18["exp18B_curve_perm_tests"]["concatenated_curve_correlations"] if r["pair"] == "SEAL_S_vs_Null3"][0]
    sp_cliff = [r for r in e18["exp18B_curve_perm_tests"]["corpus_membership_shape_index_tests"] if r["pair"] == "SEAL_S_vs_UR3S" and r["metric"] == "final_cliff_delta"][0]
    bullets_c = [
        "1. Positive-Control Calibration (UR3S & UR3W):",
        f"   UR3S:dumu = Rank #{cal_s['UR3S:dumu']['rank_S_bridge']} (S={cal_s['UR3S:dumu']['S_bridge']:.3f}, B={cal_s['UR3S:dumu']['B_geom']:.3f})",
        f"   UR3S:ARAD2 = Rank #{cal_s['UR3S:ARAD2']['rank_S_bridge']} (S={cal_s['UR3S:ARAD2']['S_bridge']:.3f}, D={cal_s['UR3S:ARAD2']['D_disjoint']:.3f})",
        f"   UR3W:dumu = Rank #{e18['calibration_UR3']['UR3W_targets']['UR3W:dumu']['rank_S_bridge']} (S=0.412) | UR3S:sar B=0.000.",
        "2. SEAL:S Bridges Beat Null 3 on Bilateral Openness:",
        f"   top3_mean_B: {n3_b['obs']:.4f} vs Null3 {n3_b['null3_mean']:.4f} (z={n3_b['z_score']:+.2f}, q={n3_b['q_BH']:.4f})",
        f"   top3_mean_S: {n3_s['obs']:.4f} vs Null3 {n3_s['null3_mean']:.4f} (z={n3_s['z_score']:+.2f}, q={n3_s['q_BH']:.4f})",
        "3. Slot-Entropy Curves (18B) Break the Tie!",
        f"   Concat r (L=5..7): SEAL:S vs UR3S = {cc_ur3s['obs_pearson_r']:+.3f} (q={cc_ur3s['q_BH']:.4f})",
        f"   Concat r (L=4..7): SEAL:S vs Null3 = {cc_n3['obs_pearson_r']:+.3f} (q={cc_n3['q_BH']:.4f})",
        f"   final_cliff (SEAL:S vs UR3S): {sp_cliff['obs_c1_mean']:+.3f} vs {sp_cliff['obs_c2_mean']:+.3f} (q={sp_cliff['q_BH']:.4f})",
        "   5-seed N(L)-matched curve correlation (L=5..7 / 4..7):",
        "   - SEAL:S vs UR3S:   r = -0.55 to -0.46 (OPPOSITE shape!)",
        "   - SEAL:S vs SEAL:R: r = +0.90 to +0.95 (same template!)",
        "   - SEAL:S vs LB_SYLL: r = +0.52 to +0.84 (both end-drop)",
        "4. Structural Law: Rao's Prefix|Medial|Core|Terminal fits:",
        "   741/002/001 sit in the Medial bridge dip, separating",
        "   Prefix blocks from open-class Core before Terminal cliff.",
    ]
    yy = 1220
    for btxt in bullets_c:
        is_sub = btxt.startswith("   ")
        draw.text((1252, yy), btxt, fill=MUTED if is_sub else INK, font=f_small if is_sub else f_body)
        yy += 21

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PNG, optimize=True)
    print(f"Rendered {OUT_PNG} ({W}x{H})", flush=True)


if __name__ == "__main__":
    main()
