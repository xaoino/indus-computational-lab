#!/usr/bin/env python3
"""
Render Sheet 09 for Phase 7 Track 3:
  reports/visuals/sheet_09_bngl_sealr_fish_anatomy.png

Reuses rendering primitives from `render_phase6_visual_sheets.py` (`resolve_m77_for_render`,
`draw_glyph_box`, `draw_badge`, `draw_strip_ltr`, `draw_strip_rtl`) with strict hygiene:
mutually exclusive badges, `[MULTI-M77]` amber tags, `R->L` for logical Indus strips,
`L->R` for unordered enriched-sign sets, and zero literal Markdown backticks.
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

EXP15_JSON = ROOT / "reports" / "exp15_pathC_detective_deep_dive.json"
OUT_PNG = ROOT / "reports" / "visuals" / "sheet_09_bngl_sealr_fish_anatomy.png"

W, H = 1920, 1620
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


def draw_card(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, title: str, subtitle: str, f_head: Any, f_sub: Any, accent: tuple[int, int, int]) -> None:
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    draw.rectangle([x, y, x + 8, y + h], fill=accent)
    draw.text((x + 22, y + 12), title, fill=INK, font=f_head)
    draw.text((x + 22, y + 36), subtitle, fill=MUTED, font=f_sub)
    draw.line([(x + 20, y + 58), (x + w - 20, y + 58)], fill=(230, 234, 240), width=1)


def main() -> None:
    sl = cc.load_signlist()
    raw_dom = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    hyb_dom = cc.load_icit_clean(sl, "HYB", exclude_nonlinear=True)["faces_domestic_linear"]
    ssets_raw = cc.get_sign_sets("Raw_ICIT")
    ssets_hyb = cc.get_sign_sets("HYB")
    exp15 = json.loads(EXP15_JSON.read_text(encoding="utf-8"))

    f_title, f_head, f_body, f_small = load_fonts()
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Header banner
    draw.rectangle([0, 0, W, 76], fill=(20, 30, 48))
    draw.text((28, 14), "Sheet 09 — Path C Detective Anatomy: Late Rectangular SEAL:R, Stoneware BNGL & Fish vs. NonFish-13", fill=(255, 255, 255), font=f_title)
    draw.text((28, 46), "Logical Indus strips plotted R->L (pos 0 on right); unordered enriched sign sets plotted L->R | Orange MULTI* / MULTI-M77 = multi-M77 mapping | n = 2,000 perms, BH-FDR q <= 0.01", fill=(195, 208, 228), font=f_body)

    # ------------------------------------------------------------------
    # PANEL A: SEAL:S vs Late Rectangular SEAL:R (c. 2000-1900 BCE)
    # ------------------------------------------------------------------
    draw_card(
        draw, 24, 92, W - 48, 470,
        "A. Mature Square SEAL:S (n=1,089) vs. Late Rectangular Bar SEAL:R (n=240, c. 2000-1900 BCE, text-only)",
        "Removing animal motifs coincides with Top-5 S-final drop (62.7%->42.5%, q=0.0017), NonFish-13 surge (+18.8 pp, q=0.0017), and specific opener/closer/stroke substitutions.",
        f_head, f_body, RED,
    )

    # Left subpanel: unordered enriched/depleted signs (L->R)
    draw.text((48, 160), "UNORDERED ENRICHED SIGNS IN LATE SEAL:R (L->R, q_BH = 0.0062)", fill=RED, font=f_body)
    r_up = ["ICIT:806", "ICIT:407", "ICIT:001", "ICIT:154", "ICIT:013"]
    r_up_labels = {
        "ICIT:806": "+12.3pp\n14.2%",
        "ICIT:407": "+9.4pp\n10.0%",
        "ICIT:001": "+6.7pp\n12.5%",
        "ICIT:154": "+6.0pp\n6.7%",
        "ICIT:013": "+4.6pp\n5.4% (7x)",
    }
    x_cur = 48
    for tok in r_up:
        m77, fb, multi = r6.resolve_m77_for_render(tok, sl)
        r6.draw_glyph_box(canvas, draw, x_cur, 184, 66, m77, fb, RED, tok.replace("ICIT:", ""), f_small, is_multi_m77=multi, border_width=2)
        draw.text((x_cur + 2, 266), r_up_labels[tok], fill=RED, font=f_small)
        x_cur += 86

    draw.text((48, 308), "UNORDERED VANISHING / DEPLETED IN SEAL:R (L->R, q_BH = 0.0062)", fill=BLUE, font=f_body)
    r_dn = ["ICIT:741", "ICIT:002", "ICIT:390", "ICIT:151", "ICIT:520"]
    r_dn_labels = {
        "ICIT:741": "-10.2pp\n0.0% in R",
        "ICIT:002": "-10.1pp\n22.9%",
        "ICIT:390": "-8.8pp\n2.5%",
        "ICIT:151": "-4.0pp\n0.0% in R",
        "ICIT:520": "-5.8pp\ncloser q=.04",
    }
    x_cur = 48
    for tok in r_dn:
        m77, fb, multi = r6.resolve_m77_for_render(tok, sl)
        r6.draw_glyph_box(canvas, draw, x_cur, 332, 66, m77, fb, BLUE, tok.replace("ICIT:", ""), f_small, is_multi_m77=multi, border_width=2)
        draw.text((x_cur + 2, 414), r_dn_labels[tok], fill=BLUE, font=f_small)
        x_cur += 86

    # Key stats badges on bottom left of Panel A
    bx = 48
    bx += r6.draw_badge(draw, bx, 452, "002 -> 013 STROKE SWAP (q=0.0017)", TEAL, f_small) + 10
    bx += r6.draw_badge(draw, bx, 452, "741 EXTINCT IN R (10.2%->0%)", RED, f_small) + 10
    r6.draw_badge(draw, 48, 484, "SURVIVES MOHENJO-DARO CONTROL (top5 & NF13 q=0.0047)", SLATE, f_small)

    # Right subpanel: Actual R->L example strips for SEAL:S vs SEAL:R
    draw.line([(510, 160), (510, 540)], fill=(225, 230, 238), width=2)
    draw.text((532, 160), "CONCRETE EXAMPLES (LOGICAL R->L ORDER: START ON RIGHT -> END ON LEFT)", fill=INK, font=f_body)

    seal_s_ded = [r for r in cc.dedup_records_global([x for x in raw_dom if x["artifact_class"] == "SEAL:S"]) if 4 <= len(r["seq"]) <= 6]
    seal_r_ded = [r for r in cc.dedup_records_global([x for x in raw_dom if x["artifact_class"] == "SEAL:R"]) if 3 <= len(r["seq"]) <= 6]

    ex_s1 = next(r for r in seal_s_ded if "ICIT:741" in r["seq"] and "ICIT:002" in r["seq"] and r["seq"][-1] == "ICIT:740")
    ex_s2 = next(r for r in seal_s_ded if r["seq"][-1] == "ICIT:390" and len(r["seq"]) <= 5)
    ex_r1 = next(r for r in seal_r_ded if any(a == "ICIT:806" and b == "ICIT:154" for a, b in zip(r["seq"], r["seq"][1:])))
    ex_r2 = next(r for r in seal_r_ded if r["seq"][-1] == "ICIT:407" and "ICIT:790" in r["seq"])
    ex_r3 = next(r for r in seal_r_ded if "ICIT:013" in r["seq"] and len(r["seq"]) == 4)
    ex_r4 = next(r for r in seal_r_ded if "ICIT:740" in r["seq"][:-1] and len(r["seq"]) >= 4)

    panel_a_strips = [
        ("SEAL:S (Classic Motif + 002 + 741 + 740)", ex_s1, BLUE, lambda t, _i, _m: BLUE if t in {"ICIT:741", "ICIT:002", "ICIT:740"} else (AMBER if _m else BORDER)),
        ("SEAL:S (Classic Motif + 390 closer)", ex_s2, BLUE, lambda t, _i, _m: BLUE if t == "ICIT:390" else (AMBER if _m else BORDER)),
        ("SEAL:R (Late Bar, 806>154 complex)", ex_r1, RED, lambda t, _i, _m: RED if t in {"ICIT:806", "ICIT:154"} else (AMBER if _m else BORDER)),
        ("SEAL:R (Late Bar, 790>407 closer)", ex_r2, RED, lambda t, _i, _m: RED if t in {"ICIT:790", "ICIT:407"} else (AMBER if _m else BORDER)),
        ("SEAL:R (Late Bar, 013 stroke swap)", ex_r3, RED, lambda t, _i, _m: RED if t == "ICIT:013" else (AMBER if _m else BORDER)),
        ("SEAL:R (Late Bar, medial 740)", ex_r4, RED, lambda t, _i, _m: AMBER if (t == "ICIT:740" or _m) else BORDER),
    ]

    for idx, (lbl, rec, col, hl) in enumerate(panel_a_strips):
        col_i = idx % 2
        row_i = idx // 2
        sx = 532 + col_i * 680
        sy = 188 + row_i * 114
        r6.draw_badge(draw, sx, sy, f"{lbl} | {rec['site']} ({rec['symbol']})", col, f_small)
        r6.draw_strip_rtl(canvas, draw, sx, sy + 24, rec["seq"], sl, 46, 10, f_small, highlight_fn=hl)

    # ------------------------------------------------------------------
    # PANEL B: BNGL Stoneware Bangles & POT Subtypes
    # ------------------------------------------------------------------
    draw_card(
        draw, 24, 578, W - 48, 470,
        "B. Stoneware Bangles (BNGL: n=42 raw, n=31 dedup) & Pottery Subtypes (POT:T:g vs. POT:T:s)",
        "BNGL shares 92.2% of vocab with SEAL:S (47/51) yet has 0% internal repeats, only 4.8% 740-final (0/17 MD), +2.38 bits bg_bnd_S (q=0.0017), and cross-city repeats.",
        f_head, f_body, TEAL,
    )

    bngl_raw = [r for r in raw_dom if r["artifact_class"] == "BNGL"]
    bngl_ded = cc.dedup_records_global(bngl_raw)
    by_seq_b = {tuple(r["seq"]): r for r in bngl_ded}

    bngl_show = [
        ("L=5 MD DK- (raw x1)", ("ICIT:175", "ICIT:090", "ICIT:595", "ICIT:032", "ICIT:705"), TEAL),
        ("L=4 MD DKG.(S) (raw x1)", ("ICIT:326", "ICIT:252", "ICIT:268", "ICIT:360"), TEAL),
        ("L=4 MD HR- (raw x1)", ("ICIT:741", "ICIT:290", "ICIT:790", "ICIT:002"), TEAL),
        ("L=3 MD HR + L (raw x2)", ("ICIT:511", "ICIT:130", "ICIT:920"), PURPLE),
        ("L=2 Bala-kot (=TAB:C!)", ("ICIT:798", "ICIT:740"), AMBER),
        ("L=2 MD MN + DK (raw x2)", ("ICIT:631", "ICIT:405"), PURPLE),
        ("L=1 Har + MD (raw x3, =SEAL:S)", ("ICIT:790",), SLATE),
        ("L=1 Har + MD x3 sect (raw x7, =SEAL:S)", ("ICIT:840",), SLATE),
    ]
    for idx, (lbl, seq_t, col) in enumerate(bngl_show):
        col_i = idx // 4
        row_i = idx % 4
        sx = 48 + col_i * 560
        sy = 648 + row_i * 94
        r6.draw_badge(draw, sx, sy, lbl, col, f_small)
        r6.draw_strip_rtl(
            canvas, draw, sx, sy + 24, list(seq_t), sl, 44, 10, f_small,
            highlight_fn=lambda t, _i, _m: AMBER if t == "ICIT:740" else TEAL,
        )

    # Right box of Panel B: Quantitative BNGL & POT Summary Card
    draw.line([(1160, 646), (1160, 1028)], fill=(225, 230, 238), width=2)
    draw.text((1182, 650), "BNGL & POT ARCHAEOLOGICAL SYNTHESIS (EXP 15A)", fill=TEAL, font=f_head)
    bullets_b = [
        "1. Urban Restriction (Kenoyer 1998; Wright 1991):",
        "   35/42 raw BNGL at Mohenjo-daro, 5/42 Harappa, 1 Bala-kot, 1 Kalibangan.",
        "2. No Adjacent / Internal Sign Repeats:",
        "   0/21 L>=2 dedup BNGL contain repeated signs (p=1.0 vs SEAL:S 1.5%).",
        "3. Anti-740 Monogram Register:",
        "   740-final = 4.8% (1/21 total; 0/17 MD vs 34.4% MD SEAL:S, p=0.0095).",
        "   Top-5 S-final = 4.8% vs 56.0% (q=0.0017); bg_bnd_S = 8.07 vs 5.68 bits.",
        "4. Cross-Sector & Cross-City Replicates:",
        "   ICIT:840 occurs 7x across Harappa + 3 MD areas (DKG, SD, MN);",
        "   ICIT:790 occurs 3x (Harappa Mound E + MD MN); 511-130-920 in MD HR + L.",
        "   Refutes isolated kiln-batch ID; supports workshop/owner seal badges.",
        "5. Pottery Split (POT:T:g vs POT:T:s):",
        "   POT:T:g (incised graffiti, n=112 dedup): multi-site, 17.6% 740, 7.03 bits.",
        "   POT:T:s (stamped jars, n=27 dedup): ONLY Harappa (18) & MD (9), 7.63 bits.",
    ]
    yy = 682
    for btxt in bullets_b:
        draw.text((1182, yy), btxt, fill=INK if not btxt.startswith("   ") else MUTED, font=f_body if not btxt.startswith("   ") else f_small)
        yy += 24

    # ------------------------------------------------------------------
    # PANEL C: Fish vs NonFish-13 Sub-Communities
    # ------------------------------------------------------------------
    draw_card(
        draw, 24, 1064, W - 48, 530,
        "C. Fish vs. NonFish-13 Sub-Communities (HYB Primary): Syntactic Closer Split Without Site or Motif Confounding",
        "Within SEAL:S, Fish_only (n=209) and NonFish13_only (n=201) share identical Mohenjo-daro (~67%) and Unicorn (~75-77%) rates yet select opposite closers (520 vs 390) & diverge on R/TAB.",
        f_head, f_body, PURPLE,
    )

    seals_hyb_ded = [r for r in cc.dedup_records_global([x for x in hyb_dom if x["artifact_class"] == "SEAL:S"]) if 3 <= len(r["seq"]) <= 6]
    sealr_hyb_ded = [r for r in cc.dedup_records_global([x for x in hyb_dom if x["artifact_class"] == "SEAL:R"]) if 3 <= len(r["seq"]) <= 6]
    tabc_hyb_ded = [r for r in cc.dedup_records_global([x for x in hyb_dom if x["artifact_class"] == "TAB:C"]) if 3 <= len(r["seq"]) <= 6]

    fish_h = ssets_hyb["fish"]
    nf13_h = ssets_hyb["nonfish13"]
    def is_fo(r): return any(t in fish_h for t in r["seq"]) and not any(t in nf13_h for t in r["seq"])
    def is_no(r): return any(t in nf13_h for t in r["seq"]) and not any(t in fish_h for t in r["seq"])

    fo_520 = next(r for r in seals_hyb_ded if is_fo(r) and r["seq"][-1] == "HYB:520")
    fo_end = next(r for r in seals_hyb_ded if is_fo(r) and r["seq"][-1] in fish_h)
    no_390 = next(r for r in seals_hyb_ded if is_no(r) and r["seq"][-1] == "HYB:390")
    no_sealr = next(r for r in sealr_hyb_ded if is_no(r) and r["seq"][-1] == "HYB:740")
    no_tabc = next(r for r in tabc_hyb_ded if is_no(r))
    fo_tabc = next(r for r in tabc_hyb_ded if is_fo(r))

    # Left column: Fish_only
    draw.text((48, 1134), "FISH_ONLY SUB-COMMUNITY (Blue = Fish; Gold = 520 closer)", fill=BLUE, font=f_head)
    left_c = [
        ("SEAL:S + 520 closer (16.8% vs 5.0%, q=0.0062; MD q=0.0080)", fo_520),
        ("SEAL:S + Fish at END (right_is_END: 10.6% vs 3.0%, q=0.0062)", fo_end),
        ("TAB:C Copper Tablet (Fish_only drops to 14.3%; SEAL:R collapses to 6.7%)", fo_tabc),
    ]
    for i, (lbl, rec) in enumerate(left_c):
        sy = 1166 + i * 102
        r6.draw_badge(draw, 48, sy, f"{lbl} | {rec['site']} ({rec['symbol']})", BLUE, f_small)
        r6.draw_strip_rtl(
            canvas, draw, 48, sy + 24, rec["seq"], sl, 46, 10, f_small,
            highlight_fn=lambda t, _i, _m: BLUE if t in fish_h else (AMBER if (t == "HYB:520" or _m) else BORDER),
        )

    # Right column: NonFish13_only
    draw.line([(955, 1134), (955, 1574)], fill=(225, 230, 238), width=2)
    draw.text((978, 1134), "NONFISH-13 SUB-COMMUNITY (Purple = NF13; Teal = 390 closer)", fill=PURPLE, font=f_head)
    right_c = [
        ("SEAL:S + 390 closer (8.0% vs 0.5%, q=0.0083)", no_390),
        ("SEAL:R Rectangular (NF13_only surges 18.5%->28.0%; Both 26.4%)", no_sealr),
        ("TAB:C Copper Tablet (NF13_only 30.4% & Both 26.8% vs Fish_only 14.3%)", no_tabc),
    ]
    for i, (lbl, rec) in enumerate(right_c):
        sy = 1166 + i * 102
        r6.draw_badge(draw, 978, sy, f"{lbl} | {rec['site']} ({rec['symbol']})", PURPLE, f_small)
        r6.draw_strip_rtl(
            canvas, draw, 978, sy + 24, rec["seq"], sl, 46, 10, f_small,
            highlight_fn=lambda t, _i, _m: PURPLE if t in nf13_h else (TEAL if t == "HYB:390" else (AMBER if _m else BORDER)),
        )

    # Bottom summary bar inside Panel C
    draw.rounded_rectangle([48, 1482, W - 48, 1576], radius=6, fill=(243, 245, 249), outline=BORDER, width=1)
    draw.text((64, 1492), "CONFOUND CHECKS PASSED (q_BH > 0.32 in SEAL:S): Mohenjo-daro (67.3% vs 67.7%), Harappa (16.8% vs 16.4%), Unicorn Bull1* (74.5% vs 77.1%).", fill=INK, font=f_body)
    draw.text((64, 1518), "REGISTER TRAJECTORY (Fish_only vs NonFish13_only): SEAL:S [19.3% vs 18.5%] -> SEAL:R [6.7% vs 28.0%] -> TAB:C [14.3% vs 30.4%] -> TAB:B [12.0% vs 29.7%] -> POT [6.0% vs 27.0%].", fill=INK, font=f_body)
    draw.text((64, 1544), "INTERPRETATION: Fish and NonFish-13 behave as orthogonal nominal/institutional qualifier classes paired with distinct closers (520 vs 390), with NonFish-13 expanding late/metal/clay.", fill=MUTED, font=f_body)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PNG, optimize=True)
    print(f"Rendered {OUT_PNG} ({W}x{H})")


if __name__ == "__main__":
    main()
