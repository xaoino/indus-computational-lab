"""Render the three Phase 5 visual contact sheets under reports/visuals/:

1. reports/visuals/sheet_04_rosetta_obverse_reverse.png
   - Panel A: Verified Test 7A Cross-Face Triangulations (TAB:C and TAB:I/B), showing
     Obverse glyph strip (R->L), Icon motif badge, and Reverse sign strip(s).
   - Panel B: Verified Test 7B Opposite Faces of [Full-Height Stroke] + [ICIT:700/M77:328]
     in Dedup Raw ICIT and Dedup Raw M77 with SEAL:S stem/exact match badges.

2. reports/visuals/sheet_05_fish_and_ligature_slots.png
   - Section A: Fish family (M77:059-072) & Exp 9A visual-distributional conservation summary.
   - Section B: Top 15 non-fish distributional substitutes from Exp 8C (with cos_LR_ppmi and
     rendered top shared [Left _ Right] contextual frames).
   - Section C: Medial pivot family ICIT:817/861 -> ICIT:002 -> [Right] (M77:267 -> M77:099)
     from Exp 8B.

3. reports/visuals/sheet_06_twins_091_portability.png
   - All 13 intact single-line domestic ICIT:091 inscriptions (marking the 5 strict-dedup
     unique types and 8 Kalibangan + 2 Harappa duplicates), 1 multiline domestic appendix,
     3 initial-slot external (2153.1, 5227.1, 5228.1), and 2 non-initial Gulf (5229.1, 5551.1).
   - Explicitly annotates M77:002 collapsing ICIT:091 (Parpola:016 twins) & ICIT:097, and
     highlights matched SEAL:S domestic stems (green/amber) vs unmatched/foreign tails (red).
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
PNG_DIR = ROOT / "external_corpora" / "m77_pngs"
HYB_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
EXP07_PATH = ROOT / "reports" / "exp07_internal_rosetta_bipartite_graph.json"
EXP08_PATH = ROOT / "reports" / "exp08_compositional_grammar_and_emblem_null.json"
EXP09_PATH = ROOT / "reports" / "exp09_visual_ligatures_mirrors_and_091_portability.json"
OUT_DIR = ROOT / "reports" / "visuals"

BG_WHITE = (255, 255, 255)
BG_ROW_ALT = (248, 250, 252)
BG_PANEL = (241, 245, 249)
BORDER_LIGHT = (203, 213, 225)
TEXT_DARK = (15, 23, 42)
TEXT_MUTED = (71, 85, 105)
COL_BLUE = (37, 99, 235)
COL_INDIGO = (79, 70, 229)
COL_GREEN = (22, 163, 74)
COL_AMBER = (217, 119, 6)
COL_RED = (220, 38, 38)
COL_TEAL = (13, 148, 136)
COL_PURPLE = (147, 51, 234)
COL_SLATE = (148, 163, 184)



def _portable_font(size: int, bold: bool = False, mono: bool = False):
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
        weight = "bold" if bold else "normal"
        fp = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight))
        if fp and pathlib.Path(fp).exists():
            return ImageFont.truetype(fp, size)
    except Exception:
        pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return _portable_font(size, bold=("bd" in str(candidates).lower() or "bold" in str(candidates).lower()), mono=("mono" in str(candidates).lower() or "consol" in str(candidates).lower()))

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["", ""]
        if bold
        else ["", ""]
    )
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return _portable_font(size, bold=("bd" in str(candidates).lower() or "bold" in str(candidates).lower()), mono=("mono" in str(candidates).lower() or "consol" in str(candidates).lower()))


def load_m77_tile(m77_tok: str | None, size: int = 56) -> Image.Image | None:
    if not m77_tok or not m77_tok.startswith("M77:"):
        return None
    try:
        num = int(m77_tok.split(":")[1])
    except ValueError:
        return None
    fp = PNG_DIR / f"{num}.png"
    if not fp.exists():
        return None
    im = Image.open(fp).convert("L")
    inv = ImageOps.invert(im).convert("RGB")
    return inv.resize((size, size), Image.Resampling.NEAREST)


def resolve_m77_for_render(sign_tok: str, hyb: dict[str, Any]) -> tuple[str | None, str]:
    """Return (m77_tok_for_tile_or_None, compact_caption)."""
    if sign_tok.startswith("M77:"):
        return sign_tok, f"M:{sign_tok.split(':')[1]}"
    u_map = hyb["icit_to_m77_unambiguous"]
    c_map = hyb["icit_to_m77_candidates"]
    ic_key = f"ICIT:{sign_tok.split(':')[1]}" if sign_tok.startswith(("ICIT:", "HYB:")) else sign_tok
    m_unamb = u_map.get(ic_key)
    cands = c_map.get(ic_key, [])
    if m_unamb:
        return m_unamb, f"I:{ic_key.split(':')[1]}/{m_unamb.split(':')[1]}"
    if len(cands) == 1:
        return cands[0], f"I:{ic_key.split(':')[1]}/{cands[0].split(':')[1]}"
    if len(cands) > 1:
        # Use first candidate as visual proxy only with explicit '*' ambiguity marker
        return cands[0], f"I:{ic_key.split(':')[1]}/{cands[0].split(':')[1]}*"
    return None, f"I:{ic_key.split(':')[1]}"


def draw_glyph_box(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    size: int,
    m77_tok: str | None,
    fallback_label: str,
    border_color: tuple[int, int, int] = COL_SLATE,
    border_width: int = 2,
    caption: str | None = None,
    font_small: Any = None,
    fill_fallback: tuple[int, int, int] = BG_PANEL,
) -> None:
    tile = load_m77_tile(m77_tok, size=size) if m77_tok else None
    if tile is not None:
        canvas.paste(tile, (x, y))
        draw.rectangle([x, y, x + size, y + size], outline=border_color, width=border_width)
    else:
        draw.rectangle([x, y, x + size, y + size], outline=border_color, width=border_width, fill=fill_fallback)
        f = font_small or load_font(10, bold=True)
        draw.text((x + 3, y + size // 2 - 7), fallback_label, fill=TEXT_DARK, font=f)
    if caption:
        f = font_small or load_font(10)
        draw.text((x + 1, y + size + 2), caption, fill=TEXT_DARK, font=f)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = BG_WHITE,
    font: Any = None,
    pad_x: int = 8,
    pad_y: int = 3,
) -> int:
    f = font or load_font(11, bold=True)
    bbox = draw.textbbox((0, 0), text, font=f)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    rw = tw + 2 * pad_x
    rh = th + 2 * pad_y
    draw.rounded_rectangle([x, y, x + rw, y + rh], radius=5, fill=bg_color)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=text_color, font=f)
    return x + rw + 6


def render_sheet_04(exp07: dict[str, Any], hyb: dict[str, Any]) -> Path:
    s4 = exp07["sheet04_export"]
    tri_c = s4["test_7a_top_triangulations"]["tab_c_icit"][:8]
    tri_ib = s4["test_7a_top_triangulations"]["tab_ib_icit"][:6]
    opp_icit = s4["test_7b_stroke_700_328_opposite_faces"]["icit_exact_formula_dedup_top"][:8]
    opp_m77 = s4["test_7b_stroke_700_328_opposite_faces"]["m77_exact_formula_dedup_top"][:6]

    rows_7a = [("TAB:C", r) for r in tri_c] + [("TAB:I/B", r) for r in tri_ib]
    rows_7b = [("ICIT", r) for r in opp_icit] + [("M77", r) for r in opp_m77]

    tile_sz = 46
    gap = 6
    w = 1860
    header_h = 115
    sec_hdr_h = 46
    row_h_7a = 78
    row_h_7b = 76
    h = header_h + sec_hdr_h + len(rows_7a) * row_h_7a + 24 + sec_hdr_h + len(rows_7b) * row_h_7b + 40

    canvas = Image.new("RGB", (w, h), BG_WHITE)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(25, bold=True)
    f_sub = load_font(14)
    f_sec = load_font(17, bold=True)
    f_lbl = load_font(13, bold=True)
    f_meta = load_font(11)
    f_cap = load_font(10)

    draw.text((28, 18), "Sheet 04: Internal Rosetta Cross-Face Triangulation (Exp 7A) & [Stroke]+M77:328/ICIT:700 Opposite Faces (Exp 7B)", fill=TEXT_DARK, font=f_title)
    draw.text(
        (28, 52),
        "All sequences rendered in R -> L reading order (pos[0] at FAR RIGHT of each strip). * indicates candidate/non-1:1 ICIT->M77 glyph mapping.",
        fill=TEXT_MUTED,
        font=f_sub,
    )
    draw.text(
        (28, 76),
        "Gate Note: Exp 7A Full entropy/purity passes (q_BH=0.0015) but Strict Dedup is NULL (0/42 pass q<=0.01); Exp 7B >=2-gram SEAL:S overlap beats random face pairing (q<=0.006) but not length-matched tablets (q>=0.126).",
        fill=COL_AMBER,
        font=f_sub,
    )

    y = header_h
    draw.rectangle([20, y, w - 20, y + 36], fill=(239, 246, 255), outline=COL_BLUE, width=1)
    draw.text((32, y + 8), "PANEL A (Exp 7A): Verified Obverse <-> Iconography <-> Reverse Sign Triangulations (TAB:C Copper Tablets & TAB:I/B Miniature Tablets)", fill=COL_BLUE, font=f_sec)
    y += sec_hdr_h

    for idx, (dom, rec) in enumerate(rows_7a):
        y0 = y + idx * row_h_7a
        bg = BG_ROW_ALT if idx % 2 == 0 else BG_WHITE
        draw.rectangle([20, y0, w - 20, y0 + row_h_7a - 4], fill=bg, outline=BORDER_LIGHT, width=1)

        icons_str = ", ".join(f"{k}({v})" for k, v in list(rec["icons_full"].items())[:4])
        obj_ids = ",".join(rec["rev_object_ids"][:3])
        draw.text((30, y0 + 8), f"[{dom}] Obv len={rec['obverse_len']} | Rev links={rec['total_rev_links_full']} (dedup {rec['total_rev_links_dedup']})", fill=TEXT_DARK, font=f_lbl)
        draw.text((30, y0 + 28), f"Icons(full): {icons_str[:46]}", fill=COL_PURPLE, font=f_meta)
        draw.text((30, y0 + 46), f"Rev IDs: {obj_ids[:35]}", fill=TEXT_MUTED, font=f_meta)

        # Obverse strip (R->L inside x=430..920)
        obv_right = 920
        obv_seq = rec["obverse_seq"]
        for p, tok in enumerate(obv_seq):
            if p >= 9:
                break
            gx = obv_right - (p + 1) * (tile_sz + gap)
            m_tok, cap = resolve_m77_for_render(tok, hyb)
            draw_glyph_box(canvas, draw, gx, y0 + 8, tile_sz, m_tok, f"I:{tok.split(':')[1]}", border_color=COL_BLUE, border_width=2, caption=cap, font_small=f_cap)

        # Arrow + Icon pill
        draw.text((938, y0 + 22), "<->", fill=TEXT_DARK, font=f_sec)
        top_icon = list(rec["icons_full"].keys())[0]
        draw_pill(draw, 976, y0 + 18, f"ICON: {top_icon}", COL_PURPLE, font=f_lbl)
        draw.text((976, y0 + 46), f"minR={rec['min_reverse_len']}", fill=TEXT_MUTED, font=f_meta)

        # Top 2 reverse entries side-by-side in x=1140..1830
        rx_cursor = 1140
        for r_i, rev in enumerate(rec["reverse_entries"][:2]):
            r_seq = rev["reverse_seq"]
            r_col = COL_AMBER if rev["len_r"] == 1 else COL_TEAL
            bw = 3 if rev["len_r"] == 1 else 2
            strip_w = min(len(r_seq), 5) * (tile_sz + gap)
            if rx_cursor + strip_w + 90 > w - 30:
                break
            for p, tok in enumerate(r_seq[:5]):
                gx = rx_cursor + strip_w - (p + 1) * (tile_sz + gap)
                m_tok, cap = resolve_m77_for_render(tok, hyb)
                draw_glyph_box(canvas, draw, gx, y0 + 8, tile_sz, m_tok, f"I:{tok.split(':')[1]}", border_color=r_col, border_width=bw, caption=cap, font_small=f_cap)
            draw.text((rx_cursor + strip_w + 4, y0 + 16), f"n={rev['full_count']}", fill=TEXT_DARK, font=f_meta)
            draw.text((rx_cursor + strip_w + 4, y0 + 32), f"(d={rev['dedup_count']})", fill=TEXT_MUTED, font=f_meta)
            rx_cursor += strip_w + 78

    y += len(rows_7a) * row_h_7a + 24
    draw.rectangle([20, y, w - 20, y + 36], fill=(236, 253, 245), outline=COL_GREEN, width=1)
    draw.text((32, y + 8), "PANEL B (Exp 7B): Opposite Faces of Exact [Full-Height Stroke] + [ICIT:700 / M77:328] (Strict Dedup Top Rows)", fill=COL_GREEN, font=f_sec)
    y += sec_hdr_h

    for idx, (cat, rec) in enumerate(rows_7b):
        y0 = y + idx * row_h_7b
        bg = BG_ROW_ALT if idx % 2 == 0 else BG_WHITE
        draw.rectangle([20, y0, w - 20, y0 + row_h_7b - 4], fill=bg, outline=BORDER_LIGHT, width=1)

        types_s = ",".join(f"{k}:{v}" for k, v in rec["types"].items())
        ids_s = ",".join(rec["sample_object_ids"][:3])
        draw.text((30, y0 + 10), f"[{cat}] Dedup count={rec['count']} | {types_s[:34]}", fill=TEXT_DARK, font=f_lbl)
        draw.text((30, y0 + 32), f"Obj IDs: {ids_s[:42]} | opp_len={rec['opp_len']}", fill=TEXT_MUTED, font=f_meta)

        # Formula face (2 glyphs R->L at x=470..580)
        f_seq = rec["formula_seq"]
        for p, tok in enumerate(f_seq):
            gx = 580 - (p + 1) * (tile_sz + gap)
            m_tok, cap = resolve_m77_for_render(tok, hyb)
            draw_glyph_box(canvas, draw, gx, y0 + 8, tile_sz, m_tok, tok, border_color=COL_AMBER, border_width=3, caption=cap, font_small=f_cap)

        draw.text((602, y0 + 22), "<->", fill=TEXT_DARK, font=f_sec)

        # Opposite face strip (R->L in x=650..1360)
        opp_seq = rec["opp_seq"]
        opp_right = 1360
        for p, tok in enumerate(opp_seq[:12]):
            gx = opp_right - (p + 1) * (tile_sz + gap)
            m_tok, cap = resolve_m77_for_render(tok, hyb)
            is_jar = tok in ("ICIT:740", "HYB:740", "M77:342")
            bcol = COL_GREEN if (rec["exact_match"] or is_jar) else (COL_BLUE if rec["stem2_match"] else COL_SLATE)
            draw_glyph_box(canvas, draw, gx, y0 + 8, tile_sz, m_tok, tok, border_color=bcol, border_width=2, caption=cap, font_small=f_cap)

        # Badges on right
        bx = 1390
        if rec["exact_match"]:
            bx = draw_pill(draw, bx, y0 + 20, "EXACT SEAL:S", COL_GREEN, font=f_lbl)
        if rec["stem2_match"]:
            bx = draw_pill(draw, bx, y0 + 20, ">=2-GRAM SEAL:S", COL_BLUE, font=f_lbl)
        else:
            bx = draw_pill(draw, bx, y0 + 20, "NO SEAL:S STEM", COL_SLATE, text_color=TEXT_DARK, font=f_lbl)
        if rec["terminal_jar"]:
            draw_pill(draw, bx, y0 + 20, "TERM 740/342", COL_TEAL, font=f_lbl)

    out_path = OUT_DIR / "sheet_04_rosetta_obverse_reverse.png"
    canvas.save(out_path)
    return out_path


def render_sheet_05(exp08: dict[str, Any], exp09: dict[str, Any], hyb: dict[str, Any]) -> Path:
    s5_8 = exp08["sheet05_export"]
    s5_9 = exp09["sheet05_visual_conservation"]

    fish_items = s5_8["fish_cluster"]["raw_icit"]
    top15 = s5_8["top15_non_fish_substitutes"]["raw_icit"][:15]
    pivots = s5_8["top_267_099_right_sequences"]["raw_icit_817_861_to_002_right_dedup"][:8]

    # Precompute Exp 9A SEAL:S dedup summary rows
    vc_rows = [
        r for r in s5_9["summary_table"]
        if r["corpus_view"] in ("Raw_M77_Dedup", "Raw_ICIT_SEAL_S_Dedup", "HYB_SEAL_S_Dedup")
    ]

    w = 1880
    tile_sz = 46
    small_tile = 38
    gap = 5
    header_h = 105
    sec_a_h = 215
    sec_b_h = 46 + 8 * 78 + 20  # 15 items in 2 columns (8 + 7 rows)
    sec_c_h = 46 + len(pivots) * 74 + 30
    h = header_h + sec_a_h + sec_b_h + sec_c_h + 30

    canvas = Image.new("RGB", (w, h), BG_WHITE)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(25, bold=True)
    f_sub = load_font(14)
    f_sec = load_font(16, bold=True)
    f_lbl = load_font(13, bold=True)
    f_meta = load_font(11)
    f_cap = load_font(10)

    draw.text((28, 16), "Sheet 05: Fish Distributional Cluster (Exp 8C/9A), Top-15 Non-Fish Slot Substitutes & 817/861->002 Medial Pivot (Exp 8B)", fill=TEXT_DARK, font=f_title)
    draw.text(
        (28, 50),
        "Deduplicated SEAL:S (n=1,181): Within-fish cos_LR=0.1483 vs null 0.0395 (q_BH=0.0005); Fish & Automated High-Sim pairs CONSERVED in Exp 9A (q_BH<=0.0042).",
        fill=COL_BLUE,
        font=f_sub,
    )
    draw.text(
        (28, 72),
        "Contextual frames [Left _ Right] rendered in R -> L reading order (Right neighbor at LEFT, Target/Slot in CENTER, Left neighbor at RIGHT).",
        fill=TEXT_MUTED,
        font=f_sub,
    )

    # SECTION A: Fish Cluster + Exp 9A Summary
    y = header_h
    draw.rectangle([20, y, w - 20, y + 34], fill=(239, 246, 255), outline=COL_BLUE, width=1)
    draw.text((30, y + 7), "SECTION A: Fish Equivalence Cluster (M77:059-072; freq>=10 in Dedup SEAL:S) & Exp 9A Visual-Distributional Conservation", fill=COL_BLUE, font=f_sec)

    # Draw Fish tiles across left half
    fx = 30
    fy = y + 48
    for idx, fitem in enumerate(fish_items):
        m_tok = fitem["concordance"].get("m77_unambiguous")
        ic_id = fitem["sign_id"]
        bcol = COL_BLUE if m_tok == "M77:059" else COL_TEAL
        draw_glyph_box(canvas, draw, fx, fy, 56, m_tok, ic_id, border_color=bcol, border_width=3 if m_tok == "M77:059" else 2, caption=f"{ic_id.replace('ICIT:', 'I:')}/{m_tok.split(':')[1] if m_tok else '?'}", font_small=f_cap)
        draw.text((fx + 2, fy + 72), f"n={fitem['freq']}", fill=TEXT_MUTED, font=f_meta)
        fx += 82

    # Also show non-freq10 fish reference M77:061,062,064,069,071 small
    draw.text((30, fy + 98), "Exp 9A Family Tests (Strict Dedup): Fish (M77:059 vs 060-072) & Automated High-Sim are CONSERVED across all 10 views; Jar (342) & Person (001) are NULL.", fill=TEXT_DARK, font=f_meta)
    vx = 30
    vy = fy + 118
    for r in vc_rows[:8]:
        if r["group"] in ("Fish", "Automated_HighSim", "Jar", "Person_Man") and r["corpus_view"] == "Raw_ICIT_SEAL_S_Dedup":
            col = COL_GREEN if "CONSERVED" in r["classification"] else COL_SLATE
            tcol = BG_WHITE if "CONSERVED" in r["classification"] else TEXT_DARK
            vx = draw_pill(draw, vx, vy, f"{r['group']}: PPMI={r['obs_ppmi_cos']:.3f} vs {r['null_mean_ppmi_cos']:.3f} (q={r['q_bh_ppmi_cos']:.4f})", col, text_color=tcol, font=f_meta)

    # SECTION B: Top 15 Non-Fish Substitutes (2 columns: 8 left, 7 right)
    y += sec_a_h
    draw.rectangle([20, y, w - 20, y + 34], fill=(236, 253, 245), outline=COL_GREEN, width=1)
    draw.text((30, y + 7), "SECTION B: Top 15 Non-Fish Distributional Partners to Fish Centroid (Dedup SEAL:S, cosine_[L;R]_PPMI) + Top Shared [L _ R] Frames", fill=COL_GREEN, font=f_sec)
    y_b0 = y + 44
    col_w = 910
    for idx, sub in enumerate(top15):
        col_i = 0 if idx < 8 else 1
        row_i = idx if idx < 8 else (idx - 8)
        x0 = 24 + col_i * (col_w + 16)
        y0 = y_b0 + row_i * 78
        bg = BG_ROW_ALT if row_i % 2 == 0 else BG_WHITE
        draw.rectangle([x0, y0, x0 + col_w, y0 + 72], fill=bg, outline=BORDER_LIGHT, width=1)

        m_tok = sub["concordance"].get("m77_unambiguous") or (sub["concordance"].get("m77_candidates") or [None])[0]
        ic_id = sub["sign_id"]
        draw_glyph_box(canvas, draw, x0 + 8, y0 + 8, tile_sz, m_tok, ic_id, border_color=COL_GREEN, border_width=2, caption=f"{ic_id.replace('ICIT:','I:')}/{m_tok.split(':')[1] if m_tok else '?'}", font_small=f_cap)

        draw.text((x0 + 64, y0 + 8), f"#{idx+1} {ic_id} ({sub['concordance'].get('m77_display') or '-'})", fill=TEXT_DARK, font=f_lbl)
        draw.text((x0 + 64, y0 + 28), f"freq={sub['freq']} | cos_LR={sub['cos_LR_ppmi']:.4f} | cos_J={sub['cos_joint_ppmi']:.4f}", fill=COL_TEAL, font=f_meta)
        draw.text((x0 + 64, y0 + 46), f"shared joint frames={sub['n_shared_joint_frames']}", fill=TEXT_MUTED, font=f_meta)

        # Render Top 2 shared [L _ R] frames in R->L order (R on left, _ middle, L on right)
        fx0 = x0 + 360
        for fi, fr in enumerate(sub["top_shared_frames"][:2]):
            # Frame box [R] [_] [L]
            draw.rectangle([fx0 - 2, y0 + 4, fx0 + 245, y0 + 68], outline=(226, 232, 240), width=1)
            # R (far left of frame)
            r_tok = fr["right"]
            if r_tok == "<END>":
                draw_glyph_box(canvas, draw, fx0 + 4, y0 + 10, small_tile, None, "<END>", border_color=COL_SLATE, border_width=1, caption="END", font_small=f_cap)
            else:
                rm, rcap = resolve_m77_for_render(r_tok, hyb)
                draw_glyph_box(canvas, draw, fx0 + 4, y0 + 10, small_tile, rm, r_tok, border_color=COL_SLATE, border_width=1, caption=rcap, font_small=f_cap)
            # Target slot _
            draw_glyph_box(canvas, draw, fx0 + 4 + small_tile + 4, y0 + 10, small_tile, m_tok, "_", border_color=COL_GREEN, border_width=2, caption="SLOT", font_small=f_cap)
            # L (far right of frame)
            l_tok = fr["left"]
            if l_tok == "<START>":
                draw_glyph_box(canvas, draw, fx0 + 4 + 2 * (small_tile + 4), y0 + 10, small_tile, None, "<ST>", border_color=COL_SLATE, border_width=1, caption="START", font_small=f_cap)
            else:
                lm, lcap = resolve_m77_for_render(l_tok, hyb)
                draw_glyph_box(canvas, draw, fx0 + 4 + 2 * (small_tile + 4), y0 + 10, small_tile, lm, l_tok, border_color=COL_SLATE, border_width=1, caption=lcap, font_small=f_cap)
            draw.text((fx0 + 134, y0 + 16), f"s={fr['sign_frame_count']}", fill=TEXT_DARK, font=f_meta)
            draw.text((fx0 + 134, y0 + 34), f"f={fr['fish_frame_count']}", fill=COL_BLUE, font=f_meta)
            fx0 += 265

    # SECTION C: Medial Pivot Family 817/861 -> 002 -> [Right]
    y = y_b0 + 8 * 78 + 16
    draw.rectangle([20, y, w - 20, y + 34], fill=(250, 245, 255), outline=COL_PURPLE, width=1)
    draw.text((30, y + 7), "SECTION C (Exp 8B): Medial Pivot ICIT:817/861 -> ICIT:002 -> [Right] (M77:267 -> M77:099/100) | Within-pivot excess_MI=+0.009b (p_dep=0.4013); bias-corr vs Med Ctrl NULL", fill=COL_PURPLE, font=f_sec)
    y_c0 = y + 44
    for idx, piv in enumerate(pivots):
        y0 = y_c0 + idx * 74
        bg = BG_ROW_ALT if idx % 2 == 0 else BG_WHITE
        draw.rectangle([20, y0, w - 20, y0 + 68], fill=bg, outline=BORDER_LIGHT, width=1)

        sites_s = ", ".join(f"{k}({v})" for k, v in piv["sites"].items())
        ids_s = ", ".join(piv["sample_ids"][:4])
        draw.text((30, y0 + 10), f"#{idx+1} Dedup count={piv['count']} | IDs: {ids_s}", fill=TEXT_DARK, font=f_lbl)
        draw.text((30, y0 + 32), f"Sites: {sites_s[:52]}", fill=TEXT_MUTED, font=f_meta)

        seq = piv["seq"]
        right_edge = 1480
        for p, tok in enumerate(seq[:14]):
            gx = right_edge - (p + 1) * (tile_sz + gap)
            m_tok, cap = resolve_m77_for_render(tok, hyb)
            if tok in ("ICIT:817", "ICIT:861"):
                bcol, bw = COL_AMBER, 3
            elif tok == "ICIT:002":
                bcol, bw = COL_PURPLE, 3
            else:
                bcol, bw = COL_TEAL, 2
            draw_glyph_box(canvas, draw, gx, y0 + 6, tile_sz, m_tok, tok, border_color=bcol, border_width=bw, caption=cap, font_small=f_cap)

        draw.text((1505, y0 + 22), f"R_block: {' '.join(piv['right_block'])}", fill=COL_TEAL, font=f_meta)

    out_path = OUT_DIR / "sheet_05_fish_and_ligature_slots.png"
    canvas.save(out_path)
    return out_path


def render_sheet_06(exp09: dict[str, Any], hyb: dict[str, Any]) -> Path:
    s6 = exp09["sheet06_export"]
    dom_13 = s6["domestic_intact_single_line_n13"]
    dedup_ids_n5 = set(s6["domestic_intact_dedup_ids_n5"])
    ext_init = s6["external_initial_n3"]
    ext_non = s6["external_non_initial_n2"]

    # Also grab 1264.1 multiline domestic from test_9c_icit_091_portability if present
    t9c = exp09["test_9c_icit_091_portability"]
    dom_multi = [x for x in t9c.get("appendix_multiline_domestic", []) if x["id"] == "1264.1"]

    rows: list[tuple[str, dict[str, Any]]] = []
    # Group Kalibangan TAG duplicates nicely with explicit tags
    kali_idx = 0
    har_idx = 0
    for r in dom_13:
        if r["site"] == "Kalibangan" and r["type"] == "TAG":
            kali_idx += 1
            tag = f"DOM DEDUP #3 (Kali DUP {kali_idx}/8)" if r["id"] in dedup_ids_n5 else f"DOM DUP (Kali {kali_idx}/8)"
        elif r["site"] == "Harappa" and r["type"] == "TAB:B" and r["seq_icit"] == ["ICIT:091", "ICIT:368"]:
            har_idx += 1
            tag = f"DOM DEDUP #2 (Har DUP {har_idx}/2)" if r["id"] in dedup_ids_n5 else f"DOM DUP (Har {har_idx}/2)"
        else:
            tag = "DOM DEDUP UNIQUE"
        rows.append((tag, r))

    for r in dom_multi:
        rows.append(("DOM MULTILINE (Appendix)", r))
    for r in ext_init:
        rows.append(("EXT INITIAL (Foreign)", r))
    for r in ext_non:
        rows.append(("EXT NON-INITIAL (Gulf)", r))

    w = 1860
    tile_sz = 50
    gap = 6
    header_h = 128
    row_h = 76
    h = header_h + len(rows) * row_h + 36

    canvas = Image.new("RGB", (w, h), BG_WHITE)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(25, bold=True)
    f_sub = load_font(14)
    f_lbl = load_font(13, bold=True)
    f_meta = load_font(11)
    f_cap = load_font(10)

    draw.text((28, 16), "Sheet 06: Complete ICIT:091 (Parpola:016 Twins) Portability & Stem Audit (13 Domestic + 1 Multiline + 5 External)", fill=TEXT_DARK, font=f_title)
    draw.text(
        (28, 50),
        "R -> L Reading Order (pos[0] at FAR RIGHT). Concordance Alert: M77:002 collapses ICIT:091 (Parpola:016 twins) and ICIT:097 (Parpola:015 bracketed person)!",
        fill=COL_INDIGO,
        font=f_sub,
    )
    draw.text(
        (28, 72),
        "Dedup Verdict (Exp 9C): Collapsing 8 identical Kalibangan TAGs + 2 Harappa TAB:Bs leaves n=5 unique domestic types -> both domestic portability (q_BH=0.0528) & ext vs dom (n=3, q_BH>=0.464) are NULL.",
        fill=COL_AMBER,
        font=f_sub,
    )
    # Legend row
    lx = 28
    lx = draw_pill(draw, lx, 98, "INDIGO: ICIT:091 (Parpola:016 / M77:002*)", COL_INDIGO, font=f_meta)
    lx = draw_pill(draw, lx, 98, "GREEN: Exact tail / SEAL:S stem (freq>=3)", COL_GREEN, font=f_meta)
    lx = draw_pill(draw, lx, 98, "AMBER: SEAL:S L=2..4 stem (freq=1..2)", COL_AMBER, font=f_meta)
    draw_pill(draw, lx, 98, "RED: Unmatched tail", COL_RED, font=f_meta)

    for idx, (tag, rec) in enumerate(rows):
        y0 = header_h + idx * row_h
        is_ext = tag.startswith("EXT")
        is_dup_copy = "DOM DUP (" in tag
        bg = (254, 242, 242) if is_ext else ((241, 245, 249) if is_dup_copy else (BG_ROW_ALT if idx % 2 == 0 else BG_WHITE))
        draw.rectangle([20, y0, w - 20, y0 + row_h - 4], fill=bg, outline=BORDER_LIGHT, width=1)

        cisi = rec.get("cisi", "-")
        dir_str = rec.get("dir", rec.get("dir.", "-"))
        draw.text((30, y0 + 8), f"{rec['id']} | {rec['site']} ({rec['type']}) | CISI={cisi} | dir={dir_str}", fill=TEXT_DARK, font=f_lbl)
        draw.text((30, y0 + 28), tag, fill=COL_INDIGO if "DEDUP" in tag else (COL_RED if is_ext else TEXT_MUTED), font=f_meta)

        scores = rec.get("Raw_ICIT_scores")
        if scores:
            st3 = ["".join(x["stem"]) if isinstance(x, dict) else str(x) for x in scores.get("matched_recurring_stems_freq3", [])]
            has_st3 = scores["has_recurring_stem_freq3_seal_s"]
            has_ex = scores["exact_full_tail_match_seal_s"] or scores["exact_full_tail_match_domestic"]
            has_any = scores["has_any_l2_4_stem_seal_s"]
            int_s = f"{scores['internal_bigram_surprisal_bits']:.2f}b" if scores["internal_bigram_surprisal_bits"] is not None else "n/a(len1)"
            unseen_s = f"{scores['unseen_internal_bigram_rate']:.2f}" if scores["unseen_internal_bigram_rate"] is not None else "n/a"
            s_txt = (
                f"tail_len={scores['tail_len']} | bnd_surp={scores['boundary_bigram_surprisal_bits']:.2f}b | "
                f"int_surp={int_s} | unseen={unseen_s}"
            )
            draw.text((30, y0 + 46), s_txt, fill=TEXT_DARK, font=f_meta)
        else:
            has_st3 = has_ex = has_any = False
            draw.text((30, y0 + 46), "Non-initial or multiline appendix (no initial-stripped tail score)", fill=TEXT_MUTED, font=f_meta)

        # Render glyph sequence R->L in x=680..1380
        seq = rec["seq_icit"]
        right_edge = 1380
        # Determine which tail signs participate in matched stems
        matched_signs: set[str] = set()
        if scores:
            for item in scores.get("matched_recurring_stems_freq3", []):
                for st_tok in item.get("stem", []):
                    matched_signs.add(st_tok)
            for item in scores.get("matched_any_l2_4_stems", []):
                for st_tok in item.get("stem", []):
                    matched_signs.add(st_tok)

        for p, tok in enumerate(seq[:10]):
            gx = right_edge - (p + 1) * (tile_sz + gap)
            # Force 2.png with explicit 091/002* badge for ICIT:091
            if tok == "ICIT:091":
                m_tok = "M77:002"
                cap = "I:091/002*"
                bcol, bw = COL_INDIGO, 4
            else:
                m_tok, cap = resolve_m77_for_render(tok, hyb)
                if scores is None:
                    bcol, bw = COL_SLATE, 2
                elif has_ex or (has_st3 and tok in matched_signs):
                    bcol, bw = COL_GREEN, 3
                elif has_any and tok in matched_signs:
                    bcol, bw = COL_AMBER, 3
                else:
                    bcol, bw = COL_RED, 2
            draw_glyph_box(canvas, draw, gx, y0 + 6, tile_sz, m_tok, tok, border_color=bcol, border_width=bw, caption=cap, font_small=f_cap)

        # Right status badges
        bx = 1410
        if scores:
            if scores["exact_full_tail_match_domestic"]:
                bx = draw_pill(draw, bx, y0 + 20, "EXACT DOM TAIL", COL_GREEN, font=f_lbl)
            if scores["has_recurring_stem_freq3_seal_s"]:
                st_names = ", ".join("-".join(x["stem"]) for x in scores["matched_recurring_stems_freq3"][:2])
                bx = draw_pill(draw, bx, y0 + 20, f"STEM>=3: {st_names}", COL_GREEN, font=f_lbl)
            elif scores["has_any_l2_4_stem_seal_s"]:
                st_names = ", ".join("-".join(x["stem"]) for x in scores["matched_any_l2_4_stems"][:2])
                bx = draw_pill(draw, bx, y0 + 20, f"STEM(1-2): {st_names}", COL_AMBER, font=f_lbl)
            else:
                bx = draw_pill(draw, bx, y0 + 20, "UNMATCHED TAIL", COL_RED, font=f_lbl)
        else:
            draw_pill(draw, bx, y0 + 20, "APPENDIX / NON-INIT", COL_SLATE, text_color=TEXT_DARK, font=f_lbl)

    out_path = OUT_DIR / "sheet_06_twins_091_portability.png"
    canvas.save(out_path)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hyb = json.loads(HYB_PATH.read_text(encoding="utf-8"))
    exp07 = json.loads(EXP07_PATH.read_text(encoding="utf-8"))
    exp08 = json.loads(EXP08_PATH.read_text(encoding="utf-8"))
    exp09 = json.loads(EXP09_PATH.read_text(encoding="utf-8"))

    p4 = render_sheet_04(exp07, hyb)
    p5 = render_sheet_05(exp08, exp09, hyb)
    p6 = render_sheet_06(exp09, hyb)
    for p in (p4, p5, p6):
        im = Image.open(p)
        print(f"Rendered {p} ({im.size[0]}x{im.size[1]}, {p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
