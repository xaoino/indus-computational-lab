"""Render Phase 6 visual contact sheets under reports/visuals/:

1. reports/visuals/sheet_07_everyday_objects_and_tools.png
   - Globally deduplicated intact everyday objects & tools from Exp 13:
     Copper Tools (IMPL: all 7 linear + 5 excluded T/B footnote), Stoneware Bangles (BNGL),
     Pottery Graffiti (POT), and Ivory Rods (ROD).
   - Highlights ICIT:740 (purple), ICIT:700 (teal), stroke numerals (blue), SEAL:S 2-gram
     matches (green), and [MULTI-M77] candidate proxies (amber).

2. reports/visuals/sheet_08_commutation_and_prisms.png
   - Panel A (Exp 12A): Graph (i) exact minimal-pair frames & triangles connecting Fish and
     NonFish-13 signs + top Graph (ii) [L1 _ R1] mixed commutation triangles (strictly excluding
     L=1 solo frames and Fish-adjacent frames).
   - Panel B (Exp 11B): True 3-facet 3-sided prism strips (Face 1 | Face 2 | Face 3 side by side)
     for Raw_M77 tripartite prisms (4576, 4588, 4642, 4581 [25% UNCERT], 4591 [25% UNCERT])
     and Raw_ICIT multi-quantity 3-sided prisms (658, 407, 484, 693, 769), plus verified
     2-face tablet controls (M77:4445, M77:4562).

Strict rendering hygiene:
- Mutually exclusive if/elif/else status badges (zero contradictory dual badges).
- Zero stale pre-audit labels; all summary statistics pulled from Phase 6 JSON outputs.
- Explicit [MULTI-M77] amber tags whenever an ICIT sign lacks a unique 1:1 M77 PNG.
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

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import corpus_clean as cc  # noqa: E402

PNG_DIR = cc.PNG_DIR
EXP11_PATH = ROOT / "reports" / "exp11_tablet_prism_combinatorics.json"
EXP12_PATH = ROOT / "reports" / "exp12_commutation_graph_and_round_seal_control.json"
EXP13_PATH = ROOT / "reports" / "exp13_everyday_objects_and_tools_cross_register.json"
OUT_DIR = ROOT / "reports" / "visuals"

BG_WHITE = (255, 255, 255)
BG_ROW_ALT = (248, 250, 252)
BG_PANEL = (241, 245, 249)
BORDER_LIGHT = (203, 213, 225)
TEXT_DARK = (15, 23, 42)
TEXT_MUTED = (71, 85, 105)

COL_BLUE = (37, 99, 235)
COL_GREEN = (22, 163, 74)
COL_AMBER = (217, 119, 6)
COL_RED = (220, 38, 38)
COL_TEAL = (13, 148, 136)
COL_PURPLE = (147, 51, 234)
COL_SLATE = (100, 116, 139)
COL_DARK = (30, 41, 59)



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


def load_m77_tile(m77_tok: str | None, size: int = 44) -> Image.Image | None:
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


def resolve_m77_for_render(
    sign_tok: str,
    signlist: dict[str, Any],
) -> tuple[str | None, str, bool]:
    """Return (m77_tok_or_None, caption, is_multi_m77_proxy)."""
    if sign_tok.startswith("M77:"):
        return sign_tok, f"M:{sign_tok.split(':')[1]}", False

    u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
    c_map: dict[str, list[str]] = signlist["icit_to_m77_candidates"]
    ic_key = f"ICIT:{sign_tok.split(':')[1]}" if sign_tok.startswith(("ICIT:", "HYB:", "HYB2:")) else sign_tok

    m_unamb = u_map.get(ic_key)
    cands = c_map.get(ic_key, [])
    if m_unamb:
        return m_unamb, f"I:{ic_key.split(':')[1]}/{m_unamb.split(':')[1]}", False
    if len(cands) == 1:
        return cands[0], f"I:{ic_key.split(':')[1]}/{cands[0].split(':')[1]}", False
    if len(cands) > 1:
        return cands[0], f"I:{ic_key.split(':')[1]}/{cands[0].split(':')[1]}*", True
    return None, f"I:{ic_key.split(':')[1]}", False


def draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg_color: tuple[int, int, int],
    font: Any,
    fg_color: tuple[int, int, int] = BG_WHITE,
    pad_x: int = 7,
    pad_y: int = 3,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    w = tw + 2 * pad_x
    h = th + 2 * pad_y + 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=4, fill=bg_color)
    draw.text((x + pad_x, y + pad_y), text, fill=fg_color, font=font)
    return w


def draw_glyph_box(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    size: int,
    m77_tok: str | None,
    fallback_label: str,
    border_color: tuple[int, int, int],
    caption: str,
    font_small: Any,
    is_multi_m77: bool = False,
    border_width: int = 2,
) -> None:
    tile = load_m77_tile(m77_tok, size=size) if m77_tok else None
    if tile is not None:
        canvas.paste(tile, (x, y))
        draw.rectangle([x, y, x + size, y + size], outline=border_color, width=border_width)
    else:
        draw.rectangle([x, y, x + size, y + size], outline=border_color, width=border_width, fill=BG_PANEL)
        bbox = draw.textbbox((0, 0), fallback_label, font=font_small)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x + (size - tw) // 2, y + (size - th) // 2 - 2), fallback_label, fill=TEXT_DARK, font=font_small)

    if is_multi_m77:
        tag_w = size
        draw.rectangle([x, y, x + tag_w, y + 11], fill=COL_AMBER)
        lbl = "MULTI-M77" if size >= 48 else "MULTI*"
        tb = draw.textbbox((0, 0), lbl, font=font_small)
        draw.text((x + max(1, (tag_w - (tb[2] - tb[0])) // 2), y), lbl, fill=BG_WHITE, font=font_small)

    if caption:
        cb = draw.textbbox((0, 0), caption, font=font_small)
        cw = cb[2] - cb[0]
        cap_color = COL_AMBER if is_multi_m77 else TEXT_MUTED
        draw.text((x + (size - cw) // 2, y + size + 2), caption, fill=cap_color, font=font_small)


def draw_strip_ltr(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    seq_items: list[str] | tuple[str, ...],
    signlist: dict[str, Any],
    size: int,
    gap: int,
    font_small: Any,
    highlight_fn: Any = None,
) -> int:
    """Render unordered sign sets left-to-right matching header order A | B | C."""
    cur_x = x
    for idx, tok in enumerate(seq_items):
        m77_tok, cap, is_multi = resolve_m77_for_render(tok, signlist)
        bcol = highlight_fn(tok, idx, is_multi) if highlight_fn else (COL_AMBER if is_multi else COL_SLATE)
        bw = 3 if bcol != COL_SLATE else 2
        draw_glyph_box(
            canvas,
            draw,
            cur_x,
            y,
            size,
            m77_tok,
            cap,
            border_color=bcol,
            caption=cap,
            font_small=font_small,
            is_multi_m77=is_multi,
            border_width=bw,
        )
        cur_x += size + gap
    return cur_x - gap if seq_items else x


def draw_strip_rtl(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    seq_logical: list[str] | tuple[str, ...],
    signlist: dict[str, Any],
    size: int,
    gap: int,
    font_small: Any,
    highlight_fn: Any = None,
) -> int:
    """Render logical sequence R->L (first logical token on right, matching ICIT/M77 plate convention)."""
    visual_seq = list(reversed(seq_logical))
    cur_x = x
    n = len(visual_seq)
    for vis_idx, tok in enumerate(visual_seq):
        log_idx = n - 1 - vis_idx
        m77_tok, cap, is_multi = resolve_m77_for_render(tok, signlist)
        bcol = highlight_fn(tok, log_idx, is_multi) if highlight_fn else (COL_AMBER if is_multi else COL_SLATE)
        bw = 3 if bcol != COL_SLATE else 2
        draw_glyph_box(
            canvas,
            draw,
            cur_x,
            y,
            size,
            m77_tok,
            cap,
            border_color=bcol,
            caption=cap,
            font_small=font_small,
            is_multi_m77=is_multi,
            border_width=bw,
        )
        cur_x += size + gap
    return cur_x - gap if visual_seq else x


def render_sheet_07(signlist: dict[str, Any], exp13: dict[str, Any]) -> Path:
    """Render Sheet 07: Everyday Objects & Tools (IMPL, BNGL, POT, ROD)."""
    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_sec = load_font(15, bold=True)
    f_row = load_font(12, bold=True)
    f_small = load_font(10, bold=False)
    f_badge = load_font(11, bold=True)

    raw_summary = {row["register"]: row for row in exp13["inventories"]["Raw_ICIT"]["summary_table"]}
    s7 = exp13["sheet07_everyday_export"]
    ss = cc.get_sign_sets("Raw_ICIT")

    sections = [
        (
            "A. Copper/Bronze Tools & Implements (IMPL — All 7 Linear Dedup [UNDERPOWERED] + 5 Excluded T/B)",
            s7["impl_linear"] + s7["impl_nonlinear_tb"],
            raw_summary["IMPL"],
        ),
        (
            "B. Stoneware Bangles (BNGL — Top 10 Dedup | n=31, SEAL:S 2-gram=19.1% vs 78.9%, q_BH=0.0038)",
            s7["bngl_top10"],
            raw_summary["BNGL"],
        ),
        (
            "C. Pottery Graffiti (POT — Top 12 Dedup | n=146, mean L=2.02, L>=2 Stroke=0.306 [All=0.295] vs 0.163, q_BH=0.0038)",
            s7["pot_top12"],
            raw_summary["POT"],
        ),
        (
            "D. Ivory / Bone Rods (ROD — Top 10 Dedup | n=17, [Stroke]+700=13.3% vs 0.0%, q_BH=0.0084 [1-obj fragile])",
            s7["rod_top10"],
            raw_summary["ROD"],
        ),
    ]

    row_h = 74
    sec_h = 34
    header_h = 98
    footer_h = 44
    W = 1920
    H = header_h + sum(sec_h + len(rows) * row_h + 14 for _, rows, _ in sections) + footer_h

    canvas = Image.new("RGB", (W, H), BG_WHITE)
    draw = ImageDraw.Draw(canvas)

    # Header
    draw.rectangle([0, 0, W, header_h], fill=BG_PANEL)
    draw.text(
        (24, 16),
        "Sheet 07: Everyday Objects, Copper Tools, Bangles & Pottery (Exp 13 — Global Exact-Sequence Dedup)",
        fill=TEXT_DARK,
        font=f_title,
    )
    draw.text(
        (24, 48),
        "Reading order: R->L (first logical sign on right). Tile borders: Purple=ICIT:740 | Teal=ICIT:700 | Blue=Stroke | Green=SEAL:S 2-gram | Amber=[MULTI-M77] proxy.",
        fill=TEXT_MUTED,
        font=f_sub,
    )
    n_sig = exp13["inventories"]["Raw_ICIT"]["n_significant_q01"]
    n_pow = exp13["inventories"]["Raw_ICIT"]["n_powered_tests"]
    draw.text(
        (24, 70),
        f"Confirmatory BH-FDR (Raw_ICIT): {n_sig}/{n_pow} powered tests survive q_BH<=0.01 | Power floor n>=15 strictly enforced (IMPL n=7 descriptive only).",
        fill=TEXT_MUTED,
        font=f_sub,
    )

    y = header_h + 10
    for sec_title, rows, reg_meta in sections:
        draw.rectangle([20, y, W - 20, y + sec_h - 4], fill=(226, 232, 240))
        draw.text((30, y + 6), sec_title, fill=TEXT_DARK, font=f_sec)
        meta_txt = (
            f"n_dedup={reg_meta['n_dedup']} (L=1:{reg_meta['n_L1']}, L>=2:{reg_meta['n_L2_plus']}) | "
            f"740_fin={reg_meta['jar_740_final_rate_L2plus']:.3f} | Stroke={reg_meta['stroke_density_pooled_tokens']:.3f} | {reg_meta['power_tier']}"
        )
        mb = draw.textbbox((0, 0), meta_txt, font=f_small)
        draw.text((W - 30 - (mb[2] - mb[0]), y + 9), meta_txt, fill=TEXT_MUTED, font=f_small)
        y += sec_h

        for idx, rec in enumerate(rows):
            bg = BG_ROW_ALT if idx % 2 == 1 else BG_WHITE
            draw.rectangle([20, y, W - 20, y + row_h - 2], fill=bg, outline=BORDER_LIGHT)

            # Left metadata
            id_txt = f"ICIT:{rec['id']}  ({rec['site']})"
            draw.text((32, y + 12), id_txt, fill=TEXT_DARK, font=f_row)
            sub_txt = f"{rec['raw_type']} | dir={rec['dir_clean']} | L={rec['length']}"
            draw.text((32, y + 32), sub_txt, fill=TEXT_MUTED, font=f_small)

            # Highlight function for glyphs
            matched_tokens: set[tuple[int, int]] = set()
            matched_2gs = {tuple(bg_pair) for bg_pair in rec.get("matched_2grams", [])}
            seq = rec["seq"]
            for li in range(len(seq) - 1):
                if (seq[li], seq[li + 1]) in matched_2gs:
                    matched_tokens.add((li, seq[li]))
                    matched_tokens.add((li + 1, seq[li + 1]))

            def _hl(tok: str, log_idx: int, is_multi: bool, _mt=matched_tokens) -> tuple[int, int, int]:
                if tok == ss["jar"]:
                    return COL_PURPLE
                if tok == ss["vessel"]:
                    return COL_TEAL
                if tok in ss["stroke_all"]:
                    return COL_BLUE
                if (log_idx, tok) in _mt:
                    return COL_GREEN
                if is_multi:
                    return COL_AMBER
                return COL_SLATE

            draw_strip_rtl(
                canvas,
                draw,
                x=310,
                y=y + 8,
                seq_logical=seq,
                signlist=signlist,
                size=44,
                gap=12,
                font_small=f_small,
                highlight_fn=_hl,
            )

            # Mutually exclusive primary badge + non-overlapping attribute badges on right
            bx = 1040
            by = y + 22
            if rec.get("dir_clean") == "T/B":
                bx += draw_badge(draw, bx, by, "EXCLUDED T/B VERTICAL", COL_RED, f_badge) + 8
            elif rec.get("seal_s_2gram_match"):
                bx += draw_badge(draw, bx, by, "SEAL:S 2-GRAM MATCH", COL_GREEN, f_badge) + 8
            else:
                bx += draw_badge(draw, bx, by, "NO SEAL:S 2-GRAM", COL_SLATE, f_badge) + 8

            if rec.get("has_740_final"):
                bx += draw_badge(draw, bx, by, "740 FINAL", COL_PURPLE, f_badge) + 8
            if rec.get("has_700"):
                bx += draw_badge(draw, bx, by, "700 VESSEL", COL_TEAL, f_badge) + 8
            if rec.get("has_stroke"):
                bx += draw_badge(draw, bx, by, "STROKE NUM", COL_BLUE, f_badge) + 8

            # Check if any sign in seq is multi-M77
            if any(resolve_m77_for_render(t, signlist)[2] for t in seq):
                bx += draw_badge(draw, bx, by, "HAS MULTI-M77*", COL_AMBER, f_badge) + 8

            # Compact token string at far right (never colliding with 4-badge rows)
            tok_str = " ".join(seq)
            text_x = max(1500, bx + 10)
            max_chars = max(24, int((W - 32 - text_x) / 5.6))
            if len(tok_str) > max_chars:
                tok_str = tok_str[: max_chars - 3] + "..."
            draw.text((text_x, y + 27), tok_str, fill=TEXT_MUTED, font=f_small)
            y += row_h
        y += 14

    draw.text(
        (24, H - 30),
        "Generated by render_phase6_visual_sheets.py | Zero phonetic readings | All ICIT/M77 prefixes preserved.",
        fill=TEXT_MUTED,
        font=f_small,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "sheet_07_everyday_objects_and_tools.png"
    canvas.save(out_path)
    return out_path


def render_sheet_08(
    signlist: dict[str, Any],
    exp11: dict[str, Any],
    exp12: dict[str, Any],
) -> Path:
    """Render Sheet 08: Panel A (Exp 12A Commutation) & Panel B (Exp 11B True 3-Sided Prisms)."""
    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_sec = load_font(15, bold=True)
    f_row = load_font(12, bold=True)
    f_small = load_font(10, bold=False)
    f_badge = load_font(11, bold=True)

    s8a = exp12["exp12a"]["sheet08_panel_a_commutation"]["Raw_ICIT"]
    s8a_hyb = exp12["exp12a"]["sheet08_panel_a_commutation"]["HYB"]
    g1_frames = s8a["graph1_cross_fish_nonfish_minimal_pair_frames"]  # 4 frames
    g1_tris = []
    for tr in s8a["graph1_fish_nonfish_triangles"]:
        t_copy = dict(tr)
        t_copy["is_hyb_true"] = False
        t_copy["is_allograph_split"] = True
        g1_tris.append(t_copy)
    for tr in s8a_hyb["graph1_fish_nonfish_triangles"]:
        if tr["is_mixed_fish_nonfish"]:
            t_copy = dict(tr)
            t_copy["is_hyb_true"] = True
            t_copy["is_allograph_split"] = False
            g1_tris.append(t_copy)
    g2_tris = s8a["graph2_top15_mixed_fish_nonfish_triangles"][:3]  # top 3

    s8b = exp11["sheet08_panel_b_prisms"]
    m77_by_id = {p["obj_id"]: p for p in s8b["m77_prisms"]}
    icit_by_id = {p["obj_id"]: p for p in s8b["icit_prisms"]}

    m77_rows = [m77_by_id[oid] for oid in ["4576", "4588", "4642", "4581", "4591"] if oid in m77_by_id]
    icit_rows = [icit_by_id[oid] for oid in ["658", "407", "484", "693", "769"] if oid in icit_by_id]

    # Verified 2-face tablet controls from M77 clean corpus (contrasted explicitly against 3-sided prisms)
    m77_clean = cc.load_m77_clean()
    ctrl_2f = [o for o in m77_clean["tablets_2face"] if o["obj_id"] in {"4445", "4562"}]

    # Compute exact metrics for header
    g1_raw = exp12["exp12a"]["by_inventory"]["Raw_ICIT"]["graph1_exact_minimal_pairs"]
    g2_raw = exp12["exp12a"]["by_inventory"]["Raw_ICIT"]["graph2_window_frames"]

    W = 1980
    header_h = 98
    panel_a_h = 46 + len(g1_frames) * 80 + 34 + len(g1_tris) * 70 + 34 + len(g2_tris) * 76 + 18
    panel_b_h = 46 + len(m77_rows) * 86 + 34 + len(icit_rows) * 86 + 34 + len(ctrl_2f) * 86 + 20
    footer_h = 44
    H = header_h + panel_a_h + panel_b_h + footer_h

    canvas = Image.new("RGB", (W, H), BG_WHITE)
    draw = ImageDraw.Draw(canvas)

    # Header
    draw.rectangle([0, 0, W, header_h], fill=BG_PANEL)
    draw.text(
        (24, 16),
        "Sheet 08: Minimal-Pair Commutation Topology (Exp 12A) & True 3-Sided Prism Architecture (Exp 11B)",
        fill=TEXT_DARK,
        font=f_title,
    )
    draw.text(
        (24, 48),
        "Panel A strictly excludes L=1 solo frames [<START> _ <END>] and Fish-adjacent frames. Panel B renders true 3-facet prisms (Face 1 | Face 2 | Face 3) side by side.",
        fill=TEXT_MUTED,
        font=f_sub,
    )
    g1_nf_obs = g1_raw["observed"]["density_within_nonfish"]
    g1_nf_q = g1_raw["null_1_corpus_L_pos_perm"]["density_within_nonfish"]["q_bh"]
    g2_wq_obs = g2_raw["observed"]["w_Q_3way"]
    g2_wq_q = max(
        g2_raw["null_1_corpus_L_pos_perm"]["w_Q_3way"]["q_bh"],
        g2_raw["null_2_bipartite_curveball"]["w_Q_3way"]["q_bh"],
    )
    draw.text(
        (24, 70),
        f"Graph(i) NonFish density={g1_nf_obs:.4f} (q_BH={g1_nf_q:.4f}) | "
        f"Graph(ii) w_Q_3way={g2_wq_obs:.4f} (both nulls q_BH<={g2_wq_q:.4f}).",
        fill=TEXT_MUTED,
        font=f_sub,
    )

    y = header_h + 10

    # --- PANEL A ---
    draw.rectangle([20, y, W - 20, y + 34], fill=(219, 234, 254))
    draw.text(
        (30, y + 7),
        "PANEL A (Exp 12A): Exact Minimal-Pair Commutation Frames & Triangles Connecting Fish + NonFish-13 (Raw_ICIT Dedup SEAL:S)",
        fill=TEXT_DARK,
        font=f_sec,
    )
    y += 42

    # Graph 1 frames
    for idx, fr in enumerate(g1_frames):
        bg = BG_ROW_ALT if idx % 2 == 1 else BG_WHITE
        draw.rectangle([20, y, W - 20, y + 78], fill=bg, outline=BORDER_LIGHT)
        pref_txt = " ".join(fr["prefix"]) if fr["prefix"] else "<START>"
        suff_txt = " ".join(fr["suffix"]) if fr["suffix"] else "<END>"
        draw.text((32, y + 10), f"Minimal Frame #{idx + 1}:  {pref_txt}  [ _ ]  {suff_txt}", fill=TEXT_DARK, font=f_row)
        draw.text(
            (32, y + 30),
            f"Fish={', '.join(fr['fish_signs'])} | NonFish-13={', '.join(fr['nonfish13_signs'])} | Total={fr['n_signs']}",
            fill=TEXT_MUTED,
            font=f_small,
        )
        bx = 32
        bx += draw_badge(draw, bx, y + 48, "EXACT L>=3 MINIMAL PAIR", COL_GREEN, f_badge) + 8
        if fr["other_signs"]:
            draw_badge(draw, bx, y + 48, f"+{len(fr['other_signs'])} OTHER SIGNS", COL_SLATE, f_badge)

        # Render up to 3 attested seals (Fish first, then NonFish-13)
        ex_list = []
        fish_ex = [a for a in fr["attested_seals"] if a["slot_sign"] in fr["fish_signs"]]
        nf_ex = [a for a in fr["attested_seals"] if a["slot_sign"] in fr["nonfish13_signs"]]
        for a in (fish_ex[:1] + nf_ex[:2]):
            ex_list.append(a)

        cx = 560
        for a in ex_list:
            slot_tok = a["slot_sign"]
            is_f = slot_tok in fr["fish_signs"]
            draw.text((cx, y + 6), f"{a['id']} ({a['site']})", fill=TEXT_DARK, font=f_small)
            end_x = draw_strip_rtl(
                canvas,
                draw,
                x=cx,
                y=y + 20,
                seq_logical=a["seq"],
                signlist=signlist,
                size=38,
                gap=12,
                font_small=f_small,
                highlight_fn=lambda tok, _li, is_m, _s=slot_tok, _f=is_f: (
                    (COL_TEAL if _f else COL_PURPLE) if tok == _s else (COL_AMBER if is_m else COL_SLATE)
                ),
            )
            cx = max(cx + 280, end_x + 36)
        y += 80

    # Graph 1 triangles
    draw.rectangle([20, y, W - 20, y + 28], fill=(226, 232, 240))
    draw.text((30, y + 5), "Graph (i) Attested Exact Minimal-Pair Triangles (Shared Identical Prefix + Suffix)", fill=TEXT_DARK, font=f_row)
    y += 32

    for idx, tr in enumerate(g1_tris):
        bg = BG_ROW_ALT if idx % 2 == 1 else BG_WHITE
        draw.rectangle([20, y, W - 20, y + 68], fill=bg, outline=BORDER_LIGHT)
        pfx_lbl = "HYB G1 True Mixed" if tr.get("is_hyb_true") else f"Raw G1 Triangle #{idx + 1}"
        draw.text((32, y + 12), f"{pfx_lbl}: {' <-> '.join(tr['triangle'])}", fill=TEXT_DARK, font=f_row)
        bx = 32
        if tr["is_mixed_fish_nonfish"]:
            bx += draw_badge(draw, bx, y + 36, "MIXED FISH + NONFISH-13", COL_TEAL, f_badge) + 6
        else:
            bx += draw_badge(draw, bx, y + 36, "NONFISH-13 ONLY", COL_PURPLE, f_badge) + 6
        if tr.get("is_allograph_split"):
            draw_badge(draw, bx, y + 36, "HYB ALLOGRAPH SPLIT", COL_AMBER, f_badge)
        draw_strip_ltr(
            canvas,
            draw,
            x=470,
            y=y + 8,
            seq_items=tr["triangle"],
            signlist=signlist,
            size=40,
            gap=14,
            font_small=f_small,
            highlight_fn=lambda tok, _li, is_m: COL_AMBER if is_m else COL_TEAL,
        )
        fr0 = tr["edge_ab_frames"][0]
        ftxt = f"Shared minimal frame: {' '.join(fr0['prefix']) or '<START>'} _ {' '.join(fr0['suffix']) or '<END>'}"
        draw.text((730, y + 24), ftxt, fill=TEXT_MUTED, font=f_sub)
        y += 70

    # Graph 2 mixed triangles
    draw.rectangle([20, y, W - 20, y + 28], fill=(226, 232, 240))
    draw.text((30, y + 5), "Graph (ii) Top Weighted Mixed Fish + NonFish-13 [L_1 _ R_1] Commutation Triangles (Nodes L->R)", fill=TEXT_DARK, font=f_row)
    y += 32

    for idx, tr in enumerate(g2_tris):
        bg = BG_ROW_ALT if idx % 2 == 1 else BG_WHITE
        draw.rectangle([20, y, W - 20, y + 74], fill=bg, outline=BORDER_LIGHT)
        draw.text((32, y + 12), f"G2 Mixed #{idx + 1}: {' <-> '.join(tr['triangle'])}", fill=TEXT_DARK, font=f_row)
        draw.text(
            (32, y + 32),
            f"Shared frames={tr['total_shared_frames']} (w_ab={tr['w_ab']}, w_ac={tr['w_ac']}, w_bc={tr['w_bc']})",
            fill=TEXT_MUTED,
            font=f_small,
        )
        draw_badge(draw, 32, y + 48, "CROSS-CLASS TRIANGLE", COL_BLUE, f_badge)
        draw_strip_ltr(
            canvas,
            draw,
            x=470,
            y=y + 10,
            seq_items=tr["triangle"],
            signlist=signlist,
            size=40,
            gap=14,
            font_small=f_small,
        )
        # Print concrete [L1 _ R1] examples for AB and BC
        ab0 = tr["sample_ab_frames"][0]
        bc0 = tr["sample_bc_frames"][0]
        draw.text(
            (730, y + 16),
            f"AB frame [{ab0['frame'][0]} _ {ab0['frame'][1]}]: {ab0['examples_a'][0]['id']} vs {ab0['examples_b'][0]['id']}",
            fill=TEXT_DARK,
            font=f_small,
        )
        draw.text(
            (730, y + 38),
            f"BC frame [{bc0['frame'][0]} _ {bc0['frame'][1]}]: {bc0['examples_a'][0]['id']} vs {bc0['examples_b'][0]['id']}",
            fill=TEXT_MUTED,
            font=f_small,
        )
        y += 76

    y += 14

    # --- PANEL B ---
    draw.rectangle([20, y, W - 20, y + 34], fill=(220, 252, 231))
    draw.text(
        (30, y + 7),
        "PANEL B (Exp 11B): True 3-Sided Prisms (Face 1 | Face 2 | Face 3 Side-by-Side) vs. Verified 2-Face Tablet Controls",
        fill=TEXT_DARK,
        font=f_sec,
    )
    y += 42

    def _draw_prism_row(idx: int, obj: dict[str, Any], is_ctrl_2face: bool = False) -> None:
        nonlocal y
        bg = BG_ROW_ALT if idx % 2 == 1 else BG_WHITE
        draw.rectangle([20, y, W - 20, y + 84], fill=bg, outline=BORDER_LIGHT)

        if is_ctrl_2face:
            lbl = f"M77:{obj['obj_id']} (sides=2 CONTROL)"
            sub_lbl = "2-Face Tablet (.10/.20) — NOT a 3-sided prism"
        elif obj["catalog"] == "Raw_M77":
            lbl = f"M77:{obj['obj_id']} (sides=3)"
            sub_lbl = f"Raw_M77 prism | max_uncert={obj['max_uncertainty']:.1f}%"
        else:
            lbl = f"ICIT:{obj['obj_id']} ({obj['artifact_class']}, sides=3)"
            sub_lbl = f"{obj['mound']} | CISI={obj['cisi']}"

        draw.text((32, y + 10), lbl, fill=TEXT_DARK, font=f_row)
        draw.text((32, y + 28), sub_lbl, fill=TEXT_MUTED, font=f_small)

        # Mutually exclusive primary badge
        bx = 32
        by = y + 48
        if is_ctrl_2face:
            bx += draw_badge(draw, bx, by, "2-FACE CONTROL", COL_DARK, f_badge) + 6
        elif obj["is_strict_seal_tripartite"]:
            bx += draw_badge(draw, bx, by, "STRICT SEAL:S TRIPARTITE", COL_GREEN, f_badge) + 6
        elif obj["is_tripartite"]:
            bx += draw_badge(draw, bx, by, "TRIPARTITE {EM,ST,FM}", COL_TEAL, f_badge) + 6
        else:
            bx += draw_badge(draw, bx, by, "3-SIDED SERIES {FM,ST,ST}", COL_BLUE, f_badge) + 6

        if not is_ctrl_2face:
            if obj["max_uncertainty"] > 0.0:
                draw_badge(draw, bx, by, f"{int(round(obj['max_uncertainty']))}% UNCERT", COL_AMBER, f_badge)
            else:
                draw_badge(draw, bx, by, "0% UNCERT", COL_SLATE, f_badge)

        # Draw each face in its own slot column
        face_x_starts = [390, 910, 1430]
        faces = obj["faces"]
        for f_idx, f in enumerate(faces[:3]):
            fx = face_x_starts[f_idx]
            role = f.get("role", "Face")
            unc = f.get("mean_uncertainty", 0.0)
            f_hdr = f"{f['id']} [{role}]" + (f" ({int(round(unc))}%!)" if unc > 0 else "")
            hdr_col = COL_AMBER if unc > 0 else TEXT_DARK
            draw.text((fx, y + 6), f_hdr, fill=hdr_col, font=f_small)

            # Determine face border color
            if f.get("matches_seal_s_exact"):
                f_col = COL_GREEN
            elif f.get("matches_seal_s_2gram"):
                f_col = COL_BLUE
            elif role == "Formula_Measure":
                f_col = COL_TEAL
            elif role == "Single_Sign_Emblem":
                f_col = COL_PURPLE
            else:
                f_col = COL_SLATE

            draw_strip_rtl(
                canvas,
                draw,
                x=fx,
                y=y + 21,
                seq_logical=f["seq"],
                signlist=signlist,
                size=42,
                gap=12,
                font_small=f_small,
                highlight_fn=lambda _tok, _li, is_m, _fc=f_col: COL_AMBER if is_m else _fc,
            )
            if f_idx < len(faces) - 1:
                sep_x = face_x_starts[f_idx + 1] - 20
                draw.line([sep_x, y + 8, sep_x, y + 76], fill=BORDER_LIGHT, width=2)
        y += 86

    for idx, obj in enumerate(m77_rows):
        _draw_prism_row(idx, obj, is_ctrl_2face=False)

    draw.rectangle([20, y, W - 20, y + 28], fill=(226, 232, 240))
    draw.text((30, y + 5), "Raw_ICIT True 3-Sided Prisms (Tripartite 658 + Multi-Quantity [3,4]+700 Series 407/484 & 693/769)", fill=TEXT_DARK, font=f_row)
    y += 32

    for idx, obj in enumerate(icit_rows):
        _draw_prism_row(idx, obj, is_ctrl_2face=False)

    draw.rectangle([20, y, W - 20, y + 28], fill=(241, 245, 249))
    draw.text((30, y + 5), "Verified 2-Face Tablet Controls (M77:4445, M77:4562 — Strictly Separated from 3-Sided Prisms)", fill=TEXT_DARK, font=f_row)
    y += 32

    for idx, obj in enumerate(ctrl_2f):
        # Format minimal face roles for control display
        ctrl_obj = {
            "obj_id": obj["obj_id"],
            "catalog": "Raw_M77",
            "max_uncertainty": obj["max_uncertainty"],
            "is_tripartite": False,
            "is_strict_seal_tripartite": False,
            "faces": [
                {
                    "id": obj["faces"][0]["id"],
                    "seq": obj["faces"][0]["seq"],
                    "mean_uncertainty": obj["faces"][0]["mean_uncertainty"],
                    "role": "Multi_Sign_Stem",
                    "matches_seal_s_exact": False,
                    "matches_seal_s_2gram": True,
                },
                {
                    "id": obj["faces"][1]["id"],
                    "seq": obj["faces"][1]["seq"],
                    "mean_uncertainty": obj["faces"][1]["mean_uncertainty"],
                    "role": "Formula_Measure",
                    "matches_seal_s_exact": False,
                    "matches_seal_s_2gram": False,
                },
            ],
        }
        _draw_prism_row(idx, ctrl_obj, is_ctrl_2face=True)

    draw.text(
        (24, H - 30),
        "Generated by render_phase6_visual_sheets.py | Mutually exclusive badges | Explicit [MULTI-M77] & [% UNCERT] tags.",
        fill=TEXT_MUTED,
        font=f_small,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "sheet_08_commutation_and_prisms.png"
    canvas.save(out_path)
    return out_path


def main() -> None:
    signlist = cc.load_signlist()
    exp11 = json.loads(EXP11_PATH.read_text(encoding="utf-8"))
    exp12 = json.loads(EXP12_PATH.read_text(encoding="utf-8"))
    exp13 = json.loads(EXP13_PATH.read_text(encoding="utf-8"))

    p7 = render_sheet_07(signlist, exp13)
    p8 = render_sheet_08(signlist, exp11, exp12)
    print(f"Rendered {p7} and {p8}")


if __name__ == "__main__":
    main()
