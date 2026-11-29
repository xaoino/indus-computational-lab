"""Render the three Phase 4 visual contact sheets under reports/visuals/:

1. reports/visuals/sheet_01_gulf_foreign_seals.png
   Full M77 glyph sequences (R -> L reading order) of verified/corpus-linked
   Gulf, Mesopotamian, Susa, and Omani foreign-syntax seals, highlighting
   initial openers (blue) vs domestic top-5 finals (green) vs non-domestic
   terminals (red). Uses unambiguous M77 concordances for ICIT-only seals
   and explicit [ICIT:NNN] placeholder boxes where no 1:1 M77 glyph exists.

2. reports/visuals/sheet_02_stroke_height_neighbors.png
   Two-panel comparison driven by Exp 5 (sheet02_export['raw_m77']):
   Partial-height (Parpola:121-124 -> M77:097..105) vs Full-height
   (Parpola:144-150 -> M77:086..095) alongside top-5 left & right neighbors.

3. reports/visuals/sheet_03_top_site_paradigms.png
   Site-enriched stems from Exp 5 (sheet03_export['raw_icit']) across
   Mohenjo-daro, Harappa, Lothal, and Kalibangan alongside their attached
   Top-5 domestic terminal suffixes (M77 glyphs) and counts.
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
EXP05_PATH = ROOT / "reports" / "exp05_ventris_site_paradigms_and_strokes.json"
EXP06_PATH = ROOT / "reports" / "exp06_powered_onomastics_and_contact_fit.json"
OUT_DIR = ROOT / "reports" / "visuals"

M77_TOP5_FINALS = {"M77:342", "M77:176", "M77:328", "M77:211", "M77:169"}
ICIT_TOP5_FINALS = {"ICIT:740", "ICIT:700", "ICIT:400", "ICIT:520", "ICIT:390"}
M77_OPENERS = {"M77:001", "M77:002"}
ICIT_OPENERS = {"ICIT:090", "ICIT:091", "ICIT:097"}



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


def load_m77_tile(m77_tok: str, size: int = 64) -> Image.Image | None:
    if not m77_tok or not m77_tok.startswith("M77:"):
        return None
    num = int(m77_tok.split(":")[1])
    fp = PNG_DIR / f"{num}.png"
    if not fp.exists():
        return None
    im = Image.open(fp).convert("L")
    inv = ImageOps.invert(im).convert("RGB")
    return inv.resize((size, size), Image.Resampling.NEAREST)


def draw_glyph_box(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    size: int,
    m77_tok: str | None,
    fallback_label: str,
    border_color: tuple[int, int, int] = (148, 163, 184),
    border_width: int = 2,
    caption: str | None = None,
    font_small: Any = None,
) -> None:
    tile = load_m77_tile(m77_tok, size=size) if m77_tok else None
    if tile is not None:
        canvas.paste(tile, (x, y))
        draw.rectangle([x, y, x + size, y + size], outline=border_color, width=border_width)
    else:
        draw.rectangle([x, y, x + size, y + size], outline=border_color, width=border_width, fill=(241, 245, 249))
        f = font_small or load_font(11, bold=True)
        draw.text((x + 4, y + size // 2 - 8), fallback_label, fill=(51, 65, 85), font=f)
    if caption:
        f = font_small or load_font(11)
        draw.text((x + 2, y + size + 3), caption, fill=(30, 41, 59), font=f)


def render_sheet_01(exp06: dict, hyb: dict) -> Path:
    t61 = exp06["test_6_1_gulf_syntax_and_p1_p3"]
    u_map = hyb["icit_to_m77_unambiguous"]
    c_map = hyb["icit_to_m77_candidates"]

    # Collect M77 foreign/gulf seals first, then unique ICIT-only seals (avoid duplicating M77:9801/3882.1 & M77:9846/6000.1)
    rows: list[dict[str, Any]] = []
    seen_refs = set()
    for r in t61["Raw_M77"]["scored_external_objects"]:
        if r["group_role"] == "gulf_round_susa" or r["classification"] == "Statistically Foreign-Syntax":
            cat = r.get("catalog_ref") or r["corpus_id"]
            seen_refs.add(cat)
            rows.append({
                "label": f"{r['corpus_id']} | {cat}",
                "meta": f"{r['seal_morphology']} | manger={r['manger_status']} | BG={r['bigram_surprisal_boundary_bits']:.2f}b | {r['classification']}",
                "seq": r["sign_sequence"],
                "source_system": "M77",
            })

    for r in t61["Raw_ICIT"]["scored_external_objects"]:
        if r["group_role"] == "gulf_round_susa" or r["classification"] == "Statistically Foreign-Syntax":
            cat = r.get("catalog_ref") or r["corpus_id"]
            if cat in seen_refs:
                continue
            rows.append({
                "label": f"{r['corpus_id']} ({r.get('site', '')}) | {cat}",
                "meta": f"{r['seal_morphology']} | manger={r['manger_status']} | BG={r['bigram_surprisal_boundary_bits']:.2f}b | {r['classification']}",
                "seq": r["sign_sequence"],
                "source_system": "ICIT",
            })

    max_len = max(len(r["seq"]) for r in rows)
    tile_sz = 64
    gap = 10
    left_col_w = 500
    right_margin = 40
    seq_area_w = max_len * (tile_sz + gap) + 30
    w = left_col_w + seq_area_w + right_margin
    row_h = 98
    header_h = 115
    h = header_h + len(rows) * row_h + 30

    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(26, bold=True)
    f_sub = load_font(15)
    f_lbl = load_font(15, bold=True)
    f_meta = load_font(13)
    f_cap = load_font(11)

    draw.text((30, 20), "Sheet 01: Foreign-Syntax Gulf, Mesopotamian, Susa & Omani Seals (M77 / ICIT)", fill=(15, 23, 42), font=f_title)
    draw.text(
        (30, 54),
        "Display Order: R -> L Reading Order (Initial Sign [0] at FAR RIGHT; Terminal Sign [-1] at FAR LEFT).",
        fill=(51, 65, 85),
        font=f_sub,
    )
    # Legend
    draw.rectangle([30, 82, 46, 98], outline=(37, 99, 235), width=3)
    draw.text((52, 81), "Initial Opener (M77:001/002 or ICIT:090/091/097)", fill=(37, 99, 235), font=f_meta)
    draw.rectangle([420, 82, 436, 98], outline=(22, 163, 74), width=3)
    draw.text((442, 81), "Domestic Top-5 Terminal", fill=(22, 163, 74), font=f_meta)
    draw.rectangle([640, 82, 656, 98], outline=(220, 38, 38), width=3)
    draw.text((662, 81), "Non-Domestic Terminal", fill=(220, 38, 38), font=f_meta)

    for r_idx, row in enumerate(rows):
        y0 = header_h + r_idx * row_h
        bg = (248, 250, 252) if r_idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([20, y0, w - 20, y0 + row_h - 6], fill=bg, outline=(226, 232, 240), width=1)
        draw.text((32, y0 + 18), row["label"][:58], fill=(15, 23, 42), font=f_lbl)
        draw.text((32, y0 + 44), row["meta"][:68], fill=(71, 85, 105), font=f_meta)

        seq = row["seq"]
        L = len(seq)
        # Render R->L: seq[0] rightmost, seq[-1] leftmost within seq_area_w
        right_edge = left_col_w + seq_area_w - 20
        for pos, tok in enumerate(seq):
            gx = right_edge - (pos + 1) * (tile_sz + gap)
            gy = y0 + 8
            if row["source_system"] == "M77":
                m_tok = tok
                cap = tok.replace("M77:", "M:")
                is_opener = (pos == 0) and (tok in M77_OPENERS)
                is_top5_fin = (pos == L - 1) and (tok in M77_TOP5_FINALS)
            else:
                # ICIT -> M77 (unambiguous first, else single candidate if unique, else None)
                m_tok = u_map.get(tok)
                if not m_tok:
                    cands = c_map.get(tok, [])
                    m_tok = cands[0] if len(cands) == 1 else None
                cap = f"I:{tok.split(':')[1]}" + (f"/{m_tok.split(':')[1]}" if m_tok else "")
                is_opener = (pos == 0) and (tok in ICIT_OPENERS)
                is_top5_fin = (pos == L - 1) and (tok in ICIT_TOP5_FINALS)

            bcol = (148, 163, 184)
            bw = 2
            if pos == 0 and is_opener:
                bcol = (37, 99, 235)
                bw = 4
            elif pos == L - 1:
                bcol = (22, 163, 74) if is_top5_fin else (220, 38, 38)
                bw = 4

            draw_glyph_box(
                canvas, draw, gx, gy, tile_sz, m_tok,
                fallback_label=f"[{tok}]", border_color=bcol, border_width=bw,
                caption=cap, font_small=f_cap,
            )

    out_path = OUT_DIR / "sheet_01_gulf_foreign_seals.png"
    canvas.save(out_path)
    return out_path


def render_sheet_02(exp05: dict) -> Path:
    items = exp05["sheet02_export"]["raw_m77"]
    partial_items = [x for x in items if x["height_group"] == "partial"]
    full_items = [x for x in items if x["height_group"] == "full"]

    tile_sz = 48
    gap = 6
    panel_w = 900
    w = 30 + panel_w * 2 + 40
    row_h = 92
    n_rows = max(len(partial_items), len(full_items))
    header_h = 115
    h = header_h + n_rows * row_h + 30

    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(26, bold=True)
    f_sub = load_font(15)
    f_hdr = load_font(18, bold=True)
    f_lbl = load_font(14, bold=True)
    f_meta = load_font(12)
    f_cap = load_font(10)

    draw.text((30, 20), "Sheet 02: Stroke-Numeral Height Split & Top-5 Left/Right Neighbors (Raw M77)", fill=(15, 23, 42), font=f_title)
    draw.text(
        (30, 54),
        "Exp 5C: Partial-height (Parpola:121-124) is 80.3% medial with higher entropy (5.98b); Full-height (Parpola:144-150) is 48.8% initial (4.62b).",
        fill=(51, 65, 85),
        font=f_sub,
    )

    panels = [
        ("LEFT PANEL: Partial-Height Strokes (Parpola:121-124 -> M77:097..105)", partial_items, 30, (37, 99, 235)),
        ("RIGHT PANEL: Full-Height Strokes (Parpola:144-150 -> M77:086..095)", full_items, 30 + panel_w + 20, (180, 83, 9)),
    ]

    for p_title, plist, px0, accent in panels:
        draw.text((px0, 85), p_title, fill=accent, font=f_hdr)
        for idx, it in enumerate(plist):
            y0 = header_h + idx * row_h
            bg = (248, 250, 252) if idx % 2 == 0 else (255, 255, 255)
            draw.rectangle([px0, y0, px0 + panel_w - 10, y0 + row_h - 6], fill=bg, outline=(226, 232, 240), width=1)

            sid = it["sign_id"]
            pc = it["positional_counts"]
            draw.text((px0 + 10, y0 + 8), f"{sid} (n={it['total_count']})", fill=(15, 23, 42), font=f_lbl)
            draw.text(
                (px0 + 10, y0 + 28),
                f"I:{pc['initial']} M:{pc['medial']} F:{pc['final']} | HL:{it['h_left_incl_start_bits']:.2f} HR:{it['h_right_incl_end_bits']:.2f}",
                fill=(71, 85, 105),
                font=f_meta,
            )
            draw.text(
                (px0 + 10, y0 + 48),
                f"<START>:{it['start_left_count']}  <END>:{it['end_right_count']}",
                fill=(100, 116, 139),
                font=f_meta,
            )

            # Center stroke glyph
            cx = px0 + 530
            draw_glyph_box(canvas, draw, cx, y0 + 10, 52, sid, sid, border_color=accent, border_width=3, caption="TARGET", font_small=f_cap)

            # Top-5 Left sign neighbors (just left of center target)
            l_nbs = it["top5_left_sign_neighbors"][:5]
            for j, nb in enumerate(l_nbs):
                nx = cx - 22 - (j + 1) * (tile_sz + gap)
                draw_glyph_box(
                    canvas, draw, nx, y0 + 12, tile_sz, nb["sign"], nb["sign"],
                    border_color=(148, 163, 184), border_width=1,
                    caption=f"L:{nb['sign'].split(':')[1]}({nb['count']})", font_small=f_cap,
                )

            # Top-5 Right sign neighbors (right of center target)
            r_nbs = it["top5_right_sign_neighbors"][:5]
            for j, nb in enumerate(r_nbs):
                nx = cx + 68 + j * (tile_sz + gap)
                draw_glyph_box(
                    canvas, draw, nx, y0 + 12, tile_sz, nb["sign"], nb["sign"],
                    border_color=(148, 163, 184), border_width=1,
                    caption=f"R:{nb['sign'].split(':')[1]}({nb['count']})", font_small=f_cap,
                )

    out_path = OUT_DIR / "sheet_02_stroke_height_neighbors.png"
    canvas.save(out_path)
    return out_path


def render_sheet_03(exp05: dict) -> Path:
    s3 = exp05["sheet03_export"]["raw_icit"]
    suf_list = s3["top5_suffix_signs"]
    suf_conc = s3["top5_suffix_concordances"]
    by_site = s3["by_site"]

    rows: list[dict[str, Any]] = []
    for site in ("Mohenjo-daro", "Harappa", "Lothal", "Kalibangan", "Chanhu-daro", "Dholavira"):
        items = by_site.get(site, [])
        for it in items[:6]:  # Top 6 per site
            rows.append(it)

    tile_sz = 54
    col_x_site = 30
    col_x_stem = 210
    col_x_meta = 285
    col_x_suf0 = 560
    col_w_suf = 115
    w = col_x_suf0 + len(suf_list) * col_w_suf + 120
    header_h = 160
    row_h = 78
    h = header_h + len(rows) * row_h + 30

    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(25, bold=True)
    f_sub = load_font(14)
    f_hdr = load_font(14, bold=True)
    f_lbl = load_font(14, bold=True)
    f_meta = load_font(12)
    f_cap = load_font(10)

    draw.text((30, 18), "Sheet 03: Site-Enriched Stems (All-Artifact) & Top-5 Domestic Terminal Suffix Grid (Exp 5A/5B)", fill=(15, 23, 42), font=f_title)
    draw.text(
        (30, 50),
        "Note: 0/50 stems survive SEAL:S-only control (site vocabulary divergence is confounded by object-type mix). Counts show Stem -> Suffix transitions.",
        fill=(180, 83, 9),
        font=f_sub,
    )

    # Header row with Top-5 suffix glyphs
    draw.text((col_x_site, 100), "Site", fill=(15, 23, 42), font=f_hdr)
    draw.text((col_x_stem, 100), "Stem", fill=(15, 23, 42), font=f_hdr)
    draw.text((col_x_meta, 100), "Counts / OR / q_BH", fill=(15, 23, 42), font=f_hdr)
    for j, suf in enumerate(suf_list):
        sx = col_x_suf0 + j * col_w_suf + 20
        m_suf = suf_conc.get(suf, {}).get("m77_unambiguous")
        draw_glyph_box(
            canvas, draw, sx, 76, 48, m_suf, suf,
            border_color=(22, 163, 74), border_width=2,
            caption=f"{suf}", font_small=f_cap,
        )
    draw.text((col_x_suf0 + len(suf_list) * col_w_suf + 10, 100), "Attach%", fill=(15, 23, 42), font=f_hdr)

    for r_idx, it in enumerate(rows):
        y0 = header_h + r_idx * row_h
        bg = (248, 250, 252) if r_idx % 2 == 0 else (255, 255, 255)
        draw.rectangle([20, y0, w - 20, y0 + row_h - 6], fill=bg, outline=(226, 232, 240), width=1)

        draw.text((col_x_site, y0 + 22), it["site"], fill=(15, 23, 42), font=f_lbl)
        conc = it["concordance"]
        m_tok = conc.get("m77_unambiguous") or (conc.get("m77_candidates")[0] if conc.get("m77_candidates") else None)
        stem_lbl = it["stem_id"].replace("ICIT:", "I:")
        if m_tok:
            stem_lbl += f"/{m_tok.split(':')[1]}"
        draw_glyph_box(
            canvas, draw, col_x_stem, y0 + 4, tile_sz, m_tok, it["stem_id"],
            border_color=(51, 65, 85), border_width=2, caption=stem_lbl, font_small=f_cap,
        )

        or_str = f"{it['odds_ratio_haldane']:.1f}"
        draw.text(
            (col_x_meta, y0 + 14),
            f"{it['stem_id']} (site {it['site_doc_count']}, rest {it['rest_doc_count']})",
            fill=(15, 23, 42), font=f_meta,
        )
        draw.text(
            (col_x_meta, y0 + 34),
            f"OR_H={or_str} | q_BH={it['q_bh_perm']:.4f} | SEAL:S={it['survives_seal_s_only']}",
            fill=(71, 85, 105), font=f_meta,
        )

        tot_occ = max(1, it["total_occurrences"])
        for j, suf in enumerate(suf_list):
            cnt = it["top5_counts"].get(suf, 0)
            sx = col_x_suf0 + j * col_w_suf + 24
            if cnt > 0:
                bar_w = min(70, max(8, int(70 * cnt / tot_occ)))
                draw.rectangle([sx, y0 + 42, sx + bar_w, y0 + 52], fill=(22, 163, 74))
                draw.text((sx, y0 + 20), f"{cnt}/{tot_occ}", fill=(22, 101, 52), font=f_lbl)
            else:
                draw.text((sx + 10, y0 + 24), "0", fill=(148, 163, 184), font=f_meta)

        draw.text(
            (col_x_suf0 + len(suf_list) * col_w_suf + 12, y0 + 24),
            f"{100 * it['suffix_attachment_rate']:.1f}%",
            fill=(15, 23, 42), font=f_lbl,
        )

    out_path = OUT_DIR / "sheet_03_top_site_paradigms.png"
    canvas.save(out_path)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hyb = json.loads(HYB_PATH.read_text(encoding="utf-8"))
    exp05 = json.loads(EXP05_PATH.read_text(encoding="utf-8"))
    exp06 = json.loads(EXP06_PATH.read_text(encoding="utf-8"))

    p1 = render_sheet_01(exp06, hyb)
    p2 = render_sheet_02(exp05)
    p3 = render_sheet_03(exp05)
    for p in (p1, p2, p3):
        im = Image.open(p)
        print(f"Wrote {p} ({im.size[0]}x{im.size[1]}, {p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
