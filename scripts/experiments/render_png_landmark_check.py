"""Render reports/visuals/png_landmark_check.png for Neon's PNG Index Gate.

Verifies N.png == M77:N across 6 unmistakable Mahadevan landmark signs:
M77:001, M77:059 (fish), M77:176 (comb), M77:211 (arrow/spear),
M77:342 (jar), M77:417 (3-leaves).
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
PNG_DIR = ROOT / "external_corpora" / "m77_pngs"
OUT_PATH = ROOT / "reports" / "visuals" / "png_landmark_check.png"

LANDMARKS = [
    ("1", "1.png -> M77:001", "Person (Parpola:013 / ICIT:090)"),
    ("59", "59.png -> M77:059", "Fish (Parpola:050 / ICIT:220)"),
    ("176", "176.png -> M77:176", "Comb (Parpola:098 / ICIT:400)"),
    ("211", "211.png -> M77:211", "Arrow/Spear (Parpola:217 / ICIT:520)"),
    ("342", "342.png -> M77:342", "Jar (Parpola:324 / ICIT:740)"),
    ("417", "417.png -> M77:417", "3-Leaves (Parpola:353 / ICIT:215)"),
]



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

def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "",
        "",
        "",
    ):
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return _portable_font(size, bold=("bd" in str(candidates).lower() or "bold" in str(candidates).lower()), mono=("mono" in str(candidates).lower() or "consol" in str(candidates).lower()))


def main() -> None:
    cols, rows = 3, 2
    cell_w, cell_h = 560, 500
    margin_x, margin_y = 40, 110
    w = margin_x * 2 + cols * cell_w
    h = margin_y + rows * cell_h + 40

    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(34)
    head_font = load_font(24)
    sub_font = load_font(20)

    draw.text(
        (margin_x, 30),
        "Indus Lab PNG Landmark Gate: Verify N.png == M77:N (0-Offset Check)",
        fill=(15, 23, 42),
        font=title_font,
    )
    draw.text(
        (margin_x, 72),
        "Source: external_corpora/m77_pngs/1..417.png (inverted to black-on-white ink)",
        fill=(71, 85, 105),
        font=sub_font,
    )

    for idx, (num_str, label, desc) in enumerate(LANDMARKS):
        r = idx // cols
        c = idx % cols
        x0 = margin_x + c * cell_w + 15
        y0 = margin_y + r * cell_h + 15
        bw = cell_w - 30
        bh = cell_h - 30

        draw.rectangle([x0, y0, x0 + bw, y0 + bh], outline=(203, 213, 225), width=2, fill=(248, 250, 252))
        draw.text((x0 + 20, y0 + 18), label, fill=(15, 23, 42), font=head_font)
        draw.text((x0 + 20, y0 + 50), desc, fill=(51, 65, 85), font=sub_font)

        img_path = PNG_DIR / f"{num_str}.png"
        glyph = Image.open(img_path).convert("L")
        glyph_inv = ImageOps.invert(glyph).convert("RGB")
        glyph_big = glyph_inv.resize((300, 300), Image.Resampling.NEAREST)
        gx = x0 + (bw - 300) // 2
        gy = y0 + 110
        draw.rectangle([gx - 4, gy - 4, gx + 304, gy + 304], outline=(148, 163, 184), width=2)
        canvas.paste(glyph_big, (gx, gy))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH)
    print(f"Wrote {OUT_PATH} ({canvas.size[0]}x{canvas.size[1]})")


if __name__ == "__main__":
    main()
