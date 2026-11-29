#!/usr/bin/env python3
"""
Parse real Bronze Age administrative comparanda for Phase 7 (Exp 14):
  1. CDLI Ur III @seal legends (`UR3W:` word-level and `UR3S:` cuneiform sign-unit)
  2. Linear B short intact tablets (`LB:` syllabogram-only `LB_SYLL` and `LB_FULL` + ideograms)
Also writes `reports/phase7_comparanda_examples.md` with 25 concrete examples per corpus
(`UR3`, `LB`, `SEAL:S`, `SEAL:R`) for qualitative side-by-side epigraphic inspection.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

CDLI_CAT = ROOT / "external_corpora" / "bronze_age_comparanda" / "cdli_ur3" / "cdli_cat.csv"
CDLI_ATF = ROOT / "external_corpora" / "bronze_age_comparanda" / "cdli_ur3" / "cdliatf_unblocked.atf"
LB_CSV = (
    ROOT
    / "external_corpora"
    / "bronze_age_comparanda"
    / "linear_b"
    / "Linear-B-Dataset-master"
    / "tablet-sets"
    / "tablets.csv"
)

OUT_DIR = ROOT / "external_corpora" / "bronze_age_comparanda"
OUT_UR3 = OUT_DIR / "parsed_ur3_seals.json"
OUT_LB = OUT_DIR / "parsed_linear_b.json"
OUT_EXAMPLES = ROOT / "reports" / "phase7_comparanda_examples.md"

UR3_DAMAGE_COMMENT_RE = re.compile(
    r"(broken|traces|illegible|missing|unreadable|erased|blank|rest\s|beginning\s|end\s)",
    re.IGNORECASE,
)
INLINE_DOLLAR_RE = re.compile(r"\(\$.*?\$\)")
UNKNOWN_X_RE = re.compile(r"(?:^|[-\s.{|(}])[xX](?:$|[-\s.}|)])")
BAD_ATF_CHARS_RE = re.compile(r"[\[\]<>?!#*…]|\.\.\.")
LINE_PREFIX_RE = re.compile(r"^\d+['\"]?\.\s*")


def split_cuneiform_signs(word: str) -> list[str]:
    """
    Split a single CDLI ATF word into cuneiform sign-unit tokens while keeping
    parenthesized/piped compounds intact (e.g. `uszurx(|LAL2.TUG2|)`, `|BAD3.AN|`)
    and separating `{d}` / `{ki}` / `{m}` determinatives as explicit sign units.
    """
    tokens: list[str] = []
    buf: list[str] = []
    paren_depth = 0
    brace_depth = 0
    in_pipe = False
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch == "|":
            in_pipe = not in_pipe
            buf.append(ch)
        elif ch == "(" and not in_pipe:
            paren_depth += 1
            buf.append(ch)
        elif ch == ")" and not in_pipe:
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif ch == "{" and paren_depth == 0 and not in_pipe:
            if buf:
                tok = "".join(buf).strip("-. ")
                if tok:
                    tokens.append(tok)
                buf = []
            brace_depth += 1
            buf.append(ch)
        elif ch == "}" and brace_depth > 0 and paren_depth == 0 and not in_pipe:
            buf.append(ch)
            brace_depth -= 1
            if brace_depth == 0:
                tok = "".join(buf).strip("-. ")
                if tok:
                    tokens.append(tok)
                buf = []
        elif ch in "-." and paren_depth == 0 and brace_depth == 0 and not in_pipe:
            if buf:
                tok = "".join(buf).strip("-. ")
                if tok:
                    tokens.append(tok)
                buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        tok = "".join(buf).strip("-. ")
        if tok:
            tokens.append(tok)
    return tokens


def parse_ur3_seals() -> tuple[dict, list[dict]]:
    ur3_meta: dict[str, dict[str, str]] = {}
    with open(CDLI_CAT, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("period") or "").strip() == "Ur III (ca. 2100-2000 BC)":
                pid = "P" + str(row["id_text"]).strip().zfill(6)
                ur3_meta[pid] = {
                    "provenience": (row.get("provenience") or "Unknown").strip() or "Unknown",
                    "genre": (row.get("genre") or "").strip(),
                    "object_type": (row.get("object_type") or "").strip(),
                }

    stats = Counter()
    intact_blocks: list[dict] = []

    cur_id: str | None = None
    in_seal = False
    seal_header = ""
    seal_lines: list[str] = []
    seal_bad = False

    def flush_seal() -> None:
        nonlocal in_seal, seal_header, seal_lines, seal_bad
        if not in_seal or cur_id is None:
            in_seal = False
            seal_lines = []
            seal_bad = False
            return
        stats["total_ur3_seal_blocks"] += 1
        if seal_bad or not seal_lines:
            stats["rejected_damaged_or_empty"] += 1
            in_seal = False
            seal_lines = []
            seal_bad = False
            return

        words: list[str] = []
        signs: list[str] = []
        for raw_line in seal_lines:
            txt = LINE_PREFIX_RE.sub("", raw_line).strip()
            for inline_c in INLINE_DOLLAR_RE.findall(txt):
                if UR3_DAMAGE_COMMENT_RE.search(inline_c):
                    stats["rejected_damaged_or_empty"] += 1
                    in_seal = False
                    seal_lines = []
                    seal_bad = False
                    return
            txt = INLINE_DOLLAR_RE.sub(" ", txt).strip()
            if not txt or "($" in txt:
                stats["rejected_damaged_or_empty"] += 1
                in_seal = False
                seal_lines = []
                seal_bad = False
                return
            for w in txt.split():
                w_clean = w.strip(",;:")
                if not w_clean or w_clean.startswith("$"):
                    continue
                if BAD_ATF_CHARS_RE.search(w_clean) or UNKNOWN_X_RE.search(w_clean):
                    stats["rejected_damaged_or_empty"] += 1
                    in_seal = False
                    seal_lines = []
                    seal_bad = False
                    return
                s_parts = split_cuneiform_signs(w_clean)
                if not s_parts or any(sp.lower() == "x" for sp in s_parts):
                    stats["rejected_damaged_or_empty"] += 1
                    in_seal = False
                    seal_lines = []
                    seal_bad = False
                    return
                words.append(w_clean)
                signs.extend(s_parts)

        if not words or not signs:
            stats["rejected_damaged_or_empty"] += 1
        else:
            stats["intact_ur3_seal_blocks"] += 1
            meta = ur3_meta[cur_id]
            intact_blocks.append(
                {
                    "id": f"{cur_id}:{seal_header}",
                    "p_id": cur_id,
                    "seal_header": seal_header,
                    "provenience": meta["provenience"],
                    "genre": meta["genre"],
                    "object_type": meta["object_type"],
                    "n_lines": len(seal_lines),
                    "raw_lines": list(seal_lines),
                    "seq_words": [f"UR3W:{w}" for w in words],
                    "seq_signs": [f"UR3S:{s}" for s in signs],
                }
            )
        in_seal = False
        seal_lines = []
        seal_bad = False

    with open(CDLI_ATF, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("&P"):
                flush_seal()
                cur_id = s[1:8]
                continue
            if cur_id not in ur3_meta:
                continue
            if s.startswith("@seal"):
                flush_seal()
                in_seal = True
                seal_header = s.replace("@", "").replace(" ", "_")
                seal_lines = []
                seal_bad = False
                continue
            if in_seal:
                if s.startswith("@"):
                    if s.startswith("@column"):
                        continue
                    flush_seal()
                    continue
                if s.startswith("#"):
                    # ATF translation/comment lines (`#tr.en:`, `#note:`)
                    continue
                if s.startswith("$"):
                    if UR3_DAMAGE_COMMENT_RE.search(s):
                        seal_bad = True
                    continue
                if LINE_PREFIX_RE.match(s):
                    if BAD_ATF_CHARS_RE.search(s) or UNKNOWN_X_RE.search(s):
                        seal_bad = True
                    else:
                        seal_lines.append(s)
                elif s:
                    # Non-numbered continuation or note line inside @seal
                    if BAD_ATF_CHARS_RE.search(s) or UNKNOWN_X_RE.search(s):
                        seal_bad = True

    flush_seal()

    dedup_signs = cc.dedup_records_global(intact_blocks, seq_key="seq_signs")
    dedup_words = cc.dedup_records_global(intact_blocks, seq_key="seq_words")

    len_signs_3_8 = Counter(len(r["seq_signs"]) for r in dedup_signs if 3 <= len(r["seq_signs"]) <= 8)
    len_words_2_8 = Counter(len(r["seq_words"]) for r in dedup_words if 2 <= len(r["seq_words"]) <= 8)
    len_words_3_8 = Counter(len(r["seq_words"]) for r in dedup_words if 3 <= len(r["seq_words"]) <= 8)

    payload = {
        "source": "CDLI unblocked ATF + cdli_cat.csv (Ur III ca. 2100-2000 BC @seal blocks)",
        "oracc_fallback_note": "ORACC epsd2-admin-ur3 zip failed SSL verification; CDLI Ur III @seal blocks used.",
        "counts": {
            **dict(stats),
            "ur3_catalog_texts": len(ur3_meta),
            "dedup_signs_all": len(dedup_signs),
            "dedup_signs_L3_8": sum(len_signs_3_8.values()),
            "dedup_words_all": len(dedup_words),
            "dedup_words_L2_8": sum(len_words_2_8.values()),
            "dedup_words_L3_8": sum(len_words_3_8.values()),
            "len_dist_signs_L3_8": dict(sorted(len_signs_3_8.items())),
            "len_dist_words_L2_8": dict(sorted(len_words_2_8.items())),
        },
        "records_dedup_signs": [
            {
                "id": r["id"],
                "p_id": r["p_id"],
                "provenience": r["provenience"],
                "n_lines": r["n_lines"],
                "raw_lines": r["raw_lines"],
                "seq_words": r["seq_words"],
                "seq": r["seq_signs"],
                "dedup_count": r.get("dedup_count", 1),
            }
            for r in dedup_signs
        ],
        "records_dedup_words": [
            {
                "id": r["id"],
                "p_id": r["p_id"],
                "provenience": r["provenience"],
                "n_lines": r["n_lines"],
                "raw_lines": r["raw_lines"],
                "seq_signs": r["seq_signs"],
                "seq": r["seq_words"],
                "dedup_count": r.get("dedup_count", 1),
            }
            for r in dedup_words
        ],
    }
    return payload, intact_blocks


LB_BAD_RE = re.compile(r"[\[\]?…]|\.\.\.|vacat|\bvac\.|\bvest|\bdeest\b", re.IGNORECASE)
LB_SYLL_WORD_RE = re.compile(r"^[a-z0-9*+\-]+$")
LB_EDITORIAL_STOP = {"Confirmed", "Ventris", "Chadwick", "with", "Bennett", "Killen", "Olivier", "Melena", "See", "cf."}
LB_EDITORIAL_LOWER = {"sigillum", "side", "sup", "sig", "vel", "fort", "lat", "inf", "med", "recto", "verso"}


def tokenize_lb_syll(inscription: str) -> list[str] | None:
    tokens: list[str] = []
    for chunk in re.split(r"[,\s/]+", inscription.strip()):
        tok = chunk.strip("'\"")
        if not tok:
            continue
        if not LB_SYLL_WORD_RE.match(tok):
            return None
        for part in tok.split("-"):
            p = part.strip()
            if not p:
                continue
            tokens.append(f"LB:{p}")
    return tokens if tokens else None


def tokenize_lb_full(original: str) -> list[str] | None:
    tokens: list[str] = []
    for raw in original.strip().split():
        if raw in LB_EDITORIAL_STOP:
            break
        if re.match(r"^[A-Z][a-z]{3,}$", raw) or re.match(r"^(18|19|20)\d\d$", raw):
            break
        tok = raw.strip(",;'\"")
        if not tok or tok in {"/", "-", "—"}:
            continue
        if tok.rstrip(".").lower() in LB_EDITORIAL_LOWER:
            continue
        if re.match(r"^\.[0-9a-zA-Z]+$", tok):
            continue
        if re.match(r"^\d+(\(\d+\))?$", tok):
            continue
        if re.match(r"^[A-Z0-9*]{2,}[a-z]?$", tok):
            tokens.append(f"LBIDEO:{tok}")
            continue
        if LB_SYLL_WORD_RE.match(tok):
            for part in tok.split("-"):
                p = part.strip()
                if p and p.lower() not in LB_EDITORIAL_LOWER:
                    tokens.append(f"LB:{p}")
    return tokens if tokens else None


def parse_linear_b() -> tuple[dict, list[dict]]:
    seen_rows: set[tuple[str, str, str]] = set()
    stats = Counter()
    intact_rows: list[dict] = []

    with open(LB_CSV, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ident = (row.get("identifier") or "").strip()
            loc = (row.get("location") or "").strip()
            series = (row.get("series") or "").strip()
            insc = (row.get("inscription") or "").strip()
            orig = (row.get("original") or "").strip()
            key = (ident, insc, orig)
            stats["raw_csv_rows"] += 1
            if key in seen_rows:
                stats["duplicate_csv_rows_dropped"] += 1
                continue
            seen_rows.add(key)

            if not insc or not orig:
                stats["empty_insc_or_orig"] += 1
                continue
            if LB_BAD_RE.search(orig) or LB_BAD_RE.search(insc):
                stats["rejected_damaged_or_uncertain"] += 1
                continue

            syll = tokenize_lb_syll(insc)
            if syll is None:
                stats["rejected_non_syllabogram_tokens"] += 1
                continue
            full = tokenize_lb_full(orig) or list(syll)

            stats["intact_linear_b_tablets"] += 1
            intact_rows.append(
                {
                    "id": ident,
                    "location": loc,
                    "series": series,
                    "inscription": insc,
                    "original": orig,
                    "seq_syll": syll,
                    "seq_full": full,
                }
            )

    dedup_syll = cc.dedup_records_global(intact_rows, seq_key="seq_syll")
    dedup_full = cc.dedup_records_global(intact_rows, seq_key="seq_full")

    len_syll_3_8 = Counter(len(r["seq_syll"]) for r in dedup_syll if 3 <= len(r["seq_syll"]) <= 8)
    len_full_3_8 = Counter(len(r["seq_full"]) for r in dedup_full if 3 <= len(r["seq_full"]) <= 8)

    payload = {
        "source": "InsiderPhD/Linear-B-Dataset tablets.csv (semicolon-delimited)",
        "counts": {
            **dict(stats),
            "unique_csv_rows": len(seen_rows),
            "dedup_syll_all": len(dedup_syll),
            "dedup_syll_L3_8": sum(len_syll_3_8.values()),
            "dedup_full_all": len(dedup_full),
            "dedup_full_L3_8": sum(len_full_3_8.values()),
            "len_dist_syll_L3_8": dict(sorted(len_syll_3_8.items())),
            "len_dist_full_L3_8": dict(sorted(len_full_3_8.items())),
        },
        "records_dedup_syll": [
            {
                "id": r["id"],
                "location": r["location"],
                "series": r["series"],
                "inscription": r["inscription"],
                "original": r["original"],
                "seq": r["seq_syll"],
                "seq_full": r["seq_full"],
                "dedup_count": r.get("dedup_count", 1),
            }
            for r in dedup_syll
        ],
        "records_dedup_full": [
            {
                "id": r["id"],
                "location": r["location"],
                "series": r["series"],
                "inscription": r["inscription"],
                "original": r["original"],
                "seq": r["seq_full"],
                "dedup_count": r.get("dedup_count", 1),
            }
            for r in dedup_full
        ],
    }
    return payload, intact_rows


def write_comparanda_examples(ur3_payload: dict, lb_payload: dict) -> None:
    rng = random.Random(20260707)
    sl = cc.load_signlist()
    ic = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    seal_s = [
        r for r in cc.dedup_records_global([x for x in ic if x["artifact_class"] == "SEAL:S"])
        if 3 <= len(r["seq"]) <= 8
    ]
    seal_r = [
        r for r in cc.dedup_records_global([x for x in ic if x["artifact_class"] == "SEAL:R"])
        if 3 <= len(r["seq"]) <= 8
    ]
    ur3_sub = [r for r in ur3_payload["records_dedup_signs"] if 3 <= len(r["seq"]) <= 8]
    lb_sub = [r for r in lb_payload["records_dedup_syll"] if 3 <= len(r["seq"]) <= 8]

    s_ur3 = rng.sample(ur3_sub, min(25, len(ur3_sub)))
    s_lb = rng.sample(lb_sub, min(25, len(lb_sub)))
    s_seals = rng.sample(seal_s, min(25, len(seal_s)))
    s_sealr = rng.sample(seal_r, min(25, len(seal_r)))

    lines = [
        "# Phase 7 Concrete Qualitative Side-by-Side Comparanda (`L = 3..8`)",
        "",
        "- **Purpose:** Direct inspection of 25 globally deduplicated, intact inscriptions from each corpus (`UR3:` Ur III seal legends, `LB:` Linear B short tablets, `SEAL:S` Mature Harappan square seals, `SEAL:R` Late Harappan rectangular bar seals).",
        "",
        "## 1. Ur III Seal Legends (`CDLI`, `L_signs = 3..8`, `n = 25` sampled)",
        "",
        "| ID | Provenience | Raw ATF Seal Text | `UR3W:` (`L_w`) | `UR3S:` (`L_s`) |",
        "|---|---|---|---|---|",
    ]
    for r in s_ur3:
        raw_txt = " / ".join(r["raw_lines"]).replace("|", "\\|")
        w_str = " ".join(r["seq_words"]).replace("|", "\\|")
        s_str = " ".join(r["seq"]).replace("|", "\\|")
        lines.append(f"| `{r['id']}` | {r['provenience']} | `{raw_txt}` | `{w_str}` (`{len(r['seq_words'])}`) | `{s_str}` (`{len(r['seq'])}`) |")

    lines.extend([
        "",
        "## 2. Linear B Intact Short Tablets (`L_syll = 3..8`, `n = 25` sampled)",
        "",
        "| Identifier | Location / Series | Original Text | `LB:` Syllabogram Stream (`L_syll`) |",
        "|---|---|---|---|",
    ])
    for r in s_lb:
        orig = r["original"].replace("|", "\\|")
        s_str = " ".join(r["seq"])
        lines.append(f"| `{r['id']}` | {r['location']} / `{r['series']}` | `{orig}` | `{s_str}` (`{len(r['seq'])}`) |")

    lines.extend([
        "",
        "## 3. Indus Mature Square Seals (`SEAL:S`, `L = 3..8`, `n = 25` sampled)",
        "",
        "| Face ID | Site | Motif | `L` | Sequence (`Raw_ICIT`, logical R->L index order) |",
        "|---|---|---|---:|---|",
    ])
    for r in s_seals:
        lines.append(f"| `{r['face_id']}` | {r['site']} | `{r['symbol']}` | {len(r['seq'])} | `{' '.join(r['seq'])}` |")

    lines.extend([
        "",
        "## 4. Indus Late Rectangular Bar Seals (`SEAL:R`, `L = 3..8`, `n = 25` sampled)",
        "",
        "| Face ID | Site | Motif | `L` | Sequence (`Raw_ICIT`, logical R->L index order) |",
        "|---|---|---|---:|---|",
    ])
    for r in s_sealr:
        lines.append(f"| `{r['face_id']}` | {r['site']} | `{r['symbol']}` | {len(r['seq'])} | `{' '.join(r['seq'])}` |")

    OUT_EXAMPLES.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ur3_payload, _ = parse_ur3_seals()
    lb_payload, _ = parse_linear_b()

    OUT_UR3.write_text(json.dumps(cc.sanitize_json(ur3_payload), indent=2), encoding="utf-8")
    OUT_LB.write_text(json.dumps(cc.sanitize_json(lb_payload), indent=2), encoding="utf-8")
    write_comparanda_examples(ur3_payload, lb_payload)

    print("UR3 summary:", json.dumps(ur3_payload["counts"], indent=2))
    print("LB summary:", json.dumps(lb_payload["counts"], indent=2))
    print("Wrote:", OUT_UR3, OUT_LB, OUT_EXAMPLES)


if __name__ == "__main__":
    main()
