#!/usr/bin/env python3
"""
Parse Proto-Elamite (ca. 3100-2900 BC) administrative corpus from local CDLI archive
(`cdli_cat.csv` + `cdliatf_unblocked.atf`) into two globally deduplicated corpora:
  - PE_FULL:   intact entry lines keeping both M-signs/|...| compounds and N-numeral tokens
  - PE_NONNUM: intact entry lines stripping N-numeral tokens (M-signs & |...| compounds only)

Enforces programmatic zero-leak assertions and writes `reports/phase9_pe_examples.md`.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

CDLI_CAT = ROOT / "external_corpora" / "bronze_age_comparanda" / "cdli_ur3" / "cdli_cat.csv"
CDLI_ATF = ROOT / "external_corpora" / "bronze_age_comparanda" / "cdli_ur3" / "cdliatf_unblocked.atf"
OUT_JSON = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_proto_elamite.json"
OUT_EXAMPLES = ROOT / "reports" / "phase9_pe_examples.md"

LINE_RE = re.compile(r"^(\d+['\"]?)\.\s+(.*)$")
BAD_LINE_RE = re.compile(
    r"[\[\]<>?!#*…]|\.\.\.|\$|\(\$|vacat|blank|broken|traces|illegible",
    re.IGNORECASE,
)

# Mutually exclusive valid Proto-Elamite token grammars
NUM_RE = re.compile(r"^\d+\(N\d+[A-Za-z0-9~@]*\)$")
M_SIGN_RE = re.compile(r"^M\d+(?:~[A-Za-z0-9]+)?(?:@[a-zA-Z]+)?$")
PIPE_RE = re.compile(r"^\|[^|\s]+\|$")


def is_valid_pipe_compound(tok: str) -> bool:
    if not PIPE_RE.match(tok):
        return False
    inner = tok[1:-1]
    parts = re.split(r"[+&%x]", inner)
    if len(parts) < 2:
        return False
    for p in parts:
        if not p:
            return False
        if not (M_SIGN_RE.match(p) or NUM_RE.match(p)):
            return False
    return True


def classify_pe_token(tok: str) -> str | None:
    if NUM_RE.match(tok):
        return "NUM"
    if M_SIGN_RE.match(tok):
        return "M"
    if is_valid_pipe_compound(tok):
        return "PIPE"
    return None


def run_leak_audit(
    records_full: list[dict[str, Any]],
    records_nonnum: list[dict[str, Any]],
) -> dict[str, Any]:
    """Programmatic zero-leak assertions across every token in both deduplicated tiers."""
    bad_markers = re.compile(r"[\[\]<>?!#*…]|\.\.\.|n\(", re.IGNORECASE)
    editorial_re = re.compile(r"^(?:[a-zA-Z]+\.?|.*\..*)$")

    counts = {
        "damaged_or_uncertain_tokens": 0,
        "dollar_comment_tokens": 0,
        "broken_pipe_compounds": 0,
        "editorial_latin_or_dot_tokens": 0,
        "cross_prefix_leaks": 0,
        "numeral_leaks_in_nonnum": 0,
    }

    for tier_name, recs, expected_pfx in [
        ("PE_FULL", records_full, "PE_FULL:"),
        ("PE_NONNUM", records_nonnum, "PE_NONNUM:"),
    ]:
        for r in recs:
            for tok in r["seq"]:
                if not tok.startswith(expected_pfx):
                    counts["cross_prefix_leaks"] += 1
                    continue
                payload = tok[len(expected_pfx) :]
                if "$" in payload:
                    counts["dollar_comment_tokens"] += 1
                if "|" in payload:
                    if not (payload.count("|") == 2 and payload.startswith("|") and payload.endswith("|") and is_valid_pipe_compound(payload)):
                        counts["broken_pipe_compounds"] += 1
                if payload.lower() in {"x", "n"} or bad_markers.search(payload):
                    counts["damaged_or_uncertain_tokens"] += 1
                elif "X" in payload or re.search(r"(?:^|[|+&%.(])(?:x|X)(?:$|[|+&%.)])", payload):
                    counts["damaged_or_uncertain_tokens"] += 1
                elif classify_pe_token(payload) is None:
                    counts["damaged_or_uncertain_tokens"] += 1
                if editorial_re.match(payload):
                    counts["editorial_latin_or_dot_tokens"] += 1
                if tier_name == "PE_NONNUM" and NUM_RE.match(payload):
                    counts["numeral_leaks_in_nonnum"] += 1

    total_leaks = sum(counts.values())
    assert total_leaks == 0, f"Proto-Elamite zero-leak assertion FAILED: {counts}"
    return {"all_zero": True, "total_leaks": total_leaks, **counts}


def parse_proto_elamite() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pe_meta: dict[str, dict[str, str]] = {}
    with open(CDLI_CAT, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            per = (row.get("period") or "").strip()
            if "proto-elamite" in per.lower():
                pid = "P" + str(row["id_text"]).strip().zfill(6)
                pe_meta[pid] = {
                    "period": per,
                    "provenience": (row.get("provenience") or "Unknown").strip() or "Unknown",
                    "genre": (row.get("genre") or "").strip(),
                    "object_type": (row.get("object_type") or "").strip(),
                }

    stats: collections.Counter[str] = collections.Counter()
    reject_reasons: collections.Counter[str] = collections.Counter()
    intact_rows_full: list[dict[str, Any]] = []
    intact_rows_nonnum: list[dict[str, Any]] = []
    m_sign_freq: collections.Counter[str] = collections.Counter()
    num_freq: collections.Counter[str] = collections.Counter()
    pipe_freq: collections.Counter[str] = collections.Counter()

    cur_id: str | None = None
    cur_surface = "unknown"
    seen_texts_in_atf: set[str] = set()

    with open(CDLI_ATF, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("&P"):
                cur_id = s[1:8]
                cur_surface = "unknown"
                if cur_id in pe_meta:
                    seen_texts_in_atf.add(cur_id)
                continue
            if cur_id not in pe_meta:
                continue
            if s.startswith("@"):
                cur_surface = s.lstrip("@").strip()
                continue
            m = LINE_RE.match(s)
            if not m:
                continue

            stats["total_numbered_lines"] += 1
            line_no = m.group(1)
            body = m.group(2).strip()
            if not body:
                stats["rejected_lines"] += 1
                reject_reasons["empty_body"] += 1
                continue
            if BAD_LINE_RE.search(body):
                stats["rejected_lines"] += 1
                reject_reasons["bad_line_marker_or_comment"] += 1
                continue

            has_comma = "," in body
            raw_toks = [t for t in body.replace(",", " ").split() if t]
            if not raw_toks:
                stats["rejected_lines"] += 1
                reject_reasons["empty_tokens"] += 1
                continue

            valid = True
            nonnum_toks: list[str] = []
            for t in raw_toks:
                kind = classify_pe_token(t)
                if kind is None:
                    valid = False
                    if t in {"x", "X", "n"} or "X" in t or "n(" in t:
                        reject_reasons["damaged_x_or_n_token"] += 1
                    elif "|" in t:
                        reject_reasons["invalid_or_broken_pipe"] += 1
                    elif "." in t:
                        reject_reasons["subcase_or_dot_token"] += 1
                    else:
                        reject_reasons["other_unmatched_token"] += 1
                    break
                if kind in {"M", "PIPE"}:
                    nonnum_toks.append(t)

            if not valid:
                stats["rejected_lines"] += 1
                continue

            stats["intact_lines"] += 1
            for t in raw_toks:
                kind = classify_pe_token(t)
                if kind == "NUM":
                    num_freq[t] += 1
                elif kind == "M":
                    m_sign_freq[t] += 1
                elif kind == "PIPE":
                    pipe_freq[t] += 1

            meta = pe_meta[cur_id]
            base_rec = {
                "id": f"{cur_id}:{cur_surface}:{line_no}",
                "p_id": cur_id,
                "provenience": meta["provenience"],
                "period": meta["period"],
                "genre": meta["genre"],
                "object_type": meta["object_type"],
                "surface": cur_surface,
                "line_no": line_no,
                "has_comma": has_comma,
                "raw_line": s,
                "seq_full": [f"PE_FULL:{t}" for t in raw_toks],
                "seq_nonnum": [f"PE_NONNUM:{t}" for t in nonnum_toks],
            }
            intact_rows_full.append(base_rec)
            if nonnum_toks:
                stats["intact_lines_with_nonnum"] += 1
                intact_rows_nonnum.append(dict(base_rec))

    dedup_full = cc.dedup_records_global(intact_rows_full, seq_key="seq_full")
    dedup_nonnum = cc.dedup_records_global(intact_rows_nonnum, seq_key="seq_nonnum")

    records_full = [
        {
            "id": r["id"],
            "p_id": r["p_id"],
            "provenience": r["provenience"],
            "surface": r["surface"],
            "has_comma": r["has_comma"],
            "raw_line": r["raw_line"],
            "seq": r["seq_full"],
            "seq_nonnum": r["seq_nonnum"],
        }
        for r in dedup_full
    ]
    records_nonnum = [
        {
            "id": r["id"],
            "p_id": r["p_id"],
            "provenience": r["provenience"],
            "surface": r["surface"],
            "has_comma": r["has_comma"],
            "raw_line": r["raw_line"],
            "seq": r["seq_nonnum"],
            "seq_full": r["seq_full"],
        }
        for r in dedup_nonnum
    ]

    leak_audit = run_leak_audit(records_full, records_nonnum)

    len_full_3_8 = collections.Counter(len(r["seq"]) for r in records_full if 3 <= len(r["seq"]) <= 8)
    len_full_4_8 = collections.Counter(len(r["seq"]) for r in records_full if 4 <= len(r["seq"]) <= 8)
    len_nn_3_8 = collections.Counter(len(r["seq"]) for r in records_nonnum if 3 <= len(r["seq"]) <= 8)
    len_nn_4_8 = collections.Counter(len(r["seq"]) for r in records_nonnum if 4 <= len(r["seq"]) <= 8)

    v_full_3_8 = len({t for r in records_full if 3 <= len(r["seq"]) <= 8 for t in r["seq"]})
    v_nn_3_8 = len({t for r in records_nonnum if 3 <= len(r["seq"]) <= 8 for t in r["seq"]})

    payload = {
        "source": "CDLI cdliatf_unblocked.atf + cdli_cat.csv (period matching Proto-Elamite)",
        "counts": {
            **dict(stats),
            "catalog_texts": len(pe_meta),
            "atf_texts_present": len(seen_texts_in_atf),
            "reject_reasons": dict(reject_reasons),
            "dedup_full_all": len(records_full),
            "dedup_full_L3_8": sum(len_full_3_8.values()),
            "dedup_full_L4_8": sum(len_full_4_8.values()),
            "vocab_full_L3_8": v_full_3_8,
            "len_dist_full_L3_8": dict(sorted(len_full_3_8.items())),
            "dedup_nonnum_all": len(records_nonnum),
            "dedup_nonnum_L3_8": sum(len_nn_3_8.values()),
            "dedup_nonnum_L4_8": sum(len_nn_4_8.values()),
            "vocab_nonnum_L3_8": v_nn_3_8,
            "len_dist_nonnum_L3_8": dict(sorted(len_nn_3_8.items())),
        },
        "top_tokens_intact": {
            "m_signs": m_sign_freq.most_common(25),
            "numerals": num_freq.most_common(15),
            "pipe_compounds": pipe_freq.most_common(20),
        },
        "leak_audit": leak_audit,
        "records_dedup_full": records_full,
        "records_dedup_nonnum": records_nonnum,
    }
    return payload, intact_rows_full


def write_pe_examples_md(payload: dict[str, Any]) -> None:
    rng = random.Random(20260901)
    c = payload["counts"]
    la = payload["leak_audit"]

    full_l3_8 = [r for r in payload["records_dedup_full"] if 3 <= len(r["seq"]) <= 8]
    nn_l3_8 = [r for r in payload["records_dedup_nonnum"] if 3 <= len(r["seq"]) <= 8]

    s_full = rng.sample(full_l3_8, min(25, len(full_l3_8)))
    s_nn = rng.sample(nn_l3_8, min(25, len(nn_l3_8)))

    lines = [
        "# Phase 9 Proto-Elamite CDLI Extraction Audit & Concrete Examples (`L = 3..8`)",
        "",
        f"- **Source:** `{payload['source']}`",
        f"- **Catalog Texts:** `{c['catalog_texts']}` | **Present in ATF:** `{c['atf_texts_present']}` | **Total Lines Scanned:** `{c['total_numbered_lines']}` | **Strictly Intact Lines:** `{c['intact_lines']}` | **Rejected Lines:** `{c['rejected_lines']}`",
        f"- **`PE_FULL:` (Signs + Numerals):** `{c['dedup_full_all']}` dedup all | **`{c['dedup_full_L3_8']}` (`L = 3..8`)** | `{c['dedup_full_L4_8']}` (`L = 4..8`) | `V(3..8) = {c['vocab_full_L3_8']}` | `len_dist = {c['len_dist_full_L3_8']}`",
        f"- **`PE_NONNUM:` (M-Signs & Compounds Only):** `{c['dedup_nonnum_all']}` dedup all | **`{c['dedup_nonnum_L3_8']}` (`L = 3..8`)** | `{c['dedup_nonnum_L4_8']}` (`L = 4..8`) | `V(3..8) = {c['vocab_nonnum_L3_8']}` | `len_dist = {c['len_dist_nonnum_L3_8']}`",
        "",
        "## 1. Programmatic Zero-Leak Assertions",
        "",
        "| Assertion | Leak Count | Status |",
        "|---|---:|---|",
        f"| Damaged / uncertain markers (`x`, `X`, `[`, `]`, `<`, `>`, `...`, `#`, `?`, `!`, `*`, `n(`) | {la['damaged_or_uncertain_tokens']} | PASS |",
        f"| `$` comment tokens | {la['dollar_comment_tokens']} | PASS |",
        f"| Broken `|...|` compound splits | {la['broken_pipe_compounds']} | PASS |",
        f"| Editorial Latin/English or `.` tokens | {la['editorial_latin_or_dot_tokens']} | PASS |",
        f"| Cross-prefix leaks (`PE_FULL:` / `PE_NONNUM:`) | {la['cross_prefix_leaks']} | PASS |",
        f"| Numeral leaks inside `PE_NONNUM:` | {la['numeral_leaks_in_nonnum']} | PASS |",
        "",
        "## 2. Sampled `PE_FULL:` Entries (`n = 25`, `L = 3..8`, `seed = 20260901`)",
        "",
        "| ID | Provenience | Surface | Raw ATF Line | Parsed `PE_FULL:` Token Stream (`L`) |",
        "|---|---|---|---|---|",
    ]
    for r in s_full:
        raw_l = r["raw_line"].replace("|", "\\|")
        tok_s = " ".join(r["seq"]).replace("|", "\\|")
        lines.append(f"| `{r['id']}` | {r['provenience']} | `{r['surface']}` | `{raw_l}` | `{tok_s}` (`{len(r['seq'])}`) |")

    lines.extend([
        "",
        "## 3. Sampled `PE_NONNUM:` Entries (`n = 25`, `L = 3..8`, `seed = 20260901`)",
        "",
        "| ID | Provenience | Surface | Raw ATF Line | Parsed `PE_NONNUM:` Token Stream (`L`) |",
        "|---|---|---|---|---|",
    ])
    for r in s_nn:
        raw_l = r["raw_line"].replace("|", "\\|")
        tok_s = " ".join(r["seq"]).replace("|", "\\|")
        lines.append(f"| `{r['id']}` | {r['provenience']} | `{r['surface']}` | `{raw_l}` | `{tok_s}` (`{len(r['seq'])}`) |")

    lines.append("")
    OUT_EXAMPLES.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    payload, _ = parse_proto_elamite()
    clean = cc.sanitize_json(payload)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    write_pe_examples_md(clean)
    print("Proto-Elamite summary:", json.dumps(clean["counts"], indent=2))
    print("Leak audit:", json.dumps(clean["leak_audit"], indent=2))
    print("Wrote:", OUT_JSON, OUT_EXAMPLES)


if __name__ == "__main__":
    main()
