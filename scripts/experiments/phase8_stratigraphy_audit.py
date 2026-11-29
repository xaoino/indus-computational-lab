#!/usr/bin/env python3
"""Stratigraphic metadata audit for Phase 8 (Step 0.3).

Strictly isolates Harappa HARP `time` periods from Mohenjo-daro Marshall/Mackay `period`
levels, applies `cc.dedup_records_global` within each artifact class (and POT:T:g / POT:T:s),
and flags strata as POWERED (n >= 15) vs UNDERPOWERED/DESCRIPTIVE (n < 15).
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

OUT_JSON = ROOT / "reports" / "phase8_stratigraphy_audit.json"
OUT_MD = ROOT / "reports" / "phase8_stratigraphy_audit.md"

ARTIFACT_CLASSES = [
    "SEAL:S",
    "SEAL:R",
    "TAB:I",
    "TAB:B",
    "TAB:C",
    "POT",
    "POT:T:g",
    "POT:T:s",
    "BNGL",
]

HARAPPA_BIN_ORDER = [
    "Period 1-2",
    "Period 3A",
    "Period 3B",
    "Period 3B/C",
    "Period 3C",
    "Period 4+",
    "Other_Time",
    "Unrecorded",
]

MD_BIN_ORDER = ["Early", "Intermediate", "Late", "Other_Period", "Unrecorded"]

TARGET_SIGNS = {
    "ICIT:740": "M77:342 (jar)",
    "ICIT:741": "M77:343 (jar+strokes)",
    "ICIT:700": "M77:328 (plain vessel)",
    "ICIT:752": "M77:347 cand 1",
    "ICIT:760": "M77:347 cand 2",
}


def map_harappa_time_bin(t: str) -> str:
    s = t.strip()
    if s in {"", "-", "--"}:
        return "Unrecorded"
    if s.startswith("Period 1") or s.startswith("Period 2"):
        return "Period 1-2"
    if s.startswith("Period 3A"):
        return "Period 3A"
    if s in {"Period 3B", "Period 3B-1", "Period 3B-2"}:
        return "Period 3B"
    if s == "Period 3B/C":
        return "Period 3B/C"
    if s in {"Period 3C", "Period 3C-1", "Period 3C-2", "Period 3C-3", "Period 3C-4"}:
        return "Period 3C"
    if s.startswith("Period 4") or s.startswith("Period 5"):
        return "Period 4+"
    return "Other_Time"


def map_md_period_bin(p: str) -> str:
    s = p.strip()
    if s in {"", "-", "--"}:
        return "Unrecorded"
    if s in {"Early", "Intermediate", "Late"}:
        return s
    return "Other_Period"


def site_group(site: str) -> str:
    if site == "Harappa":
        return "Harappa"
    if site == "Mohenjo-daro":
        return "Mohenjo-daro"
    return "Other"


def get_class_records(all_faces: list[dict[str, Any]], cls: str) -> list[dict[str, Any]]:
    if cls == "POT:T:g":
        return [r for r in all_faces if r["artifact_class"] == "POT" and r["raw_type"] == "POT:T:g"]
    if cls == "POT:T:s":
        return [r for r in all_faces if r["artifact_class"] == "POT" and r["raw_type"] == "POT:T:s"]
    return [r for r in all_faces if r["artifact_class"] == cls]


def power_flag(n: int) -> str:
    return "POWERED (n >= 15)" if n >= 15 else "UNDERPOWERED/DESCRIPTIVE (n < 15)"


def main() -> None:
    sl = cc.load_signlist()
    raw_df = pd.read_csv(cc.RAW_ICIT, dtype=str, keep_default_na=False)
    meta_by_id = {
        str(row["id"]).strip(): {
            "phase": str(row.get("phase", "")).strip(),
            "depth": str(row.get("depth", "")).strip(),
        }
        for _, row in raw_df.iterrows()
    }

    faces_dom = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    for f in faces_dom:
        extra = meta_by_id.get(f["id"], {"phase": "", "depth": ""})
        f["phase"] = extra["phase"]
        f["depth"] = extra["depth"]
        f["site_grp"] = site_group(f["site"])

    # Deduplicate within each artifact class (and POT subtypes separately)
    class_raw: dict[str, list[dict[str, Any]]] = {}
    class_ded_l1: dict[str, list[dict[str, Any]]] = {}
    class_ded_l2: dict[str, list[dict[str, Any]]] = {}

    for cls in ARTIFACT_CLASSES:
        raw_recs = get_class_records(faces_dom, cls)
        ded_l1 = cc.dedup_records_global(raw_recs)
        ded_l2 = [r for r in ded_l1 if len(r["seq"]) >= 2]
        class_raw[cls] = raw_recs
        class_ded_l1[cls] = ded_l1
        class_ded_l2[cls] = ded_l2

    # 1. Harappa HARP time coverage
    harappa_fine: dict[str, dict[str, Any]] = {}
    harappa_grouped: dict[str, dict[str, Any]] = {}
    for cls in ARTIFACT_CLASSES:
        h_raw = [r for r in class_raw[cls] if r["site"] == "Harappa"]
        h_l1 = [r for r in class_ded_l1[cls] if r["site"] == "Harappa"]
        h_l2 = [r for r in class_ded_l2[cls] if r["site"] == "Harappa"]

        fine_vals = sorted({r["time"] for r in h_l1})
        fine_rows = {}
        for tv in fine_vals:
            c_raw = sum(1 for r in h_raw if r["time"] == tv)
            c_l1 = sum(1 for r in h_l1 if r["time"] == tv)
            c_l2 = sum(1 for r in h_l2 if r["time"] == tv)
            fine_rows[tv] = {
                "raw": c_raw,
                "dedup_Lge1": c_l1,
                "dedup_Lge2": c_l2,
                "power_Lge2": power_flag(c_l2),
            }
        harappa_fine[cls] = fine_rows

        grp_rows = {}
        for b in HARAPPA_BIN_ORDER:
            c_raw = sum(1 for r in h_raw if map_harappa_time_bin(r["time"]) == b)
            c_l1 = sum(1 for r in h_l1 if map_harappa_time_bin(r["time"]) == b)
            c_l2 = sum(1 for r in h_l2 if map_harappa_time_bin(r["time"]) == b)
            grp_rows[b] = {
                "raw": c_raw,
                "dedup_Lge1": c_l1,
                "dedup_Lge2": c_l2,
                "power_Lge2": power_flag(c_l2),
                "power_Lge1": power_flag(c_l1),
            }
        harappa_grouped[cls] = grp_rows

    # 2. Mohenjo-daro period coverage
    md_grouped: dict[str, dict[str, Any]] = {}
    md_fine: dict[str, dict[str, Any]] = {}
    for cls in ARTIFACT_CLASSES:
        m_raw = [r for r in class_raw[cls] if r["site"] == "Mohenjo-daro"]
        m_l1 = [r for r in class_ded_l1[cls] if r["site"] == "Mohenjo-daro"]
        m_l2 = [r for r in class_ded_l2[cls] if r["site"] == "Mohenjo-daro"]

        fine_vals = sorted({r["period"] for r in m_l1})
        md_fine[cls] = {
            pv: {
                "raw": sum(1 for r in m_raw if r["period"] == pv),
                "dedup_Lge1": sum(1 for r in m_l1 if r["period"] == pv),
                "dedup_Lge2": sum(1 for r in m_l2 if r["period"] == pv),
            }
            for pv in fine_vals
        }

        grp_rows = {}
        for b in MD_BIN_ORDER:
            c_raw = sum(1 for r in m_raw if map_md_period_bin(r["period"]) == b)
            c_l1 = sum(1 for r in m_l1 if map_md_period_bin(r["period"]) == b)
            c_l2 = sum(1 for r in m_l2 if map_md_period_bin(r["period"]) == b)
            grp_rows[b] = {
                "raw": c_raw,
                "dedup_Lge1": c_l1,
                "dedup_Lge2": c_l2,
                "power_Lge2": power_flag(c_l2),
                "power_Lge1": power_flag(c_l1),
            }
        md_grouped[cls] = grp_rows

    # 3. Site x time x period x phase diagnostic cross-check
    site_meta_summary: dict[str, Any] = {}
    for sgrp in ["Harappa", "Mohenjo-daro", "Other"]:
        sub = [r for r in faces_dom if r["site_grp"] == sgrp]
        site_meta_summary[sgrp] = {
            "total_intact_linear_faces": len(sub),
            "top_time": dict(collections.Counter(r["time"] for r in sub).most_common(15)),
            "top_period": dict(collections.Counter(r["period"] for r in sub).most_common(15)),
            "top_phase": dict(collections.Counter(r["phase"] for r in sub).most_common(15)),
            "non_empty_depth_count": sum(1 for r in sub if r["depth"] not in {"", "-", "--"}),
            "top_sites_if_other": dict(collections.Counter(r["site"] for r in sub).most_common(15)) if sgrp == "Other" else {},
        }

    # Check if Other sites have useful time/period metadata
    other_strat: dict[str, dict[str, int]] = {}
    for cls in ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B", "POT"]:
        o_l2 = [r for r in class_ded_l2[cls] if r["site_grp"] == "Other"]
        other_strat[cls] = {
            "total_Lge2": len(o_l2),
            "non_empty_time": sum(1 for r in o_l2 if r["time"] not in {"", "-", "--"}),
            "non_empty_period": sum(1 for r in o_l2 if r["period"] not in {"", "-", "--"}),
        }

    # 4. Early Harappan census + target signs (740/342, 741/343, 700/328, 752/760/347)
    early_records: list[dict[str, Any]] = []
    seen_early_ids: set[str] = set()
    for r in faces_dom:
        t = r["time"]
        p = r["period"]
        is_early = (
            t.startswith("Period 1")
            or t.startswith("Period 2")
            or t.startswith("Period 3A")
            or p == "Early"
        )
        if is_early and r["id"] not in seen_early_ids:
            seen_early_ids.add(r["id"])
            early_records.append(
                {
                    "id": r["id"],
                    "site": r["site"],
                    "artifact_class": r["artifact_class"],
                    "raw_type": r["raw_type"],
                    "time": t,
                    "period": p,
                    "phase": r["phase"],
                    "L": len(r["seq"]),
                    "seq": list(r["seq"]),
                }
            )

    def sign_counts_in(recs: list[dict[str, Any]]) -> dict[str, int]:
        return {
            tok: sum(1 for r in recs if tok in r["seq"])
            for tok in TARGET_SIGNS
        }

    early_sign_summary = {
        "Period_1_2_all_raw_faces": {
            "n": sum(1 for r in faces_dom if r["time"].startswith("Period 1") or r["time"].startswith("Period 2")),
            "sign_hits": sign_counts_in([r for r in faces_dom if r["time"].startswith("Period 1") or r["time"].startswith("Period 2")]),
        },
        "Period_3A_all_raw_faces": {
            "n": sum(1 for r in faces_dom if r["time"].startswith("Period 3A")),
            "sign_hits": sign_counts_in([r for r in faces_dom if r["time"].startswith("Period 3A")]),
        },
        "MD_Early_all_raw_faces": {
            "n": sum(1 for r in faces_dom if r["site"] == "Mohenjo-daro" and r["period"] == "Early"),
            "sign_hits": sign_counts_in([r for r in faces_dom if r["site"] == "Mohenjo-daro" and r["period"] == "Early"]),
        },
        "POT_all_dedup_Lge1": {
            "n": len(class_ded_l1["POT"]),
            "sign_hits": sign_counts_in(class_ded_l1["POT"]),
        },
        "POT_T_g_dedup_Lge1": {
            "n": len(class_ded_l1["POT:T:g"]),
            "sign_hits": sign_counts_in(class_ded_l1["POT:T:g"]),
        },
        "POT_T_s_dedup_Lge1": {
            "n": len(class_ded_l1["POT:T:s"]),
            "sign_hits": sign_counts_in(class_ded_l1["POT:T:s"]),
        },
    }

    report = {
        "metadata": {
            "script": "scripts/phase8_stratigraphy_audit.py",
            "note": "Harappa HARP `time` and Mohenjo-daro `period` strictly separated; dedup applied within artifact class.",
            "power_threshold_n": 15,
        },
        "class_totals": {
            cls: {
                "raw": len(class_raw[cls]),
                "dedup_Lge1": len(class_ded_l1[cls]),
                "dedup_Lge2": len(class_ded_l2[cls]),
            }
            for cls in ARTIFACT_CLASSES
        },
        "harappa_grouped_time": harappa_grouped,
        "harappa_fine_time": harappa_fine,
        "mohenjo_daro_grouped_period": md_grouped,
        "mohenjo_daro_fine_period": md_fine,
        "site_meta_summary": site_meta_summary,
        "other_sites_strat_counts": other_strat,
        "early_harappan_records": early_records,
        "early_and_pot_target_signs": early_sign_summary,
    }

    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}", flush=True)


def render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# Phase 8 Stratigraphic Metadata Coverage Audit",
        "",
        "- **Rule:** Harappa HARP `time` periods and Mohenjo-daro Marshall/Mackay `period` levels are kept **strictly isolated**. Confirmatory power threshold: `n >= 15` (globally deduplicated within artifact class).",
        "",
        "## 1. Domestic Clean Linear Corpus Totals (`Raw_ICIT`)",
        "",
        "| Class | Raw Intact | Dedup `L >= 1` | Dedup `L >= 2` |",
        "|---|---:|---:|---:|",
    ]
    for cls, c in rep["class_totals"].items():
        lines.append(f"| `{cls}` | {c['raw']} | {c['dedup_Lge1']} | {c['dedup_Lge2']} |")

    lines.extend([
        "",
        "## 2. Harappa HARP `time` Coverage (`Dedup L >= 2` [and `L >= 1`])",
        "",
        "| Class | `P1-2` | `P3A` | `P3B` | `P3B/C` | `P3C` | `P4+` | `Other` | `Unrec` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cls in ARTIFACT_CLASSES:
        row = rep["harappa_grouped_time"][cls]
        cells = []
        for b in HARAPPA_BIN_ORDER:
            n2 = row[b]["dedup_Lge2"]
            n1 = row[b]["dedup_Lge1"]
            tag = " **" if n2 >= 15 else ""
            tag_e = "**" if n2 >= 15 else ""
            cells.append(f"{tag}{n2} ({n1}){tag_e}")
        lines.append(f"| `{cls}` | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("> **Bold** = `POWERED (n >= 15)` on `Dedup L >= 2`. Parentheses show `Dedup L >= 1`.")

    lines.extend([
        "",
        "## 3. Mohenjo-daro Marshall/Mackay `period` Coverage (`Dedup L >= 2` [and `L >= 1`])",
        "",
        "| Class | `Early` | `Intermediate` | `Late` | `Other` | `Unrec` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cls in ARTIFACT_CLASSES:
        row = rep["mohenjo_daro_grouped_period"][cls]
        cells = []
        for b in MD_BIN_ORDER:
            n2 = row[b]["dedup_Lge2"]
            n1 = row[b]["dedup_Lge1"]
            tag = " **" if n2 >= 15 else ""
            tag_e = "**" if n2 >= 15 else ""
            cells.append(f"{tag}{n2} ({n1}){tag_e}")
        lines.append(f"| `{cls}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 4. Site x `time` x `period` x `phase` Cross-Check",
        "",
    ])
    for sgrp, info in rep["site_meta_summary"].items():
        lines.append(f"- **`{sgrp}`** (`{info['total_intact_linear_faces']}` intact linear faces): `non_empty_depth={info['non_empty_depth_count']}`")
        lines.append(f"  - `time` top: `{info['top_time']}`")
        lines.append(f"  - `period` top: `{info['top_period']}`")
        lines.append(f"  - `phase` top: `{info['top_phase']}`")

    lines.extend([
        "",
        "## 5. Early Harappan (`Period 1*`, `Period 2*`, `Period 3A`, `MD Early`) & Target Origin Signs",
        "",
        f"- Total raw intact linear faces in Early horizons: **{len(rep['early_harappan_records'])}**",
        "",
        "| Horizon / Register | `n` | `ICIT:740` (`M77:342`) | `ICIT:741` (`M77:343`) | `ICIT:700` (`M77:328`) | `ICIT:752` (`347`?) | `ICIT:760` (`347`?) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for k, blk in rep["early_and_pot_target_signs"].items():
        sh = blk["sign_hits"]
        lines.append(
            f"| `{k}` | {blk['n']} | {sh['ICIT:740']} | {sh['ICIT:741']} | {sh['ICIT:700']} | {sh['ICIT:752']} | {sh['ICIT:760']} |"
        )

    lines.extend(["", "### Early Harappan Records Detail (Raw Intact)", ""])
    for rec in rep["early_harappan_records"]:
        lines.append(
            f"- `{rec['id']}` ({rec['site']}, `{rec['raw_type']}`, time=`{rec['time']}`, period=`{rec['period']}`, phase=`{rec['phase']}`, L={rec['L']}): `{' '.join(rec['seq'])}`"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
