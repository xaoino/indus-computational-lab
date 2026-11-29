"""Step 0 Pre-Flight Schema & Clean Corpus Audit for Phase 6.

Runs unit-test assertions on scripts/corpus_clean.py and generates:
- reports/phase6_preflight_audit.json
- reports/phase6_preflight_audit.md
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import datetime
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import corpus_clean as cc  # noqa: E402

OUT_JSON = ROOT / "reports" / "phase6_preflight_audit.json"
OUT_MD = ROOT / "reports" / "phase6_preflight_audit.md"


def summarize_icit_classes(faces: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute full, global-dedup, L=1, L>=2, mean L, max L, and power tiers per class."""
    by_cls: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for f in faces:
        by_cls[f["artifact_class"]].append(f)

    out: dict[str, dict[str, Any]] = {}
    for cls, flist in sorted(by_cls.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        dedup = cc.dedup_records_global(flist)
        n_d = len(dedup)
        l1 = sum(1 for r in dedup if len(r["seq"]) == 1)
        l2p = sum(1 for r in dedup if len(r["seq"]) >= 2)
        lens = [len(r["seq"]) for r in dedup]
        if n_d >= 15:
            tier = "POWERED (n>=15)"
        elif n_d >= 5:
            tier = "DESCRIPTIVE_UNDERPOWERED (5<=n<15)"
        else:
            tier = "SPARSE (n<5)"
        out[cls] = {
            "full_count": len(flist),
            "dedup_global_count": n_d,
            "dedup_L1": l1,
            "dedup_L2_plus": l2p,
            "dedup_mean_L": float(sum(lens) / len(lens)) if lens else 0.0,
            "dedup_max_L": max(lens) if lens else 0,
            "power_tier": tier,
        }
    return out


def audit_staged_comparanda() -> dict[str, Any]:
    """Inspect locally staged linguistic control corpora without scraping or fabricating."""
    pos_dir = ROOT / "external_corpora" / "indus-valley-script" / "positive_control" / "data_open"
    pos_files = {p.name: p.stat().st_size for p in sorted(pos_dir.iterdir()) if p.is_file()} if pos_dir.exists() else {}

    comp_out: dict[str, Any] = {}
    for key in ["wiki_titles_sa", "wiki_titles_ta", "wiki_titles_fi"]:
        fp = cc.COMPARANDA_DIR / f"{key}.txt"
        if fp.exists():
            lines = [ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            word_lens = [len(ln.split()) for ln in lines]
            comp_out[key] = {
                "exists": True,
                "path": str(fp.relative_to(ROOT)).replace("\\", "/"),
                "n_lines": len(lines),
                "mean_words": float(sum(word_lens) / len(word_lens)) if word_lens else 0.0,
                "n_ge2_words": sum(1 for w in word_lens if w >= 2),
            }
        else:
            comp_out[key] = {"exists": False, "path": str(fp.relative_to(ROOT)).replace("\\", "/")}

    return {
        "positive_control_data_open_files": pos_files,
        "oracc_akkadian_raw_staged": False,
        "dcs_sanskrit_raw_staged": False,
        "note": (
            "positive_control/data_open contains only SHA256SUMS and m77_line_length_distribution.json; "
            "raw ORACC and DCS sequences are not locally staged. Short-text comparanda "
            "wiki_titles_{sa,ta,fi}.txt (6,000 titles each) ARE locally staged under data_open/comparanda_short/."
        ),
        "staged_short_comparanda": comp_out,
    }


def main() -> None:
    signlist = cc.load_signlist()
    raw_pre_nl = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=False)
    raw = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=True)
    hyb = cc.load_icit_clean(signlist, inventory="HYB", exclude_nonlinear=True)
    hyb2 = cc.load_icit_clean(signlist, inventory="HYB2", exclude_nonlinear=True)
    m77 = cc.load_m77_clean()

    # Unit-test assertions
    assert all(not f["is_nonlinear"] for f in raw["faces_domestic_linear"]), "Non-linear face leaked into linear corpus"
    assert len(raw["excluded_nonlinear_domestic_intact"]) == 22, (
        f"Expected 22 excluded non-linear domestic intact rows, got {len(raw['excluded_nonlinear_domestic_intact'])}"
    )

    seal_s_pre_nl = cc.dedup_records_global(
        [f for f in raw_pre_nl["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
    )
    seal_s_raw = cc.dedup_records_global(
        [f for f in raw["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
    )
    seal_s_hyb = cc.dedup_records_global(
        [f for f in hyb["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
    )
    seal_s_hyb2 = cc.dedup_records_global(
        [f for f in hyb2["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
    )
    assert len(seal_s_pre_nl) == 1137, f"Expected 1137 pre-NL SEAL:S, got {len(seal_s_pre_nl)}"
    assert len(seal_s_raw) == 1132, f"Expected 1132 post-NL SEAL:S, got {len(seal_s_raw)}"
    assert len({r["seq"] for r in seal_s_raw}) == len(seal_s_raw), "Duplicate sequence leaked in SEAL:S"

    for o in raw["objects_domestic_intact"]:
        assert o["sides"] == len(o["faces"]), f"Truncated multi-face object leaked: {o['obj_id']}"
    assert all(o["sides"] == 2 for o in raw["objects_2face"])
    assert all(o["sides"] == 3 for o in raw["objects_3face"])

    m77_2f_dedup = cc.dedup_objects_global(m77["tablets_2face"])
    m77_3f_dedup = cc.dedup_objects_global(m77["prisms_3side"])
    m77_sf_dedup = cc.dedup_records_global(m77["single_face_0"])
    for o in m77["tablets_2face"]:
        assert all(f["suffix"] in {"10", "20"} for f in o["faces"]), f"Non-tablet suffix leaked: {o['obj_id']}"
    for o in m77["prisms_3side"]:
        assert all(f["suffix"] in {"10", "20", "30"} for f in o["faces"]), f"Non-prism suffix leaked: {o['obj_id']}"

    assert cc.map_icit_seq(("ICIT:817", "ICIT:861"), "HYB2", signlist) == ("HYB2:817", "HYB2:817")
    assert all(t.startswith("ICIT:") for r in seal_s_raw for t in r["seq"])
    assert all(t.startswith("HYB:") for r in seal_s_hyb for t in r["seq"])
    assert all(t.startswith("HYB2:") for r in seal_s_hyb2 for t in r["seq"])
    assert all(t.startswith("M77:") for r in m77_sf_dedup for t in r["seq"])

    icit_2f_dedup = cc.dedup_objects_global(raw["objects_2face"])
    icit_3f_dedup = cc.dedup_objects_global(raw["objects_3face"])

    pot_sub_raw: dict[str, dict[str, int]] = {}
    by_pot_sub: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for f in raw["faces_domestic_linear"]:
        if f["artifact_class"] == "POT":
            by_pot_sub[f["raw_type"]].append(f)
    for rt, flist in sorted(by_pot_sub.items()):
        dd = cc.dedup_records_global(flist)
        pot_sub_raw[rt] = {
            "full": len(flist),
            "dedup": len(dd),
            "L1": sum(1 for r in dd if len(r["seq"]) == 1),
            "L2_plus": sum(1 for r in dd if len(r["seq"]) >= 2),
        }

    m77_counts = dict(m77["counts"])
    m77_counts.update(
        {
            "single_face_0_dedup": len(m77_sf_dedup),
            "tablets_2face_dedup": len(m77_2f_dedup),
            "prisms_3side_dedup": len(m77_3f_dedup),
            "external_intact_faces": len(m77["external_intact"]),
            "provenance_note": "Raw M77 CSV sets site='unknown' and object_type='unknown' for all 3,573 rows.",
        }
    )

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "unit_tests_passed": True,
        "assertions_verified": [
            "0_nonlinear_in_linear_corpus",
            "seal_s_1137_pre_nl_and_1132_post_nl",
            "0_cross_site_or_subtype_duplicate_leaks",
            "0_truncated_multiface_icit_objects",
            "0_m77_multiline_dot1_dot2_in_tablets",
            "strict_prefix_isolation_and_hyb2_817_861_merge",
        ],
        "excluded_nonlinear_domestic_intact": raw["excluded_nonlinear_domestic_intact"],
        "icit_artifact_classes_raw": summarize_icit_classes(raw["faces_domestic_linear"]),
        "icit_artifact_classes_hyb": summarize_icit_classes(hyb["faces_domestic_linear"]),
        "icit_artifact_classes_hyb2": summarize_icit_classes(hyb2["faces_domestic_linear"]),
        "pot_subtypes_raw": pot_sub_raw,
        "icit_multiface_intact": {
            "2face_full": len(raw["objects_2face"]),
            "2face_dedup": len(icit_2f_dedup),
            "2face_types_full": dict(collections.Counter(o["artifact_class"] for o in raw["objects_2face"])),
            "2face_types_dedup": dict(collections.Counter(o["artifact_class"] for o in icit_2f_dedup)),
            "2face_mound_provenance_full": dict(collections.Counter(o["mound"] for o in raw["objects_2face"])),
            "3face_full": len(raw["objects_3face"]),
            "3face_dedup": len(icit_3f_dedup),
            "3face_types_full": dict(collections.Counter(o["artifact_class"] for o in raw["objects_3face"])),
            "3face_types_dedup": dict(collections.Counter(o["artifact_class"] for o in icit_3f_dedup)),
            "3face_mound_provenance_full": dict(collections.Counter(o["mound"] for o in raw["objects_3face"])),
            "4plus_full": len(raw["objects_4plus"]),
        },
        "m77_clean_counts": m77_counts,
        "staged_linguistic_comparanda": audit_staged_comparanda(),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(cc.sanitize_json(payload), indent=2), encoding="utf-8")

    cls_raw = payload["icit_artifact_classes_raw"]
    seal_nl_ids = ", ".join(
        r["id"] for r in raw["excluded_nonlinear_domestic_intact"] if r["raw_type"] == "SEAL:S"
    )
    comp = payload["staged_linguistic_comparanda"]
    md_lines = [
        "# Phase 6 Step 0 Pre-Flight Schema & Clean Corpus Audit",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}`",
        "- **Unit-Test Assertions:** **ALL 6 PASSED** (`0` non-linear leaks, `0` duplicate leaks, `0` truncated multi-face ICIT objects, `0` M77 `.1/.2` multiline leaks, strict prefix isolation across `Raw_ICIT`, `HYB`, `HYB2`, `M77`).",
        f"- **Non-Linear Domestic Inscriptions Excluded:** `{len(raw['excluded_nonlinear_domestic_intact'])}` (`5` `SEAL:S`: `{seal_nl_ids}`), adjusting global deduplicated `SEAL:S` from `1,137` -> **`{len(seal_s_raw)}`** (`HYB`: `{len(seal_s_hyb)}`, `HYB2`: `{len(seal_s_hyb2)}`).",
        f"- **Truncated Multi-Face ICIT Objects Blocked from Single-Face Sets:** `{raw['truncated_multiface_objects_count']}` objects.",
        f"- **M77 `.1/.2/.3` 1-Sided Multiline Pairs Isolated:** `{m77_counts['multiline_1side_objs']}` objects (`{m77_counts['multiline_1side_intact_objs']}` fully intact) kept strictly out of `2`-face tablets (`{m77_counts['tablets_2face_intact']}` full / `{m77_counts['tablets_2face_dedup']}` dedup) and `3`-sided prisms (`{m77_counts['prisms_3side_intact']}` full / `{m77_counts['prisms_3side_dedup']}` dedup).",
        "",
        "## 1. ICIT Linear Intact Domestic Inventory (`Raw_ICIT`, Global Exact-Sequence Dedup)",
        "",
        "| Class | Full | Global Dedup | `L = 1` | `L >= 2` | Mean `L` | Max `L` | Power Floor (`n >= 15`) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cls, d in cls_raw.items():
        md_lines.append(
            f"| `{cls}` | {d['full_count']} | {d['dedup_global_count']} | {d['dedup_L1']} | {d['dedup_L2_plus']} | {d['dedup_mean_L']:.2f} | {d['dedup_max_L']} | {d['power_tier']} |"
        )
    mf = payload["icit_multiface_intact"]
    md_lines += [
        "",
        "## 2. Multi-Face Provenance & 3-Sided Prism Readiness (`Exp 11`)",
        f"- **ICIT Intact 2-Face Objects:** `{mf['2face_full']}` full -> `{mf['2face_dedup']}` global dedup (`{mf['2face_types_dedup']}`).",
        f"- **Harappa Mound Strata on 2-Face Objects (Full):** `{mf['2face_mound_provenance_full']}`.",
        f"- **ICIT Intact 3-Sided Prisms:** `{mf['3face_full']}` full -> `{mf['3face_dedup']}` global dedup (`{mf['3face_types_dedup']}`; Harappa mounds: `{mf['3face_mound_provenance_full']}`).",
        f"- **Raw M77 Clean Multi-Face:** `{m77_counts['tablets_2face_intact']}` 2-face (`{m77_counts['tablets_2face_dedup']}` dedup), `{m77_counts['prisms_3side_intact']}` 3-sided prisms (`{m77_counts['prisms_3side_dedup']}` dedup); `site` and `object_type` are `unknown` in raw M77 CSV.",
        "",
        "## 3. Locally Staged Linguistic Comparanda (`Exp 10C`)",
        f"- {comp['note']}",
    ]
    for key, sd in comp["staged_short_comparanda"].items():
        if sd["exists"]:
            md_lines.append(
                f"- `{key}` (`{sd['path']}`): `{sd['n_lines']}` lines, `{sd['n_ge2_words']}` with `>= 2` words (mean `{sd['mean_words']:.2f}` words)."
            )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Pre-flight audit passed: SEAL:S={len(seal_s_raw)}, 2-face={mf['2face_dedup']}, 3-face={mf['3face_dedup']}")


if __name__ == "__main__":
    main()
