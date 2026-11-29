#!/usr/bin/env python3
"""
Build data/parsed/seals_gulf_primary_v4.json from seals_gulf_primary_v3.json
incorporating direct visual verification of Gadd (1932) Plates I-III + pp. 5-15:
  1. Promote Laursen No. 16 (Gadd No. 2, BM 122187, Ur, M77:9832.0) by linking
     verified intact ICIT:3897.1 (+093-340-924-220-528+, 5 signs R->L).
  2. Document duplicate-entry guard on Laursen No. 21 (Gadd No. 16, BM 123208 = U.17649):
     canonical ICIT:6000.1 (+354-717-001-803-415+) vs duplicate ICIT:3898.1 (+002-004-328-001-803-415+).
  3. Record plate-by-plate Gadd (1932) verification notes across all Gadd rows.
  4. Keep all 20 not_confirmed + 1 needs_primary_check rows strictly untouched (Rule 2).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

V3_PATH = ROOT / "data" / "parsed" / "seals_gulf_primary_v3.json"
V4_PATH = ROOT / "data" / "parsed" / "seals_gulf_primary_v4.json"


def main() -> None:
    v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = v3["records"]

    gadd_plate_notes: dict[int, tuple[str, str]] = {
        16: ("Pl. I/2, pp. 6-7", "Gadd No. 2 (BM 122187, Ur): Pl. I/2 + p. 7 inline drawing confirm 5 intact signs R->L matching M77:9832.0 [M77:254, M77:074, M77:297, M77:184, M77:003] and ICIT:3897.1 [ICIT:528, ICIT:220, ICIT:924, ICIT:340, ICIT:093] (+093-340-924-220-528+); promoted to Tier-1 ICIT."),
        17: ("Pl. I/3, p. 7", "Gadd No. 3 (BM 122946, U.17342, Ur): Pl. I/3 confirms broken (<half preserved), excluded."),
        18: ("Pl. I/4, p. 7", "Gadd No. 4 (BM 122188, Ur): Pl. I/4 confirms tiny edge fragment, excluded."),
        19: ("Pl. I/5, p. 7", "Gadd No. 5 (U.17341, Ur Diqdiqqah, ICIT:5225.1): Pl. I/5 confirms lower half only (comp=N), excluded."),
        20: ("Pl. III/15, p. 13", "Gadd No. 15 (U.8685, Ur PG 401, M77:9845.1): Pl. III/15 + p. 13 confirm crowded/hybrid icons + MSg0, excluded."),
        21: ("Pl. III/16, pp. 13-14", "Gadd No. 16 (BM 123208 = U.17649, Ur PG 1847 filling): Pl. III/16 confirms 5 intact signs matching canonical ICIT:6000.1 [ICIT:415, ICIT:803, ICIT:001, ICIT:717, ICIT:354] and M77:9846.0; ICIT:3898.1 (U.17649) is a duplicate catalog entry of this exact same seal."),
        23: ("Pl. III/17, p. 14", "Gadd No. 17 (BM 120228, Babylon/Babylonia, ICIT:3889.1, M77:9901.0): Pl. III/17 confirms 5 intact signs; Tier-1."),
        24: ("Pl. III/18, p. 15", "Gadd No. 18 (BM 123059, Mesopotamia unspec., M77:9902.0): Pl. III/18 + p. 15 show 5 signs (Gadd p. 15 notes rightmost fish sign slightly damaged); Tier-1 M77, absent from ICIT."),
    }

    for rec in records:
        lno = rec.get("laursen_no")
        cref = str(rec.get("Catalog_Ref", ""))
        if lno == 16:
            rec["corpus_icit_id"] = "ICIT:3897.1"
            rec["corpus_icit_sequence"] = ["ICIT:528", "ICIT:220", "ICIT:924", "ICIT:340", "ICIT:093"]
            rec["raw_icit_complete"] = "Y"
            rec["raw_icit_dir"] = "R/L"
            rec["raw_icit_text"] = "+093-340-924-220-528+"
            rec["corpus_sequence_verified"] = True
            rec["audit_status"] = "verified"
            rec["tier1_icit_eligible"] = True
            rec["gadd_1932_plate_ref"] = gadd_plate_notes[16][0]
            rec["plate_notes"] = (
                "Ur (Gadd No. 2, BM 122187) = M77:9832.0 ['M77:254', 'M77:074', 'M77:297', 'M77:184', 'M77:003'] "
                "= ICIT:3897.1 (comp=Y, dir=R/L, +093-340-924-220-528+ -> ['ICIT:528', 'ICIT:220', 'ICIT:924', 'ICIT:340', 'ICIT:093']). "
                "Direct Gadd (1932) Pl. I/2 & p. 7 inline drawing check confirms exact 5-for-5 visual match (incl. M77:254/ICIT:528, Fish M77:074/ICIT:220, M77:297=ICIT:924, M77:184/ICIT:340, M77:003=ICIT:093)."
            )
            rec["verification_source"] = (
                "Gadd 1932: pp. 6-7, Pl. I/2 (BM 122187); Laursen 2010: Table 1, Fig. 9/16, Fig. 11/16"
            )
        elif lno == 21:
            rec["gadd_1932_plate_ref"] = gadd_plate_notes[21][0]
            rec["duplicate_icit_id"] = "ICIT:3898.1"
            rec["duplicate_icit_sequence"] = ["ICIT:415", "ICIT:803", "ICIT:001", "ICIT:328", "ICIT:004", "ICIT:002"]
            rec["duplicate_note"] = (
                "Gadd 1932: pp. 13-14, Pl. III/16 proves BM 123208 (ICIT:6000.1, mislabeled site=Dilmun in ICIT) "
                "and U.17649 (ICIT:3898.1, site=Ur, excavation-idno=U17649 in ICIT) are the exact same seal; "
                "ICIT:6000.1 retained as canonical Tier-1 entry to prevent double-counting."
            )
            rec["plate_notes"] = gadd_plate_notes[21][1]
            rec["verification_source"] = (
                "Gadd 1932: pp. 13-14, Pl. III/16 (BM 123208 = U.17649); Laursen 2010: Table 1, Fig. 9/21, Fig. 11/21"
            )
        elif lno in gadd_plate_notes:
            rec["gadd_1932_plate_ref"] = gadd_plate_notes[lno][0]
            rec["gadd_1932_audit_note"] = gadd_plate_notes[lno][1]
        elif cref == "Gadd No. 1":
            rec["gadd_1932_plate_ref"] = "Pl. I/1, pp. 5-6"
            rec["gadd_1932_audit_note"] = "Gadd No. 1 (BM 120573, Ur): Pl. I/1 + pp. 5-6 confirm archaic cuneiform ('sak-ku-si'), non-Indus."
        elif cref == "Gadd No. 6":
            rec["gadd_1932_plate_ref"] = "Pl. I/6, pp. 7-8"
            rec["gadd_1932_audit_note"] = "Gadd No. 6 (U.16220, UE X 632): Pl. I/6 confirms cylinder seal without Indus script, excluded."
        elif cref == "Gadd No. 7":
            rec["gadd_1932_plate_ref"] = "Pl. I/7, p. 8"
            rec["gadd_1932_audit_note"] = (
                "Gadd No. 7 (U.11958, Pl. I/7, p. 8): cylinder seal bearing 1 certain cross-hatched Indus 'fish' sign "
                "(+ 2 uncertain marks); lacks verified L>=2 linear inscription (and cylinder morphology), excluded."
            )

    # Verify Rule 2 preservation of not_confirmed / needs_primary_check counts
    audit_counts: dict[str, int] = {}
    for r in records:
        st = r.get("audit_status", "unknown")
        audit_counts[st] = audit_counts.get(st, 0) + 1
    assert audit_counts == {"verified": 37, "not_confirmed": 20, "needs_primary_check": 1}, audit_counts

    tier1_icit_c = [
        r["corpus_icit_id"]
        for r in records
        if r.get("audit_status") == "verified"
        and r.get("tier1_icit_eligible")
        and r.get("seal_morphology") != "cylinder"
    ]
    tier1_icit_cy = [
        r["corpus_icit_id"]
        for r in records
        if r.get("audit_status") == "verified"
        and r.get("tier1_icit_eligible")
        and r.get("seal_morphology") == "cylinder"
    ]
    tier1_m77_c = [
        r["corpus_m77_id"]
        for r in records
        if r.get("audit_status") == "verified"
        and r.get("tier1_m77_eligible")
        and r.get("seal_morphology") != "cylinder"
    ]
    tier1_m77_cy = [
        r["corpus_m77_id"]
        for r in records
        if r.get("audit_status") == "verified"
        and r.get("tier1_m77_eligible")
        and r.get("seal_morphology") == "cylinder"
    ]

    v4 = {
        "schema_version": "4.0",
        "source": "Primary verification of Laursen (2010) Table 1 & Figs. 1, 8, 9, 11 + Gadd (1932) Plates I-III & pp. 5-15 against data/parsed/seals_gulf_primary_v3.json, raw ICIT, and raw M77",
        "record_count": len(records),
        "audit_status_counts": audit_counts,
        "tier1_summary": {
            "icit_verified_intact_external_seal_c": tier1_icit_c,
            "icit_verified_intact_external_seal_cy": tier1_icit_cy,
            "icit_n_seal_c": len(tier1_icit_c),
            "icit_n_seal_c_plus_cy": len(tier1_icit_c) + len(tier1_icit_cy),
            "icit_duplicate_entries_deduped": [
                {
                    "canonical": "ICIT:6000.1",
                    "duplicate": "ICIT:3898.1",
                    "seal": "Gadd No. 16 (BM 123208 = U.17649)",
                }
            ],
            "m77_verified_intact_external_seal_c": tier1_m77_c,
            "m77_verified_intact_external_seal_cy": tier1_m77_cy,
            "m77_n_seal_c": len(tier1_m77_c),
            "m77_n_seal_c_plus_cy": len(tier1_m77_c) + len(tier1_m77_cy),
        },
        "records": records,
    }

    clean = cc.sanitize_json(v4)
    V4_PATH.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote:", V4_PATH)
    print("tier1_summary:", json.dumps(clean["tier1_summary"], indent=2))


if __name__ == "__main__":
    main()
