"""Unified clean corpus module for Phase 6 of the Indus Computational Lab.

Implements all 5 Carbon Independent Referee parser fixes:
1. Exclude the 22 non-linear domestic ICIT inscriptions (BUS, T/B, SYM) from linear corpora.
2. Deterministic global exact-sequence deduplication (zero cross-site or subtype leaks).
3. Group multi-face ICIT objects by obj_id BEFORE filtering damaged (ICIT:000/999) or
   multiline (/) faces, and enforce declared_sides == len(intact_faces).
4. Strictly separate 2-face tablets from >=3-sided prisms in ICIT and M77, and exclude
   M77 .1/.2/.3 1-sided multiline pairs from .10/.20/.30 multi-face tablet/prism objects.
5. Provide strict prefix-isolated Raw_ICIT, HYB, HYB2 (+ ICIT:817/861 merge), and Raw_M77
   mappers and statistical utilities.
"""
from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
HYBRID_JSON = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
SEALS_GULF_JSON = ROOT / "data" / "parsed" / "seals_gulf_expanded.json"
PNG_DIR = ROOT / "external_corpora" / "m77_pngs"
COMPARANDA_DIR = ROOT / "external_corpora" / "indus-valley-script" / "data_open" / "comparanda_short"

NONLINEAR_DIRS = {"BUS", "SYM", "T/B"}

EXTERNAL_ICIT_SITES = {
    "Karzakan",
    "Nippur",
    "Luristan",
    "Saar",
    "Tepe Yahya",
    "Susa",
    "Qala'at al-Bahrain",
    "Ra's al-Junayz",
    "Gonur Depe",
    "Murda Sang",
    "Kish",
    "Shortughai",
    "Dilmun",
    "Tell Umma",
    "Girsu",
    "Failaka",
    "Ur",
    "Hajar",
    "Unknown",
    "Salut",
    "Tello",
    "Kalba",
    "Janabiyah",
    "Altyn Depe",
}

MAJOR_SITES = [
    "Mohenjo-daro",
    "Harappa",
    "Lothal",
    "Kalibangan",
    "Chanhu-daro",
    "Dholavira",
]

FISH_ICIT = frozenset(
    f"ICIT:{n:03d}"
    for n in (220, 222, 226, 231, 232, 233, 235, 236, 240, 241, 242, 940, 942, 943, 944)
)
FISH_M77 = frozenset(f"M77:{n:03d}" for n in range(59, 73))

NONFISH_13_HYB_CODES = [
    "798",
    "803",
    "923",
    "717",
    "415",
    "416",
    "100",
    "705",
    "033",
    "003",
    "055",
    "904",
    "176",
]
NONFISH_15_ICIT = frozenset(f"ICIT:{c}" for c in (NONFISH_13_HYB_CODES + ["806", "706"]))
NONFISH_13_HYB = frozenset(f"HYB:{c}" for c in NONFISH_13_HYB_CODES)
NONFISH_13_HYB2 = frozenset(f"HYB2:{c}" for c in NONFISH_13_HYB_CODES)

STROKE_PARTIAL_1_4_ICIT = frozenset({"ICIT:001", "ICIT:002", "ICIT:003", "ICIT:004"})
STROKE_PARTIAL_ALL_ICIT = frozenset({"ICIT:001", "ICIT:002", "ICIT:003", "ICIT:004", "ICIT:014"})
STROKE_FULL_1_4_ICIT = frozenset({"ICIT:031", "ICIT:032", "ICIT:033", "ICIT:034"})
STROKE_FULL_ALL_ICIT = frozenset(
    {"ICIT:031", "ICIT:032", "ICIT:033", "ICIT:034", "ICIT:044", "ICIT:045", "ICIT:046"}
)
STROKE_HIGHER_5PLUS_ICIT = frozenset(
    f"ICIT:{n:03d}"
    for n in (
        5, 6, 7, 12, 13, 15, 16, 17, 18, 19, 20, 25, 26, 27, 28, 29,
        35, 36, 37, 39, 41, 42, 43, 47, 48, 49, 50, 51,
    )
)
STROKE_ALL_ICIT = STROKE_PARTIAL_ALL_ICIT | STROKE_FULL_ALL_ICIT | STROKE_HIGHER_5PLUS_ICIT

STROKE_PARTIAL_M77 = frozenset(f"M77:{n:03d}" for n in (97, 98, 99, 100, 102, 103, 104, 105))
STROKE_FULL_1_4_M77 = frozenset({"M77:086", "M77:087", "M77:089", "M77:095"})
STROKE_FULL_ALL_M77 = frozenset(f"M77:{n:03d}" for n in (86, 87, 88, 89, 90, 91, 92, 95))
STROKE_HIGHER_5PLUS_M77 = frozenset(
    f"M77:{n:03d}"
    for n in (96, 101, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120)
)
STROKE_ALL_M77 = STROKE_PARTIAL_M77 | STROKE_FULL_ALL_M77 | STROKE_HIGHER_5PLUS_M77

HYB2_EXTRA_MERGES = {
    "ICIT:817": "HYB2:817",
    "ICIT:861": "HYB2:817",
}


def load_signlist(path: Path = HYBRID_JSON) -> dict[str, Any]:
    """Load canonical hybrid signlist JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def inventory_prefix(inventory: str) -> str:
    """Return strict token prefix for an inventory name."""
    if inventory == "Raw_ICIT":
        return "ICIT:"
    if inventory == "HYB":
        return "HYB:"
    if inventory == "HYB2":
        return "HYB2:"
    if inventory == "Raw_M77":
        return "M77:"
    raise ValueError(f"Unsupported inventory: {inventory}")


def get_sign_sets(inventory: str) -> dict[str, Any]:
    """Return inventory-matched special sign sets (jar, vessel, fish, nonfish13, strokes)."""
    if inventory == "Raw_M77":
        return {
            "jar": "M77:342",
            "vessel": "M77:328",
            "fish": FISH_M77,
            "nonfish13": frozenset(),
            "stroke_partial_1_4": frozenset(
                {"M77:097", "M77:098", "M77:099", "M77:100", "M77:102", "M77:103", "M77:104"}
            ),
            "stroke_partial_all": STROKE_PARTIAL_M77,
            "stroke_full_1_4": STROKE_FULL_1_4_M77,
            "stroke_full_all": STROKE_FULL_ALL_M77,
            "stroke_higher": STROKE_HIGHER_5PLUS_M77,
            "stroke_all": STROKE_ALL_M77,
            "openers": frozenset({"M77:001", "M77:002"}),
        }

    pfx = inventory_prefix(inventory)

    def conv(s: frozenset[str]) -> frozenset[str]:
        return frozenset(pfx + tok.split(":", 1)[1] for tok in s)

    if inventory == "Raw_ICIT":
        nf = NONFISH_15_ICIT
    elif inventory == "HYB":
        nf = NONFISH_13_HYB
    elif inventory == "HYB2":
        nf = NONFISH_13_HYB2
    else:
        raise ValueError(f"Unsupported inventory: {inventory}")

    return {
        "jar": f"{pfx}740",
        "vessel": f"{pfx}700",
        "fish": conv(FISH_ICIT),
        "nonfish13": nf,
        "stroke_partial_1_4": conv(STROKE_PARTIAL_1_4_ICIT),
        "stroke_partial_all": conv(STROKE_PARTIAL_ALL_ICIT),
        "stroke_full_1_4": conv(STROKE_FULL_1_4_ICIT),
        "stroke_full_all": conv(STROKE_FULL_ALL_ICIT),
        "stroke_higher": conv(STROKE_HIGHER_5PLUS_ICIT),
        "stroke_all": conv(STROKE_ALL_ICIT),
        "openers": frozenset({f"{pfx}090", f"{pfx}091", f"{pfx}097"}),
    }


def map_icit_seq(
    icit_seq: tuple[str, ...],
    inventory: str,
    signlist: dict[str, Any],
) -> tuple[str, ...]:
    """Map an ICIT: sequence into Raw_ICIT, HYB, or HYB2 keeping explicit catalog prefixes."""
    if inventory == "Raw_ICIT":
        return tuple(icit_seq)
    icit_to_hyb: dict[str, str] = signlist["icit_to_hyb"]
    if inventory == "HYB":
        out: list[str] = []
        for t in icit_seq:
            out.append(icit_to_hyb.get(t, f"HYB:{t.split(':', 1)[1]}"))
        return tuple(out)
    if inventory == "HYB2":
        out = []
        for t in icit_seq:
            if t in HYB2_EXTRA_MERGES:
                out.append(HYB2_EXTRA_MERGES[t])
            else:
                hyb_tok = icit_to_hyb.get(t, f"HYB:{t.split(':', 1)[1]}")
                out.append(f"HYB2:{hyb_tok.split(':', 1)[1]}")
        return tuple(out)
    raise ValueError(f"Unsupported ICIT-derived inventory: {inventory}")


def normalize_artifact_class(raw_type: str) -> str:
    """Normalize ICIT type column into canonical artifact classes (fixing POsT:T:g typo)."""
    t = raw_type.strip()
    if t.startswith("POT") or t == "POsT:T:g":
        return "POT"
    if t.startswith("TAG"):
        return "TAG"
    return t


def parse_harappa_mound(area_section: str, site: str) -> str:
    """Map ICIT area-section and site into clean archaeological mound/sector strata."""
    if site != "Harappa":
        return f"Site:{site}"
    s = area_section.strip()
    if s in {"", "-", "--"}:
        return "Harappa:Unrecorded"
    su = s.upper()
    if su.startswith("ETTRENCH") or su.startswith("ET-") or su == "ET":
        return "Harappa:Mound_ET"
    if su.startswith("E"):
        return "Harappa:Mound_E"
    if su.startswith("F"):
        return "Harappa:Mound_F"
    if su.startswith("D"):
        return "Harappa:Mound_D"
    if su.startswith("AB"):
        return "Harappa:Mound_AB"
    if su.startswith("G"):
        return "Harappa:Mound_G"
    if su.startswith("H"):
        return "Harappa:Mound_H"
    return f"Harappa:Other({s})"


def parse_cisi_series(cisi: str) -> str:
    """Extract CISI excavation/publication series prefix (e.g. H-18, M-10)."""
    s = cisi.strip()
    if not s or s == "-":
        return "Unrecorded"
    m = re.match(r"^([A-Za-z]+-\d{1,2})", s)
    if m:
        return m.group(1)
    m2 = re.match(r"^([A-Za-z]+)", s)
    return m2.group(1) if m2 else "Other"


def _obj_sort_key(obj_id: str) -> tuple[int, str]:
    return (0, f"{int(obj_id):09d}") if obj_id.isdigit() else (1, obj_id)


def _face_sort_key(face_id: str, full_id: str) -> tuple[int, int, str]:
    if face_id.isdigit():
        return (0, int(face_id), full_id)
    return (1, 9999, full_id)


def parse_icit_face_row(row: dict[str, Any] | pd.Series) -> dict[str, Any]:
    """Parse a single raw ICIT CSV row without discarding object-level provenance."""
    full_id = str(row["id"]).strip()
    if "." in full_id:
        obj_id, face_id = full_id.split(".", 1)
    else:
        obj_id, face_id = full_id, "1"

    dir_raw = str(row["dir."]).strip()
    dir_clean = dir_raw.upper()
    is_nonlinear = dir_clean in NONLINEAR_DIRS

    txt = str(row["text"]).strip()
    has_multiline = "/" in txt
    has_damage_marker = bool(re.search(r"000|999|\[|\]", txt))
    is_complete_flag = str(row["complete"]).strip().upper() == "Y"

    digits = re.findall(r"\d+", txt)
    seq = tuple(f"ICIT:{int(d):03d}" for d in reversed(digits))

    is_intact_linear = (
        is_complete_flag
        and not has_multiline
        and not has_damage_marker
        and len(seq) > 0
        and not is_nonlinear
    )

    site = str(row["site"]).strip()
    region = str(row["region"]).strip()
    is_external = site in EXTERNAL_ICIT_SITES or region == "Other"

    raw_type = str(row["type"]).strip()
    artifact_class = normalize_artifact_class(raw_type)

    sides_str = str(row["sides"]).strip()
    declared_sides = int(sides_str) if sides_str.isdigit() else 1

    area_section = str(row.get("area-section", "")).strip()
    cisi = str(row.get("cisi", "")).strip()
    symbol = str(row.get("symbol", "")).strip()
    if symbol in {"", "None", "-"}:
        symbol = "None"

    return {
        "id": full_id,
        "obj_id": obj_id,
        "face_id": face_id,
        "site": site,
        "region": region,
        "is_external": is_external,
        "raw_type": raw_type,
        "artifact_class": artifact_class,
        "declared_sides": declared_sides,
        "dir_raw": dir_raw,
        "dir_clean": dir_clean,
        "is_nonlinear": is_nonlinear,
        "is_complete_flag": is_complete_flag,
        "has_multiline": has_multiline,
        "has_damage_marker": has_damage_marker,
        "is_intact_linear": is_intact_linear,
        "seq": seq,
        "symbol": symbol,
        "area_section": area_section,
        "mound": parse_harappa_mound(area_section, site),
        "cisi": cisi,
        "cisi_series": parse_cisi_series(cisi),
        "time": str(row.get("time", "")).strip(),
        "period": str(row.get("period", "")).strip(),
        "material": str(row.get("material", "")).strip(),
    }


def load_icit_clean(
    signlist: dict[str, Any] | None = None,
    inventory: str = "Raw_ICIT",
    exclude_nonlinear: bool = True,
) -> dict[str, Any]:
    """Load ICIT objects grouped by obj_id BEFORE face filtering (Fixes 1, 2, 3, 5).

    Returns:
    - faces_domestic_linear: intact linear single-line domestic faces (carrying obj metadata
      including declared_sides and object_is_fully_intact).
    - faces_external_linear: intact linear single-line external faces.
    - objects_domestic_intact: fully intact linear domestic objects where
      declared_sides == len(intact_linear_faces), separated by sides (1, 2, 3, >=4).
    - objects_1face, objects_2face, objects_3face, objects_4plus: strict partitions.
    - excluded_nonlinear_domestic_intact: exact list of excluded non-linear intact domestic rows.
    - truncated_multiface_objects_count: damaged multi-face objects prevented from masquerading
      as single-face intact objects.
    """
    if signlist is None:
        signlist = load_signlist()

    df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)
    by_obj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for _, row in df.iterrows():
        r = parse_icit_face_row(row)
        r["seq"] = map_icit_seq(r["seq"], inventory, signlist)
        by_obj[r["obj_id"]].append(r)

    excluded_nonlinear_dom_intact: list[dict[str, Any]] = []
    excluded_nonlinear_ext_intact: list[dict[str, Any]] = []
    faces_dom_linear: list[dict[str, Any]] = []
    faces_ext_linear: list[dict[str, Any]] = []
    objects_dom_intact: list[dict[str, Any]] = []
    objects_1face: list[dict[str, Any]] = []
    objects_2face: list[dict[str, Any]] = []
    objects_3face: list[dict[str, Any]] = []
    objects_4plus: list[dict[str, Any]] = []

    truncated_multiface_count = 0
    sides_mismatch_raw_count = 0

    for oid in sorted(by_obj.keys(), key=_obj_sort_key):
        flist = sorted(by_obj[oid], key=lambda x: _face_sort_key(x["face_id"], x["id"]))
        declared_sides = max(f["declared_sides"] for f in flist)
        if declared_sides != len(flist):
            sides_mismatch_raw_count += 1

        is_external = any(f["is_external"] for f in flist)

        for f in flist:
            intact_ignoring_nl = (
                f["is_complete_flag"]
                and not f["has_multiline"]
                and not f["has_damage_marker"]
                and len(f["seq"]) > 0
            )
            if intact_ignoring_nl and f["is_nonlinear"]:
                rec = {
                    "id": f["id"],
                    "site": f["site"],
                    "region": f["region"],
                    "raw_type": f["raw_type"],
                    "dir_clean": f["dir_clean"],
                    "seq": list(f["seq"]),
                }
                if is_external:
                    excluded_nonlinear_ext_intact.append(rec)
                else:
                    excluded_nonlinear_dom_intact.append(rec)

        def face_ok(f: dict[str, Any]) -> bool:
            base_ok = (
                f["is_complete_flag"]
                and not f["has_multiline"]
                and not f["has_damage_marker"]
                and len(f["seq"]) > 0
            )
            if exclude_nonlinear:
                return base_ok and not f["is_nonlinear"]
            return base_ok

        ok_faces = [f for f in flist if face_ok(f)]
        fully_intact_obj = (
            len(ok_faces) == len(flist)
            and len(ok_faces) == declared_sides
            and len(ok_faces) > 0
        )

        if not is_external and declared_sides > 1 and not fully_intact_obj and len(ok_faces) > 0:
            truncated_multiface_count += 1

        for f in ok_faces:
            f_copy = dict(f)
            f_copy["object_declared_sides"] = declared_sides
            f_copy["object_raw_face_count"] = len(flist)
            f_copy["object_fully_intact"] = fully_intact_obj
            if is_external:
                faces_ext_linear.append(f_copy)
            else:
                faces_dom_linear.append(f_copy)

        if not is_external and fully_intact_obj:
            f0 = ok_faces[0]
            syms = [f["symbol"] for f in ok_faces if f["symbol"] != "None"]
            obj_rec = {
                "obj_id": oid,
                "raw_type": f0["raw_type"],
                "artifact_class": f0["artifact_class"],
                "site": f0["site"],
                "region": f0["region"],
                "mound": f0["mound"],
                "area_section": f0["area_section"],
                "cisi": f0["cisi"],
                "cisi_series": f0["cisi_series"],
                "time": f0["time"],
                "period": f0["period"],
                "symbol": syms[0] if syms else "None",
                "sides": declared_sides,
                "faces": ok_faces,
                "face_seqs": tuple(f["seq"] for f in ok_faces),
            }
            objects_dom_intact.append(obj_rec)
            if declared_sides == 1:
                objects_1face.append(obj_rec)
            elif declared_sides == 2:
                objects_2face.append(obj_rec)
            elif declared_sides == 3:
                objects_3face.append(obj_rec)
            else:
                objects_4plus.append(obj_rec)

    return {
        "inventory": inventory,
        "faces_domestic_linear": faces_dom_linear,
        "faces_external_linear": faces_ext_linear,
        "objects_domestic_intact": objects_dom_intact,
        "objects_1face": objects_1face,
        "objects_2face": objects_2face,
        "objects_3face": objects_3face,
        "objects_4plus": objects_4plus,
        "excluded_nonlinear_domestic_intact": excluded_nonlinear_dom_intact,
        "excluded_nonlinear_external_intact": excluded_nonlinear_ext_intact,
        "truncated_multiface_objects_count": truncated_multiface_count,
        "sides_mismatch_raw_count": sides_mismatch_raw_count,
    }


def load_m77_clean() -> dict[str, Any]:
    """Load M77 grouped by obj_id BEFORE filtering, separating .0, .1/.2 multiline, and .10/.20/.30 faces (Fix 4)."""
    df = pd.read_csv(RAW_M77, dtype=str, keep_default_na=False, encoding="utf-8")
    by_obj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for _, row in df.iterrows():
        ins_id = str(row["inscription_id"]).strip()
        if "." in ins_id:
            obj_id, suffix = ins_id.split(".", 1)
        else:
            obj_id, suffix = ins_id, "0"

        raw_toks = [t for t in str(row["sign_sequence"]).strip().split() if t]
        has_msg0 = "MSg0" in raw_toks
        is_damaged = str(row["damaged"]).strip() == "True"
        seq = tuple(f"M77:{int(t[3:]):03d}" for t in raw_toks if t != "MSg0" and t.startswith("MSg"))
        is_intact = (not is_damaged) and (not has_msg0) and (len(seq) > 0)
        is_external = bool(re.match(r"^(98|99)\d+", obj_id))
        uncert_str = str(row.get("mean_uncertainty", "0.0")).strip()
        uncert = float(uncert_str) if uncert_str else 0.0

        by_obj[obj_id].append(
            {
                "id": ins_id,
                "obj_id": obj_id,
                "suffix": suffix,
                "is_external": is_external,
                "is_damaged": is_damaged,
                "has_msg0": has_msg0,
                "is_intact": is_intact,
                "seq": seq,
                "mean_uncertainty": uncert,
            }
        )

    single_face_0: list[dict[str, Any]] = []
    multiline_1side: list[dict[str, Any]] = []
    tablets_2face: list[dict[str, Any]] = []
    prisms_3side: list[dict[str, Any]] = []
    multi_4plus: list[dict[str, Any]] = []
    external_intact: list[dict[str, Any]] = []
    counts: collections.Counter[str] = collections.Counter()

    for oid in sorted(by_obj.keys(), key=_obj_sort_key):
        flist = sorted(by_obj[oid], key=lambda x: _face_sort_key(x["suffix"], x["id"]))
        suffixes = {f["suffix"] for f in flist}
        is_ext = any(f["is_external"] for f in flist)

        if is_ext:
            counts["external_objs"] += 1
            for f in flist:
                if f["is_intact"]:
                    external_intact.append(f)
            continue

        if suffixes == {"0"} and len(flist) == 1:
            f0 = flist[0]
            if f0["is_intact"]:
                single_face_0.append(f0)
                counts["single_face_0_intact"] += 1
            else:
                counts["single_face_0_damaged"] += 1
            continue

        if suffixes <= {"1", "2", "3"}:
            counts["multiline_1side_objs"] += 1
            if all(f["is_intact"] for f in flist):
                multiline_1side.append(
                    {
                        "obj_id": oid,
                        "faces": flist,
                        "face_seqs": tuple(f["seq"] for f in flist),
                    }
                )
                counts["multiline_1side_intact_objs"] += 1
            continue

        if all(f["suffix"].isdigit() and int(f["suffix"]) >= 10 and int(f["suffix"]) % 10 == 0 for f in flist):
            if len(flist) == 1:
                if flist[0]["is_intact"]:
                    counts["single_dot10_intact"] += 1
                else:
                    counts["multiface_damaged_objs"] += 1
            elif all(f["is_intact"] for f in flist):
                obj_rec = {
                    "obj_id": oid,
                    "sides": len(flist),
                    "faces": flist,
                    "face_seqs": tuple(f["seq"] for f in flist),
                    "max_uncertainty": max(f["mean_uncertainty"] for f in flist),
                }
                if len(flist) == 2:
                    tablets_2face.append(obj_rec)
                    counts["tablets_2face_intact"] += 1
                elif len(flist) == 3:
                    prisms_3side.append(obj_rec)
                    counts["prisms_3side_intact"] += 1
                else:
                    multi_4plus.append(obj_rec)
                    counts["multi_4plus_intact"] += 1
            else:
                counts["multiface_damaged_objs"] += 1
            continue

        counts["mixed_or_subface_multiface_objs"] += 1

    return {
        "single_face_0": single_face_0,
        "multiline_1side": multiline_1side,
        "tablets_2face": tablets_2face,
        "prisms_3side": prisms_3side,
        "multi_4plus": multi_4plus,
        "external_intact": external_intact,
        "counts": dict(counts),
    }


def dedup_records_global(records: list[dict[str, Any]], seq_key: str = "seq") -> list[dict[str, Any]]:
    """Deterministic global exact-sequence deduplication (zero cross-site or subtype leaks)."""
    sorted_recs = sorted(records, key=lambda r: _face_sort_key(str(r.get("id", "")), str(r.get("id", ""))))
    seen: set[tuple[str, ...]] = set()
    out: list[dict[str, Any]] = []
    for r in sorted_recs:
        seq = tuple(r[seq_key])
        if seq not in seen:
            seen.add(seq)
            out.append(r)
    return out


def dedup_objects_global(objects: list[dict[str, Any]], seqs_key: str = "face_seqs") -> list[dict[str, Any]]:
    """Deterministic global exact unordered-face-multiset deduplication for multi-face objects."""
    sorted_objs = sorted(objects, key=lambda o: _obj_sort_key(str(o.get("obj_id", ""))))
    seen: set[tuple[tuple[str, ...], ...]] = set()
    out: list[dict[str, Any]] = []
    for o in sorted_objs:
        key = tuple(sorted(tuple(s) for s in o[seqs_key]))
        if key not in seen:
            seen.add(key)
            out.append(o)
    return out


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and guard against NaN/Inf in JSON exports."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    raw_q = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_idx]
        q_adj = min(running_min, p * m / (rank_idx + 1))
        running_min = q_adj
        raw_q[orig_idx] = min(1.0, max(0.0, q_adj))
    return raw_q


def p_perm_ge(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """One-sided permutation p-value P(null >= obs) with +1 smoothing."""
    arr = np.asarray(null_vals, dtype=np.float64)
    return float((np.sum(arr >= obs) + 1) / (len(arr) + 1))


def p_perm_le(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """One-sided permutation p-value P(null <= obs) with +1 smoothing."""
    arr = np.asarray(null_vals, dtype=np.float64)
    return float((np.sum(arr <= obs) + 1) / (len(arr) + 1))


def p_perm_two_sided(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """Two-sided permutation p-value centered on null mean with +1 smoothing."""
    arr = np.asarray(null_vals, dtype=np.float64)
    mu = float(np.mean(arr))
    return float((np.sum(np.abs(arr - mu) >= abs(obs - mu)) + 1) / (len(arr) + 1))


def z_score(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """Standardized z-score relative to null distribution."""
    arr = np.asarray(null_vals, dtype=np.float64)
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return 0.0
    return float((obs - float(np.mean(arr))) / sd)


def build_lm_counts(seqs: list[tuple[str, ...] | list[str]]) -> dict[str, Any]:
    """Build exact unigram, bigram, and trigram counts with <START> and <END>."""
    uni: collections.Counter[str] = collections.Counter()
    bg: collections.Counter[tuple[str, str]] = collections.Counter()
    bg_ctx: collections.Counter[str] = collections.Counter()
    tg: collections.Counter[tuple[str, str, str]] = collections.Counter()
    tg_ctx: collections.Counter[tuple[str, str]] = collections.Counter()
    vocab: set[str] = set()

    for s in seqs:
        sl = list(s)
        for w in sl:
            uni[w] += 1
            vocab.add(w)
        uni["<END>"] += 1

        bg_seq = ["<START>"] + sl + ["<END>"]
        for a, b in zip(bg_seq, bg_seq[1:]):
            bg[(a, b)] += 1
            bg_ctx[a] += 1

        tg_seq = ["<START>", "<START>"] + sl + ["<END>"]
        for a, b, c in zip(tg_seq, tg_seq[1:], tg_seq[2:]):
            tg[(a, b, c)] += 1
            tg_ctx[(a, b)] += 1

    vocab.add("<END>")
    vocab.add("<UNK>")
    return {
        "uni": uni,
        "n1": sum(uni.values()),
        "bg": bg,
        "bg_ctx": bg_ctx,
        "tg": tg,
        "tg_ctx": tg_ctx,
        "vocab": vocab,
        "vocab_size": len(vocab),
    }


def score_sequence(
    seq: tuple[str, ...] | list[str],
    counts: dict[str, Any],
    is_loo: bool = False,
    alpha: float = 0.1,
) -> dict[str, float]:
    """Compute bigram (internal & boundary) and interpolated trigram surprisals in bits."""
    sl = list(seq)
    uni = counts["uni"]
    n1 = counts["n1"]
    bg = counts["bg"]
    bg_ctx = counts["bg_ctx"]
    tg = counts["tg"]
    tg_ctx = counts["tg_ctx"]
    V = counts["vocab_size"]

    seq_uni = collections.Counter(sl + ["<END>"]) if is_loo else collections.Counter()
    seq_bg = (
        collections.Counter(zip(["<START>"] + sl, sl + ["<END>"]))
        if is_loo
        else collections.Counter()
    )
    seq_bg_ctx = collections.Counter(["<START>"] + sl) if is_loo else collections.Counter()
    tg_full = ["<START>", "<START>"] + sl + ["<END>"]
    seq_tg = (
        collections.Counter(zip(tg_full, tg_full[1:], tg_full[2:]))
        if is_loo
        else collections.Counter()
    )
    seq_tg_ctx = (
        collections.Counter(zip(tg_full[:-1], tg_full[1:]))
        if is_loo
        else collections.Counter()
    )

    def p1(w: str) -> float:
        c = uni[w] - (seq_uni[w] if is_loo else 0)
        tot = n1 - ((len(sl) + 1) if is_loo else 0)
        return (max(0, c) + alpha) / (max(1, tot) + alpha * V)

    def p2(a: str, b: str) -> float:
        c = bg[(a, b)] - (seq_bg[(a, b)] if is_loo else 0)
        ctx = bg_ctx[a] - (seq_bg_ctx[a] if is_loo else 0)
        if ctx <= 0:
            return p1(b)
        return (max(0, c) + alpha) / (ctx + alpha * V)

    def p3(a: str, b: str, c: str) -> float:
        c3 = tg[(a, b, c)] - (seq_tg[(a, b, c)] if is_loo else 0)
        ctx3 = tg_ctx[(a, b)] - (seq_tg_ctx[(a, b)] if is_loo else 0)
        prob3 = (max(0, c3) + alpha) / (ctx3 + alpha * V) if ctx3 > 0 else p2(b, c)
        return 0.7 * prob3 + 0.25 * p2(b, c) + 0.05 * p1(c)

    bg_int_surps = [-math.log2(p2(a, b)) for a, b in zip(sl, sl[1:])]
    bg_bnd_surps = [-math.log2(p2(a, b)) for a, b in zip(["<START>"] + sl, sl + ["<END>"])]
    tg_surps = [-math.log2(p3(a, b, c)) for a, b, c in zip(tg_full, tg_full[1:], tg_full[2:])]

    return {
        "bigram_surprisal_internal_bits": float(sum(bg_int_surps) / len(bg_int_surps))
        if bg_int_surps
        else 0.0,
        "bigram_surprisal_boundary_bits": float(sum(bg_bnd_surps) / len(bg_bnd_surps)),
        "trigram_surprisal_bits": float(sum(tg_surps) / len(tg_surps)),
    }


def stratified_permutation_test(
    target_by_len: dict[int, list[float]],
    control_by_len: dict[int, list[float]],
    rng: np.random.Generator,
    n_perm: int = 2000,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Vectorized length-stratified Monte Carlo permutation test comparing target vs control."""
    strata = sorted(set(target_by_len.keys()) & set(control_by_len.keys()))
    target_vals: list[float] = []
    control_vals: list[float] = []
    pooled_strata: list[tuple[int, np.ndarray]] = []

    for length in strata:
        t_list = target_by_len.get(length, [])
        c_list = control_by_len.get(length, [])
        if not t_list or not c_list:
            continue
        target_vals.extend(t_list)
        control_vals.extend(c_list)
        pooled = np.array(t_list + c_list, dtype=np.float64)
        pooled_strata.append((len(t_list), pooled))

    n_t_tot = len(target_vals)
    n_c_tot = len(control_vals)
    if n_t_tot == 0 or n_c_tot == 0:
        return {
            "n_target": n_t_tot,
            "n_control": n_c_tot,
            "obs_target_mean": 0.0,
            "obs_control_mean": 0.0,
            "obs_diff": 0.0,
            "null_diff_mean": 0.0,
            "null_diff_sd": 0.0,
            "z_score": 0.0,
            "p_perm": 1.0,
        }

    obs_target = float(np.mean(target_vals))
    obs_control = float(np.mean(control_vals))
    obs_diff = obs_target - obs_control
    total_sum = float(sum(np.sum(p) for _, p in pooled_strata))
    null_t_sums = np.zeros(n_perm, dtype=np.float64)

    for k, pooled in pooled_strata:
        n_pool = len(pooled)
        rand_keys = rng.random((n_perm, n_pool))
        idx = np.argpartition(rand_keys, k - 1, axis=1)[:, :k]
        null_t_sums += np.sum(pooled[idx], axis=1)

    null_diffs = (null_t_sums / n_t_tot) - ((total_sum - null_t_sums) / n_c_tot)

    if alternative == "greater":
        p_val = p_perm_ge(obs_diff, null_diffs)
    elif alternative == "less":
        p_val = p_perm_le(obs_diff, null_diffs)
    else:
        p_val = p_perm_two_sided(obs_diff, null_diffs)

    return {
        "n_target": n_t_tot,
        "n_control": n_c_tot,
        "obs_target_mean": obs_target,
        "obs_control_mean": obs_control,
        "obs_diff": obs_diff,
        "null_diff_mean": float(np.mean(null_diffs)),
        "null_diff_sd": float(np.std(null_diffs)),
        "z_score": z_score(obs_diff, null_diffs),
        "p_perm": p_val,
    }


def run_unit_tests() -> None:
    """Verify core clean-corpus invariants when raw upstream CSVs are staged."""
    signlist = load_signlist()
    raw = load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=True)
    assert all(not f["is_nonlinear"] for f in raw["faces_domestic_linear"]), (
        "Non-linear face leaked into linear corpus"
    )
    assert all(f["is_intact_linear"] for f in raw["faces_domestic_linear"]), (
        "Non-intact face leaked into faces_domestic_linear"
    )
    assert len(raw["excluded_nonlinear_domestic_intact"]) == 22, (
        f"Expected 22 excluded non-linear domestic intact rows, got {len(raw['excluded_nonlinear_domestic_intact'])}"
    )

    seal_s = dedup_records_global(
        [f for f in raw["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
    )
    assert len(seal_s) == len({tuple(r["seq"]) for r in seal_s}), "Global dedup failed uniqueness"
    seal_s_ge2 = [r for r in seal_s if len(r["seq"]) >= 2]
    term_740 = sum(1 for r in seal_s_ge2 if r["seq"][-1] == "ICIT:740") / len(seal_s_ge2)
    init_740 = sum(1 for r in seal_s_ge2 if r["seq"][0] == "ICIT:740") / len(seal_s_ge2)
    assert term_740 > 0.30 and term_740 > 10.0 * init_740, (
        f"Unexpected ICIT R->L orientation rates: term_740={term_740:.3f}, init_740={init_740:.3f}"
    )

    m77 = load_m77_clean()
    assert len(m77["single_face_0"]) > 1000, "Expected >1,000 intact M77 single-face .0 records"
    assert all(r["is_intact"] and not r["has_msg0"] for r in m77["single_face_0"]), (
        "Damaged or MSg0 record leaked into M77 single_face_0"
    )
