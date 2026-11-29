"""Experiment 7: Internal Rosetta Bipartite Graph & Cross-Face Tablet-Seal Bridge.

Mandatory Protocol (per GEMINI.md & Phase 5 Protocol):
- Zero prose decipherment, zero phonetic readings, etymologies, or translations.
  (Ignore `sanskrit` and `translation` columns in ICIT CSV.)
- Strict sign-system prefix isolation: every sign token in code, JSON, and Markdown
  retains its explicit catalog prefix (`ICIT:`, `HYB:`, `M77:`, `Parpola:`).
- Dual-Level Accounting: report BOTH Full Corpus AND Strict Exact-Text Deduplicated
  Corpus for every structural test:
  * ICIT/HYB object-level dedup: collapse identical (type, site, tuple(sorted(face_seqs)), symbol) to 1 copy.
  * ICIT/HYB face-level dedup: collapse identical (type, site, seq) to 1 copy.
  * M77 multi-face object dedup: collapse tuple(sorted(face_seqs)) to 1 copy.
  * M77 single-face object dedup: collapse tuple(seq) to 1 copy.
- Fixed seed = 20261207, n_perm = 2,000 Monte Carlo permutations, Benjamini-Hochberg FDR (q_BH <= 0.01).
- Honest reporting of FALSIFIED / NULL or CONFOUNDED outcomes whenever tests fail q_BH <= 0.01.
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
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import exp05_ventris_site_paradigms_and_strokes as exp05  # noqa: E402

RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
SIGNLIST_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
OUT_JSON = ROOT / "reports" / "exp07_internal_rosetta_bipartite_graph.json"
OUT_MD = ROOT / "reports" / "exp07_internal_rosetta_bipartite_graph.md"

SEED = 20261207
N_PERM = 2000
Q_FDR = 0.01

TABLET_TYPES = ("TAB:C", "TAB:I", "TAB:B")
ICIT_FULL_STROKES = {
    "ICIT:031", "ICIT:032", "ICIT:033", "ICIT:034",
    "ICIT:044", "ICIT:045", "ICIT:046",
}
M77_FULL_STROKES = {f"M77:{i:03d}" for i in range(86, 96)}


def parse_symbol(raw_sym: str) -> str | None:
    """Normalize ICIT symbol column; 'None', '-', '' represent absent iconography."""
    s = raw_sym.strip()
    if s in ("", "-", "None"):
        return None
    return s


def face_sort_key(face_id: str, full_id: str) -> tuple[int, str]:
    """Deterministic sort key for face IDs within an object."""
    return (int(face_id) if face_id.isdigit() else 999999, full_id)


def concord_sequence(seq: tuple[str, ...] | list[str], signlist: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach unambiguous/candidate M77 and HYB concordances to an ICIT/HYB sign sequence."""
    out: list[dict[str, Any]] = []
    for tok in seq:
        c = exp05.resolve_m77_concordance(tok, signlist)
        out.append({
            "sign_id": tok,
            "hyb_id": c["hyb_id"],
            "m77_unambiguous": c["m77_unambiguous"],
            "m77_candidates": c["m77_candidates"],
            "m77_display": c["m77_display"],
        })
    return out


def format_seq_str(seq: tuple[str, ...] | list[str]) -> str:
    """Format prefixed sign sequence cleanly for display/Markdown."""
    return " ".join(seq)


def load_exp07_corpora(signlist: dict[str, Any]) -> dict[str, Any]:
    """Load intact domestic ICIT/HYB and undamaged non-external M77 faces and grouped objects."""
    icit_to_hyb: dict[str, str] = signlist["icit_to_hyb"]
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False, encoding="utf-8")

    icit_faces: list[dict[str, Any]] = []
    hyb_faces: list[dict[str, Any]] = []
    icit_excl = collections.Counter()

    for _, row in icit_df.iterrows():
        site = row["site"]
        region = row["region"]
        if site in exp05.EXTERNAL_ICIT_SITES or region == "Other":
            icit_excl["external_or_unknown_site"] += 1
            continue
        if row["complete"] != "Y":
            icit_excl["incomplete_not_Y"] += 1
            continue
        txt = row["text"]
        if "/" in txt or re.search(r"000|999|\[|\]", txt):
            icit_excl["damaged_or_multiline_markers"] += 1
            continue
        digits = list(reversed(re.findall(r"\d+", txt)))
        if not digits:
            icit_excl["empty_text"] += 1
            continue

        icit_seq = tuple(f"ICIT:{d.zfill(3)}" for d in digits)
        hyb_seq = tuple(icit_to_hyb.get(tok, f"HYB:{tok.split(':')[1]}") for tok in icit_seq)
        full_id = row["id"]
        obj_id = full_id.split(".")[0]
        face_id = full_id.split(".")[1] if "." in full_id else "0"
        sym = parse_symbol(row["symbol"])

        base = {
            "id": full_id,
            "obj_id": obj_id,
            "face_id": face_id,
            "site": site,
            "region": region,
            "type": row["type"],
            "sides": row["sides"],
            "symbol": sym,
        }
        icit_faces.append({**base, "seq": icit_seq})
        hyb_faces.append({**base, "seq": hyb_seq})

    def group_icit_objects(faces: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_obj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for f in faces:
            by_obj[f["obj_id"]].append(f)
        objs: list[dict[str, Any]] = []
        for oid in sorted(by_obj.keys(), key=lambda x: (int(x) if x.isdigit() else 9999999, x)):
            flist = sorted(by_obj[oid], key=lambda f: face_sort_key(f["face_id"], f["id"]))
            syms = [f["symbol"] for f in flist if f["symbol"] is not None]
            obj_sym = syms[0] if syms else None
            objs.append({
                "obj_id": oid,
                "type": flist[0]["type"],
                "site": flist[0]["site"],
                "region": flist[0]["region"],
                "symbol": obj_sym,
                "faces": flist,
                "face_seqs": tuple(f["seq"] for f in flist),
            })
        return objs

    icit_objs = group_icit_objects(icit_faces)
    hyb_objs = group_icit_objects(hyb_faces)

    # M77 loading
    m77_df = pd.read_csv(RAW_M77, dtype=str, keep_default_na=False, encoding="utf-8")
    m77_faces: list[dict[str, Any]] = []
    m77_excl = collections.Counter()

    for _, row in m77_df.iterrows():
        ins_id = row["inscription_id"]
        if re.match(r"^(98|99)\d+", ins_id):
            m77_excl["external_98xx_99xx"] += 1
            continue
        if row["damaged"] == "True":
            m77_excl["damaged_flag"] += 1
            continue
        raw_toks = row["sign_sequence"].split()
        if not raw_toks:
            m77_excl["empty"] += 1
            continue
        if "MSg0" in raw_toks:
            m77_excl["contains_MSg0"] += 1
            continue
        seq = tuple(f"M77:{t[3:].zfill(3)}" for t in raw_toks)
        obj_id = ins_id.split(".")[0]
        face_id = ins_id.split(".")[1] if "." in ins_id else "0"
        m77_faces.append({
            "id": ins_id,
            "obj_id": obj_id,
            "face_id": face_id,
            "seq": seq,
        })

    by_m77_obj: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for f in m77_faces:
        by_m77_obj[f["obj_id"]].append(f)
    m77_objs: list[dict[str, Any]] = []
    for oid in sorted(by_m77_obj.keys(), key=lambda x: (int(x) if x.isdigit() else 9999999, x)):
        flist = sorted(by_m77_obj[oid], key=lambda f: face_sort_key(f["face_id"], f["id"]))
        m77_objs.append({
            "obj_id": oid,
            "faces": flist,
            "face_seqs": tuple(f["seq"] for f in flist),
        })

    return {
        "icit_faces": icit_faces,
        "icit_objs": icit_objs,
        "hyb_faces": hyb_faces,
        "hyb_objs": hyb_objs,
        "icit_excluded": dict(icit_excl),
        "m77_faces": m77_faces,
        "m77_objs": m77_objs,
        "m77_excluded": dict(m77_excl),
    }


def dedup_icit_objects(objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse identical (type, site, tuple(sorted(face_seqs)), symbol) to 1 copy."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for obj in objs:
        key = (obj["type"], obj["site"], tuple(sorted(obj["face_seqs"])), obj["symbol"])
        if key in seen:
            continue
        seen.add(key)
        out.append(obj)
    return out


def dedup_icit_faces(faces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse identical (type, site, seq) to 1 copy."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for f in faces:
        key = (f["type"], f["site"], f["seq"])
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def dedup_m77_objects(objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse M77 multi-face objects by tuple(sorted(face_seqs)) and single-face by tuple(seq)."""
    seen_multi: set[tuple[tuple[str, ...], ...]] = set()
    seen_single: set[tuple[str, ...]] = set()
    out: list[dict[str, Any]] = []
    for obj in objs:
        if len(obj["faces"]) >= 2:
            k = tuple(sorted(obj["face_seqs"]))
            if k in seen_multi:
                continue
            seen_multi.add(k)
        else:
            k1 = obj["face_seqs"][0]
            if k1 in seen_single:
                continue
            seen_single.add(k1)
        out.append(obj)
    return out


# ---------------------------------------------------------------------------
# Shared Information-Theoretic Helpers
# ---------------------------------------------------------------------------

def conditional_entropy_reduction(pairs: list[tuple[Any, Any]]) -> dict[str, float]:
    """Compute H(Y), H(Y|X), and I(X;Y) = H(Y) - H(Y|X) in bits from (X, Y) pairs."""
    n = len(pairs)
    if n == 0:
        return {"h_y": 0.0, "h_y_given_x": 0.0, "mi_bits": 0.0, "nmi": 0.0}
    x_counts: dict[Any, int] = collections.Counter()
    y_counts: dict[Any, int] = collections.Counter()
    xy_by_x: dict[Any, collections.Counter] = collections.defaultdict(collections.Counter)
    for x, y in pairs:
        x_counts[x] += 1
        y_counts[y] += 1
        xy_by_x[x][y] += 1

    h_x = exp05.shannon_entropy_bits(x_counts)
    h_y = exp05.shannon_entropy_bits(y_counts)
    h_y_given_x = 0.0
    for x, cnt_x in x_counts.items():
        h_y_given_x += (cnt_x / n) * exp05.shannon_entropy_bits(xy_by_x[x])
    mi = max(0.0, h_y - h_y_given_x)
    denom = min(h_x, h_y)
    nmi = (mi / denom) if denom > 0 else 0.0
    return {
        "h_y": float(h_y),
        "h_y_given_x": float(h_y_given_x),
        "mi_bits": float(mi),
        "nmi": float(nmi),
    }


def bridged_icon_rev_metrics(
    t_icons: dict[tuple[str, ...], collections.Counter],
    t_revs: dict[tuple[str, ...], collections.Counter],
    tri_texts: list[tuple[str, ...]],
) -> dict[str, float]:
    """Compute bridged Icon <-> Reverse_Sign MI and Purity across shared triangulated obverses T."""
    if not tri_texts:
        return {
            "bridged_mi_bits": 0.0,
            "bridged_nmi": 0.0,
            "purity_icon_given_rev": 0.0,
            "purity_rev_given_icon": 0.0,
        }
    joint: dict[tuple[str, tuple[str, ...]], float] = collections.defaultdict(float)
    p_icon: dict[str, float] = collections.defaultdict(float)
    p_rev: dict[tuple[str, ...], float] = collections.defaultdict(float)

    w_t = 1.0 / len(tri_texts)
    for t in tri_texts:
        ic_cnts = t_icons[t]
        rv_cnts = t_revs[t]
        tot_ic = sum(ic_cnts.values())
        tot_rv = sum(rv_cnts.values())
        if tot_ic == 0 or tot_rv == 0:
            continue
        for ic, c_ic in ic_cnts.items():
            pi = c_ic / tot_ic
            p_icon[ic] += w_t * pi
            for rv, c_rv in rv_cnts.items():
                pr = c_rv / tot_rv
                w_pair = w_t * pi * pr
                joint[(ic, rv)] += w_pair
        for rv, c_rv in rv_cnts.items():
            p_rev[rv] += w_t * (c_rv / tot_rv)

    tot_mass = sum(joint.values())
    if tot_mass <= 0:
        return {
            "bridged_mi_bits": 0.0,
            "bridged_nmi": 0.0,
            "purity_icon_given_rev": 0.0,
            "purity_rev_given_icon": 0.0,
        }

    mi = 0.0
    for (ic, rv), p_xy in joint.items():
        if p_xy > 0:
            mi += p_xy * math.log2(p_xy / (p_icon[ic] * p_rev[rv]))
    mi = max(0.0, mi)

    h_ic = -sum(p * math.log2(p) for p in p_icon.values() if p > 0)
    h_rv = -sum(p * math.log2(p) for p in p_rev.values() if p > 0)
    denom = min(h_ic, h_rv)
    nmi = (mi / denom) if denom > 0 else 0.0

    # Purity(Icon | Rev) = sum_r max_icon P(icon, r)
    max_by_rev: dict[tuple[str, ...], float] = collections.defaultdict(float)
    max_by_icon: dict[str, float] = collections.defaultdict(float)
    for (ic, rv), p_xy in joint.items():
        if p_xy > max_by_rev[rv]:
            max_by_rev[rv] = p_xy
        if p_xy > max_by_icon[ic]:
            max_by_icon[ic] = p_xy

    return {
        "bridged_mi_bits": float(mi),
        "bridged_nmi": float(nmi),
        "purity_icon_given_rev": float(sum(max_by_rev.values())),
        "purity_rev_given_icon": float(sum(max_by_icon.values())),
    }


# ---------------------------------------------------------------------------
# Test 7A: Cross-Face Semantic Triangulation
# ---------------------------------------------------------------------------

def evaluate_7a_triangulation(objs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute triangulation sets and information metrics for a list of objects."""
    t_icons: dict[tuple[str, ...], collections.Counter] = collections.defaultdict(collections.Counter)
    t_revs: dict[tuple[str, ...], collections.Counter] = collections.defaultdict(collections.Counter)
    t_icon_objs: dict[tuple[str, ...], list[str]] = collections.defaultdict(list)
    t_rev_objs: dict[tuple[str, ...], list[str]] = collections.defaultdict(list)

    icon_pairs: list[tuple[tuple[str, ...], str]] = []
    rev_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    for obj in objs:
        oid = obj["obj_id"]
        sym = obj["symbol"]
        seqs = obj["face_seqs"]
        if sym is not None:
            for s in seqs:
                t_icons[s][sym] += 1
                t_icon_objs[s].append(oid)
                icon_pairs.append((s, sym))
        if len(seqs) >= 2:
            for i, s1 in enumerate(seqs):
                for j, s2 in enumerate(seqs):
                    if i != j:
                        t_revs[s1][s2] += 1
                        t_rev_objs[s1].append(oid)
                        rev_pairs.append((s1, s2))

    tri_all = sorted(set(t_icons.keys()) & set(t_revs.keys()))
    tri_len1 = [t for t in tri_all if any(len(r) == 1 for r in t_revs[t])]
    tri_len1_distinct = [t for t in tri_all if any(len(r) == 1 and r != t for r in t_revs[t])]
    tri_len2 = [t for t in tri_all if any(len(r) <= 2 for r in t_revs[t])]

    ent_rev = conditional_entropy_reduction(rev_pairs)
    ent_icon = conditional_entropy_reduction(icon_pairs)
    bridged = bridged_icon_rev_metrics(t_icons, t_revs, tri_all)

    return {
        "t_icons": t_icons,
        "t_revs": t_revs,
        "t_icon_objs": t_icon_objs,
        "t_rev_objs": t_rev_objs,
        "tri_all": tri_all,
        "tri_len1": tri_len1,
        "tri_len1_distinct": tri_len1_distinct,
        "tri_len2": tri_len2,
        "n_tri_all": len(tri_all),
        "n_tri_len1": len(tri_len1),
        "n_tri_len1_distinct": len(tri_len1_distinct),
        "n_tri_len2": len(tri_len2),
        "n_rev_pairs": len(rev_pairs),
        "n_icon_pairs": len(icon_pairs),
        "rev_entropy_reduction_bits": ent_rev["mi_bits"],
        "h_rev_bits": ent_rev["h_y"],
        "h_rev_given_t_bits": ent_rev["h_y_given_x"],
        "icon_entropy_reduction_bits": ent_icon["mi_bits"],
        "h_icon_bits": ent_icon["h_y"],
        "h_icon_given_t_bits": ent_icon["h_y_given_x"],
        "bridged_mi_bits": bridged["bridged_mi_bits"],
        "bridged_nmi": bridged["bridged_nmi"],
        "purity_icon_given_rev": bridged["purity_icon_given_rev"],
        "purity_rev_given_icon": bridged["purity_rev_given_icon"],
    }


def build_7a_triangulation_table(
    full_eval: dict[str, Any],
    dedup_eval: dict[str, Any],
    signlist: dict[str, Any],
    other_inv_map: dict[tuple[str, ...], list[str]],
) -> list[dict[str, Any]]:
    """Build complete verified triangulation table merging Full and Dedup counts + M77 concordances."""
    rows: list[dict[str, Any]] = []
    for t in full_eval["tri_all"]:
        icons_full = dict(sorted(full_eval["t_icons"][t].items(), key=lambda x: (-x[1], x[0])))
        icons_dedup = dict(sorted(dedup_eval["t_icons"][t].items(), key=lambda x: (-x[1], x[0])))
        revs_full = full_eval["t_revs"][t]
        revs_dedup = dedup_eval["t_revs"][t]

        rev_entries = []
        for r, cnt_f in sorted(revs_full.items(), key=lambda x: (len(x[0]), -x[1], x[0])):
            rev_entries.append({
                "reverse_seq": list(r),
                "reverse_seq_str": format_seq_str(r),
                "len_r": len(r),
                "is_self_identical": bool(r == t),
                "full_count": int(cnt_f),
                "dedup_count": int(revs_dedup.get(r, 0)),
                "m77_concordances": concord_sequence(r, signlist),
            })

        min_len_r = min(len(r) for r in revs_full.keys())
        has_distinct_len1 = any(len(r) == 1 and r != t for r in revs_full.keys())
        rows.append({
            "obverse_seq": list(t),
            "obverse_seq_str": format_seq_str(t),
            "obverse_len": len(t),
            "obverse_m77_concordances": concord_sequence(t, signlist),
            "mapped_other_inventory_seqs": other_inv_map.get(t, []),
            "min_reverse_len": min_len_r,
            "has_len1_reverse": min_len_r == 1,
            "has_distinct_len1_reverse": has_distinct_len1,
            "has_len_le2_reverse": min_len_r <= 2,
            "icons_full": icons_full,
            "icons_dedup": icons_dedup,
            "total_icon_links_full": int(sum(icons_full.values())),
            "total_icon_links_dedup": int(sum(icons_dedup.values())),
            "total_rev_links_full": int(sum(revs_full.values())),
            "total_rev_links_dedup": int(sum(revs_dedup.values())),
            "icon_object_ids": sorted(set(full_eval["t_icon_objs"][t])),
            "rev_object_ids": sorted(set(full_eval["t_rev_objs"][t])),
            "reverse_entries": rev_entries,
        })

    rows.sort(
        key=lambda r: (
            not r["has_distinct_len1_reverse"],
            not r["has_len1_reverse"],
            r["min_reverse_len"],
            -(r["total_icon_links_full"] + r["total_rev_links_full"]),
            r["obverse_seq_str"],
        )
    )
    return rows


def conditional_entropy_reduction_int(pairs: list[tuple[int, int]]) -> float:
    """Fast integer-keyed I(X; Y) = H(Y) - H(Y|X) in bits."""
    n = len(pairs)
    if n == 0:
        return 0.0
    x_counts: dict[int, int] = {}
    y_counts: dict[int, int] = {}
    xy_by_x: dict[int, dict[int, int]] = {}
    for x, y in pairs:
        x_counts[x] = x_counts.get(x, 0) + 1
        y_counts[y] = y_counts.get(y, 0) + 1
        sub = xy_by_x.get(x)
        if sub is None:
            xy_by_x[x] = {y: 1}
        else:
            sub[y] = sub.get(y, 0) + 1
    inv_n = 1.0 / n
    h_y = 0.0
    for c in y_counts.values():
        p = c * inv_n
        h_y -= p * math.log2(p)
    h_y_given_x = 0.0
    for x, cx in x_counts.items():
        sub = xy_by_x[x]
        if len(sub) <= 1:
            continue
        inv_cx = 1.0 / cx
        hx = 0.0
        for cy in sub.values():
            p = cy * inv_cx
            hx -= p * math.log2(p)
        h_y_given_x += (cx * inv_n) * hx
    return max(0.0, h_y - h_y_given_x)


def bridged_icon_rev_metrics_int(
    t_icons: dict[int, dict[int, int]],
    t_revs: dict[int, dict[int, int]],
    tri_texts: list[int],
) -> tuple[float, float]:
    """Fast integer-keyed bridged (MI_bits, Purity_Icon_given_Rev)."""
    n_tri = len(tri_texts)
    if n_tri == 0:
        return 0.0, 0.0
    joint: dict[tuple[int, int], float] = {}
    p_icon: dict[int, float] = {}
    p_rev: dict[int, float] = {}
    w_t = 1.0 / n_tri
    for t in tri_texts:
        ic_cnts = t_icons[t]
        rv_cnts = t_revs[t]
        tot_ic = sum(ic_cnts.values())
        tot_rv = sum(rv_cnts.values())
        if tot_ic == 0 or tot_rv == 0:
            continue
        inv_ic = 1.0 / tot_ic
        inv_rv = 1.0 / tot_rv
        for rv, c_rv in rv_cnts.items():
            p_rev[rv] = p_rev.get(rv, 0.0) + w_t * (c_rv * inv_rv)
        for ic, c_ic in ic_cnts.items():
            pi = c_ic * inv_ic
            p_icon[ic] = p_icon.get(ic, 0.0) + w_t * pi
            w_pi = w_t * pi
            for rv, c_rv in rv_cnts.items():
                key = (ic, rv)
                joint[key] = joint.get(key, 0.0) + w_pi * (c_rv * inv_rv)
    if not joint:
        return 0.0, 0.0
    mi = 0.0
    max_by_rev: dict[int, float] = {}
    for (ic, rv), p_xy in joint.items():
        if p_xy > 0.0:
            mi += p_xy * math.log2(p_xy / (p_icon[ic] * p_rev[rv]))
            if p_xy > max_by_rev.get(rv, 0.0):
                max_by_rev[rv] = p_xy
    return max(0.0, mi), float(sum(max_by_rev.values()))


def run_7a_domain(
    objs: list[dict[str, Any]],
    domain_name: str,
    inv_name: str,
    level_name: str,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Test 7A observation + 2,000 within-class icon & cross-face permutations."""
    obs = evaluate_7a_triangulation(objs)

    # Integer-encode sequences and icons for fast permutation tallying
    seq_to_id: dict[tuple[str, ...], int] = {}
    seq_lens: list[int] = []
    sym_to_id: dict[str, int] = {}

    base_syms: list[int] = []
    base_seqs: list[tuple[int, ...]] = []
    by_type_icon_objs: dict[str, list[int]] = collections.defaultdict(list)
    by_type_multi_objs: dict[str, list[int]] = collections.defaultdict(list)

    for idx, obj in enumerate(objs):
        t = obj["type"]
        sym = obj["symbol"]
        if sym is None:
            base_syms.append(-1)
        else:
            if sym not in sym_to_id:
                sym_to_id[sym] = len(sym_to_id)
            base_syms.append(sym_to_id[sym])
            by_type_icon_objs[t].append(idx)

        f_ids: list[int] = []
        for s in obj["face_seqs"]:
            sid = seq_to_id.get(s)
            if sid is None:
                sid = len(seq_to_id)
                seq_to_id[s] = sid
                seq_lens.append(len(s))
            f_ids.append(sid)
        base_seqs.append(tuple(f_ids))
        if len(f_ids) >= 2:
            by_type_multi_objs[t].append(idx)

    metric_names = [
        "n_tri_all",
        "n_tri_len1",
        "n_tri_len2",
        "rev_entropy_reduction_bits",
        "icon_entropy_reduction_bits",
        "bridged_mi_bits",
        "purity_icon_given_rev",
    ]
    null_vals: dict[str, list[float]] = {m: [] for m in metric_names}

    # Pre-generate vectorized random anchor picks per multi-face artifact class
    multi_anchor_mats: dict[str, np.ndarray] = {}
    for t, idxs in by_type_multi_objs.items():
        if len(idxs) >= 2:
            k_arr = np.array([len(base_seqs[i]) for i in idxs], dtype=np.int32)
            multi_anchor_mats[t] = rng.integers(0, k_arr, size=(N_PERM, len(idxs)))

    n_objs = len(objs)
    for p_i in range(N_PERM):
        perm_syms = list(base_syms)
        for t, idxs in by_type_icon_objs.items():
            if len(idxs) >= 2:
                vals = [base_syms[i] for i in idxs]
                order = rng.permutation(len(idxs))
                for pos, oi in enumerate(order):
                    perm_syms[idxs[pos]] = vals[int(oi)]

        perm_seqs = list(base_seqs)
        for t, idxs in by_type_multi_objs.items():
            if len(idxs) >= 2:
                a_row = multi_anchor_mats[t][p_i]
                anchors: list[int] = []
                opp_bags: list[tuple[int, ...]] = []
                for pos, obj_idx in enumerate(idxs):
                    fseqs = base_seqs[obj_idx]
                    a_idx = int(a_row[pos])
                    anchors.append(fseqs[a_idx])
                    opp_bags.append(tuple(s for k, s in enumerate(fseqs) if k != a_idx))
                order = rng.permutation(len(idxs))
                for pos, oi in enumerate(order):
                    perm_seqs[idxs[pos]] = (anchors[pos],) + opp_bags[int(oi)]

        t_icons: dict[int, dict[int, int]] = {}
        t_revs: dict[int, dict[int, int]] = {}
        icon_pairs: list[tuple[int, int]] = []
        rev_pairs: list[tuple[int, int]] = []

        for idx in range(n_objs):
            sym = perm_syms[idx]
            seqs = perm_seqs[idx]
            if sym >= 0:
                for s in seqs:
                    d_ic = t_icons.get(s)
                    if d_ic is None:
                        t_icons[s] = {sym: 1}
                    else:
                        d_ic[sym] = d_ic.get(sym, 0) + 1
                    icon_pairs.append((s, sym))
            if len(seqs) >= 2:
                for i, s1 in enumerate(seqs):
                    for j, s2 in enumerate(seqs):
                        if i != j:
                            d_rv = t_revs.get(s1)
                            if d_rv is None:
                                t_revs[s1] = {s2: 1}
                            else:
                                d_rv[s2] = d_rv.get(s2, 0) + 1
                            rev_pairs.append((s1, s2))

        tri_all = [t for t in t_icons if t in t_revs]
        tri_l1 = 0
        tri_l2 = 0
        for t in tri_all:
            has1 = False
            has2 = False
            for r in t_revs[t]:
                lr = seq_lens[r]
                if lr == 1:
                    has1 = True
                    has2 = True
                    break
                if lr <= 2:
                    has2 = True
            if has1:
                tri_l1 += 1
            if has2:
                tri_l2 += 1

        er_mi = conditional_entropy_reduction_int(rev_pairs)
        ei_mi = conditional_entropy_reduction_int(icon_pairs)
        br_mi, br_pur = bridged_icon_rev_metrics_int(t_icons, t_revs, tri_all)

        null_vals["n_tri_all"].append(float(len(tri_all)))
        null_vals["n_tri_len1"].append(float(tri_l1))
        null_vals["n_tri_len2"].append(float(tri_l2))
        null_vals["rev_entropy_reduction_bits"].append(er_mi)
        null_vals["icon_entropy_reduction_bits"].append(ei_mi)
        null_vals["bridged_mi_bits"].append(br_mi)
        null_vals["purity_icon_given_rev"].append(br_pur)

    metrics_out: dict[str, Any] = {}
    for m in metric_names:
        obs_v = float(obs[m])
        arr = np.asarray(null_vals[m], dtype=np.float64)
        p_greater = float((1 + np.sum(arr >= obs_v - 1e-12)) / (N_PERM + 1))
        metrics_out[m] = {
            "observed": round(obs_v, 6),
            "null_mean": round(float(np.mean(arr)), 6),
            "null_sd": round(float(np.std(arr)), 6),
            "p_perm_greater": round(p_greater, 6),
        }

    summary = {
        "domain": domain_name,
        "inventory": inv_name,
        "accounting": level_name,
        "n_objects": len(objs),
        "n_multi_face_objects": sum(1 for o in objs if len(o["face_seqs"]) >= 2),
        "n_icon_objects": sum(1 for o in objs if o["symbol"] is not None),
        "n_tri_all": obs["n_tri_all"],
        "n_tri_len1": obs["n_tri_len1"],
        "n_tri_len1_distinct": obs["n_tri_len1_distinct"],
        "n_tri_len2": obs["n_tri_len2"],
        "n_rev_pairs": obs["n_rev_pairs"],
        "n_icon_pairs": obs["n_icon_pairs"],
        "h_rev_bits": round(obs["h_rev_bits"], 6),
        "h_rev_given_t_bits": round(obs["h_rev_given_t_bits"], 6),
        "h_icon_bits": round(obs["h_icon_bits"], 6),
        "h_icon_given_t_bits": round(obs["h_icon_given_t_bits"], 6),
        "bridged_nmi": round(obs["bridged_nmi"], 6),
        "purity_rev_given_icon": round(obs["purity_rev_given_icon"], 6),
        "metrics": metrics_out,
    }
    return summary, obs


# ---------------------------------------------------------------------------
# Test 7B: Opposite Face of [Full-Height Stroke] + [M77:328 / ICIT:700]
# ---------------------------------------------------------------------------

def seq_features_against_ref(
    seq: tuple[str, ...],
    ref_seqs: set[tuple[str, ...]],
    ref_bgs: set[tuple[str, str]],
    jar_sign: str,
) -> tuple[int, int, int]:
    """Return (exact_match, >=2_gram_match, terminal_jar) binary indicators."""
    ex = 1 if seq in ref_seqs else 0
    st2 = 1 if (len(seq) >= 2 and any(bg in ref_bgs for bg in zip(seq, seq[1:]))) else 0
    jar = 1 if (len(seq) >= 1 and seq[-1] == jar_sign) else 0
    return ex, st2, jar


def run_7b_case(
    objs_full: list[dict[str, Any]],
    objs_dedup: list[dict[str, Any]],
    ref_seqs: set[tuple[str, ...]],
    non_formula_pool: list[tuple[str, ...]],
    full_strokes: set[str],
    target_sign: str,
    jar_sign: str,
    formula_mode: str,
    inv_name: str,
    rng: np.random.Generator,
    is_icit_tablet: bool,
    signlist: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Test 7B for one inventory and one formula mode across Full & Strict Dedup."""
    ref_bgs = {bg for s in ref_seqs for bg in zip(s, s[1:])}

    def is_formula(seq: tuple[str, ...]) -> bool:
        if formula_mode == "exact_2sign":
            return len(seq) == 2 and seq[0] in full_strokes and seq[1] == target_sign
        return any(a in full_strokes and b == target_sign for a, b in zip(seq, seq[1:]))

    def eval_level(objs: list[dict[str, Any]], level_name: str) -> dict[str, Any]:
        multi_objs = [o for o in objs if len(o["face_seqs"]) >= 2]

        formula_objs: list[dict[str, Any]] = []
        opp_records: list[dict[str, Any]] = []
        # Anchor vs opposite-bag decomposition for Null (i) across all multi_objs
        all_opp_bags: list[list[tuple[str, ...]]] = []
        is_formula_obj_flag: list[bool] = []

        for obj in multi_objs:
            seqs = obj["face_seqs"]
            f_idxs = [i for i, s in enumerate(seqs) if is_formula(s)]
            if f_idxs:
                formula_objs.append(obj)
                is_formula_obj_flag.append(True)
                anchor_idx = f_idxs[0]
                f_seq = seqs[anchor_idx]
                opp_bag = [s for i, s in enumerate(seqs) if i != anchor_idx]
                all_opp_bags.append(opp_bag)
                for s_opp in opp_bag:
                    ex, st2, jar = seq_features_against_ref(s_opp, ref_seqs, ref_bgs, jar_sign)
                    opp_records.append({
                        "obj_id": obj["obj_id"],
                        "type": obj.get("type", "M77"),
                        "site": obj.get("site", "M77"),
                        "formula_seq": f_seq,
                        "opp_seq": s_opp,
                        "exact_match": ex,
                        "stem2_match": st2,
                        "terminal_jar": jar,
                    })
            else:
                is_formula_obj_flag.append(False)
                # Representative bag for non-formula multi-face objects (face index 0 as anchor)
                all_opp_bags.append(list(seqs[1:]))

        n_opp = len(opp_records)
        if n_opp == 0:
            return {"accounting": level_name, "n_multi_objs": len(multi_objs), "n_formula_objs": 0, "n_opp_faces": 0}

        obs_exact = sum(r["exact_match"] for r in opp_records) / n_opp
        obs_stem2 = sum(r["stem2_match"] for r in opp_records) / n_opp
        obs_jar = sum(r["terminal_jar"] for r in opp_records) / n_opp
        n_opp_len_ge2 = sum(1 for r in opp_records if len(r["opp_seq"]) >= 2)
        obs_stem2_len_ge2 = (
            sum(r["stem2_match"] for r in opp_records if len(r["opp_seq"]) >= 2) / n_opp_len_ge2
            if n_opp_len_ge2 > 0
            else 0.0
        )

        # Precompute bag-sum table (n_multi, max_K, 4) -> [sum_ex, sum_st2, sum_jar, count]
        n_multi = len(multi_objs)
        max_k = max(len(o["face_seqs"]) for o in multi_objs)
        bag_table = np.zeros((n_multi, max_k, 4), dtype=np.int32)
        k_choices = np.ones(n_multi, dtype=np.int32)
        n_f_objs = int(sum(1 for fl in is_formula_obj_flag if fl))

        for m_i, obj in enumerate(multi_objs):
            seqs = obj["face_seqs"]
            feats = [seq_features_against_ref(s, ref_seqs, ref_bgs, jar_sign) for s in seqs]
            f_idxs = [i for i, s in enumerate(seqs) if is_formula(s)]
            if f_idxs:
                a_idx = f_idxs[0]
                sx = sum(feats[j][0] for j in range(len(seqs)) if j != a_idx)
                ss = sum(feats[j][1] for j in range(len(seqs)) if j != a_idx)
                sj = sum(feats[j][2] for j in range(len(seqs)) if j != a_idx)
                cnt = len(seqs) - 1
                bag_table[m_i, 0, :] = (sx, ss, sj, cnt)
                k_choices[m_i] = 1
            else:
                k_choices[m_i] = len(seqs)
                for a_idx in range(len(seqs)):
                    sx = sum(feats[j][0] for j in range(len(seqs)) if j != a_idx)
                    ss = sum(feats[j][1] for j in range(len(seqs)) if j != a_idx)
                    sj = sum(feats[j][2] for j in range(len(seqs)) if j != a_idx)
                    cnt = len(seqs) - 1
                    bag_table[m_i, a_idx, :] = (sx, ss, sj, cnt)

        # Null (i): permute opposite-face bags across all multi-face tablets (vectorized)
        null1_exact = np.empty(N_PERM, dtype=np.float64)
        null1_stem2 = np.empty(N_PERM, dtype=np.float64)
        null1_jar = np.empty(N_PERM, dtype=np.float64)
        row_idx_arr = np.arange(n_multi, dtype=np.int32)
        a_mat = rng.integers(0, k_choices, size=(N_PERM, n_multi))

        for p_i in range(N_PERM):
            bags_p = bag_table[row_idx_arr, a_mat[p_i]]
            chosen = rng.choice(n_multi, size=n_f_objs, replace=False)
            sums = bags_p[chosen].sum(axis=0)
            tot = int(sums[3])
            null1_exact[p_i] = sums[0] / tot if tot else 0.0
            null1_stem2[p_i] = sums[1] / tot if tot else 0.0
            null1_jar[p_i] = sums[2] / tot if tot else 0.0

        # Null (ii): length-matched random draws from clean non-formula objects
        # Exclude ALL faces of any object carrying [Full-Height Stroke] -> target_sign,
        # and deduplicate identically to Strict_Dedup when level_name == "Strict_Dedup".
        def has_any_formula_bg(seq: tuple[str, ...]) -> bool:
            return any(a in full_strokes and b == target_sign for a, b in zip(seq, seq[1:]))

        level_non_formula_pool: list[tuple[str, ...]] = []
        seen_nf_keys: set[tuple[Any, ...]] = set()
        for o in objs:
            if is_icit_tablet and o.get("type") not in ("TAB:I", "TAB:B"):
                continue
            if (not is_icit_tablet) and len(o["face_seqs"]) < 2:
                continue
            if any(has_any_formula_bg(fs) for fs in o["face_seqs"]):
                continue
            for fs in o["face_seqs"]:
                if level_name == "Strict_Dedup":
                    nf_key = (o.get("type", "M77"), o.get("site", "M77"), fs) if is_icit_tablet else (fs,)
                    if nf_key in seen_nf_keys:
                        continue
                    seen_nf_keys.add(nf_key)
                level_non_formula_pool.append(fs)
        if not level_non_formula_pool:
            level_non_formula_pool = non_formula_pool

        pool_by_len: dict[int, list[tuple[int, int, int]]] = collections.defaultdict(list)
        all_pool_lens: list[int] = []
        for s in level_non_formula_pool:
            feats = seq_features_against_ref(s, ref_seqs, ref_bgs, jar_sign)
            pool_by_len[len(s)].append(feats)
            all_pool_lens.append(len(s))
        avail_lens = sorted(pool_by_len.keys())
        opp_lens = [len(r["opp_seq"]) for r in opp_records]
        len_counts = collections.Counter(opp_lens)

        # Map each target length to nearest available pool length
        len_target_map: dict[int, np.ndarray] = {}
        for L in len_counts:
            best_L = min(avail_lens, key=lambda x: (abs(x - L), x))
            len_target_map[L] = np.array(pool_by_len[best_L], dtype=np.int32)

        null2_exact = np.empty(N_PERM, dtype=np.float64)
        null2_stem2 = np.empty(N_PERM, dtype=np.float64)
        null2_jar = np.empty(N_PERM, dtype=np.float64)

        for p_i in range(N_PERM):
            c_ex = c_st2 = c_jar = 0
            for L, cnt in len_counts.items():
                arr_feats = len_target_map[L]
                replace = cnt > len(arr_feats)
                idxs = rng.choice(len(arr_feats), size=cnt, replace=replace)
                picked = arr_feats[idxs]
                c_ex += int(picked[:, 0].sum())
                c_st2 += int(picked[:, 1].sum())
                c_jar += int(picked[:, 2].sum())
            null2_exact[p_i] = c_ex / n_opp
            null2_stem2[p_i] = c_st2 / n_opp
            null2_jar[p_i] = c_jar / n_opp

        def summarize_metric(obs_v: float, n1: np.ndarray, n2: np.ndarray) -> dict[str, Any]:
            p1_ge = float((1 + np.sum(n1 >= obs_v - 1e-12)) / (N_PERM + 1))
            p2_ge = float((1 + np.sum(n2 >= obs_v - 1e-12)) / (N_PERM + 1))
            m1, m2 = float(np.mean(n1)), float(np.mean(n2))
            p1_two = float((1 + np.sum(np.abs(n1 - m1) >= abs(obs_v - m1) - 1e-12)) / (N_PERM + 1))
            p2_two = float((1 + np.sum(np.abs(n2 - m2) >= abs(obs_v - m2) - 1e-12)) / (N_PERM + 1))
            return {
                "observed": round(obs_v, 6),
                "null_face_perm_mean": round(m1, 6),
                "null_face_perm_sd": round(float(np.std(n1)), 6),
                "p_face_perm_greater": round(p1_ge, 6),
                "p_face_perm_two_sided": round(p1_two, 6),
                "null_len_match_mean": round(m2, 6),
                "null_len_match_sd": round(float(np.std(n2)), 6),
                "p_len_match_greater": round(p2_ge, 6),
                "p_len_match_two_sided": round(p2_two, 6),
            }

        # Aggregate unique opposite sequences for inspection / Sheet 04
        opp_group: dict[tuple[tuple[str, ...], tuple[str, ...]], dict[str, Any]] = {}
        for r in opp_records:
            k = (r["formula_seq"], r["opp_seq"])
            if k not in opp_group:
                opp_group[k] = {
                    "formula_seq": list(r["formula_seq"]),
                    "formula_seq_str": format_seq_str(r["formula_seq"]),
                    "opp_seq": list(r["opp_seq"]),
                    "opp_seq_str": format_seq_str(r["opp_seq"]),
                    "opp_len": len(r["opp_seq"]),
                    "exact_match": bool(r["exact_match"]),
                    "stem2_match": bool(r["stem2_match"]),
                    "terminal_jar": bool(r["terminal_jar"]),
                    "count": 0,
                    "object_ids": [],
                    "types": collections.Counter(),
                }
            opp_group[k]["count"] += 1
            opp_group[k]["object_ids"].append(r["obj_id"])
            opp_group[k]["types"][r["type"]] += 1

        top_opps = sorted(
            opp_group.values(),
            key=lambda x: (-x["count"], -int(x["exact_match"]), -int(x["terminal_jar"]), x["opp_seq_str"]),
        )
        formatted_opps = []
        for x in top_opps[:40]:
            entry = {
                "formula_seq": x["formula_seq"],
                "formula_seq_str": x["formula_seq_str"],
                "opp_seq": x["opp_seq"],
                "opp_seq_str": x["opp_seq_str"],
                "opp_len": x["opp_len"],
                "exact_match": x["exact_match"],
                "stem2_match": x["stem2_match"],
                "terminal_jar": x["terminal_jar"],
                "count": x["count"],
                "types": dict(x["types"]),
                "sample_object_ids": x["object_ids"][:8],
            }
            if signlist is not None and is_icit_tablet:
                entry["formula_m77_concordances"] = concord_sequence(x["formula_seq"], signlist)
                entry["opp_m77_concordances"] = concord_sequence(x["opp_seq"], signlist)
            formatted_opps.append(entry)

        return {
            "accounting": level_name,
            "n_multi_objs": len(multi_objs),
            "n_formula_objs": len(formula_objs),
            "n_opp_faces": n_opp,
            "n_opp_len_ge2": n_opp_len_ge2,
            "obs_stem2_len_ge2_rate": round(obs_stem2_len_ge2, 6),
            "counts": {
                "exact_match": int(sum(r["exact_match"] for r in opp_records)),
                "stem2_match": int(sum(r["stem2_match"] for r in opp_records)),
                "terminal_jar": int(sum(r["terminal_jar"] for r in opp_records)),
            },
            "metrics": {
                "exact_seal_match_rate": summarize_metric(obs_exact, null1_exact, null2_exact),
                "stem2_seal_match_rate": summarize_metric(obs_stem2, null1_stem2, null2_stem2),
                "terminal_jar_rate": summarize_metric(obs_jar, null1_jar, null2_jar),
            },
            "top_opposite_faces": formatted_opps,
        }

    return {
        "inventory": inv_name,
        "formula_mode": formula_mode,
        "ref_target_size": len(ref_seqs),
        "non_formula_pool_size": len(non_formula_pool),
        "full": eval_level(objs_full, "Full"),
        "dedup": eval_level(objs_dedup, "Strict_Dedup"),
    }


# ---------------------------------------------------------------------------
# Test 7C: Tablet <-> Seal Vocabulary Bridge
# ---------------------------------------------------------------------------

def run_7c_class(
    tab_faces: list[tuple[str, ...]],
    two_face_objs: list[tuple[tuple[str, ...], tuple[str, ...]]],
    seal_seqs: set[tuple[str, ...]],
    formula_tokens_or_700: str,
    class_name: str,
    inv_name: str,
    level_name: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Test 7C vocabulary bridge + 2,000 sign-order shuffle and unigram synthetic nulls."""
    # Integer-encode vocabulary across tab_faces + seal_seqs
    vocab = sorted({tok for s in tab_faces for tok in s} | {tok for s in seal_seqs for tok in s})
    tok_to_id = {tok: i for i, tok in enumerate(vocab)}
    V = max(1, len(vocab) + 1)

    seal_int_seqs = {tuple(tok_to_id[t] for t in s) for s in seal_seqs}
    seal_uni = {x for s in seal_int_seqs for x in s}
    seal_bg = {a * V + b for s in seal_int_seqs for a, b in zip(s, s[1:])}
    seal_tg = {(a * V + b) * V + c for s in seal_int_seqs for a, b, c in zip(s, s[1:], s[2:])}

    tab_int_lists = [[tok_to_id[t] for t in s] for s in tab_faces]
    tab_two_lists = [
        ([tok_to_id[t] for t in s1], [tok_to_id[t] for t in s2])
        for s1, s2 in two_face_objs
    ]
    tok_700_id = tok_to_id.get(formula_tokens_or_700, -1)

    def eval_vocab_metrics(
        seqs_list: list[list[int]],
        two_list: list[tuple[list[int], list[int]]],
    ) -> dict[str, float]:
        n = len(seqs_list)
        if n == 0:
            return {
                "exact_overlap_rate": 0.0,
                "stem2_overlap_rate": 0.0,
                "stem3_overlap_rate": 0.0,
                "unigram_jaccard": 0.0,
                "bigram_jaccard": 0.0,
                "two_face_asymmetry_rate": 0.0,
                "two_face_strict_one_side_stem2_rate": 0.0,
            }
        ex_cnt = 0
        s2_cnt = 0
        s3_cnt = 0
        tab_uni: set[int] = set()
        tab_bg: set[int] = set()

        for lst in seqs_list:
            L = len(lst)
            if tuple(lst) in seal_int_seqs:
                ex_cnt += 1
            tab_uni.update(lst)
            if L >= 2:
                hit2 = False
                for i in range(L - 1):
                    code2 = lst[i] * V + lst[i + 1]
                    tab_bg.add(code2)
                    if not hit2 and code2 in seal_bg:
                        hit2 = True
                if hit2:
                    s2_cnt += 1
            if L >= 3:
                for i in range(L - 2):
                    code3 = (lst[i] * V + lst[i + 1]) * V + lst[i + 2]
                    if code3 in seal_tg:
                        s3_cnt += 1
                        break

        u_inter = len(tab_uni & seal_uni)
        u_union = len(tab_uni | seal_uni)
        b_inter = len(tab_bg & seal_bg)
        b_union = len(tab_bg | seal_bg)

        asym_formula = 0
        asym_strict = 0
        n_two = len(two_list)
        for l1, l2 in two_list:
            h1 = len(l1) >= 2 and any((l1[i] * V + l1[i + 1]) in seal_bg for i in range(len(l1) - 1))
            h2 = len(l2) >= 2 and any((l2[i] * V + l2[i + 1]) in seal_bg for i in range(len(l2) - 1))
            if h1 != h2:
                asym_strict += 1
            f1_form = (len(l1) == 1) or (tok_700_id in l1)
            f2_form = (len(l2) == 1) or (tok_700_id in l2)
            if (h1 and not h2 and f2_form) or (h2 and not h1 and f1_form):
                asym_formula += 1

        return {
            "exact_overlap_rate": ex_cnt / n,
            "stem2_overlap_rate": s2_cnt / n,
            "stem3_overlap_rate": s3_cnt / n,
            "unigram_jaccard": (u_inter / u_union) if u_union else 0.0,
            "bigram_jaccard": (b_inter / b_union) if b_union else 0.0,
            "two_face_asymmetry_rate": (asym_formula / n_two) if n_two else 0.0,
            "two_face_strict_one_side_stem2_rate": (asym_strict / n_two) if n_two else 0.0,
        }

    obs = eval_vocab_metrics(tab_int_lists, tab_two_lists)

    # Empirical unigram distribution for Null (ii)
    flat_all = [x for lst in tab_int_lists for x in lst]
    if flat_all:
        uniq_toks, tok_cnts = np.unique(np.array(flat_all, dtype=np.int64), return_counts=True)
        tok_probs = tok_cnts / tok_cnts.sum()
    else:
        uniq_toks = np.array([0], dtype=np.int64)
        tok_probs = np.array([1.0], dtype=np.float64)

    # Pre-group sequences by length for fast batch rng.permuted(axis=1)
    def make_len_buckets(seqs: list[list[int]]) -> tuple[dict[int, tuple[list[int], np.ndarray]], list[int]]:
        by_len: dict[int, list[tuple[int, list[int]]]] = collections.defaultdict(list)
        for i, lst in enumerate(seqs):
            by_len[len(lst)].append((i, lst))
        packed: dict[int, tuple[list[int], np.ndarray]] = {}
        for L, items in by_len.items():
            idxs = [it[0] for it in items]
            mat = np.array([it[1] for it in items], dtype=np.int64)
            packed[L] = (idxs, mat)
        return packed, [len(lst) for lst in seqs]

    faces_packed, face_lens = make_len_buckets(tab_int_lists)
    two_f1_packed, two_f1_lens = make_len_buckets([p[0] for p in tab_two_lists])
    two_f2_packed, two_f2_lens = make_len_buckets([p[1] for p in tab_two_lists])
    tot_face_toks = sum(face_lens)
    tot_two_f1_toks = sum(two_f1_lens)
    tot_two_f2_toks = sum(two_f2_lens)

    metric_names = list(obs.keys())
    null_shuf: dict[str, list[float]] = {m: [] for m in metric_names}
    null_unig: dict[str, list[float]] = {m: [] for m in metric_names}

    n_faces = len(tab_int_lists)
    n_two = len(tab_two_lists)

    for _ in range(N_PERM):
        # Null (i): batch length-grouped within-text sign-order shuffle
        shuf_faces: list[list[int]] = [[] for _ in range(n_faces)]
        for L, (idxs, mat) in faces_packed.items():
            res_mat = mat if L <= 1 else rng.permuted(mat, axis=1)
            res_lst = res_mat.tolist()
            for pos, orig_i in enumerate(idxs):
                shuf_faces[orig_i] = res_lst[pos]

        shuf_f1: list[list[int]] = [[] for _ in range(n_two)]
        shuf_f2: list[list[int]] = [[] for _ in range(n_two)]
        for L, (idxs, mat) in two_f1_packed.items():
            res_lst = (mat if L <= 1 else rng.permuted(mat, axis=1)).tolist()
            for pos, orig_i in enumerate(idxs):
                shuf_f1[orig_i] = res_lst[pos]
        for L, (idxs, mat) in two_f2_packed.items():
            res_lst = (mat if L <= 1 else rng.permuted(mat, axis=1)).tolist()
            for pos, orig_i in enumerate(idxs):
                shuf_f2[orig_i] = res_lst[pos]
        shuf_two = list(zip(shuf_f1, shuf_f2))

        m_shuf = eval_vocab_metrics(shuf_faces, shuf_two)
        for m in metric_names:
            null_shuf[m].append(m_shuf[m])

        # Null (ii): batch unigram-matched synthetic sequences
        flat_syn = rng.choice(uniq_toks, size=tot_face_toks, replace=True, p=tok_probs).tolist() if tot_face_toks else []
        syn_faces: list[list[int]] = []
        pos_c = 0
        for L in face_lens:
            syn_faces.append(flat_syn[pos_c:pos_c + L])
            pos_c += L

        flat_s1 = rng.choice(uniq_toks, size=tot_two_f1_toks, replace=True, p=tok_probs).tolist() if tot_two_f1_toks else []
        flat_s2 = rng.choice(uniq_toks, size=tot_two_f2_toks, replace=True, p=tok_probs).tolist() if tot_two_f2_toks else []
        syn_two: list[tuple[list[int], list[int]]] = []
        p1 = p2 = 0
        for L1, L2 in zip(two_f1_lens, two_f2_lens):
            syn_two.append((flat_s1[p1:p1 + L1], flat_s2[p2:p2 + L2]))
            p1 += L1
            p2 += L2

        m_unig = eval_vocab_metrics(syn_faces, syn_two)
        for m in metric_names:
            null_unig[m].append(m_unig[m])

    metrics_out: dict[str, Any] = {}
    for m in metric_names:
        ov = obs[m]
        a_sh = np.asarray(null_shuf[m], dtype=np.float64)
        a_un = np.asarray(null_unig[m], dtype=np.float64)
        p_sh_ge = float((1 + np.sum(a_sh >= ov - 1e-12)) / (N_PERM + 1))
        p_un_ge = float((1 + np.sum(a_un >= ov - 1e-12)) / (N_PERM + 1))
        metrics_out[m] = {
            "observed": round(ov, 6),
            "null_order_shuffle_mean": round(float(np.mean(a_sh)), 6),
            "null_order_shuffle_sd": round(float(np.std(a_sh)), 6),
            "p_order_shuffle_greater": round(p_sh_ge, 6),
            "null_unigram_syn_mean": round(float(np.mean(a_un)), 6),
            "null_unigram_syn_sd": round(float(np.std(a_un)), 6),
            "p_unigram_syn_greater": round(p_un_ge, 6),
        }

    return {
        "tablet_class": class_name,
        "inventory": inv_name,
        "accounting": level_name,
        "n_tablet_faces": len(tab_faces),
        "n_two_face_tablets": len(two_face_objs),
        "n_seal_unique_seqs": len(seal_seqs),
        "metrics": metrics_out,
    }


# ---------------------------------------------------------------------------
# BH-FDR Attachment & Markdown Reporting
# ---------------------------------------------------------------------------

def apply_fdr_to_7a(results_7a: list[dict[str, Any]]) -> None:
    """Apply BH-FDR across all 7A domain x metric p-values within each (inventory, accounting)."""
    grouped: dict[tuple[str, str], list[tuple[int, str, float]]] = collections.defaultdict(list)
    for idx, res in enumerate(results_7a):
        key = (res["inventory"], res["accounting"])
        for m_name, m_obj in res["metrics"].items():
            grouped[key].append((idx, m_name, m_obj["p_perm_greater"]))

    for _key, items in grouped.items():
        q_vals = exp05.benjamini_hochberg([x[2] for x in items])
        for (idx, m_name, _p), q in zip(items, q_vals):
            results_7a[idx]["metrics"][m_name]["q_bh"] = round(q, 6)
            results_7a[idx]["metrics"][m_name]["significant_q01"] = bool(q <= Q_FDR)


def apply_fdr_to_7b(results_7b: list[dict[str, Any]]) -> None:
    """Apply BH-FDR across 7B metrics within each (inventory, accounting, formula_mode) or null family."""
    for null_tag, p_key, q_key, sig_key in [
        ("face_perm", "p_face_perm_greater", "q_bh_face_perm", "sig_q01_face_perm"),
        ("len_match", "p_len_match_greater", "q_bh_len_match", "sig_q01_len_match"),
        ("len_match_two", "p_len_match_two_sided", "q_bh_len_match_two_sided", "sig_q01_len_match_two_sided"),
    ]:
        # Pool across (inventory, formula_mode) for each accounting level so FDR is strict and honest
        for level in ("full", "dedup"):
            refs: list[tuple[dict[str, Any], float]] = []
            for res in results_7b:
                lvl_obj = res[level]
                if lvl_obj.get("n_opp_faces", 0) == 0:
                    continue
                for m_obj in lvl_obj["metrics"].values():
                    refs.append((m_obj, m_obj[p_key]))
            q_vals = exp05.benjamini_hochberg([x[1] for x in refs])
            for (m_obj, _p), q in zip(refs, q_vals):
                m_obj[q_key] = round(q, 6)
                m_obj[sig_key] = bool(q <= Q_FDR)


def apply_fdr_to_7c(results_7c: list[dict[str, Any]]) -> None:
    """Apply BH-FDR across all 7C tablet classes & metrics within each (inventory, accounting)."""
    for p_key, q_key, sig_key in [
        ("p_order_shuffle_greater", "q_bh_order_shuffle", "sig_q01_order_shuffle"),
        ("p_unigram_syn_greater", "q_bh_unigram_syn", "sig_q01_unigram_syn"),
    ]:
        grouped: dict[tuple[str, str], list[tuple[dict[str, Any], float]]] = collections.defaultdict(list)
        for res in results_7c:
            key = (res["inventory"], res["accounting"])
            for m_name, m_obj in res["metrics"].items():
                # Unigram Jaccard is invariant under within-text order shuffle
                if p_key == "p_order_shuffle_greater" and m_name == "unigram_jaccard":
                    m_obj[q_key] = 1.0
                    m_obj[sig_key] = False
                    continue
                grouped[key].append((m_obj, m_obj[p_key]))
        for _key, refs in grouped.items():
            q_vals = exp05.benjamini_hochberg([x[1] for x in refs])
            for (m_obj, _p), q in zip(refs, q_vals):
                m_obj[q_key] = round(q, 6)
                m_obj[sig_key] = bool(q <= Q_FDR)


def generate_markdown_report(out: dict[str, Any]) -> str:
    """Render concise, strictly prefixed Markdown report for Experiment 7."""
    lines: list[str] = [
        "# Experiment 7: Internal Rosetta Bipartite Graph & Tablet–Seal Bridge",
        "",
        f"- **Generated (UTC):** `{out['metadata']['generated_utc']}`",
        f"- **Seed:** `{out['metadata']['seed']}` | **Permutations:** `{out['metadata']['n_perm']}` | **BH-FDR:** `q_BH <= {out['metadata']['q_fdr']}`",
        "- **Protocol:** Zero prose decipherment or phonetic guesses; strict `ICIT:` / `HYB:` / `M77:` prefix isolation; Full Token vs. Strict Exact-Text Deduplicated accounting.",
        "",
        "## Corpus Overview",
        f"- **ICIT Intact Domestic Faces:** `{out['metadata']['corpus_counts']['icit_faces']}` across `{out['metadata']['corpus_counts']['icit_objects_full']}` full objects (`{out['metadata']['corpus_counts']['icit_objects_dedup']}` strict dedup objects).",
        f"- **M77 Undamaged Non-External Faces:** `{out['metadata']['corpus_counts']['m77_faces']}` across `{out['metadata']['corpus_counts']['m77_objects_full']}` full objects (`{out['metadata']['corpus_counts']['m77_objects_dedup']}` strict dedup objects).",
        "",
        "## Test 7A: Cross-Face Semantic Triangulation (`Obverse_Text <-> Reverse_Sign <-> Icon`)",
        "",
        "| Inventory | Accounting | Domain | Objs (Multi / Icon) | Tri All (`len=1` / `len=1 distinct` / `len<=2`) | `H(R)-H(R|T)` (`q_BH`) | `H(Icon)-H(Icon|T)` (`q_BH`) | Bridged `I(Icon;R)` (`q_BH`) | Purity `Icon|R` (`q_BH`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in out["test_7a"]["summaries"]:
        m = r["metrics"]
        lines.append(
            f"| `{r['inventory']}` | `{r['accounting']}` | `{r['domain']}` | "
            f"{r['n_objects']} ({r['n_multi_face_objects']} / {r['n_icon_objects']}) | "
            f"{r['n_tri_all']} ({r['n_tri_len1']} / {r['n_tri_len1_distinct']} / {r['n_tri_len2']}) | "
            f"{m['rev_entropy_reduction_bits']['observed']:.3f}b (`q={m['rev_entropy_reduction_bits']['q_bh']:.4f}`) | "
            f"{m['icon_entropy_reduction_bits']['observed']:.3f}b (`q={m['icon_entropy_reduction_bits']['q_bh']:.4f}`) | "
            f"{m['bridged_mi_bits']['observed']:.3f}b (`q={m['bridged_mi_bits']['q_bh']:.4f}`) | "
            f"{m['purity_icon_given_rev']['observed']:.3f} (`q={m['purity_icon_given_rev']['q_bh']:.4f}`) |"
        )

    lines.extend([
        "",
        "### Test 7A Triangulation Counts vs. Permutation Nulls (`n_tri_all`, `n_tri_len1`, `n_tri_len2`)",
        "",
        "| Inventory | Accounting | Domain | `n_tri_all` (null, `q_BH`) | `n_tri_len1` (null, `q_BH`) | `n_tri_len2` (null, `q_BH`) |",
        "|---|---|---|---:|---:|---:|",
    ])
    for r in out["test_7a"]["summaries"]:
        m = r["metrics"]
        lines.append(
            f"| `{r['inventory']}` | `{r['accounting']}` | `{r['domain']}` | "
            f"{m['n_tri_all']['observed']:.0f} ({m['n_tri_all']['null_mean']:.1f}, `q={m['n_tri_all']['q_bh']:.4f}`) | "
            f"{m['n_tri_len1']['observed']:.0f} ({m['n_tri_len1']['null_mean']:.1f}, `q={m['n_tri_len1']['q_bh']:.4f}`) | "
            f"{m['n_tri_len2']['observed']:.0f} ({m['n_tri_len2']['null_mean']:.1f}, `q={m['n_tri_len2']['q_bh']:.4f}`) |"
        )

    lines.extend([
        "",
        "### Complete Verified Triangulation Table (`All_Tablets`, `Raw_ICIT`, `len(R) <= 2` Highlight + Full Summary)",
        "",
        "| Obverse Text `T` | `Icon` (Full / Dedup) | Reverse Sign `R` (Full / Dedup) | `len(R)` | Self-Id? | M77 Conc. (Obv -> Rev) |",
        "|---|---|---|---:|---|---|",
    ])
    for row in out["test_7a"]["tables"]["Raw_ICIT"]["All_Tablets"]:
        if row["min_reverse_len"] > 2 and row["total_icon_links_full"] < 2:
            continue
        ic_str = ", ".join(f"{k}:{v}/{row['icons_dedup'].get(k,0)}" for k, v in list(row["icons_full"].items())[:4])
        obv_m77 = "/".join(c["m77_display"] or "?" for c in row["obverse_m77_concordances"])
        for re_ent in row["reverse_entries"]:
            if re_ent["len_r"] > 2 and row["min_reverse_len"] <= 2:
                continue
            rev_m77 = "/".join(c["m77_display"] or "?" for c in re_ent["m77_concordances"])
            lines.append(
                f"| `{row['obverse_seq_str']}` | `{ic_str}` | `{re_ent['reverse_seq_str']}` ({re_ent['full_count']}/{re_ent['dedup_count']}) | "
                f"{re_ent['len_r']} | {re_ent['is_self_identical']} | `{obv_m77}` -> `{rev_m77}` |"
            )

    lines.extend([
        "",
        "## Test 7B: Opposite Face of `[Full-Height Stroke] + [M77:328 / ICIT:700]`",
        "",
        "| Inventory | Formula Scope | Accounting | Opp Faces | Exact `SEAL:S` (`q_face` / `q_len`) | `>=2`-gram `SEAL:S` (`q_face` / `q_len`) | Terminal Jar (`q_face` / `q_len`) |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for r in out["test_7b"]["results"]:
        for lvl_key in ("full", "dedup"):
            lv = r[lvl_key]
            if lv.get("n_opp_faces", 0) == 0:
                continue
            m = lv["metrics"]
            ex = m["exact_seal_match_rate"]
            st = m["stem2_seal_match_rate"]
            jr = m["terminal_jar_rate"]
            lines.append(
                f"| `{r['inventory']}` | `{r['formula_mode']}` | `{lv['accounting']}` | {lv['n_opp_faces']} | "
                f"{ex['observed']:.4f} (`{ex['q_bh_face_perm']:.4f}` / `{ex['q_bh_len_match']:.4f}`) | "
                f"{st['observed']:.4f} (`{st['q_bh_face_perm']:.4f}` / `{st['q_bh_len_match']:.4f}`) | "
                f"{jr['observed']:.4f} (`{jr['q_bh_face_perm']:.4f}` / `{jr['q_bh_len_match']:.4f}`) |"
            )

    lines.extend([
        "",
        "## Test 7C: Tablet <-> Seal Vocabulary Bridge (`SEAL:S` Reference)",
        "",
        "| Inventory | Accounting | Tablet Class | Faces / 2-Face | Exact Overlap (`q_shuf` / `q_uni`) | `>=2`-gram Overlap (`q_shuf` / `q_uni`) | `>=3`-gram Overlap (`q_shuf` / `q_uni`) | Uni / Bigram Jaccard | 2-Face Asym (`q_shuf` / `q_uni`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in out["test_7c"]["results"]:
        m = r["metrics"]
        ex = m["exact_overlap_rate"]
        s2 = m["stem2_overlap_rate"]
        s3 = m["stem3_overlap_rate"]
        uj = m["unigram_jaccard"]
        bj = m["bigram_jaccard"]
        ay = m["two_face_asymmetry_rate"]
        lines.append(
            f"| `{r['inventory']}` | `{r['accounting']}` | `{r['tablet_class']}` | {r['n_tablet_faces']} / {r['n_two_face_tablets']} | "
            f"{ex['observed']:.4f} (`{ex['q_bh_order_shuffle']:.4f}` / `{ex['q_bh_unigram_syn']:.4f}`) | "
            f"{s2['observed']:.4f} (`{s2['q_bh_order_shuffle']:.4f}` / `{s2['q_bh_unigram_syn']:.4f}`) | "
            f"{s3['observed']:.4f} (`{s3['q_bh_order_shuffle']:.4f}` / `{s3['q_bh_unigram_syn']:.4f}`) | "
            f"{uj['observed']:.4f} / {bj['observed']:.4f} (`q_uni={bj['q_bh_unigram_syn']:.4f}`) | "
            f"{ay['observed']:.4f} (`{ay['q_bh_order_shuffle']:.4f}` / `{ay['q_bh_unigram_syn']:.4f}`) |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    signlist = json.loads(SIGNLIST_PATH.read_text(encoding="utf-8"))
    corpora = load_exp07_corpora(signlist)
    rng = np.random.default_rng(SEED)

    icit_objs_full = corpora["icit_objs"]
    hyb_objs_full = corpora["hyb_objs"]
    icit_objs_dedup = dedup_icit_objects(icit_objs_full)
    hyb_objs_dedup = dedup_icit_objects(hyb_objs_full)

    m77_objs_full = corpora["m77_objs"]
    m77_objs_dedup = dedup_m77_objects(m77_objs_full)

    # Cross-inventory sequence mapping for 7A annotation
    icit_to_hyb_seqs: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)
    hyb_to_icit_seqs: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)
    for fi, fh in zip(corpora["icit_faces"], corpora["hyb_faces"]):
        icit_to_hyb_seqs[fi["seq"]].add(format_seq_str(fh["seq"]))
        hyb_to_icit_seqs[fh["seq"]].add(format_seq_str(fi["seq"]))

    # -----------------------------------------------------------------------
    # Test 7A: Cross-Face Semantic Triangulation
    # -----------------------------------------------------------------------
    domains_7a = [
        ("TAB:C", {"TAB:C"}),
        ("TAB:I/B", {"TAB:I", "TAB:B"}),
        ("All_Tablets", {"TAB:C", "TAB:I", "TAB:B"}),
    ]
    summaries_7a: list[dict[str, Any]] = []
    tables_7a: dict[str, dict[str, list[dict[str, Any]]]] = {"Raw_ICIT": {}, "HYB": {}}

    for inv_name, objs_f, objs_d, seq_map in [
        ("Raw_ICIT", icit_objs_full, icit_objs_dedup, {k: sorted(v) for k, v in icit_to_hyb_seqs.items()}),
        ("HYB", hyb_objs_full, hyb_objs_dedup, {k: sorted(v) for k, v in hyb_to_icit_seqs.items()}),
    ]:
        for dom_name, dom_types in domains_7a:
            sub_f = [o for o in objs_f if o["type"] in dom_types]
            sub_d = [o for o in objs_d if o["type"] in dom_types]
            sum_f, obs_f = run_7a_domain(sub_f, dom_name, inv_name, "Full", rng)
            sum_d, obs_d = run_7a_domain(sub_d, dom_name, inv_name, "Strict_Dedup", rng)
            summaries_7a.extend([sum_f, sum_d])
            tables_7a[inv_name][dom_name] = build_7a_triangulation_table(obs_f, obs_d, signlist, seq_map)

    apply_fdr_to_7a(summaries_7a)

    # -----------------------------------------------------------------------
    # Test 7B: Opposite Face of [Full-Height Stroke] + [M77:328 / ICIT:700]
    # -----------------------------------------------------------------------
    icit_seals_dedup = dedup_icit_faces([f for f in corpora["icit_faces"] if f["type"] == "SEAL:S"])
    hyb_seals_dedup = dedup_icit_faces([f for f in corpora["hyb_faces"] if f["type"] == "SEAL:S"])
    icit_seal_seqs = {f["seq"] for f in icit_seals_dedup}
    hyb_seal_seqs = {f["seq"] for f in hyb_seals_dedup}

    m77_single_non328 = {
        o["face_seqs"][0]
        for o in m77_objs_dedup
        if len(o["face_seqs"]) == 1 and "M77:328" not in o["face_seqs"][0]
    }

    icit_tab_objs_f = [o for o in icit_objs_full if o["type"] in TABLET_TYPES]
    icit_tab_objs_d = [o for o in icit_objs_dedup if o["type"] in TABLET_TYPES]
    hyb_tab_objs_f = [o for o in hyb_objs_full if o["type"] in TABLET_TYPES]
    hyb_tab_objs_d = [o for o in hyb_objs_dedup if o["type"] in TABLET_TYPES]

    def has_bg(seq: tuple[str, ...], strokes: set[str], tgt: str) -> bool:
        return any(a in strokes and b == tgt for a, b in zip(seq, seq[1:]))

    icit_nonf_ib = [
        f["seq"] for f in corpora["icit_faces"]
        if f["type"] in ("TAB:I", "TAB:B") and not has_bg(f["seq"], ICIT_FULL_STROKES, "ICIT:700")
    ]
    hyb_nonf_ib = [
        f["seq"] for f in corpora["hyb_faces"]
        if f["type"] in ("TAB:I", "TAB:B") and not has_bg(f["seq"], {icit_to_hyb_s for icit_to_hyb_s in [signlist["icit_to_hyb"].get(x, f"HYB:{x.split(':')[1]}") for x in ICIT_FULL_STROKES]}, "HYB:700")
    ]
    m77_nonf_multi = [
        f["seq"]
        for o in m77_objs_full if len(o["face_seqs"]) >= 2
        for f in o["faces"] if not has_bg(f["seq"], M77_FULL_STROKES, "M77:328")
    ]

    hyb_full_strokes = {signlist["icit_to_hyb"].get(x, f"HYB:{x.split(':')[1]}") for x in ICIT_FULL_STROKES}

    results_7b: list[dict[str, Any]] = []
    for formula_mode in ("exact_2sign", "containing_bigram"):
        results_7b.append(
            run_7b_case(
                icit_tab_objs_f, icit_tab_objs_d, icit_seal_seqs, icit_nonf_ib,
                ICIT_FULL_STROKES, "ICIT:700", "ICIT:740", formula_mode, "Raw_ICIT",
                rng, is_icit_tablet=True, signlist=signlist,
            )
        )
        results_7b.append(
            run_7b_case(
                hyb_tab_objs_f, hyb_tab_objs_d, hyb_seal_seqs, hyb_nonf_ib,
                hyb_full_strokes, "HYB:700", "HYB:740", formula_mode, "HYB",
                rng, is_icit_tablet=True, signlist=signlist,
            )
        )
        results_7b.append(
            run_7b_case(
                m77_objs_full, m77_objs_dedup, m77_single_non328, m77_nonf_multi,
                M77_FULL_STROKES, "M77:328", "M77:342", formula_mode, "Raw_M77",
                rng, is_icit_tablet=False, signlist=None,
            )
        )

    apply_fdr_to_7b(results_7b)

    # -----------------------------------------------------------------------
    # Test 7C: Tablet <-> Seal Vocabulary Bridge
    # -----------------------------------------------------------------------
    classes_7c = [
        ("TAB:C", {"TAB:C"}),
        ("TAB:I", {"TAB:I"}),
        ("TAB:B", {"TAB:B"}),
        ("TAB:C/I/B", {"TAB:C", "TAB:I", "TAB:B"}),
    ]
    results_7c: list[dict[str, Any]] = []

    for inv_name, faces_all, objs_f, objs_d, seal_seqs, tok_700 in [
        ("Raw_ICIT", corpora["icit_faces"], icit_objs_full, icit_objs_dedup, icit_seal_seqs, "ICIT:700"),
        ("HYB", corpora["hyb_faces"], hyb_objs_full, hyb_objs_dedup, hyb_seal_seqs, "HYB:700"),
    ]:
        for cls_name, cls_types in classes_7c:
            faces_full_cls = [f["seq"] for f in faces_all if f["type"] in cls_types]
            faces_dedup_cls = [f["seq"] for f in dedup_icit_faces([f for f in faces_all if f["type"] in cls_types])]
            two_full = [o["face_seqs"] for o in objs_f if len(o["face_seqs"]) == 2 and o["type"] in cls_types]
            two_dedup = [o["face_seqs"] for o in objs_d if len(o["face_seqs"]) == 2 and o["type"] in cls_types]

            results_7c.append(run_7c_class(faces_full_cls, two_full, seal_seqs, tok_700, cls_name, inv_name, "Full", rng))
            results_7c.append(run_7c_class(faces_dedup_cls, two_dedup, seal_seqs, tok_700, cls_name, inv_name, "Strict_Dedup", rng))

    apply_fdr_to_7c(results_7c)

    # -----------------------------------------------------------------------
    # Sheet 04 Export (for render_visual_contact_sheets.py)
    # -----------------------------------------------------------------------
    icit_7b_exact = next(r for r in results_7b if r["inventory"] == "Raw_ICIT" and r["formula_mode"] == "exact_2sign")
    m77_7b_exact = next(r for r in results_7b if r["inventory"] == "Raw_M77" and r["formula_mode"] == "exact_2sign")

    sheet04_export = {
        "description": "Top verified Test 7A triangulation sets (TAB:C and TAB:I/B) and Test 7B [Stroke]+700/328 opposite faces with M77 concordances for Sheet 04 rendering.",
        "test_7a_top_triangulations": {
            "tab_c_icit": tables_7a["Raw_ICIT"]["TAB:C"][:15],
            "tab_ib_icit": tables_7a["Raw_ICIT"]["TAB:I/B"][:20],
        },
        "test_7b_stroke_700_328_opposite_faces": {
            "icit_exact_formula_dedup_top": icit_7b_exact["dedup"]["top_opposite_faces"][:20],
            "icit_exact_formula_full_top": icit_7b_exact["full"]["top_opposite_faces"][:20],
            "m77_exact_formula_dedup_top": m77_7b_exact["dedup"]["top_opposite_faces"][:20],
            "m77_exact_formula_full_top": m77_7b_exact["full"]["top_opposite_faces"][:20],
        },
    }

    out = {
        "metadata": {
            "experiment": "exp07_internal_rosetta_bipartite_graph",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "corpus_counts": {
                "icit_faces": len(corpora["icit_faces"]),
                "icit_objects_full": len(icit_objs_full),
                "icit_objects_dedup": len(icit_objs_dedup),
                "icit_excluded": corpora["icit_excluded"],
                "m77_faces": len(corpora["m77_faces"]),
                "m77_objects_full": len(m77_objs_full),
                "m77_objects_dedup": len(m77_objs_dedup),
                "m77_excluded": corpora["m77_excluded"],
                "icit_seal_s_dedup_seqs": len(icit_seal_seqs),
                "hyb_seal_s_dedup_seqs": len(hyb_seal_seqs),
                "m77_single_non328_dedup_seqs": len(m77_single_non328),
            },
        },
        "test_7a": {
            "summaries": summaries_7a,
            "tables": tables_7a,
        },
        "test_7b": {
            "results": results_7b,
        },
        "test_7c": {
            "results": results_7c,
        },
        "sheet04_export": sheet04_export,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(generate_markdown_report(out), encoding="utf-8")

    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
