#!/usr/bin/env python3
"""
Experiment 15: Path C Deep Detective Investigation (Phase 7 Track 3)
  - 15A: Stoneware Bangles (BNGL) & Pottery (POT) forensic census, repetition,
         kiln/site clustering, overlap, and subtype syntax tests.
  - 15B: Mature Square (SEAL:S) vs. Late Rectangular (SEAL:R) iconography-loss
         shift: metadata audit, opener/closer/bigram/stroke/740-medial shifts,
         motif-free SEAL:S check, and site-stratified controls.
  - 15C: Anatomy of Fish vs. NonFish-13 sub-communities across SEAL:S, SEAL:R,
         and TAB:C (left headers, right closers, relative position, sites,
         iconographic motifs, and site-controlled permutations).
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import datetime
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

SEED = 20261515
N_PERM = 2000
Q_FDR = 0.01

OUT_JSON = ROOT / "reports" / "exp15_pathC_detective_deep_dive.json"
OUT_MD = ROOT / "reports" / "exp15_pathC_detective_deep_dive.md"


def perm_test_by_len(
    target_recs: list[dict],
    control_recs: list[dict],
    val_fn,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    t_by: dict[int, list[float]] = defaultdict(list)
    c_by: dict[int, list[float]] = defaultdict(list)
    for r in target_recs:
        t_by[len(r["seq"])].append(float(val_fn(r)))
    for r in control_recs:
        c_by[len(r["seq"])].append(float(val_fn(r)))
    return cc.stratified_permutation_test(t_by, c_by, rng, n_perm=n_perm, alternative=alternative)


def perm_test_flat(
    target_vals: list[float],
    control_vals: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    return cc.stratified_permutation_test({0: target_vals}, {0: control_vals}, rng, n_perm=n_perm, alternative="two-sided")


def run_feature_family(
    target_recs: list[dict],
    control_recs: list[dict],
    features: list[tuple[str, Any]],
    rng: np.random.Generator,
    stratified_by_len: bool = True,
) -> list[dict[str, Any]]:
    rows = []
    for fname, fn in features:
        if stratified_by_len:
            res = perm_test_by_len(target_recs, control_recs, fn, rng)
        else:
            res = perm_test_flat([float(fn(r)) for r in target_recs], [float(fn(r)) for r in control_recs], rng)
        rows.append({"feature": fname, **res})
    qs = cc.benjamini_hochberg([r["p_perm"] for r in rows])
    for r, q in zip(rows, qs):
        r["q_BH"] = q
        r["sig"] = q <= Q_FDR
    return rows


# ---------------------------------------------------------------------------
# 15A: BNGL & POT
# ---------------------------------------------------------------------------

def run_15a_bngl_pot(
    raw_dom: list[dict],
    ssets: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    jar = ssets["jar"]
    fish = ssets["fish"]
    nf13 = ssets["nonfish13"]
    strokes = ssets["stroke_all"]

    bngl_raw = [r for r in raw_dom if r["artifact_class"] == "BNGL"]
    bngl_ded = cc.dedup_records_global(bngl_raw)
    bngl_ge2 = [r for r in bngl_ded if len(r["seq"]) >= 2]

    seals_ded = cc.dedup_records_global([r for r in raw_dom if r["artifact_class"] == "SEAL:S"])
    seals_ge2 = [r for r in seals_ded if len(r["seq"]) >= 2]
    sealr_ded = cc.dedup_records_global([r for r in raw_dom if r["artifact_class"] == "SEAL:R"])
    sealr_ge2 = [r for r in sealr_ded if len(r["seq"]) >= 2]
    pot_raw = [r for r in raw_dom if r["artifact_class"] == "POT"]
    pot_ded = cc.dedup_records_global(pot_raw)

    # Exact-sequence lookup in all other registers (dedup)
    by_class_seqs: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for r in raw_dom:
        if r["artifact_class"] != "BNGL":
            by_class_seqs[r["artifact_class"]].add(tuple(r["seq"]))

    by_seq_raw_bngl: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for r in bngl_raw:
        by_seq_raw_bngl[tuple(r["seq"])].append(r)

    census_rows = []
    same_site_area_repeats = []
    for r in sorted(bngl_ded, key=lambda x: (-len(x["seq"]), -x.get("dedup_count", 1), tuple(x["seq"]))):
        tup = tuple(r["seq"])
        occs = by_seq_raw_bngl[tup]
        sites = Counter(o["site"] for o in occs)
        areas = Counter(f"{o['site']}|{o['mound']}|{o['area_section']}" for o in occs)
        matching_regs = sorted([cls for cls, sset in by_class_seqs.items() if tup in sset])
        row = {
            "id": r["id"],
            "seq": list(tup),
            "L": len(tup),
            "raw_count": len(occs),
            "sites": dict(sites),
            "locations": dict(areas),
            "matching_other_registers": matching_regs,
            "has_adj_repeat": any(tup[i] == tup[i + 1] for i in range(len(tup) - 1)),
            "has_any_repeat": len(set(tup)) < len(tup),
            "raw_types": sorted({o["raw_type"] for o in occs}),
            "materials": sorted({o["material"] for o in occs}),
        }
        census_rows.append(row)
        if len(occs) >= 2:
            same_site_area_repeats.append(row)

    # LM scoring on SEAL:S and SEAL:R (non-LOO since BNGL is disjoint class)
    lm_s = cc.build_lm_counts([r["seq"] for r in seals_ge2])
    lm_r = cc.build_lm_counts([r["seq"] for r in sealr_ge2])
    top5_s_fin = {s for s, _ in Counter(r["seq"][-1] for r in seals_ge2).most_common(5)}

    def add_lm_scores(recs: list[dict], is_s: bool, is_r: bool) -> dict[str, dict[str, float]]:
        out = {}
        for r in recs:
            sc_s = cc.score_sequence(r["seq"], lm_s, is_loo=is_s)
            sc_r = cc.score_sequence(r["seq"], lm_r, is_loo=is_r)
            out[r["id"]] = {
                "bg_bnd_S": sc_s["bigram_surprisal_boundary_bits"],
                "bg_int_S": sc_s["bigram_surprisal_internal_bits"],
                "bg_bnd_R": sc_r["bigram_surprisal_boundary_bits"],
            }
        return out

    scores_bngl = add_lm_scores(bngl_ge2, False, False)
    scores_s = add_lm_scores(seals_ge2, True, False)
    scores_r = add_lm_scores(sealr_ge2, False, True)

    def make_bngl_feats(sc_map: dict[str, dict[str, float]]) -> list[tuple[str, Any]]:
        return [
            ("adj_repeat", lambda r: any(r["seq"][i] == r["seq"][i + 1] for i in range(len(r["seq"]) - 1))),
            ("any_repeat", lambda r: len(set(r["seq"])) < len(r["seq"])),
            ("jar_740_final", lambda r: r["seq"][-1] == jar),
            ("jar_740_anywhere", lambda r: jar in r["seq"]),
            ("top5_S_final", lambda r: r["seq"][-1] in top5_s_fin),
            ("has_fish", lambda r: any(s in fish for s in r["seq"])),
            ("has_nonfish13", lambda r: any(s in nf13 for s in r["seq"])),
            ("has_stroke_all", lambda r: any(s in strokes for s in r["seq"])),
            ("bg_bnd_S", lambda r: sc_map[r["id"]]["bg_bnd_S"]),
            ("bg_bnd_R", lambda r: sc_map[r["id"]]["bg_bnd_R"]),
        ]

    bngl_vs_s = run_feature_family(bngl_ge2, seals_ge2, make_bngl_feats(scores_bngl | scores_s), rng, stratified_by_len=True)
    bngl_vs_r = run_feature_family(bngl_ge2, sealr_ge2, make_bngl_feats(scores_bngl | scores_r), rng, stratified_by_len=True)

    # Mohenjo-daro controlled check
    bngl_md = [r for r in bngl_ge2 if r["site"] == "Mohenjo-daro"]
    seals_md = [r for r in seals_ge2 if r["site"] == "Mohenjo-daro"]
    bngl_vs_s_md = run_feature_family(bngl_md, seals_md, make_bngl_feats(scores_bngl | scores_s), rng, stratified_by_len=True)

    # Sign inventory overlap
    bngl_toks = {s for r in bngl_ded for s in r["seq"]}
    s_toks = {s for r in seals_ded for s in r["seq"]}
    r_toks = {s for r in sealr_ded for s in r["seq"]}
    tab_ib_toks = {s for r in raw_dom if r["artifact_class"] in {"TAB:I", "TAB:B"} for s in r["seq"]}
    pot_toks = {s for r in pot_ded for s in r["seq"]}

    def overlap_stats(ref_toks: set[str]) -> dict[str, Any]:
        inter = bngl_toks & ref_toks
        return {
            "bngl_vocab": len(bngl_toks),
            "ref_vocab": len(ref_toks),
            "shared_types": len(inter),
            "bngl_type_coverage": float(len(inter) / len(bngl_toks)) if bngl_toks else 0.0,
            "jaccard": float(len(inter) / len(bngl_toks | ref_toks)) if (bngl_toks | ref_toks) else 0.0,
        }

    # Exact L=1 vs L>=2 overlap summary
    bngl_l1 = [r for r in bngl_ded if len(r["seq"]) == 1]
    pot_subtypes: dict[str, Any] = {}
    by_ptype: dict[str, list[dict]] = defaultdict(list)
    for r in pot_raw:
        by_ptype[r["raw_type"]].append(r)

    for ptype, raw_list in sorted(by_ptype.items(), key=lambda kv: -len(kv[1])):
        ded_list = cc.dedup_records_global(raw_list)
        ge2_list = [r for r in ded_list if len(r["seq"]) >= 2]
        sc_p = add_lm_scores(ge2_list, False, False)
        pot_subtypes[ptype] = {
            "raw_n": len(raw_list),
            "dedup_n": len(ded_list),
            "dedup_L1": sum(1 for r in ded_list if len(r["seq"]) == 1),
            "dedup_Lge2": len(ge2_list),
            "top_sites": dict(Counter(r["site"] for r in ded_list).most_common(6)),
            "jar_740_final_dedup_Lge2": float(np.mean([r["seq"][-1] == jar for r in ge2_list])) if ge2_list else 0.0,
            "top5_S_final_dedup_Lge2": float(np.mean([r["seq"][-1] in top5_s_fin for r in ge2_list])) if ge2_list else 0.0,
            "fish_or_nf13_dedup_Lge2": float(np.mean([any(s in fish or s in nf13 for s in r["seq"]) for r in ge2_list])) if ge2_list else 0.0,
            "mean_bg_bnd_S": float(np.mean([sc_p[r["id"]]["bg_bnd_S"] for r in ge2_list])) if ge2_list else 0.0,
        }

    pot_ge2 = [r for r in pot_ded if len(r["seq"]) >= 2]
    pot_tg_ge2 = [r for r in cc.dedup_records_global([x for x in pot_raw if x["raw_type"] == "POT:T:g"]) if len(r["seq"]) >= 2]
    pot_other_ge2 = [r for r in cc.dedup_records_global([x for x in pot_raw if x["raw_type"] != "POT:T:g"]) if len(r["seq"]) >= 2]
    sc_pot_all = add_lm_scores(pot_ge2, False, False)
    sc_pot_tg = add_lm_scores(pot_tg_ge2, False, False)
    sc_pot_oth = add_lm_scores(pot_other_ge2, False, False)
    pot_vs_s = run_feature_family(pot_ge2, seals_ge2, make_bngl_feats(sc_pot_all | scores_s), rng, stratified_by_len=True)
    pot_tg_vs_oth = run_feature_family(pot_tg_ge2, pot_other_ge2, make_bngl_feats(sc_pot_tg | sc_pot_oth), rng, stratified_by_len=True)

    return {
        "bngl_counts": {
            "raw_n": len(bngl_raw),
            "dedup_n": len(bngl_ded),
            "dedup_L1": len(bngl_l1),
            "dedup_Lge2": len(bngl_ge2),
            "sites_raw": dict(Counter(r["site"] for r in bngl_raw).most_common()),
            "sites_dedup": dict(Counter(r["site"] for r in bngl_ded).most_common()),
            "bngl_raw_types": dict(Counter(r["raw_type"] for r in bngl_raw)),
            "bngl_len_dist_dedup": dict(sorted(Counter(len(r["seq"]) for r in bngl_ded).items())),
        },
        "bngl_full_dedup_census": census_rows,
        "bngl_repeated_sequences": same_site_area_repeats,
        "bngl_vocab_overlap": {
            "vs_SEAL_S": overlap_stats(s_toks),
            "vs_SEAL_R": overlap_stats(r_toks),
            "vs_TAB_I_B": overlap_stats(tab_ib_toks),
            "vs_POT": overlap_stats(pot_toks),
        },
        "bngl_Lge2_vs_SEAL_S": bngl_vs_s,
        "bngl_Lge2_vs_SEAL_R": bngl_vs_r,
        "bngl_Lge2_vs_SEAL_S_mohenjodaro_only": bngl_vs_s_md,
        "pot_counts": {"raw_n": len(pot_raw), "dedup_n": len(pot_ded), "dedup_Lge2": len(pot_ge2)},
        "pot_subtypes": pot_subtypes,
        "pot_Lge2_vs_SEAL_S": pot_vs_s,
        "pot_Tg_vs_other_POT": pot_tg_vs_oth,
    }


# ---------------------------------------------------------------------------
# 15B: SEAL:S vs SEAL:R
# ---------------------------------------------------------------------------

def run_15b_seal_r_vs_s(
    raw_dom: list[dict],
    ssets: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    jar = ssets["jar"]
    fish = ssets["fish"]
    nf13 = ssets["nonfish13"]
    strokes_p14 = ssets["stroke_partial_1_4"]
    strokes_f14 = ssets["stroke_full_1_4"]
    strokes_hi = ssets["stroke_higher"]
    strokes_all = ssets["stroke_all"]
    openers = ssets["openers"]
    prefix = jar.split(":")[0]
    s013 = f"{prefix}:013"
    s002 = f"{prefix}:002"

    r_raw = [r for r in raw_dom if r["artifact_class"] == "SEAL:R"]
    s_raw = [r for r in raw_dom if r["artifact_class"] == "SEAL:S"]
    r_ded = cc.dedup_records_global(r_raw)
    s_ded = cc.dedup_records_global(s_raw)
    r_ge2 = [r for r in r_ded if len(r["seq"]) >= 2]
    s_ge2 = [r for r in s_ded if len(r["seq"]) >= 2]

    non_none_r = [
        {"id": r["id"], "site": r["site"], "symbol": r["symbol"], "raw_type": r["raw_type"], "seq": r["seq"]}
        for r in r_raw if r["symbol"] != "None"
    ]
    r_strict_ge2 = [r for r in cc.dedup_records_global([x for x in r_raw if x["symbol"] == "None"]) if len(r["seq"]) >= 2]
    s_motif_bearing_ge2 = [r for r in cc.dedup_records_global([x for x in s_raw if x["symbol"] != "None"]) if len(r["seq"]) >= 2]
    s_motif_free_ge2 = [r for r in cc.dedup_records_global([x for x in s_raw if x["symbol"] == "None"]) if len(r["seq"]) >= 2]

    top5_s_fin = {s for s, _ in Counter(r["seq"][-1] for r in s_ge2).most_common(5)}

    macro_feats = [
        ("jar_740_final", lambda r: r["seq"][-1] == jar),
        ("jar_740_medial", lambda r: jar in r["seq"][:-1]),
        ("jar_740_anywhere", lambda r: jar in r["seq"]),
        ("top5_S_final", lambda r: r["seq"][-1] in top5_s_fin),
        ("has_fish", lambda r: any(s in fish for s in r["seq"])),
        ("has_nonfish13", lambda r: any(s in nf13 for s in r["seq"])),
        ("has_fish_or_nf13", lambda r: any(s in fish or s in nf13 for s in r["seq"])),
        ("has_stroke_partial_1_4", lambda r: any(s in strokes_p14 for s in r["seq"])),
        ("has_stroke_full_1_4", lambda r: any(s in strokes_f14 for s in r["seq"])),
        ("has_stroke_higher", lambda r: any(s in strokes_hi for s in r["seq"])),
        ("has_stroke_013", lambda r: s013 in r["seq"]),
        ("has_stroke_002", lambda r: s002 in r["seq"]),
        ("has_stroke_all", lambda r: any(s in strokes_all for s in r["seq"])),
        ("opener_090_091_097_at_pos0", lambda r: r["seq"][0] in openers),
    ]

    macro_r_vs_s = run_feature_family(r_ge2, s_ge2, macro_feats, rng, stratified_by_len=True)
    macro_rstrict_vs_smotif = run_feature_family(r_strict_ge2, s_motif_bearing_ge2, macro_feats, rng, stratified_by_len=True)
    macro_smotiffree_vs_smotif = run_feature_family(s_motif_free_ge2, s_motif_bearing_ge2, macro_feats, rng, stratified_by_len=True)

    # Site-stratified macro check (Mohenjo-daro & Harappa separately)
    r_md = [r for r in r_ge2 if r["site"] == "Mohenjo-daro"]
    s_md = [r for r in s_ge2 if r["site"] == "Mohenjo-daro"]
    r_ha = [r for r in r_ge2 if r["site"] == "Harappa"]
    s_ha = [r for r in s_ge2 if r["site"] == "Harappa"]
    macro_md = run_feature_family(r_md, s_md, macro_feats, rng, stratified_by_len=True)
    macro_ha = run_feature_family(r_ha, s_ha, macro_feats, rng, stratified_by_len=True)

    # Sign-level unigram, opener (pos 0), closer (pos -1), internal bigram screens
    u_counts = Counter(tok for r in (r_ge2 + s_ge2) for tok in set(r["seq"]))
    cand_u = sorted([tok for tok, c in u_counts.items() if c >= 8])
    unigram_screen = sorted(
        run_feature_family(r_ge2, s_ge2, [(t, (lambda tok: (lambda r: tok in r["seq"]))(t)) for t in cand_u], rng, True),
        key=lambda x: (x["p_perm"], -abs(x["obs_diff"])),
    )

    op_counts = Counter(r["seq"][0] for r in (r_ge2 + s_ge2))
    cand_op = sorted([tok for tok, c in op_counts.items() if c >= 6])
    opener_screen = sorted(
        run_feature_family(r_ge2, s_ge2, [(t, (lambda tok: (lambda r: r["seq"][0] == tok))(t)) for t in cand_op], rng, True),
        key=lambda x: (x["p_perm"], -abs(x["obs_diff"])),
    )

    cl_counts = Counter(r["seq"][-1] for r in (r_ge2 + s_ge2))
    cand_cl = sorted([tok for tok, c in cl_counts.items() if c >= 6])
    closer_screen = sorted(
        run_feature_family(r_ge2, s_ge2, [(t, (lambda tok: (lambda r: r["seq"][-1] == tok))(t)) for t in cand_cl], rng, True),
        key=lambda x: (x["p_perm"], -abs(x["obs_diff"])),
    )

    bg_counts = Counter(bg for r in (r_ge2 + s_ge2) for bg in set(zip(r["seq"], r["seq"][1:])))
    cand_bg = sorted([bg for bg, c in bg_counts.items() if c >= 6])
    bigram_screen = sorted(
        run_feature_family(
            r_ge2,
            s_ge2,
            [(f"{bg[0]}>{bg[1]}", (lambda p: (lambda r: p in zip(r["seq"], r["seq"][1:])))(bg)) for bg in cand_bg],
            rng,
            True,
        ),
        key=lambda x: (x["p_perm"], -abs(x["obs_diff"])),
    )

    return {
        "counts": {
            "SEAL_R_raw": len(r_raw),
            "SEAL_R_dedup": len(r_ded),
            "SEAL_R_dedup_Lge2": len(r_ge2),
            "SEAL_R_strict_motif_free_Lge2": len(r_strict_ge2),
            "SEAL_S_dedup_Lge2": len(s_ge2),
            "SEAL_S_motif_bearing_Lge2": len(s_motif_bearing_ge2),
            "SEAL_S_motif_free_Lge2": len(s_motif_free_ge2),
            "SEAL_R_sites_raw": dict(Counter(r["site"] for r in r_raw).most_common(12)),
            "SEAL_R_sites_dedup": dict(Counter(r["site"] for r in r_ded).most_common(12)),
            "SEAL_R_symbols_raw": dict(Counter(r["symbol"] for r in r_raw)),
            "SEAL_R_time_raw": dict(Counter(r["time"] for r in r_raw)),
            "SEAL_R_period_raw": dict(Counter(r["period"] for r in r_raw)),
            "SEAL_R_materials_raw": dict(Counter(r["material"] for r in r_raw)),
            "SEAL_R_declared_sides_raw": dict(Counter(r["declared_sides"] for r in r_raw)),
            "SEAL_R_top10_openers": Counter(r["seq"][0] for r in r_ge2).most_common(10),
            "SEAL_S_top10_openers": Counter(r["seq"][0] for r in s_ge2).most_common(10),
            "SEAL_R_top10_closers": Counter(r["seq"][-1] for r in r_ge2).most_common(10),
            "SEAL_S_top10_closers": Counter(r["seq"][-1] for r in s_ge2).most_common(10),
        },
        "non_none_seal_r_rows": non_none_r,
        "macro_r_vs_s": macro_r_vs_s,
        "macro_rstrict_vs_smotif": macro_rstrict_vs_smotif,
        "macro_smotiffree_vs_smotif": macro_smotiffree_vs_smotif,
        "macro_mohenjodaro_only": macro_md,
        "macro_harappa_only": macro_ha,
        "unigram_screen_top25": unigram_screen[:25],
        "opener_screen_top20": opener_screen[:20],
        "closer_screen_top20": closer_screen[:20],
        "bigram_screen_top25": bigram_screen[:25],
    }


# ---------------------------------------------------------------------------
# 15C: Fish vs NonFish-13 Sub-Communities
# ---------------------------------------------------------------------------

def run_15c_fish_vs_nf13(
    raw_dom: list[dict],
    ssets: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    fish = ssets["fish"]
    nf13 = ssets["nonfish13"]
    jar = ssets["jar"]
    vessel = ssets["vessel"]
    strokes_p14 = ssets["stroke_partial_1_4"]
    strokes_f14 = ssets["stroke_full_1_4"]
    strokes_all = ssets["stroke_all"]
    prefix = jar.split(":")[0]
    s390 = f"{prefix}:390"
    s090 = f"{prefix}:090"
    s520 = f"{prefix}:520"
    s527 = f"{prefix}:527"
    s220 = f"{prefix}:220"

    def stratum(seq: list[str]) -> str:
        hf = any(s in fish for s in seq)
        hn = any(s in nf13 for s in seq)
        if hf and hn:
            return "Both"
        if hf:
            return "Fish_only"
        if hn:
            return "NonFish13_only"
        return "Neither"

    # Register trajectory (dedup L>=2)
    reg_traj: dict[str, dict[str, Any]] = {}
    for cls in ["SEAL:S", "SEAL:R", "TAB:C", "TAB:I", "TAB:B", "BNGL", "POT"]:
        sub = [r for r in cc.dedup_records_global([x for x in raw_dom if x["artifact_class"] == cls]) if len(r["seq"]) >= 2]
        c = Counter(stratum(r["seq"]) for r in sub)
        n = len(sub)
        reg_traj[cls] = {
            "n_Lge2": n,
            "counts": dict(c),
            "pct_fish_only": float(100 * c["Fish_only"] / n) if n else 0.0,
            "pct_nf13_only": float(100 * c["NonFish13_only"] / n) if n else 0.0,
            "pct_both": float(100 * c["Both"] / n) if n else 0.0,
        }

    def analyze_class_pair(cls: str) -> dict[str, Any]:
        ded = [r for r in cc.dedup_records_global([x for x in raw_dom if x["artifact_class"] == cls]) if len(r["seq"]) >= 2]
        fo = [r for r in ded if stratum(r["seq"]) == "Fish_only"]
        no = [r for r in ded if stratum(r["seq"]) == "NonFish13_only"]
        bo = [r for r in ded if stratum(r["seq"]) == "Both"]

        target_set = fish | nf13

        def left_neighbor(r: dict, target: frozenset[str]) -> str | None:
            for i, tok in enumerate(r["seq"]):
                if tok in target:
                    return "<START>" if i == 0 else r["seq"][i - 1]
            return None

        def right_neighbor(r: dict, target: frozenset[str]) -> str | None:
            for i, tok in enumerate(r["seq"]):
                if tok in target:
                    return "<END>" if i == len(r["seq"]) - 1 else r["seq"][i + 1]
            return None

        def rel_pos(r: dict, target: frozenset[str]) -> float:
            vals = [i / (len(r["seq"]) - 1) for i, tok in enumerate(r["seq"]) if tok in target]
            return float(np.mean(vals)) if vals else 0.5

        feats = [
            ("closer_jar_740", lambda r: r["seq"][-1] == jar),
            ("closer_390", lambda r: r["seq"][-1] == s390),
            ("closer_090", lambda r: r["seq"][-1] == s090),
            ("closer_vessel_700", lambda r: r["seq"][-1] == vessel),
            ("closer_520", lambda r: r["seq"][-1] == s520),
            ("closer_527", lambda r: r["seq"][-1] == s527),
            ("closer_220", lambda r: r["seq"][-1] == s220),
            ("left_is_START", lambda r: left_neighbor(r, target_set) == "<START>"),
            ("left_is_stroke_partial_1_4", lambda r: left_neighbor(r, target_set) in strokes_p14),
            ("left_is_stroke_full_1_4", lambda r: left_neighbor(r, target_set) in strokes_f14),
            ("left_is_any_stroke", lambda r: left_neighbor(r, target_set) in strokes_all),
            ("left_is_817", lambda r: left_neighbor(r, target_set) == f"{prefix}:817"),
            ("left_is_060", lambda r: left_neighbor(r, target_set) == f"{prefix}:060"),
            ("right_is_END", lambda r: right_neighbor(r, target_set) == "<END>"),
            ("right_is_740", lambda r: right_neighbor(r, target_set) == jar),
            ("rel_pos_mean", lambda r: rel_pos(r, target_set)),
            ("site_Mohenjo_daro", lambda r: r["site"] == "Mohenjo-daro"),
            ("site_Harappa", lambda r: r["site"] == "Harappa"),
            ("site_Lothal", lambda r: r["site"] == "Lothal"),
            ("site_Chanhu_daro", lambda r: r["site"] == "Chanhu-daro"),
            ("site_Kalibangan", lambda r: r["site"] == "Kalibangan"),
            ("motif_Unicorn_Bull1_star", lambda r: str(r["symbol"]).startswith("Bull1")),
            ("motif_None", lambda r: r["symbol"] == "None"),
            ("motif_Othr", lambda r: r["symbol"] == "Othr"),
            ("motif_Zebu_Gaur_Buff_Elep_Rhin", lambda r: r["symbol"] in {"Zebu", "Gaur", "Buff", "Elep", "Rhin", "Tigr"}),
        ]

        comp = run_feature_family(fo, no, feats, rng, stratified_by_len=True)

        # Site-controlled check inside Mohenjo-daro + Harappa
        fo_md = [r for r in fo if r["site"] == "Mohenjo-daro"]
        no_md = [r for r in no if r["site"] == "Mohenjo-daro"]
        comp_md = run_feature_family(fo_md, no_md, feats[:16], rng, stratified_by_len=True) if (fo_md and no_md) else []

        return {
            "n_Fish_only": len(fo),
            "n_NonFish13_only": len(no),
            "n_Both": len(bo),
            "top_closers_Fish_only": Counter(r["seq"][-1] for r in fo).most_common(8),
            "top_closers_NonFish13_only": Counter(r["seq"][-1] for r in no).most_common(8),
            "top_left_neighbors_Fish": Counter(left_neighbor(r, fish) for r in fo).most_common(10),
            "top_left_neighbors_NonFish13": Counter(left_neighbor(r, nf13) for r in no).most_common(10),
            "sites_Fish_only": Counter(r["site"] for r in fo).most_common(8),
            "sites_NonFish13_only": Counter(r["site"] for r in no).most_common(8),
            "motifs_Fish_only": Counter(r["symbol"] for r in fo).most_common(10),
            "motifs_NonFish13_only": Counter(r["symbol"] for r in no).most_common(10),
            "fish_only_vs_nonfish13_only": comp,
            "fish_only_vs_nonfish13_only_mohenjodaro": comp_md,
        }

    return {
        "register_trajectory": reg_traj,
        "SEAL_S": analyze_class_pair("SEAL:S"),
        "SEAL_R": analyze_class_pair("SEAL:R"),
        "TAB_C": analyze_class_pair("TAB:C"),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()

    raw_dom = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    hyb_dom = cc.load_icit_clean(sl, "HYB", exclude_nonlinear=True)["faces_domestic_linear"]
    ssets_raw = cc.get_sign_sets("Raw_ICIT")
    ssets_hyb = cc.get_sign_sets("HYB")

    print("[15A] Running BNGL & POT...", flush=True)
    res_15a = run_15a_bngl_pot(raw_dom, ssets_raw, rng)
    print("[15B] Running SEAL:S vs SEAL:R (Raw_ICIT)...", flush=True)
    res_15b_raw = run_15b_seal_r_vs_s(raw_dom, ssets_raw, rng)
    print("[15B] Running SEAL:S vs SEAL:R (HYB sensitivity)...", flush=True)
    res_15b_hyb = run_15b_seal_r_vs_s(hyb_dom, ssets_hyb, rng)
    print("[15C] Running Fish vs NonFish-13 (HYB primary)...", flush=True)
    res_15c_hyb = run_15c_fish_vs_nf13(hyb_dom, ssets_hyb, rng)
    print("[15C] Running Fish vs NonFish-13 (Raw_ICIT sensitivity)...", flush=True)
    res_15c_raw = run_15c_fish_vs_nf13(raw_dom, ssets_raw, rng)

    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp15_pathC_detective_deep_dive",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "runtime_seconds": runtime,
        },
        "exp15a_bngl_pot": res_15a,
        "exp15b_seal_r_vs_s_Raw_ICIT": res_15b_raw,
        "exp15b_seal_r_vs_s_HYB": res_15b_hyb,
        "exp15c_fish_vs_nf13_HYB": res_15c_hyb,
        "exp15c_fish_vs_nf13_Raw_ICIT": res_15c_raw,
    }

    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Exp 15 completed in {runtime:.2f}s -> {OUT_MD}", flush=True)


def render_md(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    a = rep["exp15a_bngl_pot"]
    b = rep["exp15b_seal_r_vs_s_Raw_ICIT"]
    c = rep["exp15c_fish_vs_nf13_HYB"]

    lines = [
        "# Experiment 15: Path C Detective Deep Dive (`BNGL`, `POT`, Late `SEAL:R`, and `Fish` vs. `NonFish-13`)",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}` | **Runtime:** `{m['runtime_seconds']:.2f} s`",
        "",
        "## 15A: Stoneware Bangles (`BNGL`) & Pottery (`POT`) Forensic Census",
        "",
        f"- **Counts:** `raw = {a['bngl_counts']['raw_n']}`, `dedup = {a['bngl_counts']['dedup_n']}` (`L=1: {a['bngl_counts']['dedup_L1']}`, `L>=2: {a['bngl_counts']['dedup_Lge2']}`).",
        f"- **Sites (raw):** `{a['bngl_counts']['sites_raw']}` | **Sites (dedup):** `{a['bngl_counts']['sites_dedup']}`",
        f"- **Vocab overlap:** `SEAL:S` `{a['bngl_vocab_overlap']['vs_SEAL_S']}` | `SEAL:R` `{a['bngl_vocab_overlap']['vs_SEAL_R']}` | `TAB:I/B` `{a['bngl_vocab_overlap']['vs_TAB_I_B']}` | `POT` `{a['bngl_vocab_overlap']['vs_POT']}`",
        "",
        "### Complete `BNGL` Globally Deduplicated Census (`n = 31`)",
        "",
        "| `L` | Sequence (`Raw_ICIT`) | `raw_n` | Locations (`site|mound|area`) | Matching Other Registers | Flags |",
        "|---:|---|---:|---|---|---|",
    ]
    for row in a["bngl_full_dedup_census"]:
        flags = []
        if row["has_adj_repeat"]:
            flags.append("ADJ_REPEAT")
        elif row["has_any_repeat"]:
            flags.append("REPEAT")
        lines.append(
            f"| {row['L']} | `{' '.join(row['seq'])}` | {row['raw_count']} | `{row['locations']}` | "
            f"`{', '.join(row['matching_other_registers']) if row['matching_other_registers'] else '-'}` | `{', '.join(flags) if flags else '-'}` |"
        )

    def feat_table(title: str, rows: list[dict]) -> None:
        lines.extend([
            "",
            f"### {title}",
            "",
            "| Feature | Target Mean | Control Mean | Diff | `z` | `p_perm` | `q_BH` | Sig |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for r in rows:
            lines.append(
                f"| `{r['feature']}` | {r['obs_target_mean']:.4f} | {r['obs_control_mean']:.4f} | "
                f"{r['obs_diff']:+.4f} | {r['z_score']:+.2f} | {r['p_perm']:.4f} | {r['q_BH']:.4f} | {'**YES**' if r['sig'] else 'no'} |"
            )

    feat_table("`BNGL` (`L>=2`) vs. `SEAL:S` (Length-Stratified)", a["bngl_Lge2_vs_SEAL_S"])
    feat_table("`BNGL` (`L>=2`) vs. `SEAL:S` — Mohenjo-daro Controlled", a["bngl_Lge2_vs_SEAL_S_mohenjodaro_only"])

    lines.extend([
        "",
        "### `POT` Subtypes (`raw_type` Breakdown)",
        "",
        "| `raw_type` | `raw_n` | `dedup_n` (`L>=2`) | `740` Final | Top-5 `S` Final | `Fish+13` | Mean `bg_bnd_S` | Top Sites |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for pt, pd in a["pot_subtypes"].items():
        lines.append(
            f"| `{pt}` | {pd['raw_n']} | {pd['dedup_n']} ({pd['dedup_Lge2']}) | "
            f"{pd['jar_740_final_dedup_Lge2']:.3f} | {pd['top5_S_final_dedup_Lge2']:.3f} | "
            f"{pd['fish_or_nf13_dedup_Lge2']:.3f} | {pd['mean_bg_bnd_S']:.3f} | `{pd['top_sites']}` |"
        )

    lines.extend([
        "",
        "## 15B: `SEAL:S` (Mature Square) vs. `SEAL:R` (Late Rectangular Bar Seal, `Raw_ICIT`)",
        "",
        f"- **Counts:** `SEAL:R raw = {b['counts']['SEAL_R_raw']}`, `dedup L>=2 = {b['counts']['SEAL_R_dedup_Lge2']}`, `strict motif-free L>=2 = {b['counts']['SEAL_R_strict_motif_free_Lge2']}`; `SEAL:S dedup L>=2 = {b['counts']['SEAL_S_dedup_Lge2']}` (`motif-free = {b['counts']['SEAL_S_motif_free_Lge2']}`).",
        f"- **Non-`None` `symbol` in `SEAL:R` (`raw`):** `{b['counts']['SEAL_R_symbols_raw']}`",
        f"- **`SEAL:R` periods/times:** `period={b['counts']['SEAL_R_period_raw']}`, `time={b['counts']['SEAL_R_time_raw']}`",
        f"- **`SEAL:R` top closers:** `{b['counts']['SEAL_R_top10_closers'][:6]}` vs `SEAL:S`: `{b['counts']['SEAL_S_top10_closers'][:6]}`",
        f"- **`SEAL:R` top openers:** `{b['counts']['SEAL_R_top10_openers'][:6]}` vs `SEAL:S`: `{b['counts']['SEAL_S_top10_openers'][:6]}`",
    ])
    feat_table("15B Macro Shift: `SEAL:R` vs. `SEAL:S` (Length-Stratified)", b["macro_r_vs_s"])
    feat_table("15B Sensitivity: Strict Motif-Free `SEAL:R` vs. Motif-Bearing `SEAL:S`", b["macro_rstrict_vs_smotif"])
    feat_table("15B Sensitivity: Motif-Free `SEAL:S` vs. Motif-Bearing `SEAL:S`", b["macro_smotiffree_vs_smotif"])
    feat_table("15B Site Control: Mohenjo-daro Only (`SEAL:R` vs. `SEAL:S`)", b["macro_mohenjodaro_only"])
    feat_table("15B Site Control: Harappa Only (`SEAL:R` vs. `SEAL:S`)", b["macro_harappa_only"])

    def screen_table(title: str, rows: list[dict], limit: int = 12) -> None:
        feat_table(title, rows[:limit])

    screen_table("15B Enriched/Depleted Unigrams (`SEAL:R` vs `SEAL:S`)", b["unigram_screen_top25"], 15)
    screen_table("15B Enriched/Depleted Openers (`pos 0`)", b["opener_screen_top20"], 12)
    screen_table("15B Enriched/Depleted Closers (`pos -1`)", b["closer_screen_top20"], 12)
    screen_table("15B Enriched/Depleted Internal Bigrams", b["bigram_screen_top25"], 12)

    lines.extend([
        "",
        "## 15C: Anatomy of `Fish` vs. `NonFish-13` Sub-Communities (`HYB` Primary)",
        "",
        "| Register | `n` (`L>=2`) | `Fish_only` (%) | `NonFish13_only` (%) | `Both` (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for cls, rd in c["register_trajectory"].items():
        lines.append(
            f"| `{cls}` | {rd['n_Lge2']} | {rd['counts'].get('Fish_only', 0)} ({rd['pct_fish_only']:.1f}%) | "
            f"{rd['counts'].get('NonFish13_only', 0)} ({rd['pct_nf13_only']:.1f}%) | {rd['counts'].get('Both', 0)} ({rd['pct_both']:.1f}%) |"
        )

    feat_table("15C `SEAL:S`: `Fish_only` vs. `NonFish13_only` (Length-Stratified)", c["SEAL_S"]["fish_only_vs_nonfish13_only"])
    feat_table("15C `SEAL:S` Mohenjo-daro Controlled: `Fish_only` vs. `NonFish13_only`", c["SEAL_S"]["fish_only_vs_nonfish13_only_mohenjodaro"])
    feat_table("15C `SEAL:R`: `Fish_only` vs. `NonFish13_only` (Length-Stratified)", c["SEAL_R"]["fish_only_vs_nonfish13_only"])
    feat_table("15C `TAB:C` Copper Tablets: `Fish_only` vs. `NonFish13_only`", c["TAB_C"]["fish_only_vs_nonfish13_only"])

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
