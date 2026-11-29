#!/usr/bin/env python3
"""
Experiment 23: Complexity-Controlled Late Harappan -> Megalithic Graffiti ->
Tamil-Brahmi Anti-Pareidolia Test.

  - 23A: Deterministic Zhang-Suen morphological complexity metric across all 417
         M77 glyph PNGs (`1.png` - `417.png`), calibrated against Yadav & Vahia
         (2011) Table-6 compounds (`n=28`) and Table-2 modifiers (`n_perm=2,000`,
         `q_BH <= 0.01`).
  - 23B: Late Harappan (`1900-1300 BCE`) survival & extinction test across Dossier
         05 verified records + raw ICIT Period 4/5 / Late / peripheral strata,
         contrasted against uniform M77 and Mature SEAL:S frequency-weighted nulls.
  - 23C: Megalithic complexity test, directional multi-sign order test (Sulur
         BM 1935.4.19.15 flagged UNDERPOWERED / DESCRIPTIVE at n_seq=1; plus
         needs_primary_check sensitivity n_seq=3) in BOTH R->L and L->R against
         2,000 random draws and exact L! sign permutations, plus Graffiti +
         Tamil-Brahmi co-occurrence audit.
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
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402
import exp16_diachronic_stratigraphy_and_origins as e16  # noqa: E402

SEED = 20262323
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12

LH_JSON = ROOT / "data" / "parsed" / "late_harappan_intermediaries_v1.json"
MEG_JSON = ROOT / "data" / "parsed" / "megalithic_graffiti_v1.json"
OUT_JSON = ROOT / "reports" / "exp23_late_harappan_megalithic_anti_pareidolia.json"
OUT_MD = ROOT / "reports" / "exp23_late_harappan_megalithic_anti_pareidolia.md"


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """Deterministic Zhang-Suen thinning on boolean foreground array (1px padded)."""
    img = np.pad(binary.astype(np.uint8), 1, mode="constant", constant_values=0)
    while True:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            # Transitions 0 -> 1 in clockwise order p2..p9..p2
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = np.zeros_like(center, dtype=np.uint8)
            for a, b in zip(seq, seq[1:]):
                transitions += ((a == 0) & (b == 1)).astype(np.uint8)

            if step == 0:
                cond_prod = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond_prod = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            mask = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond_prod
            if np.any(mask):
                img[1:-1, 1:-1][mask] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


def compute_m77_complexity_catalog() -> dict[str, Any]:
    """Compute objective morphological complexity features for all 417 M77 PNGs."""
    rows: list[dict[str, Any]] = []
    struct_8 = np.ones((3, 3), dtype=np.int32)
    struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    kernel_nb = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)

    for num in range(1, 418):
        fp = cc.PNG_DIR / f"{num}.png"
        assert fp.exists(), f"Missing M77 PNG: {fp}"
        arr = np.array(Image.open(fp).convert("L"), dtype=np.uint8)
        border_mean = float(np.mean(np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])))
        assert border_mean < 55.0, f"Unexpected non-dark background in {fp.name}: border={border_mean}"
        ink = arr > 128
        ys, xs = np.where(ink)
        assert len(ys) > 0, f"Empty glyph in {fp.name}"

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = ink[y0:y1, x0:x1]
        h, w = crop.shape
        diag = max(1.0, math.hypot(h, w))

        skel = zhang_suen_thinning(crop)
        skel_len = int(np.sum(skel))
        skel_norm = float(skel_len / diag)

        nb_cnt = ndimage.convolve(skel.astype(np.int32), kernel_nb, mode="constant", cval=0)
        junc_mask = skel & (nb_cnt >= 3)
        _, n_junc_clusters = ndimage.label(junc_mask, structure=struct_8)
        n_endpoints = int(np.sum(skel & (nb_cnt == 1)))

        # Enclosed background holes (pad by 1 white pixel so exterior is single component)
        bg_pad = np.pad(~crop, 1, mode="constant", constant_values=True)
        _, n_bg_comp = ndimage.label(bg_pad, structure=struct_4)
        euler_holes = max(0, int(n_bg_comp - 1))

        _, n_ink_comp = ndimage.label(crop, structure=struct_8)

        # 8x8 spatial ink entropy over cropped bbox
        grid = np.zeros((8, 8), dtype=np.float64)
        r_splits = np.array_split(np.arange(h), 8)
        c_splits = np.array_split(np.arange(w), 8)
        for ri, r_idx in enumerate(r_splits):
            if len(r_idx) == 0:
                continue
            for ci, c_idx in enumerate(c_splits):
                if len(c_idx) == 0:
                    continue
                grid[ri, ci] = float(np.sum(crop[np.ix_(r_idx, c_idx)]))
        tot_mass = float(np.sum(grid))
        probs = grid.ravel() / tot_mass if tot_mass > 0 else np.zeros(64)
        nz = probs[probs > 0]
        spatial_entropy = float(-np.sum(nz * np.log2(nz)) / math.log2(64.0))

        tok = f"M77:{num:03d}"
        yv_class = (
            "YV_Compound_T6" if tok in e16.YV_COMPOUND_M77
            else ("YV_Modified_T2" if tok in e16.YV_ALL_MODIFIED_M77 else "YV_Basic_Unmodified")
        )
        rows.append({
            "m77_tok": tok,
            "m77_num": num,
            "bbox_h": h,
            "bbox_w": w,
            "ink_pixels": int(np.sum(crop)),
            "skeleton_len": skel_len,
            "skeleton_norm": skel_norm,
            "junction_clusters": int(n_junc_clusters),
            "endpoints": n_endpoints,
            "euler_holes": euler_holes,
            "ink_components": int(n_ink_comp),
            "spatial_entropy": spatial_entropy,
            "yv_class": yv_class,
        })

    # Compute deterministic percentile-rank composite complexity score (0..100)
    feat_keys = ["skeleton_len", "junction_clusters", "endpoints", "euler_holes", "ink_components", "spatial_entropy"]
    n = len(rows)
    pct_matrix = np.zeros((n, len(feat_keys)), dtype=np.float64)
    for j, fk in enumerate(feat_keys):
        vals = np.array([r[fk] for r in rows], dtype=np.float64)
        # Average rank percentile (0..100)
        ranks = np.argsort(np.argsort(vals, kind="mergesort"), kind="mergesort").astype(np.float64)
        # Handle ties via scipy.stats.rankdata
        from scipy.stats import rankdata
        ranks = rankdata(vals, method="average") - 1.0
        pct_matrix[:, j] = 100.0 * (ranks / float(max(1, n - 1)))

    comp_scores = np.mean(pct_matrix, axis=1)
    q33, q67 = np.percentile(comp_scores, [33.3333, 66.6667])
    for i, r in enumerate(rows):
        sc = float(comp_scores[i])
        r["composite_complexity_score"] = sc
        if sc < q33:
            r["complexity_tier"] = "Tier1_Simple_Geometric"
        elif sc < q67:
            r["complexity_tier"] = "Tier2_Moderate_Pictographic"
        else:
            r["complexity_tier"] = "Tier3_Complex_Compound"

    by_tok = {r["m77_tok"]: r for r in rows}
    return {
        "n_glyphs": n,
        "tercile_thresholds": {"q33": float(q33), "q67": float(q67)},
        "by_tok": by_tok,
        "rows": rows,
    }


def perm_two_sample(
    vals_a: list[float],
    vals_b: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    na, nb = len(vals_a), len(vals_b)
    if na == 0 or nb == 0:
        return {"n_a": na, "n_b": nb, "mean_a": 0.0, "mean_b": 0.0, "obs_diff": 0.0, "z_score": 0.0, "p_perm": 1.0, "flag": "EMPTY"}
    comb = np.array(vals_a + vals_b, dtype=np.float64)
    ma = float(np.mean(comb[:na]))
    mb = float(np.mean(comb[na:]))
    obs_diff = ma - mb
    if float(np.ptp(comb)) <= TOL:
        return {"n_a": na, "n_b": nb, "mean_a": ma, "mean_b": mb, "obs_diff": 0.0, "z_score": 0.0, "p_perm": 1.0, "flag": "DEGENERATE_ZERO_VAR"}
    tot = float(np.sum(comb))
    null_d = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        idx = rng.choice(na + nb, size=na, replace=False)
        sa = float(np.sum(comb[idx]))
        null_d[p_i] = (sa / float(na)) - ((tot - sa) / float(nb))
    mu = float(np.mean(null_d))
    sd = float(np.std(null_d))
    p_val = float((int(np.sum(np.abs(null_d - mu) >= abs(obs_diff - mu) - TOL)) + 1) / (n_perm + 1))
    z_v = float((obs_diff - mu) / sd) if sd > TOL else 0.0
    flg = "OK" if min(na, nb) >= 5 else f"UNDERPOWERED_N_{min(na, nb)}"
    return {
        "n_a": na,
        "n_b": nb,
        "mean_a": ma,
        "mean_b": mb,
        "obs_diff": obs_diff,
        "z_score": z_v,
        "p_perm": p_val,
        "flag": flg,
    }


def perm_against_weighted_draws(
    sample_toks: list[str],
    ref_toks: list[str],
    ref_weights: np.ndarray | None,
    cat_by_tok: dict[str, dict[str, Any]],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    k = len(sample_toks)
    metrics = ["composite_complexity_score", "is_tier1", "is_tier3", "is_yv_compound", "is_yv_modified", "skeleton_len", "euler_holes", "junction_clusters"]

    def feat(t: str) -> dict[str, float]:
        r = cat_by_tok[t]
        return {
            "composite_complexity_score": r["composite_complexity_score"],
            "is_tier1": 1.0 if r["complexity_tier"] == "Tier1_Simple_Geometric" else 0.0,
            "is_tier3": 1.0 if r["complexity_tier"] == "Tier3_Complex_Compound" else 0.0,
            "is_yv_compound": 1.0 if r["yv_class"] == "YV_Compound_T6" else 0.0,
            "is_yv_modified": 1.0 if r["yv_class"] != "YV_Basic_Unmodified" else 0.0,
            "skeleton_len": float(r["skeleton_len"]),
            "euler_holes": float(r["euler_holes"]),
            "junction_clusters": float(r["junction_clusters"]),
        }

    obs_feats = [feat(t) for t in sample_toks]
    ref_feats = [feat(t) for t in ref_toks]

    if ref_weights is None:
        probs = np.full(len(ref_toks), 1.0 / len(ref_toks), dtype=np.float64)
    else:
        probs = ref_weights / float(np.sum(ref_weights))

    # Draw n_perm samples of size k with replacement under ref_weights (or without if uniform <= len(ref))
    draw_idx = rng.choice(len(ref_toks), size=(n_perm, k), replace=True, p=probs)
    out: dict[str, Any] = {}
    for mk in metrics:
        obs_m = float(np.mean([f[mk] for f in obs_feats])) if k > 0 else 0.0
        ref_arr = np.array([f[mk] for f in ref_feats], dtype=np.float64)
        null_m = np.mean(ref_arr[draw_idx], axis=1)
        mu = float(np.mean(null_m))
        sd = float(np.std(null_m))
        if sd <= TOL and abs(obs_m - mu) <= TOL:
            p_val, z_v, flg = 1.0, 0.0, "DEGENERATE_ZERO_VAR"
        else:
            p_val = float((int(np.sum(np.abs(null_m - mu) >= abs(obs_m - mu) - TOL)) + 1) / (n_perm + 1))
            z_v = float((obs_m - mu) / sd) if sd > TOL else 0.0
            flg = "OK" if k >= 5 else f"UNDERPOWERED_N_{k}"
        out[mk] = {
            "k": k,
            "obs": obs_m,
            "null_mean": mu,
            "null_sd": sd,
            "z_score": z_v,
            "p_perm": p_val,
            "q_BH": p_val,
            "flag": flg,
        }
    return out


def run_23b_late_harappan(
    sl: dict[str, Any],
    cat: dict[str, Any],
    lh_data: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    by_tok = cat["by_tok"]
    u_map = sl["icit_to_m77_unambiguous"]
    c_map = sl["icit_to_m77_candidates"]
    df = pd.read_csv(cc.RAW_ICIT, dtype=str, keep_default_na=False)

    # Mature SEAL:S baseline token distribution in M77 space
    ds_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)
    seal_s_dedup = cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:S"])
    seal_s_m77_counts: collections.Counter[str] = collections.Counter()
    for r in seal_s_dedup:
        for t in r["seq"]:
            m = u_map.get(t)
            if m and m in by_tok:
                seal_s_m77_counts[m] += 1

    all_m77_toks = [r["m77_tok"] for r in cat["rows"]]
    seal_s_ref_toks = sorted(seal_s_m77_counts.keys())
    seal_s_ref_w = np.array([seal_s_m77_counts[t] for t in seal_s_ref_toks], dtype=np.float64)

    # Functional Phase 9 markers in ICIT space
    left_header_icit = {"ICIT:920", "ICIT:060", "ICIT:861", "ICIT:817", "ICIT:820", "ICIT:840", "ICIT:790"}
    bridge_icit = {"ICIT:741", "ICIT:002", "ICIT:001"}

    def extract_icit_stratum(mask: pd.Series, only_intact: bool = False) -> dict[str, Any]:
        sub = df[mask]
        icit_toks: list[str] = []
        m77_toks_unamb: list[str] = []
        m77_toks_cand: list[str] = []
        row_summaries = []
        for _, row in sub.iterrows():
            p = cc.parse_icit_face_row(row)
            if only_intact and not p["is_intact_linear"]:
                continue
            digits = [t for t in p["seq"] if t not in {"ICIT:000", "ICIT:999"}]
            if not digits:
                continue
            icit_toks.extend(digits)
            for t in digits:
                if t in u_map and u_map[t] in by_tok:
                    m77_toks_unamb.append(u_map[t])
                    m77_toks_cand.append(u_map[t])
                elif c_map.get(t) and c_map[t][0] in by_tok:
                    m77_toks_cand.append(c_map[t][0])
            row_summaries.append({
                "id": p["id"], "site": p["site"], "type": p["raw_type"],
                "time": p["time"], "period": p["period"],
                "complete": row["complete"], "seq": list(digits),
            })
        n_tok = max(1, len(icit_toks))
        return {
            "n_rows": len(row_summaries),
            "n_icit_tokens": len(icit_toks),
            "n_m77_unamb": len(m77_toks_unamb),
            "m77_unamb_toks": m77_toks_unamb,
            "m77_cand_toks": m77_toks_cand,
            "marker_counts": {
                "ICIT:740": sum(1 for t in icit_toks if t == "ICIT:740"),
                "ICIT:741": sum(1 for t in icit_toks if t == "ICIT:741"),
                "ICIT:002_001": sum(1 for t in icit_toks if t in {"ICIT:002", "ICIT:001"}),
                "Left_Headers_7": sum(1 for t in icit_toks if t in left_header_icit),
                "Fish": sum(1 for t in icit_toks if t in cc.FISH_ICIT),
                "NonFish13": sum(1 for t in icit_toks if t in cc.NONFISH_15_ICIT),
            },
            "marker_rates": {
                "ICIT:740": sum(1 for t in icit_toks if t == "ICIT:740") / n_tok,
                "ICIT:741": sum(1 for t in icit_toks if t == "ICIT:741") / n_tok,
                "ICIT:002_001": sum(1 for t in icit_toks if t in {"ICIT:002", "ICIT:001"}) / n_tok,
                "Left_Headers_7": sum(1 for t in icit_toks if t in left_header_icit) / n_tok,
                "Fish": sum(1 for t in icit_toks if t in cc.FISH_ICIT) / n_tok,
                "NonFish13": sum(1 for t in icit_toks if t in cc.NONFISH_15_ICIT) / n_tok,
            },
            "rows": row_summaries,
        }

    # Domestic SEAL:S & POT:T:g baselines
    pot_g_intact = cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["raw_type"] in {"POT:T:g", "POsT:T:g"}])
    pot_g_m77 = [u_map[t] for r in pot_g_intact for t in r["seq"] if t in u_map and u_map[t] in by_tok]

    strata = {
        "Dossier05_Verified_Hulas_Hls1": {
            "m77_toks": ["M77:249", "M77:169", "M77:342"],
            "note": "Only multi-sign sequence_verified Late Harappan item in Dossier 05 (unstratified Hls-1)",
        },
        "Dossier05_Verified_Hulas_plus_Dmd1": {
            "m77_toks": ["M77:249", "M77:169", "M77:342", "M77:342"],
            "note": "Sensitivity adding Daimabad Dmd-1 solo jar M77:342",
        },
        "ICIT_Harappa_P45_SEALS": extract_icit_stratum(
            (df["site"] == "Harappa") & df["time"].str.contains("Period 4|Period 5", case=False, na=False) & df["type"].str.startswith("SEAL")
        ),
        "ICIT_Harappa_P45_TABS": extract_icit_stratum(
            (df["site"] == "Harappa") & df["time"].str.contains("Period 4|Period 5", case=False, na=False) & df["type"].str.startswith("TAB")
        ),
        "ICIT_Harappa_P45_POT": extract_icit_stratum(
            (df["site"] == "Harappa") & df["time"].str.contains("Period 4|Period 5", case=False, na=False) & df["type"].str.startswith("POT")
        ),
        "ICIT_Peripheral_LH_POT": extract_icit_stratum(
            df["site"].isin(["Alamgirpur", "Daimabad", "Rodji", "Surkotada"]) & df["type"].str.startswith("POT")
        ),
        "ICIT_Peripheral_LH_SEAL_TAG": extract_icit_stratum(
            df["site"].isin(["Daimabad", "Hulas", "Jhukar", "Pirak", "Tigrana", "Desalpur", "Surkotada", "Sibri"]) & df["type"].str.match(r"^(SEAL|TAG)")
        ),
        "ICIT_Domestic_POT_T_g_Intact": {
            "n_rows": len(pot_g_intact),
            "m77_unamb_toks": pot_g_m77,
        },
    }

    # Test complexity vs uniform M77 and vs SEAL:S weighted M77
    tests_vs_unif = {}
    tests_vs_seals = {}
    p_collect: list[tuple[str, str, str, float]] = []

    for sname, sinfo in strata.items():
        toks = sinfo.get("m77_toks") or sinfo.get("m77_unamb_toks", [])
        if not toks:
            continue
        tu = perm_against_weighted_draws(toks, all_m77_toks, None, by_tok, rng)
        ts = perm_against_weighted_draws(toks, seal_s_ref_toks, seal_s_ref_w, by_tok, rng)
        tests_vs_unif[sname] = tu
        tests_vs_seals[sname] = ts
        for mk, r in tu.items():
            if r["flag"] == "OK":
                p_collect.append(("unif", sname, mk, r["p_perm"]))
        for mk, r in ts.items():
            if r["flag"] == "OK":
                p_collect.append(("seals", sname, mk, r["p_perm"]))

    if p_collect:
        qs = cc.benjamini_hochberg([x[3] for x in p_collect])
        for (which, sname, mk, _), qv in zip(p_collect, qs):
            tgt = tests_vs_unif if which == "unif" else tests_vs_seals
            tgt[sname][mk]["q_BH"] = float(qv)

    # Strip raw row lists from heavy strata output if needed, keep concise
    strata_summary = {}
    for k, v in strata.items():
        strata_summary[k] = {kk: vv for kk, vv in v.items() if kk != "rows"}
        if "rows" in v:
            strata_summary[k]["sample_rows"] = v["rows"][:15]

    return {
        "lh_dossier05_survival_740_counts": collections.Counter(r["survival_of_740"] for r in lh_data["records"]),
        "lh_dossier05_survival_741_counts": collections.Counter(r["survival_of_741"] for r in lh_data["records"]),
        "strata_summary": strata_summary,
        "complexity_vs_uniform_M77": tests_vs_unif,
        "complexity_vs_SEAL_S_weighted": tests_vs_seals,
    }


def run_23c_megalithic_anti_pareidolia(
    sl: dict[str, Any],
    cat: dict[str, Any],
    meg_data: dict[str, Any],
    pot_g_m77: list[str],
    seal_s_ref_toks: list[str],
    seal_s_ref_w: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    by_tok = cat["by_tok"]
    all_m77_toks = [r["m77_tok"] for r in cat["rows"]]
    u_map = sl["icit_to_m77_unambiguous"]
    c_map = sl["icit_to_m77_candidates"]

    # 1. Complexity profile of Megalithic graffiti M77 candidates
    # Tier A: strict verified & sequence_verified (Sulur + Sanur)
    sulur_toks = ["M77:342", "M77:176", "M77:328", "M77:089", "M77:137"]
    sanur_toks = ["M77:047", "M77:048"]
    tier_a_toks = sorted(set(sulur_toks + sanur_toks))
    # Tier B: verified rows including undated Edakkal approximate matches
    edakkal_toks = ["M77:015", "M77:391", "M77:124", "M77:125", "M77:126", "M77:146"]
    tier_b_toks = sorted(set(tier_a_toks + edakkal_toks))
    # Tier C: sensitivity adding needs_primary_check (Sembiyankandiyur celt + 2008 + Phu Khao Thong)
    npc_toks = ["M77:367", "M77:301", "M77:211", "M77:261", "M77:373"]
    tier_c_toks = sorted(set(tier_b_toks + npc_toks))

    meg_sets = {
        "TierA_Verified_Sulur_Sanur": tier_a_toks,
        "TierB_Verified_Plus_Edakkal": tier_b_toks,
        "TierC_Sensitivity_All_Dossier": tier_c_toks,
    }

    comp_tests: dict[str, Any] = {}
    p_comp: list[tuple[str, str, str, float]] = []
    pot_toks_clean = [t for t in pot_g_m77 if t in by_tok]

    for sname, toks in meg_sets.items():
        u_res = perm_against_weighted_draws(toks, all_m77_toks, None, by_tok, rng)
        s_res = perm_against_weighted_draws(toks, seal_s_ref_toks, seal_s_ref_w, by_tok, rng)
        p_res = perm_against_weighted_draws(toks, pot_toks_clean, None, by_tok, rng)
        comp_tests[sname] = {
            "tokens": [{"tok": t, "tier": by_tok[t]["complexity_tier"], "score": round(by_tok[t]["composite_complexity_score"], 2), "yv": by_tok[t]["yv_class"]} for t in toks],
            "vs_uniform_M77": u_res,
            "vs_SEAL_S_weighted": s_res,
            "vs_POT_T_g": p_res,
        }
        for ref_k, rdict in [("vs_uniform_M77", u_res), ("vs_SEAL_S_weighted", s_res), ("vs_POT_T_g", p_res)]:
            for mk, r in rdict.items():
                if r["flag"] == "OK":
                    p_comp.append((sname, ref_k, mk, r["p_perm"]))

    if p_comp:
        qs = cc.benjamini_hochberg([x[3] for x in p_comp])
        for (sname, ref_k, mk, _), qv in zip(p_comp, qs):
            comp_tests[sname][ref_k][mk]["q_BH"] = float(qv)

    # 2. Ordered Multi-Sign Megalithic Sequence Test (R->L vs L->R)
    # Build domestic M77 bigram tables across SEAL:S, SEAL:R, TAB:I/B, POT, and raw M77 corpus
    ds_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)
    m77_clean = cc.load_m77_clean()

    def seqs_to_m77_bigrams(recs: list[dict[str, Any]]) -> collections.Counter[tuple[str, str]]:
        bg: collections.Counter[tuple[str, str]] = collections.Counter()
        for r in recs:
            seq = r["seq"]
            # Map each ICIT token to candidate M77 tokens (if 1-to-1 or multi-candidate)
            for a, b in zip(seq, seq[1:]):
                ma_list = c_map.get(a, []) or ([u_map[a]] if a in u_map else [])
                mb_list = c_map.get(b, []) or ([u_map[b]] if b in u_map else [])
                for ma in ma_list:
                    for mb in mb_list:
                        bg[(ma, mb)] += 1
        return bg

    bg_seal_s = seqs_to_m77_bigrams(cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:S"]))
    bg_seal_r = seqs_to_m77_bigrams(cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:R"]))
    bg_tab = seqs_to_m77_bigrams(cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] in {"TAB:I", "TAB:B", "TAB:C"}]))
    bg_pot = seqs_to_m77_bigrams(cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "POT"]))

    # Raw M77 corpus (intact domestic single + multiline + tablets + prisms)
    raw_m77_seqs: list[tuple[str, ...]] = [r["seq"] for r in cc.dedup_records_global(m77_clean["single_face_0"])]
    for grp in (m77_clean["multiline_1side"], m77_clean["tablets_2face"], m77_clean["prisms_3side"], m77_clean["multi_4plus"]):
        for obj in grp:
            for f in obj["faces"]:
                raw_m77_seqs.append(tuple(f["seq"]))
    raw_m77_seqs = list(dict.fromkeys(raw_m77_seqs))
    bg_m77_all: collections.Counter[tuple[str, str]] = collections.Counter()
    m77_uni: collections.Counter[str] = collections.Counter()
    for sq in raw_m77_seqs:
        m77_uni.update(sq)
        for a, b in zip(sq, sq[1:]):
            bg_m77_all[(a, b)] += 1

    # Verify Harappa H-351 (4581) or exact Sulur 4-sign sequence in raw M77 & ICIT
    sulur_rl = ("M77:342", "M77:176", "M77:328", "M77:089")
    sulur_lr = ("M77:089", "M77:328", "M77:176", "M77:342")
    m77_exact_sulur_rl = [i for i, s in enumerate(raw_m77_seqs) if any(s[k:k+4] == sulur_rl for k in range(len(s)-3))]
    m77_exact_sulur_lr = [i for i, s in enumerate(raw_m77_seqs) if any(s[k:k+4] == sulur_lr for k in range(len(s)-3))]

    def score_seq_orientations(seq: tuple[str, ...], label: str, audit_tier: str) -> dict[str, Any]:
        rev = tuple(reversed(seq))
        def eval_one(s: tuple[str, ...]) -> dict[str, Any]:
            bgs = list(zip(s, s[1:]))
            hits_m77 = [bg_m77_all[p] for p in bgs]
            hits_seals = [bg_seal_s[p] for p in bgs]
            hits_tab = [bg_tab[p] for p in bgs]
            hits_pot = [bg_pot[p] for p in bgs]
            return {
                "seq": list(s),
                "n_bigrams": len(bgs),
                "bigram_pairs": [list(p) for p in bgs],
                "raw_M77_all_counts": hits_m77,
                "SEAL_S_counts": hits_seals,
                "TAB_counts": hits_tab,
                "POT_counts": hits_pot,
                "n_nonzero_raw_M77": sum(1 for c in hits_m77 if c > 0),
                "mean_raw_M77": float(np.mean(hits_m77)) if hits_m77 else 0.0,
                "n_nonzero_TAB": sum(1 for c in hits_tab if c > 0),
                "mean_TAB": float(np.mean(hits_tab)) if hits_tab else 0.0,
            }

        f_res = eval_one(seq)
        r_res = eval_one(rev)

        # Exact L! within-sequence permutation test
        all_perms = list(set(itertools.permutations(seq)))
        perm_means_m77 = [float(np.mean([bg_m77_all[p] for p in zip(pm, pm[1:])])) for pm in all_perms]
        perm_nz_m77 = [sum(1 for p in zip(pm, pm[1:]) if bg_m77_all[p] > 0) for pm in all_perms]
        perm_means_tab = [float(np.mean([bg_tab[p] for p in zip(pm, pm[1:])])) for pm in all_perms]

        p_exact_f_m77 = float(sum(1 for v in perm_means_m77 if v >= f_res["mean_raw_M77"] - TOL) / len(all_perms))
        p_exact_r_m77 = float(sum(1 for v in perm_means_m77 if v >= r_res["mean_raw_M77"] - TOL) / len(all_perms))
        p_exact_f_tab = float(sum(1 for v in perm_means_tab if v >= f_res["mean_TAB"] - TOL) / len(all_perms))
        p_exact_r_tab = float(sum(1 for v in perm_means_tab if v >= r_res["mean_TAB"] - TOL) / len(all_perms))

        # 2,000 SEAL:S-frequency-weighted random draws of same length
        L_s = len(seq)
        draws = rng.choice(len(seal_s_ref_toks), size=(N_PERM, L_s), replace=True, p=seal_s_ref_w / np.sum(seal_s_ref_w))
        null_rand_m77 = np.empty(N_PERM, dtype=np.float64)
        null_rand_nz = np.empty(N_PERM, dtype=np.float64)
        for p_i in range(N_PERM):
            cand = [seal_s_ref_toks[idx] for idx in draws[p_i]]
            cnts = [bg_m77_all[(a, b)] for a, b in zip(cand, cand[1:])]
            null_rand_m77[p_i] = float(np.mean(cnts))
            null_rand_nz[p_i] = float(sum(1 for c in cnts if c > 0))
        p_rand_f = float((int(np.sum(null_rand_m77 >= f_res["mean_raw_M77"] - TOL)) + 1) / (N_PERM + 1))
        p_rand_r = float((int(np.sum(null_rand_m77 >= r_res["mean_raw_M77"] - TOL)) + 1) / (N_PERM + 1))

        return {
            "label": label,
            "audit_tier": audit_tier,
            "status": "UNDERPOWERED_DESCRIPTIVE (n_seq=1)" if L_s > 0 else "EMPTY",
            "forward_reported": f_res,
            "reversed_orientation": r_res,
            "exact_L_factorial_test": {
                "n_unique_perms": len(all_perms),
                "p_exact_forward_rawM77": p_exact_f_m77,
                "p_exact_reversed_rawM77": p_exact_r_m77,
                "p_exact_forward_TAB": p_exact_f_tab,
                "p_exact_reversed_TAB": p_exact_r_tab,
                "perm_max_mean_rawM77": float(max(perm_means_m77)),
            },
            "random_SEAL_S_freq_draws_2000": {
                "null_mean_rawM77": float(np.mean(null_rand_m77)),
                "null_mean_nz": float(np.mean(null_rand_nz)),
                "p_perm_forward": p_rand_f,
                "p_perm_reversed": p_rand_r,
            },
        }

    seq_tests = {
        "Verified_Sulur_BM_1935_4_19_15_RL": score_seq_orientations(
            ("M77:342", "M77:176", "M77:328", "M77:089"),
            "Sulur BM 1935.4.19.15 (Mahadevan 2007 R->L vs 2001 L->R)",
            "verified_sequence_verified (n_seq=1, UNDERPOWERED / DESCRIPTIVE)",
        ),
        "Sensitivity_Sembiyankandiyur_Celt": score_seq_orientations(
            ("M77:048", "M77:342", "M77:367", "M77:301"),
            "Sembiyankandiyur surface celt (2006)",
            "needs_primary_check (unstratified, UNDERPOWERED / DESCRIPTIVE)",
        ),
        "Sensitivity_PhuKhaoThong_v1": score_seq_orientations(
            ("M77:047", "M77:261"),
            "Phu Khao Thong BRW sherd (M77:047-261)",
            "needs_primary_check (2-sign, UNDERPOWERED / DESCRIPTIVE)",
        ),
        "Sensitivity_PhuKhaoThong_v2": score_seq_orientations(
            ("M77:048", "M77:373"),
            "Phu Khao Thong BRW sherd (M77:048-373)",
            "needs_primary_check (2-sign, UNDERPOWERED / DESCRIPTIVE)",
        ),
    }

    # 3. Graffiti + Tamil-Brahmi Co-Occurrence Audit
    co_tb_rows = []
    for r in meg_data["records"]:
        if r["co_occurring_tamil_brahmi"]:
            co_tb_rows.append({
                "entry_id": r["entry_id"],
                "site": r["site"],
                "site_date": r["site_date"],
                "audit_status": r["audit_status"],
                "sequence_verified": r["sequence_verified"],
                "complexity_tier": r["complexity_tier"],
                "tamil_brahmi_text": r["tamil_brahmi_text"],
                "graffiti_raw": r["graffiti_raw"],
                "candidate_indus_signs": r["candidate_indus_signs"],
                "scholarly_status": r["scholarly_status"],
            })

    return {
        "complexity_tests": comp_tests,
        "sulur_exact_4gram_in_raw_M77": {
            "n_matches_RL": len(m77_exact_sulur_rl),
            "n_matches_LR": len(m77_exact_sulur_lr),
        },
        "ordered_sequence_tests": seq_tests,
        "graffiti_plus_tamil_brahmi_audit": {
            "n_total": len(co_tb_rows),
            "n_verified_site_rows": sum(1 for r in co_tb_rows if r["audit_status"] == "verified"),
            "n_sequence_verified": sum(1 for r in co_tb_rows if r["sequence_verified"]),
            "records": co_tb_rows,
        },
    }


def render_md(res: dict[str, Any]) -> str:
    cal = res["exp23A_complexity_calibration"]
    lines = [
        "# Experiment 23: Complexity-Controlled Late Harappan -> Megalithic Graffiti Anti-Pareidolia Test",
        "",
        f"- **Generated (UTC):** `{res['generated_utc']}` | `n_perm = {N_PERM}` | `q_BH <= {Q_FDR}` | `0 NaN/Inf`",
        "",
        "## 1. Exp 23A: Objective M77 PNG Complexity Calibration (`1.png` - `417.png`)",
        f"- Tercile thresholds (`composite_complexity_score` 0–100): `q33 = {cal['tercile_thresholds']['q33']:.2f}`, `q67 = {cal['tercile_thresholds']['q67']:.2f}`.",
        f"- **Yadav & Vahia (2011) Table-6 Compounds (`n = {cal['t6_compounds_vs_basic']['n_a']}`) vs. Unmodified Basic (`n = {cal['t6_compounds_vs_basic']['n_b']}`):** mean complexity `{cal['t6_compounds_vs_basic']['mean_a']:.2f}` vs. `{cal['t6_compounds_vs_basic']['mean_b']:.2f}` (`z = {cal['t6_compounds_vs_basic']['z_score']:+.2f}`, `q_BH = {cal['t6_compounds_vs_basic']['q_BH']:.4f}`).",
        f"- **Yadav & Vahia (2011) Table-2 Modified (`n = {cal['t2_modified_vs_basic']['n_a']}`) vs. Unmodified Basic (`n = {cal['t2_modified_vs_basic']['n_b']}`):** mean complexity `{cal['t2_modified_vs_basic']['mean_a']:.2f}` vs. `{cal['t2_modified_vs_basic']['mean_b']:.2f}` (`z = {cal['t2_modified_vs_basic']['z_score']:+.2f}`, `q_BH = {cal['t2_modified_vs_basic']['q_BH']:.4f}`).",
        "",
        "## 2. Exp 23B: Late Harappan (`1900–1300 BCE`) Survival & Complexity",
        "",
        "| Stratum | `k` (M77) | Mean Score vs. Unif (`q_BH`) | Mean Score vs. SEAL:S (`q_BH`) | `Tier 1` % | `Tier 3` % | `YV_Compound` % |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    lh_u = res["exp23B_late_harappan"]["complexity_vs_uniform_M77"]
    lh_s = res["exp23B_late_harappan"]["complexity_vs_SEAL_S_weighted"]
    for sname in lh_u:
        ru = lh_u[sname]["composite_complexity_score"]
        rs = lh_s[sname]["composite_complexity_score"]
        t1 = 100.0 * lh_u[sname]["is_tier1"]["obs"]
        t3 = 100.0 * lh_u[sname]["is_tier3"]["obs"]
        yc = 100.0 * lh_u[sname]["is_yv_compound"]["obs"]
        lines.append(
            f"| `{sname}` | {ru['k']} | {ru['obs']:.1f} vs {ru['null_mean']:.1f} (q={ru['q_BH']:.4f}, {ru['flag']}) | {rs['obs']:.1f} vs {rs['null_mean']:.1f} (q={rs['q_BH']:.4f}, {rs['flag']}) | {t1:.1f}% | {t3:.1f}% | {yc:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Exp 23C: Megalithic Anti-Pareidolia Complexity & Ordered Sequence Tests",
        "",
        "| Megalithic Tier | `k` | Score vs. Unif (`q_BH`) | Score vs. SEAL:S (`q_BH`) | Score vs. `POT:T:g` (`q_BH`) | `Tier 1` % | `Tier 3` % |",
        "|---|---:|---|---|---|---:|---:|",
    ])
    mc = res["exp23C_megalithic"]["complexity_tests"]
    for tname, td in mc.items():
        u = td["vs_uniform_M77"]["composite_complexity_score"]
        s = td["vs_SEAL_S_weighted"]["composite_complexity_score"]
        p = td["vs_POT_T_g"]["composite_complexity_score"]
        t1 = 100.0 * td["vs_uniform_M77"]["is_tier1"]["obs"]
        t3 = 100.0 * td["vs_uniform_M77"]["is_tier3"]["obs"]
        lines.append(
            f"| `{tname}` | {u['k']} | {u['obs']:.1f} vs {u['null_mean']:.1f} (q={u['q_BH']:.4f}) | {s['obs']:.1f} vs {s['null_mean']:.1f} (q={s['q_BH']:.4f}) | {p['obs']:.1f} vs {p['null_mean']:.1f} (q={p['q_BH']:.4f}) | {t1:.1f}% | {t3:.1f}% |"
        )

    sul = res["exp23C_megalithic"]["ordered_sequence_tests"]["Verified_Sulur_BM_1935_4_19_15_RL"]
    lines.extend([
        "",
        f"- **Sulur Dish (`BM 1935.4.19.15`, `UNDERPOWERED / DESCRIPTIVE n_seq=1`):**",
        f"  - `R->L` (`342-176-328-089`): `raw_M77` bigram counts = `{sul['forward_reported']['raw_M77_all_counts']}` (`mean = {sul['forward_reported']['mean_raw_M77']:.1f}`), exact `4! = 24` permutation `p = {sul['exact_L_factorial_test']['p_exact_forward_rawM77']:.4f}`, random `SEAL:S` draws `p = {sul['random_SEAL_S_freq_draws_2000']['p_perm_forward']:.4f}`.",
        f"  - `L->R` (`089-328-176-342`): `raw_M77` bigram counts = `{sul['reversed_orientation']['raw_M77_all_counts']}` (`mean = {sul['reversed_orientation']['mean_raw_M77']:.1f}`), exact `4! = 24` permutation `p = {sul['exact_L_factorial_test']['p_exact_reversed_rawM77']:.4f}`, random `SEAL:S` draws `p = {sul['random_SEAL_S_freq_draws_2000']['p_perm_reversed']:.4f}`.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()
    lh_data = json.loads(LH_JSON.read_text(encoding="utf-8"))
    meg_data = json.loads(MEG_JSON.read_text(encoding="utf-8"))

    cat = compute_m77_complexity_catalog()
    rows = cat["rows"]
    basic_scores = [r["composite_complexity_score"] for r in rows if r["yv_class"] == "YV_Basic_Unmodified"]
    t6_scores = [r["composite_complexity_score"] for r in rows if r["yv_class"] == "YV_Compound_T6"]
    t2_scores = [r["composite_complexity_score"] for r in rows if r["yv_class"] == "YV_Modified_T2"]
    t26_scores = [r["composite_complexity_score"] for r in rows if r["yv_class"] != "YV_Basic_Unmodified"]

    cal_t6 = perm_two_sample(t6_scores, basic_scores, rng)
    cal_t2 = perm_two_sample(t2_scores, basic_scores, rng)
    cal_t26 = perm_two_sample(t26_scores, basic_scores, rng)
    cal_qs = cc.benjamini_hochberg([cal_t6["p_perm"], cal_t2["p_perm"], cal_t26["p_perm"]])
    cal_t6["q_BH"], cal_t2["q_BH"], cal_t26["q_BH"] = float(cal_qs[0]), float(cal_qs[1]), float(cal_qs[2])

    res_23a = {
        "n_glyphs": cat["n_glyphs"],
        "tercile_thresholds": cat["tercile_thresholds"],
        "t6_compounds_vs_basic": cal_t6,
        "t2_modified_vs_basic": cal_t2,
        "all_t2_t6_vs_basic": cal_t26,
        "top_10_most_complex": sorted(rows, key=lambda r: -r["composite_complexity_score"])[:10],
        "top_10_simplest": sorted(rows, key=lambda r: r["composite_complexity_score"])[:10],
        "catalog_summary_by_tier": dict(collections.Counter(r["complexity_tier"] for r in rows)),
    }

    res_23b = run_23b_late_harappan(sl, cat, lh_data, rng)

    # Pass POT:T:g and SEAL:S weights to 23C
    ds_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)
    u_map = sl["icit_to_m77_unambiguous"]
    seal_s_dedup = cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:S"])
    seal_s_cnt = collections.Counter(u_map[t] for r in seal_s_dedup for t in r["seq"] if t in u_map and u_map[t] in cat["by_tok"])
    seal_s_ref_toks = sorted(seal_s_cnt.keys())
    seal_s_ref_w = np.array([seal_s_cnt[t] for t in seal_s_ref_toks], dtype=np.float64)
    pot_g_m77 = res_23b["strata_summary"]["ICIT_Domestic_POT_T_g_Intact"]["m77_unamb_toks"]

    res_23c = run_23c_megalithic_anti_pareidolia(sl, cat, meg_data, pot_g_m77, seal_s_ref_toks, seal_s_ref_w, rng)

    payload = cc.sanitize_json({
        "experiment": "exp23_late_harappan_megalithic_anti_pareidolia",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "n_perm": N_PERM,
        "q_fdr": Q_FDR,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "exp23A_complexity_calibration": res_23a,
        "exp23A_full_catalog": rows,
        "exp23B_late_harappan": res_23b,
        "exp23C_megalithic": res_23c,
    })
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(payload), encoding="utf-8")
    print(f"Exp 23 done in {payload['elapsed_sec']}s -> {OUT_JSON.name}", flush=True)


if __name__ == "__main__":
    main()
