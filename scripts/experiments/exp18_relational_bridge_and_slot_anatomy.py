#!/usr/bin/env python3
"""
Experiment 18: Breaking the UR3S: vs. Null 3 Tie (Phase 8)
  - 18A: Blind Positive-Control Relational-Bridge Detector calibrated on UR3S: and UR3W:,
         evaluated on LB_SYLL:, SEAL:S (Raw_ICIT, HYB, HYB2), SEAL:R, and benchmarked
         against n_perm = 2,000 Null 3 (Modular Block-Concatenation) synthetic corpora.
  - 18B: Normalized Positional Slot-Entropy Curves (L = 4, 5, 6, 7; unrestricted +
         5-seed N(L)-matched + Miller-Madow sensitivity) comparing SEAL:S/R against
         UR3S:, UR3W:, LB_SYLL:, and Null 3.
  - 18C: Qualitative Structural Alignment Showcase -> reports/phase8_bridge_examples.md
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import concurrent.futures
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402
import exp10_nonlocal_agreement_and_generative_ceiling as e10  # noqa: E402
import exp14_bronze_age_comparanda_benchmark as e14  # noqa: E402

SEED = 20261818
N_PERM = 2000
N_INNER_NULL3 = 50
Q_FDR = 0.01
TOL = 1e-12
MATCH_SEEDS = [101, 202, 303, 404, 505]
MIN_LEN, MAX_LEN = 4, 8

UR3_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_ur3_seals.json"
LB_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_linear_b.json"

OUT_JSON = ROOT / "reports" / "exp18_relational_bridge_and_slot_anatomy.json"
OUT_MD = ROOT / "reports" / "exp18_relational_bridge_and_slot_anatomy.md"
OUT_EXAMPLES = ROOT / "reports" / "phase8_bridge_examples.md"


def p_perm_two_sided_safe(obs: float, arr: np.ndarray) -> tuple[float, float, str]:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - mu) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_val = float((int(np.sum(np.abs(arr - mu) >= abs(obs - mu) - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - mu) / sd) if sd > TOL else 0.0
    return p_val, z, "OK"


def entropy_bits_from_counts(counts: np.ndarray) -> float:
    tot = float(np.sum(counts))
    if tot <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / tot
    return float(-np.sum(p * np.log2(p)))


def miller_madow_entropy_bits(counts: np.ndarray) -> float:
    tot = float(np.sum(counts))
    if tot <= 0:
        return 0.0
    nz = counts[counts > 0].astype(np.float64)
    p = nz / tot
    h = float(-np.sum(p * np.log2(p)))
    k_nz = len(nz)
    # Bias correction: (K - 1) / (2 * N * ln(2))
    return max(0.0, h + (k_nz - 1.0) / (2.0 * tot * math.log(2.0)))


def exact_cmi_for_medial_token(
    cells_list: list[tuple[np.ndarray, np.ndarray]],
    n_perm: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute exact within-(L, i) permutation CMI I(X_{i-1}; X_{i+1} | L, i, X_i=m)."""
    c_parts, a_parts, b_parts = [], [], []
    slices: list[tuple[int, int]] = []
    pos = 0
    n_tot = 0
    for cid, (a_arr, b_arr) in enumerate(cells_list):
        ln = len(a_arr)
        n_tot += ln
        if ln >= 2:
            c_parts.append(np.full(ln, cid, dtype=np.uint64))
            a_parts.append(a_arr.astype(np.uint64))
            b_parts.append(b_arr.astype(np.uint64))
            slices.append((pos, pos + ln))
            pos += ln

    if pos == 0:
        return {"obs_cmi": 0.0, "null_mean_cmi": 0.0, "excess_cmi": 0.0, "z_cmi": 0.0, "p_perm": 1.0, "flag": "DEGENERATE_ALL_SINGLETONS"}

    c_ge2 = np.concatenate(c_parts)
    a_ge2 = np.concatenate(a_parts)
    b_ge2 = np.concatenate(b_parts)
    m_ge2 = len(c_ge2)

    obs_cmi = float(e10.compute_batched_cmi_bits(np.zeros(m_ge2, dtype=np.uint64), c_ge2, a_ge2, b_ge2, 1, n_tot)[0])

    null_vals: list[float] = []
    batch_size = min(250, max(1, n_perm))
    for b_st in range(0, n_perm, batch_size):
        nb = min(batch_size, n_perm - b_st)
        b_perm_mat = np.empty((nb, m_ge2), dtype=np.uint64)
        for st, en in slices:
            ln = en - st
            ords = np.argsort(rng.random((nb, ln)), axis=1)
            b_perm_mat[:, st:en] = b_ge2[st:en][ords]
        batches = np.repeat(np.arange(nb, dtype=np.uint64), m_ge2)
        vals = e10.compute_batched_cmi_bits(batches, np.tile(c_ge2, nb), np.tile(a_ge2, nb), b_perm_mat.ravel(), nb, n_tot)
        null_vals.extend(vals.tolist())

    arr = np.asarray(null_vals, dtype=np.float64)
    p_val, z, flag = e14.p_perm_ge_safe(obs_cmi, arr)
    mu = float(np.mean(arr))
    return {
        "obs_cmi": obs_cmi,
        "null_mean_cmi": mu,
        "excess_cmi": obs_cmi - mu,
        "z_cmi": z,
        "p_perm": p_val,
        "flag": flag,
    }


def scan_bridges_on_mats(
    by_len_mats: dict[int, np.ndarray],
    vocab_size: int,
    id2tok: list[str] | None,
    min_medial_freq: int,
    n_perm_cmi: int,
    rng: np.random.Generator,
    top_k_cmi_only: int | None = None,
) -> list[dict[str, Any]]:
    """Blind relational-bridge detector on L=4..8 integer matrices."""
    log2_v = math.log2(max(2, vocab_size))
    # Accumulate per medial token m: list of (L, i, a, b)
    med_occ: dict[int, dict[tuple[int, int], tuple[list[int], list[int]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: ([], []))
    )
    left_cnts: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    right_cnts: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    tot_med_freq: collections.Counter[int] = collections.Counter()

    for L, mat in sorted(by_len_mats.items()):
        if L < MIN_LEN or L > MAX_LEN or len(mat) == 0:
            continue
        for row in mat.tolist():
            for i in range(1, L - 1):
                m = row[i]
                a = row[i - 1]
                b = row[i + 1]
                tot_med_freq[m] += 1
                left_cnts[m][a] += 1
                right_cnts[m][b] += 1
                al, bl = med_occ[m][(L, i)]
                al.append(a)
                bl.append(b)

    prelim: list[dict[str, Any]] = []
    for m, freq in tot_med_freq.items():
        if freq < min_medial_freq:
            continue
        lc = left_cnts[m]
        rc = right_cnts[m]
        h_l = entropy_bits_from_counts(np.array(list(lc.values()), dtype=np.float64)) / log2_v
        h_r = entropy_bits_from_counts(np.array(list(rc.values()), dtype=np.float64)) / log2_v
        b_geom = math.sqrt(max(0.0, h_l) * max(0.0, h_r))
        lset = set(lc.keys())
        rset = set(rc.keys())
        union_sz = len(lset | rset)
        disjoint = 1.0 - (len(lset & rset) / union_sz if union_sz else 0.0)
        bd = b_geom * disjoint
        prelim.append({
            "tok_id": m,
            "tok": id2tok[m] if id2tok is not None else str(m),
            "medial_freq": int(freq),
            "n_left_types": len(lset),
            "n_right_types": len(rset),
            "h_L": float(h_l),
            "h_R": float(h_r),
            "B_geom": float(b_geom),
            "D_disjoint": float(disjoint),
            "BD_score": float(bd),
        })

    prelim.sort(key=lambda x: (-x["BD_score"], -x["medial_freq"], x["tok"]))

    # Compute exact within-(L, i) excess CMI
    limit = len(prelim) if top_k_cmi_only is None else min(len(prelim), top_k_cmi_only)
    for idx in range(limit):
        row = prelim[idx]
        m = row["tok_id"]
        cells = [(np.array(al, dtype=np.uint64), np.array(bl, dtype=np.uint64)) for (al, bl) in med_occ[m].values()]
        cmi_res = exact_cmi_for_medial_token(cells, n_perm_cmi, rng)
        row.update(cmi_res)
        row["S_bridge"] = float(row["BD_score"] / (1.0 + max(0.0, row["excess_cmi"])))

    for idx in range(limit, len(prelim)):
        prelim[idx].update({"obs_cmi": 0.0, "null_mean_cmi": 0.0, "excess_cmi": 0.0, "z_cmi": 0.0, "p_perm": 1.0, "flag": "SKIPPED", "S_bridge": prelim[idx]["BD_score"]})

    # Re-sort evaluated rows by S_bridge descending
    evaluated = sorted(prelim[:limit], key=lambda x: (-x["S_bridge"], -x["BD_score"], -x["medial_freq"]))
    return evaluated + prelim[limit:]


def compute_slot_entropy_curves(
    by_len_mats: dict[int, np.ndarray],
    vocab_size: int,
    lengths: list[int] = [4, 5, 6, 7],
) -> dict[str, Any]:
    """Compute h_p(L) = H(X_p | L) / log2(V_L) and Miller-Madow sensitivity per L."""
    curves: dict[str, Any] = {}
    for L in lengths:
        mat = by_len_mats.get(L)
        if mat is None or len(mat) == 0:
            continue
        n_l = len(mat)
        # Normalize by V(L) (observed unique tokens at length L) and also V_corpus
        v_l = len(np.unique(mat))
        denom_vl = math.log2(max(2, v_l))
        denom_vc = math.log2(max(2, vocab_size))

        h_raw_vl = []
        h_mm_vl = []
        h_raw_vc = []
        for p in range(L):
            _, cnts = np.unique(mat[:, p], return_counts=True)
            hr = entropy_bits_from_counts(cnts)
            hm = miller_madow_entropy_bits(cnts)
            h_raw_vl.append(hr / denom_vl)
            h_mm_vl.append(hm / denom_vl)
            h_raw_vc.append(hr / denom_vc)

        med_vals = h_raw_vl[1 : L - 1]
        med_mean = float(np.mean(med_vals))
        med_min = float(np.min(med_vals))
        init_to_med_delta = float(h_raw_vl[0] - med_mean)
        final_cliff_delta = float(med_mean - h_raw_vl[-1])
        medial_trough_depth = float(med_mean - med_min)
        argmax_rel = float(int(np.argmax(h_raw_vl)) / float(L - 1))

        curves[str(L)] = {
            "n_seqs": int(n_l),
            "V_L": int(v_l),
            "h_norm_VL": h_raw_vl,
            "h_norm_VL_miller_madow": h_mm_vl,
            "h_norm_Vcorpus": h_raw_vc,
            "shapes": {
                "init_to_med_delta": init_to_med_delta,
                "final_cliff_delta": final_cliff_delta,
                "medial_trough_depth": medial_trough_depth,
                "argmax_pos_rel": argmax_rel,
            },
        }
    return curves


def curve_similarity(c1: list[float], c2: list[float]) -> dict[str, float]:
    a = np.array(c1, dtype=np.float64) - np.mean(c1)
    b = np.array(c2, dtype=np.float64) - np.mean(c2)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= TOL or nb <= TOL:
        return {"pearson_r": 0.0, "cosine_centered": 0.0}
    cos = float(np.dot(a, b) / (na * nb))
    return {"pearson_r": cos, "cosine_centered": cos}


def null3_bridge_and_entropy_worker(
    args: tuple[str, list[dict[int, np.ndarray]], int, int],
) -> tuple[str, list[dict[str, float]], dict[str, list[list[float]]]]:
    label, corpora_chunk, vocab_size, seed_offset = args
    rng = np.random.default_rng(SEED + seed_offset)
    summary_rows: list[dict[str, float]] = []
    ent_by_L: dict[str, list[list[float]]] = {str(L): [] for L in [4, 5, 6, 7]}

    for mats in corpora_chunk:
        bridges = scan_bridges_on_mats(mats, vocab_size, None, min_medial_freq=10, n_perm_cmi=N_INNER_NULL3, rng=rng, top_k_cmi_only=10)
        if bridges:
            b_sorted = sorted([r["B_geom"] for r in bridges], reverse=True)
            bd_sorted = sorted([r["BD_score"] for r in bridges], reverse=True)
            s_sorted = sorted([r["S_bridge"] for r in bridges[:10]], reverse=True)
            summary_rows.append({
                "n_cand": float(len(bridges)),
                "max_B": float(b_sorted[0]),
                "top3_mean_B": float(np.mean(b_sorted[:3])),
                "max_BD": float(bd_sorted[0]),
                "top3_mean_BD": float(np.mean(bd_sorted[:3])),
                "max_S_bridge": float(s_sorted[0]),
                "top3_mean_S_bridge": float(np.mean(s_sorted[:3])),
                "n_bridges_B045_D070": float(sum(1 for r in bridges if r["B_geom"] >= 0.45 and r["D_disjoint"] >= 0.70)),
            })
        else:
            summary_rows.append({
                "n_cand": 0.0, "max_B": 0.0, "top3_mean_B": 0.0,
                "max_BD": 0.0, "top3_mean_BD": 0.0,
                "max_S_bridge": 0.0, "top3_mean_S_bridge": 0.0, "n_bridges_B045_D070": 0.0,
            })

        cur = compute_slot_entropy_curves(mats, vocab_size, [4, 5, 6, 7])
        for L_str, cinfo in cur.items():
            ent_by_L[L_str].append(cinfo["h_norm_VL"])

    return label, summary_rows, ent_by_L


def eval_null3_benchmark(
    name: str,
    seqs_4_8: list[tuple[str, ...]],
    obs_bridges: list[dict[str, Any]],
    rng: np.random.Generator,
    max_workers: int,
) -> dict[str, Any]:
    tok2id, id2tok, mats = e10.encode_corpora(seqs_4_8)
    v_size = len(id2tok)
    null3_corpora, seg_meta, null3_diag = e10._sample_unique_modular_block(seqs_4_8, tok2id, rng, n_perm=N_PERM)

    chunk_sz = max(1, (N_PERM + max_workers - 1) // max_workers)
    tasks = []
    for w_idx in range(max_workers):
        chunk = null3_corpora[w_idx * chunk_sz : (w_idx + 1) * chunk_sz]
        if chunk:
            tasks.append((f"{name}_{w_idx}", chunk, v_size, 5000 + w_idx + (100 if "HYB" in name else 0)))

    all_rows: list[dict[str, float]] = []
    ent_collector: dict[str, list[list[float]]] = {str(L): [] for L in [4, 5, 6, 7]}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for _, srows, e_chunk in pool.map(null3_bridge_and_entropy_worker, tasks):
            all_rows.extend(srows)
            for L_str, lst in e_chunk.items():
                ent_collector[L_str].extend(lst)

    obs_b_sorted = sorted([r["B_geom"] for r in obs_bridges], reverse=True)
    obs_bd_sorted = sorted([r["BD_score"] for r in obs_bridges], reverse=True)
    obs_s_sorted = sorted([r["S_bridge"] for r in obs_bridges], reverse=True)
    obs_stats = {
        "n_cand": float(len(obs_bridges)),
        "max_B": float(obs_b_sorted[0]) if obs_b_sorted else 0.0,
        "top3_mean_B": float(np.mean(obs_b_sorted[:3])) if obs_b_sorted else 0.0,
        "max_BD": float(obs_bd_sorted[0]) if obs_bd_sorted else 0.0,
        "top3_mean_BD": float(np.mean(obs_bd_sorted[:3])) if obs_bd_sorted else 0.0,
        "max_S_bridge": float(obs_s_sorted[0]) if obs_s_sorted else 0.0,
        "top3_mean_S_bridge": float(np.mean(obs_s_sorted[:3])) if obs_s_sorted else 0.0,
        "n_bridges_B045_D070": float(sum(1 for r in obs_bridges if r["B_geom"] >= 0.45 and r["D_disjoint"] >= 0.70)),
    }

    tests = []
    for k, ov in obs_stats.items():
        arr = np.array([r[k] for r in all_rows], dtype=np.float64)
        p_two, z_v, flg = p_perm_two_sided_safe(ov, arr)
        p_hi, _, _ = e14.p_perm_ge_safe(ov, arr)
        tests.append({
            "metric": k,
            "obs": ov,
            "null3_mean": float(np.mean(arr)),
            "null3_sd": float(np.std(arr)),
            "z_score": z_v,
            "p_perm_two_sided": p_two,
            "p_perm_ge": p_hi,
            "flag": flg,
        })
    qs = cc.benjamini_hochberg([t["p_perm_two_sided"] for t in tests])
    for t, q in zip(tests, qs):
        t["q_BH"] = q
        t["sig"] = q <= Q_FDR

    ent_summary = {}
    for L_str, mat_list in ent_collector.items():
        if mat_list:
            arr_e = np.array(mat_list, dtype=np.float64)
            ent_summary[L_str] = {
                "mean": np.mean(arr_e, axis=0).tolist(),
                "sd": np.std(arr_e, axis=0).tolist(),
            }

    return {
        "seg_meta": seg_meta,
        "null3_diag": null3_diag,
        "bridge_tests_vs_Null3": tests,
        "null3_slot_entropy_L4_7": ent_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()

    ic_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    ic_hyb = cc.load_icit_clean(sl, "HYB", exclude_nonlinear=True)["faces_domestic_linear"]
    ic_hyb2 = cc.load_icit_clean(sl, "HYB2", exclude_nonlinear=True)["faces_domestic_linear"]
    ur3 = json.loads(UR3_PATH.read_text(encoding="utf-8"))
    lb = json.loads(LB_PATH.read_text(encoding="utf-8"))

    # Keep metadata lookup for 18C examples
    seal_s_recs = cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:S"])
    seal_r_recs = cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:R"])
    seal_s_by_seq = {tuple(r["seq"]): r for r in seal_s_recs if MIN_LEN <= len(r["seq"]) <= MAX_LEN}
    seal_r_by_seq = {tuple(r["seq"]): r for r in seal_r_recs if MIN_LEN <= len(r["seq"]) <= MAX_LEN}
    ur3s_by_seq = {tuple(r["seq"]): r for r in ur3["records_dedup_signs"] if MIN_LEN <= len(r["seq"]) <= MAX_LEN}
    ur3w_by_seq = {tuple(r["seq"]): r for r in ur3["records_dedup_words"] if MIN_LEN <= len(r["seq"]) <= MAX_LEN}
    lb_by_seq = {tuple(r["seq"]): r for r in lb["records_dedup_syll"] if MIN_LEN <= len(r["seq"]) <= MAX_LEN}

    corpora_4_8: dict[str, list[tuple[str, ...]]] = {
        "UR3S_UrIII_Signs": [tuple(r["seq"]) for r in ur3["records_dedup_signs"] if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
        "UR3W_UrIII_Words": [tuple(r["seq"]) for r in ur3["records_dedup_words"] if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
        "LB_SYLL_LinearB": [tuple(r["seq"]) for r in lb["records_dedup_syll"] if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
        "SEAL_S_Raw_ICIT": [tuple(r["seq"]) for r in seal_s_recs if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
        "SEAL_S_HYB": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_hyb if x["artifact_class"] == "SEAL:S"]) if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
        "SEAL_S_HYB2": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_hyb2 if x["artifact_class"] == "SEAL:S"]) if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
        "SEAL_R_Raw_ICIT": [tuple(r["seq"]) for r in seal_r_recs if MIN_LEN <= len(r["seq"]) <= MAX_LEN],
    }

    # 18A: Blind bridge detection across all 7 corpora
    bridges_18a: dict[str, Any] = {}
    entropy_18b_unrestricted: dict[str, Any] = {}

    for cname, seqs in corpora_4_8.items():
        tok2id, id2tok, mats = e10.encode_corpora(seqs)
        v_size = len(id2tok)
        assert v_size < 8192, f"Vocab {cname} ({v_size}) exceeds 13-bit CMI packing limit!"
        min_mf = 6 if cname == "SEAL_R_Raw_ICIT" else 10
        b_rows = scan_bridges_on_mats(mats, v_size, id2tok, min_medial_freq=min_mf, n_perm_cmi=N_PERM, rng=rng, top_k_cmi_only=None)
        bridges_18a[cname] = {
            "n_seqs_L4_8": len(seqs),
            "vocab_size": v_size,
            "min_medial_freq": min_mf,
            "n_candidates": len(b_rows),
            "top_20_by_S_bridge": b_rows[:20],
            "top_20_by_BD": sorted(b_rows, key=lambda x: (-x["BD_score"], -x["medial_freq"]))[:20],
            "all_candidates": b_rows,
        }
        entropy_18b_unrestricted[cname] = {
            "n_seqs_L4_8": len(seqs),
            "vocab_size": v_size,
            "curves": compute_slot_entropy_curves(mats, v_size, [4, 5, 6, 7]),
        }
        print(f"[18A/18B] {cname}: n={len(seqs)}, V={v_size}, cands={len(b_rows)}", flush=True)

    # Positive-control calibration check on UR3S and UR3W
    def find_ranks(rows: list[dict[str, Any]], targets: list[str]) -> dict[str, Any]:
        by_s = {r["tok"]: (idx + 1, r["S_bridge"], r["BD_score"], r["B_geom"], r["D_disjoint"], r["excess_cmi"], r["medial_freq"]) for idx, r in enumerate(rows)}
        by_bd = {r["tok"]: idx + 1 for idx, r in enumerate(sorted(rows, key=lambda x: (-x["BD_score"], -x["medial_freq"])))}
        out = {}
        for t in targets:
            if t in by_s:
                rk, sb, bd, bg, dj, ec, mf = by_s[t]
                out[t] = {"rank_S_bridge": rk, "rank_BD": by_bd[t], "S_bridge": sb, "BD": bd, "B_geom": bg, "D_disjoint": dj, "excess_cmi": ec, "medial_freq": mf}
            else:
                out[t] = None
        return out

    calibration = {
        "UR3S_targets": find_ranks(bridges_18a["UR3S_UrIII_Signs"]["all_candidates"], ["UR3S:dumu", "UR3S:ARAD2", "UR3S:dub", "UR3S:sar", "UR3S:{d}"]),
        "UR3W_targets": find_ranks(bridges_18a["UR3W_UrIII_Words"]["all_candidates"], ["UR3W:dumu", "UR3W:ARAD2", "UR3W:dub-sar"]),
    }
    print("[Calibration] UR3S:", calibration["UR3S_targets"], flush=True)
    print("[Calibration] UR3W:", calibration["UR3W_targets"], flush=True)

    # Null 3 benchmark for SEAL_S_Raw_ICIT and SEAL_S_HYB
    max_workers = min(4, os.cpu_count() or 2)
    null3_raw = eval_null3_benchmark("SEAL_S_Raw_ICIT", corpora_4_8["SEAL_S_Raw_ICIT"], bridges_18a["SEAL_S_Raw_ICIT"]["all_candidates"], rng, max_workers)
    null3_hyb = eval_null3_benchmark("SEAL_S_HYB", corpora_4_8["SEAL_S_HYB"], bridges_18a["SEAL_S_HYB"]["all_candidates"], rng, max_workers)

    # 18B: 5-seed N(L)-matched slot-entropy curve comparisons + curve similarity permutation tests
    matched_specs = [
        ("SEAL_S_vs_UR3S_L5_8", {"SEAL_S": corpora_4_8["SEAL_S_Raw_ICIT"], "UR3S": corpora_4_8["UR3S_UrIII_Signs"]}, [5, 6, 7]),
        ("SEAL_S_vs_UR3W_L4_7", {"SEAL_S": corpora_4_8["SEAL_S_Raw_ICIT"], "UR3W": corpora_4_8["UR3W_UrIII_Words"]}, [4, 5, 6, 7]),
        ("SEAL_S_vs_LB_SYLL_L4_7", {"SEAL_S": corpora_4_8["SEAL_S_Raw_ICIT"], "LB_SYLL": corpora_4_8["LB_SYLL_LinearB"]}, [4, 5, 6, 7]),
        ("SEAL_S_vs_SEAL_R_L4_7", {"SEAL_S": corpora_4_8["SEAL_S_Raw_ICIT"], "SEAL_R": corpora_4_8["SEAL_R_Raw_ICIT"]}, [4, 5, 6, 7]),
    ]
    matched_entropy: dict[str, Any] = {}
    for label, pools, lens in matched_specs:
        by_c_len = {cn: {L: sum(1 for s in sq if len(s) == L) for L in lens} for cn, sq in pools.items()}
        target_cnt = {L: min(by_c_len[c][L] for c in pools) for L in lens}
        acc_curves: dict[str, dict[str, list[list[float]]]] = {cn: {str(L): [] for L in lens} for cn in pools}
        acc_shapes: dict[str, dict[str, list[dict[str, float]]]] = {cn: {str(L): [] for L in lens} for cn in pools}
        for sd in MATCH_SEEDS:
            rs = np.random.default_rng(sd)
            for cn, sq in pools.items():
                sub = e14.match_to_len_counts(sq, target_cnt, rs)
                _, id2t, mats_sub = e10.encode_corpora(sub)
                cur = compute_slot_entropy_curves(mats_sub, len(id2t), lens)
                for L in lens:
                    cinfo = cur[str(L)]
                    acc_curves[cn][str(L)].append(cinfo["h_norm_VL"])
                    acc_shapes[cn][str(L)].append(cinfo["shapes"])

        summary_c: dict[str, Any] = {}
        cnames = list(pools.keys())
        for cn in cnames:
            summary_c[cn] = {}
            for L in lens:
                arr = np.array(acc_curves[cn][str(L)], dtype=np.float64)
                sh_list = acc_shapes[cn][str(L)]
                summary_c[cn][str(L)] = {
                    "mean_h_norm_VL": np.mean(arr, axis=0).tolist(),
                    "sd_h_norm_VL": np.std(arr, axis=0).tolist(),
                    "mean_shapes": {sk: float(np.mean([x[sk] for x in sh_list])) for sk in sh_list[0]},
                }
        sim_by_L = {}
        c1, c2 = cnames[0], cnames[1]
        for L in lens:
            sim_by_L[str(L)] = curve_similarity(summary_c[c1][str(L)]["mean_h_norm_VL"], summary_c[c2][str(L)]["mean_h_norm_VL"])
        matched_entropy[label] = {"target_counts": {str(k): v for k, v in target_cnt.items()}, "summary": summary_c, "similarity": sim_by_L}

    # Permutation test on curve similarity & shape differences (unrestricted L=4,5,6,7 vs Null 3 and SEAL:S vs UR3S/LB_SYLL)
    # Test: Does SEAL:S's slot-entropy curve shape (init_to_med_delta, final_cliff_delta, medial_trough_depth) differ from Null 3?
    shape_tests_vs_null3 = []
    obs_curves_s = entropy_18b_unrestricted["SEAL_S_Raw_ICIT"]["curves"]
    null3_curves_s = null3_raw["null3_slot_entropy_L4_7"]
    for L_str in ["4", "5", "6", "7"]:
        obs_c = obs_curves_s[L_str]["h_norm_VL"]
        n3_mean = null3_curves_s[L_str]["mean"]
        sim = curve_similarity(obs_c, n3_mean)
        shape_tests_vs_null3.append({
            "L": int(L_str),
            "SEAL_S_curve": obs_c,
            "Null3_mean_curve": n3_mean,
            "Null3_sd_curve": null3_curves_s[L_str]["sd"],
            "pearson_r_SEAL_S_vs_Null3": sim["pearson_r"],
        })

    # Curve similarities across unrestricted pairs
    pair_sims_unrestricted: dict[str, Any] = {}
    for p1, p2, lens in [
        ("SEAL_S_Raw_ICIT", "UR3S_UrIII_Signs", [5, 6, 7]),
        ("SEAL_S_Raw_ICIT", "UR3W_UrIII_Words", [4, 5, 6, 7]),
        ("SEAL_S_Raw_ICIT", "LB_SYLL_LinearB", [4, 5, 6, 7]),
        ("SEAL_S_Raw_ICIT", "SEAL_R_Raw_ICIT", [4, 5, 6, 7]),
        ("UR3S_UrIII_Signs", "UR3W_UrIII_Words", [5, 6, 7]),
        ("UR3S_UrIII_Signs", "LB_SYLL_LinearB", [5, 6, 7]),
    ]:
        pair_sims_unrestricted[f"{p1}_vs_{p2}"] = {
            str(L): curve_similarity(
                entropy_18b_unrestricted[p1]["curves"][str(L)]["h_norm_VL"],
                entropy_18b_unrestricted[p2]["curves"][str(L)]["h_norm_VL"],
            )
            for L in lens
        }

    # Explicit n_perm = 2,000 curve correlation & shape-index permutation tests (18B)
    def _concat_slot_perm_test(
        c1_curves: dict[str, list[float]],
        c2_curves: dict[str, list[float]],
        lens: list[int],
    ) -> dict[str, Any]:
        a_parts = [np.array(c1_curves[str(L)], dtype=np.float64) - np.mean(c1_curves[str(L)]) for L in lens]
        b_parts = [np.array(c2_curves[str(L)], dtype=np.float64) - np.mean(c2_curves[str(L)]) for L in lens]
        a_vec = np.concatenate(a_parts)
        b_vec = np.concatenate(b_parts)
        denom = float(np.linalg.norm(a_vec) * np.linalg.norm(b_vec))
        obs_r = float(np.dot(a_vec, b_vec) / denom) if denom > TOL else 0.0

        null_rs = np.zeros(N_PERM, dtype=np.float64)
        for L, a_l, b_l in zip(lens, a_parts, b_parts):
            ords = np.argsort(rng.random((N_PERM, L)), axis=1)
            null_rs += a_l[ords] @ b_l
        if denom > TOL:
            null_rs /= denom
        p_two, z_v, flg = p_perm_two_sided_safe(obs_r, null_rs)
        return {
            "lengths": lens,
            "n_slots": int(sum(lens)),
            "obs_pearson_r": obs_r,
            "null_mean_r": float(np.mean(null_rs)),
            "null_sd_r": float(np.std(null_rs)),
            "z_score": z_v,
            "p_perm": p_two,
            "flag": flg,
        }

    concat_specs = [
        ("SEAL_S_vs_UR3S", {str(L): entropy_18b_unrestricted["SEAL_S_Raw_ICIT"]["curves"][str(L)]["h_norm_VL"] for L in [5, 6, 7]}, {str(L): entropy_18b_unrestricted["UR3S_UrIII_Signs"]["curves"][str(L)]["h_norm_VL"] for L in [5, 6, 7]}, [5, 6, 7]),
        ("SEAL_S_vs_UR3W", {str(L): entropy_18b_unrestricted["SEAL_S_Raw_ICIT"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, {str(L): entropy_18b_unrestricted["UR3W_UrIII_Words"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, [4, 5, 6, 7]),
        ("SEAL_S_vs_LB_SYLL", {str(L): entropy_18b_unrestricted["SEAL_S_Raw_ICIT"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, {str(L): entropy_18b_unrestricted["LB_SYLL_LinearB"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, [4, 5, 6, 7]),
        ("SEAL_S_vs_SEAL_R", {str(L): entropy_18b_unrestricted["SEAL_S_Raw_ICIT"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, {str(L): entropy_18b_unrestricted["SEAL_R_Raw_ICIT"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, [4, 5, 6, 7]),
        ("SEAL_S_vs_Null3", {str(L): entropy_18b_unrestricted["SEAL_S_Raw_ICIT"]["curves"][str(L)]["h_norm_VL"] for L in [4, 5, 6, 7]}, {str(L): null3_curves_s[str(L)]["mean"] for L in [4, 5, 6, 7]}, [4, 5, 6, 7]),
    ]
    concat_corr_tests = []
    for lbl, c1m, c2m, lens in concat_specs:
        res_c = _concat_slot_perm_test(c1m, c2m, lens)
        concat_corr_tests.append({"pair": lbl, **res_c})
    qs_cc = cc.benjamini_hochberg([x["p_perm"] for x in concat_corr_tests])
    for x, q in zip(concat_corr_tests, qs_cc):
        x["q_BH"] = q
        x["sig"] = q <= Q_FDR

    def _shape_vec_from_mat(mat: np.ndarray, L: int) -> tuple[float, float, float]:
        v_l = len(np.unique(mat))
        denom = math.log2(max(2, v_l))
        h = []
        for p in range(L):
            _, cnts = np.unique(mat[:, p], return_counts=True)
            h.append(entropy_bits_from_counts(cnts) / denom)
        med = h[1 : L - 1]
        med_mean = float(np.mean(med))
        return (float(h[0] - med_mean), float(med_mean - h[-1]), float(med_mean - float(np.min(med))))

    shape_metric_names = ["init_to_med_delta", "final_cliff_delta", "medial_trough_depth"]
    shape_perm_tests = []
    for lbl, c1, c2, lens in [
        ("SEAL_S_vs_UR3S", "SEAL_S_Raw_ICIT", "UR3S_UrIII_Signs", [5, 6, 7]),
        ("SEAL_S_vs_UR3W", "SEAL_S_Raw_ICIT", "UR3W_UrIII_Words", [4, 5, 6, 7]),
        ("SEAL_S_vs_LB_SYLL", "SEAL_S_Raw_ICIT", "LB_SYLL_LinearB", [4, 5, 6, 7]),
        ("SEAL_S_vs_SEAL_R", "SEAL_S_Raw_ICIT", "SEAL_R_Raw_ICIT", [4, 5, 6, 7]),
    ]:
        pooled_by_L = {}
        obs1_sum = np.zeros(3, dtype=np.float64)
        obs2_sum = np.zeros(3, dtype=np.float64)
        for L in lens:
            s1 = [s for s in corpora_4_8[c1] if len(s) == L]
            s2 = [s for s in corpora_4_8[c2] if len(s) == L]
            _, _, mats_p = e10.encode_corpora(s1 + s2)
            mat_p = mats_p[L]
            n1 = len(s1)
            obs1_sum += np.array(_shape_vec_from_mat(mat_p[:n1], L))
            obs2_sum += np.array(_shape_vec_from_mat(mat_p[n1:], L))
            pooled_by_L[L] = (n1, mat_p)

        n_l_cnt = float(len(lens))
        obs1_mean = obs1_sum / n_l_cnt
        obs2_mean = obs2_sum / n_l_cnt
        obs_diff = obs1_mean - obs2_mean

        null_diffs = np.zeros((N_PERM, 3), dtype=np.float64)
        for L, (n1, mat_p) in pooled_by_L.items():
            n_tot_l = len(mat_p)
            for k_idx in range(N_PERM):
                perm = rng.permutation(n_tot_l)
                v1 = _shape_vec_from_mat(mat_p[perm[:n1]], L)
                v2 = _shape_vec_from_mat(mat_p[perm[n1:]], L)
                null_diffs[k_idx, 0] += (v1[0] - v2[0]) / n_l_cnt
                null_diffs[k_idx, 1] += (v1[1] - v2[1]) / n_l_cnt
                null_diffs[k_idx, 2] += (v1[2] - v2[2]) / n_l_cnt

        for j, sm in enumerate(shape_metric_names):
            p_v, z_v, flg = p_perm_two_sided_safe(float(obs_diff[j]), null_diffs[:, j])
            shape_perm_tests.append({
                "pair": lbl,
                "lengths": lens,
                "metric": sm,
                "obs_c1_mean": float(obs1_mean[j]),
                "obs_c2_mean": float(obs2_mean[j]),
                "obs_diff": float(obs_diff[j]),
                "null_diff_mean": float(np.mean(null_diffs[:, j])),
                "null_diff_sd": float(np.std(null_diffs[:, j])),
                "z_score": z_v,
                "p_perm": p_v,
                "flag": flg,
            })

    qs_sp = cc.benjamini_hochberg([x["p_perm"] for x in shape_perm_tests])
    for x, q in zip(shape_perm_tests, qs_sp):
        x["q_BH"] = q
        x["sig"] = q <= Q_FDR

    curve_perm_tests = {
        "concatenated_curve_correlations": concat_corr_tests,
        "corpus_membership_shape_index_tests": shape_perm_tests,
    }

    # Trim all_candidates in JSON to top 40 so JSON stays compact and fast
    bridges_compact = {}
    for k, v in bridges_18a.items():
        v_copy = dict(v)
        v_copy["all_candidates"] = v["all_candidates"][:40]
        bridges_compact[k] = v_copy

    # 18C: Generate phase8_bridge_examples.md
    top3_indus = [r["tok"] for r in bridges_18a["SEAL_S_Raw_ICIT"]["top_20_by_S_bridge"][:3]]
    top3_lb = [r["tok"] for r in bridges_18a["LB_SYLL_LinearB"]["top_20_by_S_bridge"][:3]]
    ex_md = build_examples_md(top3_indus, top3_lb, seal_s_by_seq, seal_r_by_seq, ur3s_by_seq, ur3w_by_seq, lb_by_seq)
    OUT_EXAMPLES.write_text(ex_md, encoding="utf-8")

    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp18_relational_bridge_and_slot_anatomy",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "n_inner_null3": N_INNER_NULL3,
            "q_fdr": Q_FDR,
            "tie_tolerance": TOL,
            "lengths": [MIN_LEN, MAX_LEN],
            "runtime_seconds": runtime,
        },
        "calibration_UR3": calibration,
        "exp18A_bridges_by_corpus": bridges_compact,
        "exp18A_null3_SEAL_S_Raw_ICIT": null3_raw,
        "exp18A_null3_SEAL_S_HYB": null3_hyb,
        "exp18B_entropy_unrestricted": entropy_18b_unrestricted,
        "exp18B_entropy_matched_5seed": matched_entropy,
        "exp18B_shape_vs_Null3": shape_tests_vs_null3,
        "exp18B_pair_similarities_unrestricted": pair_sims_unrestricted,
        "exp18B_curve_perm_tests": curve_perm_tests,
        "top3_indus_bridges_Raw_ICIT": top3_indus,
        "top3_lb_bridges": top3_lb,
    }
    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Exp 18 completed in {runtime:.2f}s -> {OUT_MD} & {OUT_EXAMPLES}", flush=True)


def build_examples_md(
    top3_indus: list[str],
    top3_lb: list[str],
    seal_s_by_seq: dict[tuple[str, ...], dict[str, Any]],
    seal_r_by_seq: dict[tuple[str, ...], dict[str, Any]],
    ur3s_by_seq: dict[tuple[str, ...], dict[str, Any]],
    ur3w_by_seq: dict[tuple[str, ...], dict[str, Any]],
    lb_by_seq: dict[tuple[str, ...], dict[str, Any]],
) -> str:
    lines = [
        "# Phase 8 Qualitative Structural Alignment Showcase (`Exp 18C`)",
        "",
        "- **Purpose:** Side-by-side inspection of real `SEAL:S`/`SEAL:R` inscriptions centered on the Top 3 blind-detected Indus candidate bridges (`Raw_ICIT` `L = 4..8`) alongside real `UR3S:`/`UR3W:` legends anchored on `dumu` (`son of`) / `ARAD2` (`servant of`) and `LB_SYLL:` short tablets anchored on Top 3 `LB_SYLL` medial connectors.",
        "- **Reading Order:** Indus sequences are printed in logical `R->L` array order (`pos 0` on left of string -> `pos -1` on right, with `[LEFT_CONTEXT] | <BRIDGE> | [RIGHT_CONTEXT]`).",
        "",
        f"## 1. Indus `SEAL:S` & `SEAL:R` Centered on Top 3 Candidate Bridges (`{', '.join(top3_indus)}`)",
        "",
    ]

    all_indus = list(seal_s_by_seq.values()) + list(seal_r_by_seq.values())
    for br in top3_indus:
        lines.append(f"### Bridge `{br}` (5 real sequences)")
        hits = []
        for r in sorted(all_indus, key=lambda x: (0 if x["artifact_class"] == "SEAL:S" else 1, len(x["seq"]), x["id"])):
            seq = r["seq"]
            for i in range(1, len(seq) - 1):
                if seq[i] == br:
                    hits.append((r, i))
                    break
        # Pick diverse examples (include both SEAL:S and SEAL:R if present)
        s_hits = [h for h in hits if h[0]["artifact_class"] == "SEAL:S"][:4]
        r_hits = [h for h in hits if h[0]["artifact_class"] == "SEAL:R"][:1]
        chosen = s_hits + r_hits
        if len(chosen) < 5:
            chosen = hits[:5]
        for r, idx in chosen:
            seq = r["seq"]
            left = " ".join(seq[:idx])
            right = " ".join(seq[idx + 1 :])
            lines.append(f"- `{r['id']}` (`{r['artifact_class']}`, `{r['site']}`, sym=`{r['symbol']}`, L={len(seq)}): `[{left}] | <{br}> | [{right}]`")
        lines.append("")

    lines.extend(["## 2. Ur III Cuneiform Seal Legends Anchored on `dumu` / `ARAD2` (15 real legends)", ""])
    ur3_hits = []
    for r in ur3w_by_seq.values():
        seq = r["seq"]
        for i in range(1, len(seq) - 1):
            if seq[i] in {"UR3W:dumu", "UR3W:ARAD2"}:
                ur3_hits.append((r, i, seq[i]))
                break
    dumu_ex = [h for h in ur3_hits if h[2] == "UR3W:dumu"][:10]
    arad_ex = [h for h in ur3_hits if h[2] == "UR3W:ARAD2"][:5]
    for r, idx, br in dumu_ex + arad_ex:
        seq = r["seq"]
        left = " ".join(seq[:idx])
        right = " ".join(seq[idx + 1 :])
        sign_str = " ".join(r.get("seq_signs", [])[:12])
        lines.append(f"- `{r['id']}` ({r.get('provenience', '')}, L_w={len(seq)}): `[{left}] | <{br}> | [{right}]` | signs: `{sign_str}`")
    lines.append("")

    lines.extend([f"## 3. Mycenaean Linear B Short Tablets Anchored on Top 3 `LB_SYLL` Connectors (`{', '.join(top3_lb)}`)", ""])
    for br in top3_lb:
        lines.append(f"### Connector `{br}` (5 real tablets)")
        hits = []
        for r in lb_by_seq.values():
            seq = r["seq"]
            for i in range(1, len(seq) - 1):
                if seq[i] == br:
                    hits.append((r, i))
                    break
        for r, idx in hits[:5]:
            seq = r["seq"]
            left = " ".join(seq[:idx])
            right = " ".join(seq[idx + 1 :])
            lines.append(f"- `{r['id']}` (`{r.get('location', '')}`, L={len(seq)}): `[{left}] | <{br}> | [{right}]` | raw: `{r.get('inscription', '')}`")
        lines.append("")
    return "\n".join(lines)


def render_md(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    lines = [
        "# Experiment 18: Blind Relational-Bridge Detector & Slot-Entropy Anatomy (`UR3S:` vs. `SEAL:S` vs. `Null 3`)",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` (`n_inner = {m['n_inner_null3']}` on `Null 3`) | **BH-FDR:** `q_BH <= {m['q_fdr']}` | **Runtime:** `{m['runtime_seconds']:.2f} s`",
        "",
        "## 1. Positive-Control Calibration (`UR3S:` & `UR3W:` Blind Discovery Ranks)",
        "",
    ]
    for cname, cmap in rep["calibration_UR3"].items():
        lines.append(f"### `{cname}`")
        lines.append("| Token | `Rank(S_bridge)` | `Rank(BD)` | `S_bridge` | `BD` | `B_geom` | `D_disj` | `excess_CMI` | `med_freq` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tok, info in cmap.items():
            if info is None:
                lines.append(f"| `{tok}` | n/a | n/a | - | - | - | - | - | <10 |")
            else:
                lines.append(
                    f"| `{tok}` | **{info['rank_S_bridge']}** | {info['rank_BD']} | {info['S_bridge']:.4f} | {info['BD']:.4f} | "
                    f"{info['B_geom']:.4f} | {info['D_disjoint']:.4f} | {info['excess_cmi']:+.4f} | {info['medial_freq']} |"
                )
        lines.append("")

    lines.extend(["## 2. Top 10 Blind Bridges per Corpus (`18A`)", ""])
    for cname in ["UR3S_UrIII_Signs", "UR3W_UrIII_Words", "LB_SYLL_LinearB", "SEAL_S_Raw_ICIT", "SEAL_S_HYB", "SEAL_S_HYB2", "SEAL_R_Raw_ICIT"]:
        blk = rep["exp18A_bridges_by_corpus"][cname]
        lines.append(f"### `{cname}` (`n = {blk['n_seqs_L4_8']}`, `V = {blk['vocab_size']}`, `cands = {blk['n_candidates']}`)")
        lines.append("| Rank | Token | `freq` | `h_L` | `h_R` | `B_geom` | `D_disj` | `BD` | `excess_CMI` (`p_perm`) | `S_bridge` |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for idx, r in enumerate(blk["top_20_by_S_bridge"][:10], start=1):
            lines.append(
                f"| {idx} | `{r['tok']}` | {r['medial_freq']} | {r['h_L']:.3f} | {r['h_R']:.3f} | "
                f"{r['B_geom']:.3f} | {r['D_disjoint']:.3f} | {r['BD_score']:.3f} | {r['excess_cmi']:+.4f} (`p={r['p_perm']:.4f}`) | {r['S_bridge']:.4f} |"
            )
        lines.append("")

    lines.extend(["## 3. `SEAL:S` Bridges vs. `Null 3` (`n = 2,000` Modular Block Corpora)", ""])
    for nkey in ["exp18A_null3_SEAL_S_Raw_ICIT", "exp18A_null3_SEAL_S_HYB"]:
        lines.append(f"### `{nkey}`")
        lines.append("| Metric | `Obs` | `Null 3 Mean ± SD` | `z` | `p_perm (2s)` | `p_perm (>=)` | `q_BH` |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for t in rep[nkey]["bridge_tests_vs_Null3"]:
            sig = " **SIG**" if t["sig"] else ""
            lines.append(
                f"| `{t['metric']}` | {t['obs']:.4f} | {t['null3_mean']:.4f} ± {t['null3_sd']:.4f} | {t['z_score']:+.2f} | "
                f"{t['p_perm_two_sided']:.4f} | {t['p_perm_ge']:.4f} | {t['q_BH']:.4f}{sig} |"
            )
        lines.append("")

    lines.extend(["## 4. Normalized Slot-Entropy Curves (`18B`, `h_norm_VL`)", ""])
    for cname in ["UR3S_UrIII_Signs", "UR3W_UrIII_Words", "LB_SYLL_LinearB", "SEAL_S_Raw_ICIT", "SEAL_R_Raw_ICIT"]:
        lines.append(f"### `{cname}`")
        for L_str, cinfo in rep["exp18B_entropy_unrestricted"][cname]["curves"].items():
            vec = ", ".join(f"{x:.3f}" for x in cinfo["h_norm_VL"])
            sh = cinfo["shapes"]
            lines.append(
                f"- **L={L_str}** (`n={cinfo['n_seqs']}`, `V_L={cinfo['V_L']}`): `[{vec}]` | "
                f"`init->med={sh['init_to_med_delta']:+.3f}`, `final_cliff={sh['final_cliff_delta']:+.3f}`, `trough={sh['medial_trough_depth']:+.3f}`"
            )
        lines.append("")

    lines.extend(["### `SEAL:S` vs. `Null 3` Slot-Entropy Curve Shape (`L = 4..7`)", ""])
    for row in rep["exp18B_shape_vs_Null3"]:
        o_str = ", ".join(f"{x:.3f}" for x in row["SEAL_S_curve"])
        n_str = ", ".join(f"{x:.3f}" for x in row["Null3_mean_curve"])
        lines.append(f"- **L={row['L']}:** `SEAL:S = [{o_str}]` vs `Null 3 = [{n_str}]` (`r = {row['pearson_r_SEAL_S_vs_Null3']:+.4f}`)")

    lines.extend(["", "### 5-Seed `N(L)`-Matched Curve Similarities (`pearson_r`)", ""])
    for pname, pblk in rep["exp18B_entropy_matched_5seed"].items():
        sims = ", ".join(f"L={L}: r={d['pearson_r']:+.3f}" for L, d in pblk["similarity"].items())
        lines.append(f"- **`{pname}`** (`target_counts={pblk['target_counts']}`): {sims}")

    cpt = rep["exp18B_curve_perm_tests"]
    lines.extend(["", "### Concatenated Curve Correlation Permutation Tests (`n = 2,000`)", ""])
    lines.append("| Pair | `Lengths` (`Slots`) | `obs_r` | `null_mean ± SD` | `z` | `p_perm` | `q_BH` |")
    lines.append("|---|---|---:|---|---:|---:|---:|")
    for row in cpt["concatenated_curve_correlations"]:
        sig = " **SIG**" if row["sig"] else ""
        lines.append(
            f"| `{row['pair']}` | `{row['lengths']}` (`{row['n_slots']}`) | {row['obs_pearson_r']:+.4f} | "
            f"{row['null_mean_r']:+.4f} ± {row['null_sd_r']:.4f} | {row['z_score']:+.2f} | {row['p_perm']:.4f} | {row['q_BH']:.4f}{sig} |"
        )

    lines.extend(["", "### Corpus-Membership Shape-Index Permutation Tests (`n = 2,000`)", ""])
    lines.append("| Pair | `Metric` | `C1 Mean` | `C2 Mean` | `Diff` | `z` | `p_perm` | `q_BH` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in cpt["corpus_membership_shape_index_tests"]:
        sig = " **SIG**" if row["sig"] else ""
        lines.append(
            f"| `{row['pair']}` | `{row['metric']}` | {row['obs_c1_mean']:+.4f} | {row['obs_c2_mean']:+.4f} | "
            f"{row['obs_diff']:+.4f} | {row['z_score']:+.2f} | {row['p_perm']:.4f} | {row['q_BH']:.4f}{sig} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
