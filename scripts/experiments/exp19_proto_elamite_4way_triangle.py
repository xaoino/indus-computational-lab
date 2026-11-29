#!/usr/bin/env python3
"""
Experiment 19: 4-Way Bronze Age Typological Triangle (Phase 9 Track 1)

Completes the 4-way Bronze Age administrative benchmark adding Proto-Elamite
(`PE_FULL:` with numerals, `PE_NONNUM:` M-signs/compounds only) and Indus
`TAB:I/B` alongside `UR3S:`, `UR3W:`, `LB_SYLL:`, `SEAL:S`, `SEAL:R`, and `Null 3`:
  - 19A: Exp 14 structural & non-local agreement metrics (unrestricted L=3..8 + 5-seed matched)
  - 19B: Exp 18A blind relational-bridge detector (including Dahl 2002 PE structural signs
         M001, M009, M388, M288, M157) + Null 3 benchmark (symmetric top_k_cmi_only=10)
  - 19C: Exp 18B normalized slot-entropy curves & full 8x8 typological distance matrix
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
import exp18_relational_bridge_and_slot_anatomy as e18  # noqa: E402

SEED = 20261919
N_PERM = 2000
N_INNER_NULL3 = 50
Q_FDR = 0.01
TOL = 1e-12
MATCH_SEEDS = [101, 202, 303, 404, 505]
MIN_LEN, MAX_LEN = 4, 8

PE_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_proto_elamite.json"
UR3_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_ur3_seals.json"
LB_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_linear_b.json"

OUT_JSON = ROOT / "reports" / "exp19_proto_elamite_4way_triangle.json"
OUT_MD = ROOT / "reports" / "exp19_proto_elamite_4way_triangle.md"

PE_STRUCTURAL_BASES = ["M001", "M009", "M388", "M288", "M157"]


def null3_bridge_entropy_worker_flex(
    args: tuple[str, list[dict[int, np.ndarray]], int, int, int],
) -> tuple[str, list[dict[str, float]], dict[str, list[list[float]]]]:
    label, corpora_chunk, vocab_size, min_mf, seed_offset = args
    rng = np.random.default_rng(SEED + seed_offset)
    summary_rows: list[dict[str, float]] = []
    ent_by_L: dict[str, list[list[float]]] = {str(L): [] for L in [4, 5, 6, 7]}

    for mats in corpora_chunk:
        bridges = e18.scan_bridges_on_mats(
            mats, vocab_size, None, min_medial_freq=min_mf, n_perm_cmi=N_INNER_NULL3, rng=rng, top_k_cmi_only=10
        )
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
        cur = e18.compute_slot_entropy_curves(mats, vocab_size, [4, 5, 6, 7])
        for L_str, cinfo in cur.items():
            ent_by_L[L_str].append(cinfo["h_norm_VL"])

    return label, summary_rows, ent_by_L


def eval_null3_symmetric(
    name: str,
    seqs_4_8: list[tuple[str, ...]],
    obs_bridges: list[dict[str, Any]],
    min_mf: int,
    seed_base: int,
    rng: np.random.Generator,
    max_workers: int,
) -> dict[str, Any]:
    tok2id, id2tok, mats = e10.encode_corpora(seqs_4_8)
    v_size = len(id2tok)
    assert v_size < 8192, f"Vocab {name} ({v_size}) exceeds 13-bit CMI packing limit!"
    null3_corpora, seg_meta, null3_diag = e10._sample_unique_modular_block(seqs_4_8, tok2id, rng, n_perm=N_PERM)

    chunk_sz = max(1, (N_PERM + max_workers - 1) // max_workers)
    tasks = []
    for w_idx in range(max_workers):
        chunk = null3_corpora[w_idx * chunk_sz : (w_idx + 1) * chunk_sz]
        if chunk:
            tasks.append((f"{name}_{w_idx}", chunk, v_size, min_mf, seed_base + w_idx))

    all_rows: list[dict[str, float]] = []
    ent_collector: dict[str, list[list[float]]] = {str(L): [] for L in [4, 5, 6, 7]}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for _, srows, e_chunk in pool.map(null3_bridge_entropy_worker_flex, tasks):
            all_rows.extend(srows)
            for L_str, lst in e_chunk.items():
                ent_collector[L_str].extend(lst)

    obs_b_sorted = sorted([r["B_geom"] for r in obs_bridges], reverse=True)
    obs_bd_sorted = sorted([r["BD_score"] for r in obs_bridges], reverse=True)
    # Symmetric top_k_cmi_only=10 selection: top 10 by BD_score, then sorted by S_bridge
    obs_top10_bd = sorted(obs_bridges, key=lambda x: (-x["BD_score"], -x["medial_freq"], x["tok"]))[:10]
    obs_s_sorted = sorted([r["S_bridge"] for r in obs_top10_bd], reverse=True)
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
        p_two, z_v, flg = e18.p_perm_two_sided_safe(ov, arr)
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
        "min_medial_freq": min_mf,
        "top_k_cmi_only": 10,
        "seg_meta": seg_meta,
        "null3_diag": null3_diag,
        "bridge_tests_vs_Null3": tests,
        "null3_slot_entropy_L4_7": ent_summary,
    }


def concat_slot_perm_test(
    c1_curves: dict[str, list[float]],
    c2_curves: dict[str, list[float]],
    lens: list[int],
    rng: np.random.Generator,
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
    p_two, z_v, flg = e18.p_perm_two_sided_safe(obs_r, null_rs)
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


def shape_vec_from_mat(mat: np.ndarray, L: int) -> tuple[float, float, float]:
    v_l = len(np.unique(mat))
    denom = float(np.log2(max(2, v_l)))
    h = []
    for p in range(L):
        _, cnts = np.unique(mat[:, p], return_counts=True)
        h.append(e18.entropy_bits_from_counts(cnts) / denom)
    med = h[1 : L - 1]
    med_mean = float(np.mean(med))
    return (float(h[0] - med_mean), float(med_mean - h[-1]), float(med_mean - float(np.min(med))))


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()

    ic_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    ic_hyb = cc.load_icit_clean(sl, "HYB", exclude_nonlinear=True)["faces_domestic_linear"]
    pe = json.loads(PE_PATH.read_text(encoding="utf-8"))
    ur3 = json.loads(UR3_PATH.read_text(encoding="utf-8"))
    lb = json.loads(LB_PATH.read_text(encoding="utf-8"))

    corpora_full: dict[str, list[tuple[str, ...]]] = {
        "PE_FULL": [tuple(r["seq"]) for r in pe["records_dedup_full"]],
        "PE_NONNUM": [tuple(r["seq"]) for r in pe["records_dedup_nonnum"]],
        "UR3S_UrIII_Signs": [tuple(r["seq"]) for r in ur3["records_dedup_signs"]],
        "UR3W_UrIII_Words": [tuple(r["seq"]) for r in ur3["records_dedup_words"]],
        "LB_SYLL_LinearB": [tuple(r["seq"]) for r in lb["records_dedup_syll"]],
        "SEAL_S_Raw_ICIT": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:S"])],
        "SEAL_S_HYB": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_hyb if x["artifact_class"] == "SEAL:S"])],
        "SEAL_R_Raw_ICIT": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:R"])],
        "TAB_IB_Raw_ICIT": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] in {"TAB:I", "TAB:B"}])],
    }

    # ------------------------------------------------------------------
    # 19A: Exp 14 Structural & Non-Local Agreement Benchmark (L = 3..8)
    # ------------------------------------------------------------------
    track_a_tasks = [
        (cname, seqs, SEED + idx, 3, 8, True)
        for idx, (cname, seqs) in enumerate(corpora_full.items())
    ]

    # Build 5-seed N(L)-matched tasks
    m1_pools = {
        "SEAL_S": corpora_full["SEAL_S_Raw_ICIT"],
        "SEAL_R": corpora_full["SEAL_R_Raw_ICIT"],
        "TAB_IB": corpora_full["TAB_IB_Raw_ICIT"],
        "PE_FULL": corpora_full["PE_FULL"],
        "PE_NONNUM": corpora_full["PE_NONNUM"],
        "LB_SYLL": corpora_full["LB_SYLL_LinearB"],
    }
    m1_lens_min5 = [
        L for L in range(3, 9)
        if min(sum(1 for s in sq if len(s) == L) for sq in m1_pools.values()) >= 5
    ]

    track_b_specs = [
        ("M1_6way_L3_8", m1_pools, list(range(3, 9))),
        ("M1_6way_powered_min5", m1_pools, m1_lens_min5),
        (
            "M2_5way_with_UR3S_L5_8",
            {
                "SEAL_S": corpora_full["SEAL_S_Raw_ICIT"],
                "SEAL_R": corpora_full["SEAL_R_Raw_ICIT"],
                "PE_FULL": corpora_full["PE_FULL"],
                "UR3S": corpora_full["UR3S_UrIII_Signs"],
                "LB_SYLL": corpora_full["LB_SYLL_LinearB"],
            },
            [5, 6, 7, 8],
        ),
        (
            "Pair_SEAL_S_vs_PE_FULL_L3_8",
            {"SEAL_S": corpora_full["SEAL_S_Raw_ICIT"], "PE_FULL": corpora_full["PE_FULL"]},
            list(range(3, 9)),
        ),
        (
            "Pair_SEAL_S_vs_PE_NONNUM_L3_8",
            {"SEAL_S": corpora_full["SEAL_S_Raw_ICIT"], "PE_NONNUM": corpora_full["PE_NONNUM"]},
            list(range(3, 9)),
        ),
        (
            "Pair_TAB_IB_vs_PE_FULL_L3_7",
            {"TAB_IB": corpora_full["TAB_IB_Raw_ICIT"], "PE_FULL": corpora_full["PE_FULL"]},
            list(range(3, 8)),
        ),
    ]

    track_b_metas: dict[str, dict[str, Any]] = {}
    track_b_tasks: list[tuple[str, str, int, list[tuple[str, ...]], int, int, int]] = []
    for lbl, pools, lens in track_b_specs:
        meta, tlist = e14.build_matched_tasks(lbl, pools, lens, MATCH_SEEDS)
        track_b_metas[lbl] = meta
        track_b_tasks.extend(tlist)

    max_workers = min(4, os.cpu_count() or 2)
    print(f"[19A] Running {len(track_a_tasks)} Track A + {len(track_b_tasks)} Track B tasks ({max_workers} workers)...", flush=True)

    unrestricted_19a: dict[str, Any] = {}
    runs_collector: dict[str, dict[str, list[dict[str, float]]]] = {
        lbl: {c: [] for c in meta["corpora_order"]}
        for lbl, meta in track_b_metas.items()
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for name, res in pool.map(e14.analyze_corpus_worker, track_a_tasks):
            unrestricted_19a[name] = res
            print(f"  [19A Track A] {name} done (n={res['n_seqs']}, V={res['vocab_size']})", flush=True)
        for lbl, cname, sd, summ in pool.map(e14.matched_worker, track_b_tasks):
            runs_collector[lbl][cname].append(summ)
        print("  [19A Track B] Matched tasks done", flush=True)

    c_order = list(corpora_full.keys())
    q_ec_full = cc.benjamini_hochberg([unrestricted_19a[k]["exact_cell_full"]["p_perm"] for k in c_order])
    q_ec_coll = cc.benjamini_hochberg([unrestricted_19a[k]["exact_cell_collapsed"]["p_perm"] for k in c_order])
    q_ibnd_n3 = cc.benjamini_hochberg([unrestricted_19a[k]["nulls_full"]["I_bnd"]["Null3_modular_block_unique"]["p_perm"] for k in c_order])
    q_ma = cc.benjamini_hochberg([unrestricted_19a[k]["menzerath_altmann"]["p_perm_seq_level_two_sided"] for k in c_order])
    for idx, k in enumerate(c_order):
        unrestricted_19a[k]["exact_cell_full"]["q_BH"] = q_ec_full[idx]
        unrestricted_19a[k]["exact_cell_collapsed"]["q_BH"] = q_ec_coll[idx]
        unrestricted_19a[k]["nulls_full"]["I_bnd"]["Null3_modular_block_unique"]["q_BH"] = q_ibnd_n3[idx]
        unrestricted_19a[k]["menzerath_altmann"]["q_BH_seq_level_two_sided"] = q_ma[idx]

    matched_19a = {
        lbl: e14.aggregate_matched(track_b_metas[lbl], runs_collector[lbl])
        for lbl in track_b_metas
    }

    # ------------------------------------------------------------------
    # 19B & 19C: Blind Bridges (L=4..8) & Slot-Entropy Curves (L=4..7)
    # ------------------------------------------------------------------
    corpora_4_8 = {
        cname: [s for s in seqs if MIN_LEN <= len(s) <= MAX_LEN]
        for cname, seqs in corpora_full.items()
    }

    bridges_19b: dict[str, Any] = {}
    entropy_19c_unrestricted: dict[str, Any] = {}
    min_mf_map = {
        "PE_FULL": 10,
        "PE_NONNUM": 6,
        "UR3S_UrIII_Signs": 10,
        "UR3W_UrIII_Words": 10,
        "LB_SYLL_LinearB": 10,
        "SEAL_S_Raw_ICIT": 10,
        "SEAL_S_HYB": 10,
        "SEAL_R_Raw_ICIT": 6,
        "TAB_IB_Raw_ICIT": 6,
    }

    for cname, seqs in corpora_4_8.items():
        tok2id, id2tok, mats = e10.encode_corpora(seqs)
        v_size = len(id2tok)
        assert v_size < 8192, f"Vocab {cname} ({v_size}) exceeds 13-bit CMI packing limit!"
        min_mf = min_mf_map[cname]
        b_rows = e18.scan_bridges_on_mats(mats, v_size, id2tok, min_medial_freq=min_mf, n_perm_cmi=N_PERM, rng=rng, top_k_cmi_only=None)
        bridges_19b[cname] = {
            "n_seqs_L4_8": len(seqs),
            "vocab_size": v_size,
            "min_medial_freq": min_mf,
            "n_candidates": len(b_rows),
            "top_20_by_S_bridge": b_rows[:20],
            "top_20_by_BD": sorted(b_rows, key=lambda x: (-x["BD_score"], -x["medial_freq"]))[:20],
            "all_candidates": b_rows,
        }
        curves = e18.compute_slot_entropy_curves(mats, v_size, [4, 5, 6, 7])
        for L_str, cinfo in curves.items():
            cinfo["sparse_flag"] = "SPARSE_N_LT_15" if cinfo["n_seqs"] < 15 else "POWERED"
        entropy_19c_unrestricted[cname] = {
            "n_seqs_L4_8": len(seqs),
            "vocab_size": v_size,
            "curves": curves,
        }
        print(f"[19B/19C] {cname}: n={len(seqs)}, V={v_size}, cands={len(b_rows)}", flush=True)

    # Extract Dahl (2002) Proto-Elamite structural sign ranks
    def extract_pe_structural_ranks(cname: str, pfx: str) -> dict[str, Any]:
        rows = bridges_19b[cname]["all_candidates"]
        by_s = {r["tok"]: (idx + 1, r) for idx, r in enumerate(rows)}
        by_bd = {r["tok"]: idx + 1 for idx, r in enumerate(sorted(rows, key=lambda x: (-x["BD_score"], -x["medial_freq"])))}
        exact = {}
        variants = {}
        for base in PE_STRUCTURAL_BASES:
            tok = f"{pfx}{base}"
            if tok in by_s:
                rk, r = by_s[tok]
                exact[tok] = {
                    "rank_S_bridge": rk,
                    "rank_BD": by_bd[tok],
                    "S_bridge": r["S_bridge"],
                    "BD_score": r["BD_score"],
                    "B_geom": r["B_geom"],
                    "D_disjoint": r["D_disjoint"],
                    "excess_cmi": r["excess_cmi"],
                    "medial_freq": r["medial_freq"],
                }
            else:
                exact[tok] = None
            var_hits = []
            for t, (rk, r) in by_s.items():
                pay = t[len(pfx) :]
                if pay == base or pay.startswith(base + "~") or pay.startswith(base + "@"):
                    var_hits.append({
                        "tok": t,
                        "rank_S_bridge": rk,
                        "rank_BD": by_bd[t],
                        "S_bridge": r["S_bridge"],
                        "B_geom": r["B_geom"],
                        "D_disjoint": r["D_disjoint"],
                        "excess_cmi": r["excess_cmi"],
                        "medial_freq": r["medial_freq"],
                    })
            variants[tok] = var_hits
        return {"exact": exact, "including_variants": variants}

    pe_structural_ranks = {
        "PE_FULL": extract_pe_structural_ranks("PE_FULL", "PE_FULL:"),
        "PE_NONNUM": extract_pe_structural_ranks("PE_NONNUM", "PE_NONNUM:"),
    }

    # Null 3 bridge + entropy benchmarks (symmetric top_k_cmi_only=10)
    null3_targets = [
        ("PE_FULL", 10, 1000),
        ("PE_NONNUM", 6, 2000),
        ("TAB_IB_Raw_ICIT", 6, 3000),
        ("SEAL_S_Raw_ICIT", 10, 4000),
        ("SEAL_S_HYB", 10, 5000),
    ]
    null3_19b: dict[str, Any] = {}
    for cname, min_mf, sb in null3_targets:
        null3_19b[cname] = eval_null3_symmetric(
            cname, corpora_4_8[cname], bridges_19b[cname]["all_candidates"], min_mf, sb, rng, max_workers
        )
        print(f"[19B Null3] {cname} done (fallback_seqs={null3_19b[cname]['null3_diag']['unique_fallback_sequences_filled']})", flush=True)

    # 19C: 5-seed N(L)-matched curves
    matched_curve_specs = [
        ("SEAL_S_vs_PE_FULL_L4_7", {"SEAL_S": corpora_4_8["SEAL_S_Raw_ICIT"], "PE_FULL": corpora_4_8["PE_FULL"]}, [4, 5, 6, 7]),
        ("SEAL_S_vs_PE_NONNUM_L4_6", {"SEAL_S": corpora_4_8["SEAL_S_Raw_ICIT"], "PE_NONNUM": corpora_4_8["PE_NONNUM"]}, [4, 5, 6]),
        ("TAB_IB_vs_PE_FULL_L4_6", {"TAB_IB": corpora_4_8["TAB_IB_Raw_ICIT"], "PE_FULL": corpora_4_8["PE_FULL"]}, [4, 5, 6]),
        ("PE_FULL_vs_UR3S_L5_7", {"PE_FULL": corpora_4_8["PE_FULL"], "UR3S": corpora_4_8["UR3S_UrIII_Signs"]}, [5, 6, 7]),
        ("PE_FULL_vs_LB_SYLL_L4_7", {"PE_FULL": corpora_4_8["PE_FULL"], "LB_SYLL": corpora_4_8["LB_SYLL_LinearB"]}, [4, 5, 6, 7]),
    ]
    matched_curves_19c: dict[str, Any] = {}
    for label, pools, lens in matched_curve_specs:
        by_c_len = {cn: {L: sum(1 for s in sq if len(s) == L) for L in lens} for cn, sq in pools.items()}
        target_cnt = {L: min(by_c_len[c][L] for c in pools) for L in lens}
        acc_curves: dict[str, dict[str, list[list[float]]]] = {cn: {str(L): [] for L in lens} for cn in pools}
        acc_shapes: dict[str, dict[str, list[dict[str, float]]]] = {cn: {str(L): [] for L in lens} for cn in pools}
        for sd in MATCH_SEEDS:
            rs = np.random.default_rng(sd)
            for cn, sq in pools.items():
                sub = e14.match_to_len_counts(sq, target_cnt, rs)
                _, id2t, mats_sub = e10.encode_corpora(sub)
                cur = e18.compute_slot_entropy_curves(mats_sub, len(id2t), lens)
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
        sim_by_L = {
            str(L): e18.curve_similarity(summary_c[cnames[0]][str(L)]["mean_h_norm_VL"], summary_c[cnames[1]][str(L)]["mean_h_norm_VL"])
            for L in lens
        }
        concat_5seed = concat_slot_perm_test(
            {str(L): summary_c[cnames[0]][str(L)]["mean_h_norm_VL"] for L in lens},
            {str(L): summary_c[cnames[1]][str(L)]["mean_h_norm_VL"] for L in lens},
            lens,
            rng,
        )
        matched_curves_19c[label] = {
            "target_counts": {str(k): v for k, v in target_cnt.items()},
            "summary": summary_c,
            "similarity_by_L": sim_by_L,
            "concat_perm": concat_5seed,
        }

    qs_mc = cc.benjamini_hochberg([matched_curves_19c[k]["concat_perm"]["p_perm"] for k in matched_curves_19c])
    for k, q in zip(matched_curves_19c, qs_mc):
        matched_curves_19c[k]["concat_perm"]["q_BH"] = q
        matched_curves_19c[k]["concat_perm"]["sig"] = q <= Q_FDR

    # Build 8-node slot-entropy curve lookup for pairwise matrix
    matrix_nodes = [
        "SEAL_S_Raw_ICIT",
        "SEAL_R_Raw_ICIT",
        "TAB_IB_Raw_ICIT",
        "PE_FULL",
        "PE_NONNUM",
        "UR3S_UrIII_Signs",
        "LB_SYLL_LinearB",
        "Null3_SEAL_S",
    ]
    node_curves: dict[str, dict[str, list[float]]] = {}
    for nd in matrix_nodes:
        if nd == "Null3_SEAL_S":
            node_curves[nd] = {
                L_str: null3_19b["SEAL_S_Raw_ICIT"]["null3_slot_entropy_L4_7"][L_str]["mean"]
                for L_str in ["4", "5", "6", "7"]
            }
        else:
            node_curves[nd] = {
                L_str: entropy_19c_unrestricted[nd]["curves"][L_str]["h_norm_VL"]
                for L_str in ["4", "5", "6", "7"]
                if L_str in entropy_19c_unrestricted[nd]["curves"]
            }

    # Common lengths per pair:
    # - Matrix A (common powered L=4,5,6 for all non-UR3S; L=5,6 whenever UR3S is included)
    # - Matrix B (max available common L: [5,6,7] if UR3S else [4,5,6,7] if both powered or [4,5,6] if TAB_IB/PE_NONNUM)
    sparse_l7_nodes = {"TAB_IB_Raw_ICIT", "PE_NONNUM"}
    pairwise_matrix_tests: list[dict[str, Any]] = []
    for i in range(len(matrix_nodes)):
        for j in range(i + 1, len(matrix_nodes)):
            n1, n2 = matrix_nodes[i], matrix_nodes[j]
            if "UR3S_UrIII_Signs" in (n1, n2):
                lens_common = [5, 6] if (n1 in sparse_l7_nodes or n2 in sparse_l7_nodes) else [5, 6, 7]
            else:
                lens_common = [4, 5, 6] if (n1 in sparse_l7_nodes or n2 in sparse_l7_nodes) else [4, 5, 6, 7]
            res_p = concat_slot_perm_test(node_curves[n1], node_curves[n2], lens_common, rng)
            pairwise_matrix_tests.append({"node_1": n1, "node_2": n2, "mode": "max_powered_L", **res_p})

    qs_pm = cc.benjamini_hochberg([x["p_perm"] for x in pairwise_matrix_tests])
    for x, q in zip(pairwise_matrix_tests, qs_pm):
        x["q_BH"] = q
        x["sig"] = q <= Q_FDR

    # Uniform L=[4,5,6] matrix for the 7 corpora that have L=4..6
    non_ur3s_nodes = [n for n in matrix_nodes if n != "UR3S_UrIII_Signs"]
    matrix_L4_6_tests: list[dict[str, Any]] = []
    for i in range(len(non_ur3s_nodes)):
        for j in range(i + 1, len(non_ur3s_nodes)):
            n1, n2 = non_ur3s_nodes[i], non_ur3s_nodes[j]
            res_p = concat_slot_perm_test(node_curves[n1], node_curves[n2], [4, 5, 6], rng)
            matrix_L4_6_tests.append({"node_1": n1, "node_2": n2, "mode": "common_L4_6", **res_p})
    qs_l46 = cc.benjamini_hochberg([x["p_perm"] for x in matrix_L4_6_tests])
    for x, q in zip(matrix_L4_6_tests, qs_l46):
        x["q_BH"] = q
        x["sig"] = q <= Q_FDR

    # Shape-index corpus-membership permutation tests (n_perm=2,000, BH-FDR)
    shape_metric_names = ["init_to_med_delta", "final_cliff_delta", "medial_trough_depth"]
    shape_pairs = [
        ("SEAL_S_Raw_ICIT", "PE_FULL", [4, 5, 6, 7]),
        ("SEAL_S_Raw_ICIT", "PE_NONNUM", [4, 5, 6]),
        ("SEAL_S_Raw_ICIT", "TAB_IB_Raw_ICIT", [4, 5, 6]),
        ("SEAL_S_Raw_ICIT", "UR3S_UrIII_Signs", [5, 6, 7]),
        ("SEAL_S_Raw_ICIT", "LB_SYLL_LinearB", [4, 5, 6, 7]),
        ("SEAL_S_Raw_ICIT", "SEAL_R_Raw_ICIT", [4, 5, 6, 7]),
        ("PE_FULL", "PE_NONNUM", [4, 5, 6]),
        ("PE_FULL", "TAB_IB_Raw_ICIT", [4, 5, 6]),
        ("PE_FULL", "UR3S_UrIII_Signs", [5, 6, 7]),
        ("PE_FULL", "LB_SYLL_LinearB", [4, 5, 6, 7]),
        ("PE_FULL", "SEAL_R_Raw_ICIT", [4, 5, 6, 7]),
    ]
    shape_perm_tests: list[dict[str, Any]] = []
    for c1, c2, lens in shape_pairs:
        pooled_by_L = {}
        obs1_sum = np.zeros(3, dtype=np.float64)
        obs2_sum = np.zeros(3, dtype=np.float64)
        for L in lens:
            s1 = [s for s in corpora_4_8[c1] if len(s) == L]
            s2 = [s for s in corpora_4_8[c2] if len(s) == L]
            _, _, mats_p = e10.encode_corpora(s1 + s2)
            mat_p = mats_p[L]
            n1 = len(s1)
            obs1_sum += np.array(shape_vec_from_mat(mat_p[:n1], L))
            obs2_sum += np.array(shape_vec_from_mat(mat_p[n1:], L))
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
                v1 = shape_vec_from_mat(mat_p[perm[:n1]], L)
                v2 = shape_vec_from_mat(mat_p[perm[n1:]], L)
                null_diffs[k_idx, 0] += (v1[0] - v2[0]) / n_l_cnt
                null_diffs[k_idx, 1] += (v1[1] - v2[1]) / n_l_cnt
                null_diffs[k_idx, 2] += (v1[2] - v2[2]) / n_l_cnt

        for j, sm in enumerate(shape_metric_names):
            p_v, z_v, flg = e18.p_perm_two_sided_safe(float(obs_diff[j]), null_diffs[:, j])
            shape_perm_tests.append({
                "pair": f"{c1}_vs_{c2}",
                "c1": c1,
                "c2": c2,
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

    # Compact bridge lists to top 40 for clean JSON output
    bridges_compact = {}
    for k, v in bridges_19b.items():
        v_copy = dict(v)
        v_copy["all_candidates"] = v["all_candidates"][:40]
        bridges_compact[k] = v_copy

    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp19_proto_elamite_4way_triangle",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "match_seeds": MATCH_SEEDS,
            "n_perm": N_PERM,
            "n_inner_null3": N_INNER_NULL3,
            "q_fdr": Q_FDR,
            "tie_tolerance": TOL,
            "runtime_seconds": runtime,
        },
        "exp19A_unrestricted_L3_8": unrestricted_19a,
        "exp19A_matched_5seed": matched_19a,
        "exp19B_bridges_by_corpus": bridges_compact,
        "exp19B_pe_structural_ranks": pe_structural_ranks,
        "exp19B_null3_benchmarks": null3_19b,
        "exp19C_entropy_unrestricted": entropy_19c_unrestricted,
        "exp19C_entropy_matched_5seed": matched_curves_19c,
        "exp19C_pairwise_matrix_max_powered_L": pairwise_matrix_tests,
        "exp19C_pairwise_matrix_common_L4_6": matrix_L4_6_tests,
        "exp19C_shape_index_perm_tests": shape_perm_tests,
    }

    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Exp 19 completed in {runtime:.2f}s -> {OUT_MD}", flush=True)


def render_md(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    lines = [
        "# Experiment 19: 4-Way Bronze Age Typological Triangle (`PE_FULL:`, `PE_NONNUM:`, `UR3S:`, `LB_SYLL:`, `SEAL:S`, `SEAL:R`, `TAB:I/B`)",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}` | **Runtime:** `{m['runtime_seconds']:.2f} s`",
        "",
        "## 1. Exp 19A — Unrestricted Structural Benchmark (`L = 3..8`)",
        "",
        "| Corpus | `n` (`V`) | `>=3`-gram Collapse | `ExactCellPerm` Full `excess` (`z`, `q_BH`) | `ExactCellPerm` Coll `excess` (`z`, `q_BH`) | `I_bnd` Obs vs `Null 3` (`z`, `q_BH`) | MA `rho_seq` (`q_BH`) |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for cname, d in rep["exp19A_unrestricted_L3_8"].items():
        ef = d["exact_cell_full"]
        ec = d["exact_cell_collapsed"]
        ib = d["nulls_full"]["I_bnd"]
        ib3 = ib["Null3_modular_block_unique"]
        ma = d["menzerath_altmann"]
        lines.append(
            f"| `{cname}` | {d['n_seqs']} ({d['vocab_size']}) | {100*d['collapse_frac']:.1f}% (`{d['collapse_n_kept']}`) | "
            f"{ef['excess_bits']:+.4f} (`z={ef['z_score']:+.2f}`, `q={ef['q_BH']:.4f}`) | "
            f"{ec['excess_bits']:+.4f} (`z={ec['z_score']:+.2f}`, `q={ec['q_BH']:.4f}`) | "
            f"{ib['obs_bits']:.4f} vs {ib3['null_mean_bits']:.4f} (`z={ib3['z_score']:+.2f}`, `q={ib3['q_BH']:.4f}`) | "
            f"{ma['rho_sequence_level_L3_7']:+.4f} (`q={ma['q_BH_seq_level_two_sided']:.4f}`) |"
        )

    lines.extend(["", "## 2. Exp 19A — 5-Seed `N(L)`-Matched Common-Support Comparisons", ""])
    for lbl, blk in rep["exp19A_matched_5seed"].items():
        lines.extend([
            f"### `{lbl}` (`L={blk['lengths']}`, `n_matched={blk['n_matched_total']}`, `target={blk['target_counts']}`)",
            "",
            "| Corpus | `V` (mean±SD) | Collapse % | `ExactCellPerm` Full `excess` (`z`) | `ExactCellPerm` Coll `excess` (`z`) | `I_bnd` Obs vs `Null3` (`z`) |",
            "|---|---:|---:|---|---|---|",
        ])
        for cn, s in blk["summary"].items():
            lines.append(
                f"| `{cn}` | {s['vocab_size']['mean']:.1f}±{s['vocab_size']['sd']:.1f} | "
                f"{s['collapse_pct']['mean']:.1f}±{s['collapse_pct']['sd']:.1f}% | "
                f"{s['ec_full_excess']['mean']:+.4f}±{s['ec_full_excess']['sd']:.4f} (`z={s['ec_full_z']['mean']:+.2f}`) | "
                f"{s['ec_coll_excess']['mean']:+.4f}±{s['ec_coll_excess']['sd']:.4f} (`z={s['ec_coll_z']['mean']:+.2f}`) | "
                f"{s['ibnd_obs']['mean']:.4f} vs {s['ibnd_null3']['mean']:.4f} (`z={s['ibnd_z_null3']['mean']:+.2f}`) |"
            )
        lines.append("")

    lines.extend([
        "## 3. Exp 19B — Blind Bridge Detection & Proto-Elamite Structural Signs (`L = 4..8`)",
        "",
        "### 3.1 Top-10 Blind Bridges in `PE_FULL:` and `PE_NONNUM:`",
        "",
    ])
    for cname in ["PE_FULL", "PE_NONNUM", "TAB_IB_Raw_ICIT", "SEAL_S_Raw_ICIT"]:
        binfo = rep["exp19B_bridges_by_corpus"][cname]
        lines.extend([
            f"**`{cname}`** (`n={binfo['n_seqs_L4_8']}`, `V={binfo['vocab_size']}`, `min_mf={binfo['min_medial_freq']}`, `cands={binfo['n_candidates']}`):",
            "",
            "| Rank | Token | `S_bridge` | `BD` | `B_geom` | `D_disjoint` | `excess_CMI` | `medial_freq` |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for rk, r in enumerate(binfo["top_20_by_S_bridge"][:10], 1):
            lines.append(
                f"| {rk} | `{r['tok']}` | {r['S_bridge']:.4f} | {r['BD_score']:.4f} | {r['B_geom']:.4f} | "
                f"{r['D_disjoint']:.4f} | {r['excess_cmi']:+.4f} | {r['medial_freq']} |"
            )
        lines.append("")

    lines.extend(["### 3.2 Known Dahl (2002) Proto-Elamite Structural Sign Ranks (`M001`, `M009`, `M388`, `M288`, `M157`)", ""])
    for cname in ["PE_FULL", "PE_NONNUM"]:
        lines.append(f"**`{cname}`:**")
        for tok, info in rep["exp19B_pe_structural_ranks"][cname]["exact"].items():
            if info:
                lines.append(
                    f"- `{tok}`: Rank `# {info['rank_S_bridge']}` (`BD` `# {info['rank_BD']}`), `S={info['S_bridge']:.4f}`, `B={info['B_geom']:.4f}`, `D={info['D_disjoint']:.4f}`, `excess_CMI={info['excess_cmi']:+.4f}`, `mf={info['medial_freq']}`"
                )
            else:
                lines.append(f"- `{tok}`: absent / below `min_mf`")
        lines.append("")

    lines.extend(["### 3.3 Symmetric `Null 3` Bridge Benchmarks (`top_k_cmi_only = 10`)", ""])
    for cname, n3 in rep["exp19B_null3_benchmarks"].items():
        diag = n3["null3_diag"]
        lines.append(f"**`{cname}`** (`min_mf={n3['min_medial_freq']}`, `fallback_steps={diag['fallback_block_steps']}`, `unique_fallback_seqs={diag['unique_fallback_sequences_filled']}`):")
        for t in n3["bridge_tests_vs_Null3"]:
            if t["metric"] in {"top3_mean_B", "top3_mean_S_bridge", "max_S_bridge", "top3_mean_BD", "n_bridges_B045_D070"}:
                lines.append(f"- `{t['metric']}`: obs=`{t['obs']:.4f}` vs Null3=`{t['null3_mean']:.4f}±{t['null3_sd']:.4f}` (`z={t['z_score']:+.2f}`, `q_BH={t['q_BH']:.4f}`, sig=`{t['sig']}`)")
        lines.append("")

    lines.extend([
        "## 4. Exp 19C — Normalized Slot-Entropy Curves & 4-Way Typological Matrix",
        "",
        "| Corpus (`L = 6`) | `n_6` | `V_6` | `h_norm_VL` (`p = 0..5`) | `init->med` | `final_cliff` | `medial_trough` | Flag |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ])
    for cname in ["SEAL_S_Raw_ICIT", "SEAL_R_Raw_ICIT", "TAB_IB_Raw_ICIT", "PE_FULL", "PE_NONNUM", "UR3S_UrIII_Signs", "LB_SYLL_LinearB"]:
        c6 = rep["exp19C_entropy_unrestricted"][cname]["curves"].get("6")
        if c6:
            sh = c6["shapes"]
            curve_str = "[" + ", ".join(f"{v:.3f}" for v in c6["h_norm_VL"]) + "]"
            lines.append(
                f"| `{cname}` | {c6['n_seqs']} | {c6['V_L']} | `{curve_str}` | {sh['init_to_med_delta']:+.3f} | "
                f"{sh['final_cliff_delta']:+.3f} | {sh['medial_trough_depth']:+.3f} | `{c6['sparse_flag']}` |"
            )
    n3_6 = rep["exp19B_null3_benchmarks"]["SEAL_S_Raw_ICIT"]["null3_slot_entropy_L4_7"]["6"]["mean"]
    lines.append(f"| `Null3_SEAL_S` | - | - | `[{', '.join(f'{v:.3f}' for v in n3_6)}]` | - | - | - | NULL3 |")

    lines.extend(["", "### 4.1 Pairwise Concatenated Slot-Entropy Correlations (`max_powered_L`)", ""])
    lines.append("| Pair | `L` | `r` | `z` | `q_BH` | Sig (`<=0.01`) |")
    lines.append("|---|---|---:|---:|---:|---|")
    for r in rep["exp19C_pairwise_matrix_max_powered_L"]:
        lines.append(f"| `{r['node_1']}` vs `{r['node_2']}` | `{r['lengths']}` | {r['obs_pearson_r']:+.4f} | {r['z_score']:+.2f} | {r['q_BH']:.4f} | {r['sig']} |")

    lines.extend(["", "### 4.2 Shape-Index Corpus-Membership Permutation Tests (`n_perm = 2,000`)", ""])
    lines.append("| Pair | `L` | Metric | `c1` | `c2` | `diff` | `z` | `q_BH` | Sig |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for r in rep["exp19C_shape_index_perm_tests"]:
        lines.append(
            f"| `{r['pair']}` | `{r['lengths']}` | `{r['metric']}` | {r['obs_c1_mean']:+.3f} | {r['obs_c2_mean']:+.3f} | "
            f"{r['obs_diff']:+.3f} | {r['z_score']:+.2f} | {r['q_BH']:.4f} | {r['sig']} |"
        )

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
