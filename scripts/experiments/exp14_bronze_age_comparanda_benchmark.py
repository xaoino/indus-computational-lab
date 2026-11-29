#!/usr/bin/env python3
"""
Experiment 14: Real Bronze Age Administrative Comparanda Benchmark (Phase 7 Track 2)

Benchmarks Mature Indus square seals (`SEAL:S`) and Late Harappan rectangular bar seals
(`SEAL:R`) directly against real Bronze Age short administrative inscriptions:
  - CDLI Ur III @seal legends (`UR3S:` cuneiform sign units, `UR3W:` word/lemma units)
  - Mycenaean Linear B intact short tablets (`LB:` syllabograms `LB_SYLL` + `LB_FULL`)
  - Staged Phase 5 orthographic baselines (`SA:`, `TA:`, `FI:`)

Fixes the 2-ULP floating-point tie bug by computing `obs_bits` through
`compute_batched_cmi_bits` and guarding ties with `abs(arr - obs) <= 1e-12`.
Runs both unrestricted (`L = 3..8`) and 5-seed `N(L)`-matched subsamples (`n_perm = 2,000`),
parallelized across worker processes with deterministic per-task seeds.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import concurrent.futures
import datetime
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402
import exp10_nonlocal_agreement_and_generative_ceiling as e10  # noqa: E402

SEED = 20261414
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12
MATCH_SEEDS = [101, 202, 303, 404, 505]

UR3_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_ur3_seals.json"
LB_PATH = ROOT / "external_corpora" / "bronze_age_comparanda" / "parsed_linear_b.json"
COMP_DIR = ROOT / "external_corpora" / "indus-valley-script" / "data_open" / "comparanda_short"

OUT_JSON = ROOT / "reports" / "exp14_bronze_age_comparanda_benchmark.json"
OUT_MD = ROOT / "reports" / "exp14_bronze_age_comparanda_benchmark.md"


def p_perm_ge_safe(obs: float, arr: np.ndarray) -> tuple[float, float, str]:
    """Perm test P(null >= obs) with 1e-12 tie tolerance and zero-variance guard."""
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - mu) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_ge = float((int(np.sum(arr >= obs - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - mu) / sd) if sd > TOL else 0.0
    return p_ge, z, "OK"


def _pack_ibnd_i_adj_iskip2(
    corpora_mats: list[dict[int, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Vectorized batched computation of I_bnd, I_adj, and MI_skip2 across corpora."""
    nb = len(corpora_mats)
    bnd_batch, bnd_c, bnd_a, bnd_b = [], [], [], []
    bnd_n = np.zeros(nb, dtype=np.float64)

    adj_batch, adj_c, adj_a, adj_b = [], [], [], []
    adj_n = np.zeros(nb, dtype=np.float64)

    sk_batch, sk_c, sk_a, sk_b = [], [], [], []
    sk_n = np.zeros(nb, dtype=np.float64)

    for b_idx, mats in enumerate(corpora_mats):
        for L, mat in sorted(mats.items()):
            if L < 3 or len(mat) == 0:
                continue
            n_l = len(mat)
            bnd_n[b_idx] += n_l
            bnd_batch.append(np.full(n_l, b_idx, dtype=np.uint64))
            bnd_c.append(np.full(n_l, L, dtype=np.uint64))
            bnd_a.append(mat[:, 0].astype(np.uint64))
            bnd_b.append(mat[:, L - 1].astype(np.uint64))

            n_adj = L - 1
            adj_n[b_idx] += n_l * n_adj
            adj_batch.append(np.full(n_l * n_adj, b_idx, dtype=np.uint64))
            i_adj = np.tile(np.arange(n_adj, dtype=np.uint64), n_l)
            adj_c.append((np.uint64(L) << np.uint64(10)) | i_adj)
            adj_a.append(mat[:, :n_adj].ravel().astype(np.uint64))
            adj_b.append(mat[:, 1:].ravel().astype(np.uint64))

            n_win = L - 2
            sk_n[b_idx] += n_l * n_win
            sk_batch.append(np.full(n_l * n_win, b_idx, dtype=np.uint64))
            i_sk = np.tile(np.arange(n_win, dtype=np.uint64), n_l)
            sk_c.append((np.uint64(L) << np.uint64(10)) | i_sk)
            sk_a.append(mat[:, :n_win].ravel().astype(np.uint64))
            sk_b.append(mat[:, 2:].ravel().astype(np.uint64))

    if not bnd_batch:
        zeros = np.zeros(nb, dtype=np.float64)
        return {"I_bnd": zeros, "I_adj": zeros, "MI_skip2": zeros}

    return {
        "I_bnd": e10.compute_batched_cmi_bits(
            np.concatenate(bnd_batch), np.concatenate(bnd_c), np.concatenate(bnd_a), np.concatenate(bnd_b), nb, bnd_n
        ),
        "I_adj": e10.compute_batched_cmi_bits(
            np.concatenate(adj_batch), np.concatenate(adj_c), np.concatenate(adj_a), np.concatenate(adj_b), nb, adj_n
        ),
        "MI_skip2": e10.compute_batched_cmi_bits(
            np.concatenate(sk_batch), np.concatenate(sk_c), np.concatenate(sk_a), np.concatenate(sk_b), nb, sk_n
        ),
    }


def eval_null1_null3_fast(
    seqs: list[tuple[str, ...]],
    tok2id: dict[str, int],
    by_len_mats: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Evaluate I_bnd, I_adj, MI_skip2 against Null 1 (slot perm) and Null 3 (block concat)."""
    obs = _pack_ibnd_i_adj_iskip2([by_len_mats])

    null1_corpora: list[dict[int, np.ndarray]] = [{} for _ in range(n_perm)]
    for L, mat in by_len_mats.items():
        if L < 3 or len(mat) == 0:
            continue
        n_l = len(mat)
        pmat_all = np.empty((n_perm, n_l, L), dtype=np.int32)
        for pos in range(L):
            orders = np.argsort(rng.random((n_perm, n_l)), axis=1)
            pmat_all[:, :, pos] = mat[:, pos][orders]
        for k in range(n_perm):
            null1_corpora[k][L] = pmat_all[k]

    n1_res: dict[str, list[float]] = {"I_bnd": [], "I_adj": [], "MI_skip2": []}
    batch_sz = 250
    for st in range(0, n_perm, batch_sz):
        out = _pack_ibnd_i_adj_iskip2(null1_corpora[st : st + batch_sz])
        for m in n1_res:
            n1_res[m].extend(out[m].tolist())

    null3_corpora, seg_meta, null3_diag = e10._sample_unique_modular_block(seqs, tok2id, rng, n_perm=n_perm)
    n3_res: dict[str, list[float]] = {"I_bnd": [], "I_adj": [], "MI_skip2": []}
    for st in range(0, n_perm, batch_sz):
        out = _pack_ibnd_i_adj_iskip2(null3_corpora[st : st + batch_sz])
        for m in n3_res:
            n3_res[m].extend(out[m].tolist())

    metrics_out: dict[str, Any] = {}
    for m in ["I_bnd", "I_adj", "MI_skip2"]:
        ov = float(obs[m][0])
        arr1 = np.asarray(n1_res[m], dtype=np.float64)
        p1, z1, f1 = p_perm_ge_safe(ov, arr1)
        mu1 = float(np.mean(arr1))
        arr3 = np.asarray(n3_res[m], dtype=np.float64)
        p3, z3, f3 = p_perm_ge_safe(ov, arr3)
        mu3 = float(np.mean(arr3))
        metrics_out[m] = {
            "obs_bits": ov,
            "Null1_slot_emblem": {
                "null_mean_bits": mu1,
                "null_sd_bits": float(np.std(arr1)),
                "excess_bits": ov - mu1,
                "z_score": z1,
                "p_perm": p1,
                "flag": f1,
            },
            "Null3_modular_block_unique": {
                "null_mean_bits": mu3,
                "null_sd_bits": float(np.std(arr3)),
                "excess_bits": ov - mu3,
                "z_score": z3,
                "p_perm": p3,
                "flag": f3,
            },
        }
    return {"metrics": metrics_out, "seg_meta": seg_meta, "null3_diag": null3_diag}


def exact_cell_perm_cmi_safe(
    by_len_mats: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Exact within-(L, i, X_{i+1})-cell permutation for CMI_markov1 with 1e-12 tie guard."""
    c_l, a_l, b_l = [], [], []
    for L, mat in sorted(by_len_mats.items()):
        if L < 3 or len(mat) == 0:
            continue
        n_l = len(mat)
        n_win = L - 2
        a_l.append(mat[:, :n_win].ravel().astype(np.uint64))
        b_l.append(mat[:, 2:].ravel().astype(np.uint64))
        x_mid = mat[:, 1 : L - 1].ravel().astype(np.uint64)
        i_grid = np.tile(np.arange(n_win, dtype=np.uint64), n_l)
        c_l.append((np.uint64(L) << np.uint64(18)) | (i_grid << np.uint64(14)) | x_mid)

    if not c_l:
        return {
            "obs_bits": 0.0,
            "null_mean_bits": 0.0,
            "null_sd_bits": 0.0,
            "excess_bits": 0.0,
            "z_score": 0.0,
            "p_perm": 1.0,
            "flag": "EMPTY",
            "n_triplets": 0,
            "n_cells": 0,
            "n_cells_ge2": 0,
            "n_triplets_ge2": 0,
        }

    c_arr = np.concatenate(c_l)
    a_arr = np.concatenate(a_l)
    b_arr = np.concatenate(b_l)
    n_tot = len(c_arr)

    order = np.argsort(c_arr)
    c_s = c_arr[order]
    a_s = a_arr[order]
    b_s = b_arr[order]

    diff = np.flatnonzero(c_s[1:] != c_s[:-1]) + 1
    starts = np.concatenate(([0], diff))
    ends = np.concatenate((diff, [n_tot]))
    lens = ends - starts

    ge2_mask = lens >= 2
    n_cells = len(starts)
    n_cells_ge2 = int(np.sum(ge2_mask))
    if n_cells_ge2 == 0:
        return {
            "obs_bits": 0.0,
            "null_mean_bits": 0.0,
            "null_sd_bits": 0.0,
            "excess_bits": 0.0,
            "z_score": 0.0,
            "p_perm": 1.0,
            "flag": "DEGENERATE_ALL_SINGLETONS",
            "n_triplets": int(n_tot),
            "n_cells": int(n_cells),
            "n_cells_ge2": 0,
            "n_triplets_ge2": 0,
        }

    c_ge2_list, a_ge2_list, b_ge2_list = [], [], []
    cell_slices: list[tuple[int, int]] = []
    pos = 0
    for cid_new, (st, en) in enumerate(zip(starts[ge2_mask], ends[ge2_mask])):
        ln = int(en - st)
        c_ge2_list.append(np.full(ln, cid_new, dtype=np.uint64))
        a_ge2_list.append(a_s[st:en])
        b_ge2_list.append(b_s[st:en])
        cell_slices.append((pos, pos + ln))
        pos += ln

    c_ge2 = np.concatenate(c_ge2_list)
    a_ge2 = np.concatenate(a_ge2_list)
    b_ge2 = np.concatenate(b_ge2_list)
    m_ge2 = len(c_ge2)

    obs_bits = float(
        e10.compute_batched_cmi_bits(
            np.zeros(m_ge2, dtype=np.uint64),
            c_ge2,
            a_ge2,
            b_ge2,
            1,
            n_tot,
        )[0]
    )

    null_vals: list[float] = []
    batch_size = 250
    for b_start in range(0, n_perm, batch_size):
        nb = min(batch_size, n_perm - b_start)
        b_perm_mat = np.empty((nb, m_ge2), dtype=np.uint64)
        for st, en in cell_slices:
            ln = en - st
            ords = np.argsort(rng.random((nb, ln)), axis=1)
            b_perm_mat[:, st:en] = b_ge2[st:en][ords]

        batches = np.repeat(np.arange(nb, dtype=np.uint64), m_ge2)
        c_rep = np.tile(c_ge2, nb)
        a_rep = np.tile(a_ge2, nb)
        vals = e10.compute_batched_cmi_bits(batches, c_rep, a_rep, b_perm_mat.ravel(), nb, n_tot)
        null_vals.extend(vals.tolist())

    arr = np.array(null_vals, dtype=np.float64)
    p_val, z, flag = p_perm_ge_safe(obs_bits, arr)
    mu = float(np.mean(arr))
    return {
        "obs_bits": obs_bits,
        "null_mean_bits": mu,
        "null_sd_bits": float(np.std(arr)),
        "excess_bits": obs_bits - mu,
        "z_score": z,
        "p_perm": p_val,
        "flag": flag,
        "n_triplets": int(n_tot),
        "n_cells": int(n_cells),
        "n_cells_ge2": int(n_cells_ge2),
        "n_triplets_ge2": int(m_ge2),
    }


def load_comparanda_pool(path: Path, tokenizer_fn) -> list[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    out: list[tuple[str, ...]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        seq = tokenizer_fn(line.strip())
        if len(seq) >= 3 and seq not in seen:
            seen.add(seq)
            out.append(seq)
    return out


def match_to_len_counts(
    pool: list[tuple[str, ...]],
    target_counts: dict[int, int],
    rng: np.random.Generator,
) -> list[tuple[str, ...]]:
    by_len: dict[int, list[tuple[str, ...]]] = {}
    for s in pool:
        by_len.setdefault(len(s), []).append(s)
    out: list[tuple[str, ...]] = []
    for L in sorted(target_counts):
        k = target_counts[L]
        cand = by_len.get(L, [])
        if k <= 0 or len(cand) < k:
            continue
        idx = rng.choice(len(cand), size=k, replace=False)
        for i in sorted(idx.tolist()):
            out.append(cand[i])
    return out


def analyze_corpus_worker(args: tuple[str, list[tuple[str, ...]], int, int, int, bool]) -> tuple[str, dict[str, Any]]:
    name, seqs_all_len, task_seed, min_len, max_len, run_ma = args
    rng = np.random.default_rng(task_seed)
    seqs = [s for s in seqs_all_len if min_len <= len(s) <= max_len]
    tok2id, id2tok, mats = e10.encode_corpora(seqs)
    vocab_size = len(id2tok)
    assert vocab_size < 8192, f"Vocab {name} ({vocab_size}) exceeds 13-bit CMI packing limit!"

    g3_counts = Counter()
    for s in seqs:
        for i in range(len(s) - 2):
            g3_counts[s[i : i + 3]] += 1
    top_3grams = [
        {"trigram": " ".join(k), "count": int(v)}
        for k, v in g3_counts.most_common(8)
        if v >= 2
    ]

    kept, n_dropped = e10.collapse_ge3_templates(seqs)
    collapse_frac = float(n_dropped) / float(len(seqs)) if seqs else 0.0

    ec_full = exact_cell_perm_cmi_safe(mats, rng, n_perm=N_PERM)
    _, _, mats_kept = e10.encode_corpora(kept)
    ec_coll = exact_cell_perm_cmi_safe(mats_kept, rng, n_perm=N_PERM)
    nulls_full = eval_null1_null3_fast(seqs, tok2id, mats, rng, n_perm=N_PERM)
    ma_res = e10._menzerath_altmann_with_null(seqs, rng, n_perm=N_PERM) if (run_ma and min_len == 3 and max_len >= 7) else None

    len_dist = {str(L): int(sum(1 for s in seqs if len(s) == L)) for L in range(min_len, max_len + 1)}
    return name, {
        "name": name,
        "n_seqs": len(seqs),
        "vocab_size": vocab_size,
        "len_dist": len_dist,
        "collapse_n_kept": len(kept),
        "collapse_n_dropped": int(n_dropped),
        "collapse_frac": collapse_frac,
        "top_3grams": top_3grams,
        "exact_cell_full": ec_full,
        "exact_cell_collapsed": ec_coll,
        "nulls_full": nulls_full["metrics"],
        "nulls_collapsed": None,
        "menzerath_altmann": ma_res,
    }


def summarize_core_metrics(res: dict[str, Any]) -> dict[str, float]:
    ib = res["nulls_full"]["I_bnd"]
    ia = res["nulls_full"]["I_adj"]
    return {
        "n_seqs": float(res["n_seqs"]),
        "vocab_size": float(res["vocab_size"]),
        "collapse_pct": 100.0 * float(res["collapse_frac"]),
        "ec_full_obs": float(res["exact_cell_full"]["obs_bits"]),
        "ec_full_excess": float(res["exact_cell_full"]["excess_bits"]),
        "ec_full_z": float(res["exact_cell_full"]["z_score"]),
        "ec_coll_obs": float(res["exact_cell_collapsed"]["obs_bits"]),
        "ec_coll_excess": float(res["exact_cell_collapsed"]["excess_bits"]),
        "ec_coll_z": float(res["exact_cell_collapsed"]["z_score"]),
        "ibnd_obs": float(ib["obs_bits"]),
        "ibnd_null3": float(ib["Null3_modular_block_unique"]["null_mean_bits"]),
        "ibnd_z_null3": float(ib["Null3_modular_block_unique"]["z_score"]),
        "ibnd_null1": float(ib["Null1_slot_emblem"]["null_mean_bits"]),
        "iadj_obs": float(ia["obs_bits"]),
        "iadj_null1": float(ia["Null1_slot_emblem"]["null_mean_bits"]),
    }


def matched_worker(args: tuple[str, str, int, list[tuple[str, ...]], int, int, int]) -> tuple[str, str, int, dict[str, float]]:
    label, cname, sd, sub, min_l, max_l, task_seed = args
    _, res = analyze_corpus_worker((f"{label}:{cname}:seed{sd}", sub, task_seed, min_l, max_l, False))
    return label, cname, sd, summarize_core_metrics(res)


def build_matched_tasks(
    label: str,
    pools: dict[str, list[tuple[str, ...]]],
    lengths: list[int],
    seeds: list[int],
) -> tuple[dict[str, Any], list[tuple[str, str, int, list[tuple[str, ...]], int, int, int]]]:
    counts_by_c = {
        cname: {L: sum(1 for s in seqs if len(s) == L) for L in lengths}
        for cname, seqs in pools.items()
    }
    target_counts = {L: min(counts_by_c[c][L] for c in pools) for L in lengths}
    total_matched = sum(target_counts.values())

    tasks = []
    corpus_names = list(pools.keys())
    for sd in seeds:
        rng_sub = np.random.default_rng(sd)
        for c_idx, cname in enumerate(corpus_names):
            sub = match_to_len_counts(pools[cname], target_counts, rng_sub)
            tasks.append((label, cname, sd, sub, min(lengths), max(lengths), sd * 1000 + c_idx))

    meta = {
        "label": label,
        "lengths": lengths,
        "target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "n_matched_total": int(total_matched),
        "seeds": seeds,
        "corpora_order": corpus_names,
    }
    return meta, tasks


def aggregate_matched(meta: dict[str, Any], runs_by_c: dict[str, list[dict[str, float]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for cname in meta["corpora_order"]:
        runs = runs_by_c[cname]
        agg: dict[str, Any] = {}
        for k in runs[0].keys():
            vals = np.array([r[k] for r in runs], dtype=np.float64)
            agg[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}
        summary[cname] = agg
    return {**meta, "summary": summary}


def main() -> None:
    t0 = time.perf_counter()
    rng_init = np.random.default_rng(SEED)

    sl = cc.load_signlist()
    ic_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    ic_hyb = cc.load_icit_clean(sl, "HYB", exclude_nonlinear=True)["faces_domestic_linear"]
    ic_hyb2 = cc.load_icit_clean(sl, "HYB2", exclude_nonlinear=True)["faces_domestic_linear"]

    ur3 = json.loads(UR3_PATH.read_text(encoding="utf-8"))
    lb = json.loads(LB_PATH.read_text(encoding="utf-8"))

    corpora_full: dict[str, list[tuple[str, ...]]] = {
        "SEAL_S_Raw_ICIT": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:S"])],
        "SEAL_S_HYB": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_hyb if x["artifact_class"] == "SEAL:S"])],
        "SEAL_S_HYB2": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_hyb2 if x["artifact_class"] == "SEAL:S"])],
        "SEAL_R_Raw_ICIT": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:R"])],
        "SEAL_R_HYB": [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ic_hyb if x["artifact_class"] == "SEAL:R"])],
        "UR3S_UrIII_Signs": [tuple(r["seq"]) for r in ur3["records_dedup_signs"]],
        "UR3W_UrIII_Words": [tuple(r["seq"]) for r in ur3["records_dedup_words"]],
        "LB_SYLL_LinearB": [tuple(r["seq"]) for r in lb["records_dedup_syll"]],
        "LB_FULL_LinearB": [tuple(r["seq"]) for r in lb["records_dedup_full"]],
    }

    sa_pool = load_comparanda_pool(COMP_DIR / "wiki_titles_sa.txt", e10._tokenize_sa)
    ta_pool = load_comparanda_pool(COMP_DIR / "wiki_titles_ta.txt", e10._tokenize_ta)
    fi_pool = load_comparanda_pool(COMP_DIR / "wiki_titles_fi.txt", e10._tokenize_fi)

    seal_s_len_3_8 = {L: sum(1 for s in corpora_full["SEAL_S_Raw_ICIT"] if len(s) == L) for L in range(3, 9)}
    corpora_full["SA_Sanskrit_Akshara"] = match_to_len_counts(sa_pool, seal_s_len_3_8, rng_init)
    corpora_full["TA_Tamil_Syllable"] = match_to_len_counts(ta_pool, seal_s_len_3_8, rng_init)
    corpora_full["FI_Finnish_Syllable"] = match_to_len_counts(fi_pool, seal_s_len_3_8, rng_init)

    track_a_tasks = [
        (cname, seqs, SEED + idx, 3, 8, True)
        for idx, (cname, seqs) in enumerate(corpora_full.items())
    ]
    track_a_tasks.append(("UR3W_UrIII_Words_L2_8", corpora_full["UR3W_UrIII_Words"], SEED + 99, 2, 8, False))

    track_b_specs = [
        (
            "B1_6way_L3_8",
            {
                "SEAL_S": corpora_full["SEAL_S_Raw_ICIT"],
                "SEAL_R": corpora_full["SEAL_R_Raw_ICIT"],
                "LB_SYLL": corpora_full["LB_SYLL_LinearB"],
                "SA": sa_pool,
                "TA": ta_pool,
                "FI": fi_pool,
            },
            list(range(3, 9)),
        ),
        (
            "B2_Seals_LB_L5_8_with_UR3S",
            {
                "SEAL_S": corpora_full["SEAL_S_Raw_ICIT"],
                "SEAL_R": corpora_full["SEAL_R_Raw_ICIT"],
                "UR3S": corpora_full["UR3S_UrIII_Signs"],
                "LB_SYLL": corpora_full["LB_SYLL_LinearB"],
                "SA": sa_pool,
                "TA": ta_pool,
                "FI": fi_pool,
            },
            [5, 6, 7, 8],
        ),
        (
            "Pair_SEAL_S_vs_UR3S_L5_8",
            {"SEAL_S": corpora_full["SEAL_S_Raw_ICIT"], "UR3S": corpora_full["UR3S_UrIII_Signs"]},
            [5, 6, 7, 8],
        ),
        (
            "Pair_SEAL_S_vs_UR3W_L3_8",
            {"SEAL_S": corpora_full["SEAL_S_Raw_ICIT"], "UR3W": corpora_full["UR3W_UrIII_Words"]},
            list(range(3, 9)),
        ),
        (
            "Pair_SEAL_S_vs_LB_SYLL_L3_8",
            {"SEAL_S": corpora_full["SEAL_S_Raw_ICIT"], "LB_SYLL": corpora_full["LB_SYLL_LinearB"]},
            list(range(3, 9)),
        ),
    ]

    track_b_metas: dict[str, dict[str, Any]] = {}
    track_b_tasks: list[tuple[str, str, int, list[tuple[str, ...]], int, int, int]] = []
    for lbl, pools, lens in track_b_specs:
        meta, tlist = build_matched_tasks(lbl, pools, lens, MATCH_SEEDS)
        track_b_metas[lbl] = meta
        track_b_tasks.extend(tlist)

    max_workers = min(4, os.cpu_count() or 2)
    print(f"Launching Exp 14 with {max_workers} workers ({len(track_a_tasks)} Track A, {len(track_b_tasks)} Track B tasks)...", flush=True)

    unrestricted: dict[str, Any] = {}
    runs_collector: dict[str, dict[str, list[dict[str, float]]]] = {
        lbl: {c: [] for c in meta["corpora_order"]}
        for lbl, meta in track_b_metas.items()
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for name, res in pool.map(analyze_corpus_worker, track_a_tasks):
            unrestricted[name] = res
            print(f"[Track A] {name} done", flush=True)

        for lbl, cname, sd, summ in pool.map(matched_worker, track_b_tasks):
            runs_collector[lbl][cname].append(summ)
        print(f"[Track B] All {len(track_b_tasks)} matched tasks done", flush=True)

    primary_names = [k for k in corpora_full.keys()]
    q_ec_full = cc.benjamini_hochberg([unrestricted[k]["exact_cell_full"]["p_perm"] for k in primary_names])
    q_ec_coll = cc.benjamini_hochberg([unrestricted[k]["exact_cell_collapsed"]["p_perm"] for k in primary_names])
    q_ibnd_n3 = cc.benjamini_hochberg([unrestricted[k]["nulls_full"]["I_bnd"]["Null3_modular_block_unique"]["p_perm"] for k in primary_names])
    q_ma = cc.benjamini_hochberg([unrestricted[k]["menzerath_altmann"]["p_perm_seq_level_two_sided"] for k in primary_names])
    for idx, k in enumerate(primary_names):
        unrestricted[k]["exact_cell_full"]["q_BH"] = q_ec_full[idx]
        unrestricted[k]["exact_cell_collapsed"]["q_BH"] = q_ec_coll[idx]
        unrestricted[k]["nulls_full"]["I_bnd"]["Null3_modular_block_unique"]["q_BH"] = q_ibnd_n3[idx]
        if unrestricted[k]["menzerath_altmann"]:
            unrestricted[k]["menzerath_altmann"]["q_BH_seq_level_two_sided"] = q_ma[idx]

    matched_b1 = aggregate_matched(track_b_metas["B1_6way_L3_8"], runs_collector["B1_6way_L3_8"])
    matched_b2 = aggregate_matched(track_b_metas["B2_Seals_LB_L5_8_with_UR3S"], runs_collector["B2_Seals_LB_L5_8_with_UR3S"])
    pairwise_matched = {
        "SEAL_S_vs_UR3S_L5_8": aggregate_matched(track_b_metas["Pair_SEAL_S_vs_UR3S_L5_8"], runs_collector["Pair_SEAL_S_vs_UR3S_L5_8"]),
        "SEAL_S_vs_UR3W_L3_8": aggregate_matched(track_b_metas["Pair_SEAL_S_vs_UR3W_L3_8"], runs_collector["Pair_SEAL_S_vs_UR3W_L3_8"]),
        "SEAL_S_vs_LB_SYLL_L3_8": aggregate_matched(track_b_metas["Pair_SEAL_S_vs_LB_SYLL_L3_8"], runs_collector["Pair_SEAL_S_vs_LB_SYLL_L3_8"]),
    }

    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp14_bronze_age_comparanda_benchmark",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "match_seeds": MATCH_SEEDS,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "tie_tolerance": TOL,
            "max_workers": max_workers,
            "runtime_seconds": runtime,
        },
        "track_a_unrestricted_L3_8": unrestricted,
        "track_b1_6way_L3_8": matched_b1,
        "track_b2_L5_8_with_UR3S": matched_b2,
        "track_b3_pairwise": pairwise_matched,
    }

    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Exp 14 completed in {runtime:.2f}s -> {OUT_MD}", flush=True)


def render_md(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    lines = [
        "# Experiment 14: Real Bronze Age Comparanda Benchmark (`UR3:` Ur III Seals & `LB:` Linear B vs. Indus `SEAL:S` & `SEAL:R`)",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}` | **Tie Tol:** `{m['tie_tolerance']}` | **Runtime:** `{m['runtime_seconds']:.2f} s`",
        "- **2-ULP Tie Erratum Fixed:** `obs_bits` is computed via `compute_batched_cmi_bits` alongside `abs(arr - obs) <= 1e-12` + `DEGENERATE_ZERO_VAR` guard.",
        "",
        "## 1. Unrestricted Structural & Non-Local Agreement Benchmark (`L = 3..8`)",
        "",
        "| Corpus | `n` (`V`) | `>=3`-gram Collapse | `ExactCellPerm` Full `obs` / `excess` (`z`, `q_BH`, flag) | `ExactCellPerm` Collapsed `obs` / `excess` (`z`, `q_BH`, flag) | `I_bnd` Obs vs `Null3` (`z`, `q_BH`) | MA `rho_seq` (`q_BH`) |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for cname, d in rep["track_a_unrestricted_L3_8"].items():
        ef = d["exact_cell_full"]
        ec = d["exact_cell_collapsed"]
        ib = d["nulls_full"]["I_bnd"]
        ib_n3 = ib["Null3_modular_block_unique"]
        ma = d.get("menzerath_altmann")
        ma_str = f"{ma['rho_sequence_level_L3_7']:+.4f} (`q={ma.get('q_BH_seq_level_two_sided', ma['p_perm_seq_level_two_sided']):.4f}`)" if ma else "n/a"
        qf = f"`q={ef['q_BH']:.4f}`" if "q_BH" in ef else f"`p={ef['p_perm']:.4f}`"
        qc = f"`q={ec['q_BH']:.4f}`" if "q_BH" in ec else f"`p={ec['p_perm']:.4f}`"
        qn3 = f"`q={ib_n3['q_BH']:.4f}`" if "q_BH" in ib_n3 else f"`p={ib_n3['p_perm']:.4f}`"
        lines.append(
            f"| `{cname}` | {d['n_seqs']} ({d['vocab_size']}) | {100*d['collapse_frac']:.1f}% (`{d['collapse_n_kept']}` kept) | "
            f"{ef['obs_bits']:.4f} / {ef['excess_bits']:+.4f} (`z={ef['z_score']:+.2f}`, {qf}, `{ef['flag']}`) | "
            f"{ec['obs_bits']:.4f} / {ec['excess_bits']:+.4f} (`z={ec['z_score']:+.2f}`, {qc}, `{ec['flag']}`) | "
            f"{ib['obs_bits']:.4f} vs {ib_n3['null_mean_bits']:.4f} (`z={ib_n3['z_score']:+.2f}`, {qn3}) | {ma_str} |"
        )

    def add_matched_table(title: str, blk: dict[str, Any]) -> None:
        lines.extend([
            "",
            f"## {title}",
            f"- **Lengths:** `{blk['lengths']}` | **`target_counts`:** `{blk['target_counts']}` | **Total Matched `n`:** `{blk['n_matched_total']}` | **Seeds:** `{blk['seeds']}` (mean ± SD)",
            "",
            "| Corpus | `V` (mean±SD) | Collapse % | `ExactCellPerm` Full `excess` (`z`) | `ExactCellPerm` Coll `excess` (`z`) | `I_bnd` Obs vs `Null3` (`z_Null3`) |",
            "|---|---:|---:|---|---|---|",
        ])
        for cname, s in blk["summary"].items():
            lines.append(
                f"| `{cname}` | {s['vocab_size']['mean']:.1f}±{s['vocab_size']['sd']:.1f} | "
                f"{s['collapse_pct']['mean']:.1f}±{s['collapse_pct']['sd']:.1f}% | "
                f"{s['ec_full_excess']['mean']:+.4f}±{s['ec_full_excess']['sd']:.4f} (`z={s['ec_full_z']['mean']:+.2f}`) | "
                f"{s['ec_coll_excess']['mean']:+.4f}±{s['ec_coll_excess']['sd']:.4f} (`z={s['ec_coll_z']['mean']:+.2f}`) | "
                f"{s['ibnd_obs']['mean']:.4f} vs {s['ibnd_null3']['mean']:.4f} (`z={s['ibnd_z_null3']['mean']:+.2f}`) |"
            )

    add_matched_table("2. Common-Support 6-Way `N(L)`-Matched Benchmark (`L = 3..8`)", rep["track_b1_6way_L3_8"])
    add_matched_table("3. Common-Support Bronze Age Benchmark with `UR3S:` (`L = 5..8`)", rep["track_b2_L5_8_with_UR3S"])
    for pkey, pblk in rep["track_b3_pairwise"].items():
        add_matched_table(f"4. Pairwise `N(L)`-Matched: `{pkey}`", pblk)

    lines.extend(["", "## 5. Top Recurring 3-Grams Across Real Bronze Age Corpora", ""])
    for cname in ["SEAL_S_Raw_ICIT", "SEAL_R_Raw_ICIT", "UR3S_UrIII_Signs", "UR3W_UrIII_Words", "LB_SYLL_LinearB", "LB_FULL_LinearB"]:
        t3 = rep["track_a_unrestricted_L3_8"][cname]["top_3grams"]
        t3_str = "; ".join(f"`{x['trigram']}` ({x['count']})" for x in t3[:6]) if t3 else "None with count >= 2"
        lines.append(f"- **`{cname}`:** {t3_str}")

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
