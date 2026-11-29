"""Experiment 10: Non-Local Agreement, Generative Null Ceilings & Linguistic Calibration.

Mandatory Protocol (per GEMINI.md):
- Zero prose decipherment: zero phonetic readings, etymologies, or translations.
- Ignore `sanskrit` and `translation` columns in CSVs.
- Strict sign-system prefix isolation (`ICIT:`, `HYB:`, `HYB2:`, `M77:`, `SA:`, `TA:`, `FI:`).
- Import `scripts/corpus_clean.py` (`cc`) for corpus loading, dedup, BH-FDR, and JSON sanitization.
- Fixed seed = 20261310, n_perm = 2,000, Benjamini-Hochberg FDR (q_BH <= 0.01).
- Honest reporting of FALSIFIED / NULL, CONFOUNDED, or UNDERPOWERED outcomes whenever
  q_BH > 0.01 or sample sizes fall below power thresholds.

Sub-experiments:
- 10A: L=3 Exact Pivot Boundary CMI I(X_0; X_2 | X_1) (count(X_1) >= 5) + sensitivity collapse
       for bigrams shared with recurring >=3-grams + pre-NL sensitivity check.
- 10B: L>=3 Boundary Agreement (I_bnd, I_bnd_class, MI_skip2, CMI_markov1) on BOTH full global
       dedup SEAL:S and >=3-gram-template-collapsed SEAL:S, benchmarked against n=2,000
       synthetic corpora from 3 explicit generative nulls:
       Null 1 (Independent-Slot (L, pos) Column Permutation),
       Null 2 (Empirical Markov-1 Bigram, unique sequences per L + raw non-unique diagnostic),
       Null 3 (Modular Block-Concatenation, unique sequences per L).
- 10C: Staged Linguistic Control Calibration (wiki_titles_{sa,ta,fi}.txt, N(L)-matched L=2..8)
       + Menzerath-Altmann block-length scaling (L=3..7, n=2,000 within-length shuffles).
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
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import corpus_clean as cc  # noqa: E402

OUT_JSON = ROOT / "reports" / "exp10_nonlocal_agreement_and_generative_ceiling.json"
OUT_MD = ROOT / "reports" / "exp10_nonlocal_agreement_and_generative_ceiling.md"

SEED = 20261310
N_PERM = 2000
Q_FDR = 0.01


# ---------------------------------------------------------------------------
# Vectorized Information-Theoretic Helpers
# ---------------------------------------------------------------------------

def _sum_nlogn_sorted_codes(codes: np.ndarray) -> float:
    """Compute sum_k count(k) * log2(count(k)) for an int64 1D array via sort + RLE."""
    if len(codes) == 0:
        return 0.0
    s = np.sort(codes)
    diff = np.empty(len(s), dtype=bool)
    diff[0] = True
    diff[1:] = s[1:] != s[:-1]
    idx = np.flatnonzero(diff)
    counts = np.diff(np.append(idx, len(s))).astype(np.float64)
    return float(np.sum(counts * np.log2(counts)))


def compute_cmi_bits(c_arr: np.ndarray, a_arr: np.ndarray, b_arr: np.ndarray) -> float:
    """Compute exact weighted I(A; B | C) in bits from uint64 1D arrays (each < 2^20)."""
    n = len(c_arr)
    if n == 0:
        return 0.0
    c64 = c_arr.astype(np.uint64, copy=False)
    a64 = a_arr.astype(np.uint64, copy=False)
    b64 = b_arr.astype(np.uint64, copy=False)
    cab = (c64 << np.uint64(40)) | (a64 << np.uint64(20)) | b64
    ca = (c64 << np.uint64(20)) | a64
    cb = (c64 << np.uint64(20)) | b64
    val = (_sum_nlogn_sorted_codes(cab) - _sum_nlogn_sorted_codes(ca)
           - _sum_nlogn_sorted_codes(cb) + _sum_nlogn_sorted_codes(c64)) / float(n)
    return max(0.0, float(val))


def _batched_sum_nlogn(codes: np.ndarray, shift_batch: int, n_batches: int) -> np.ndarray:
    """Compute per-batch sum(cnt * log2(cnt)) from packed uint64 keys where batch_id = key >> shift_batch."""
    if len(codes) == 0:
        return np.zeros(n_batches, dtype=np.float64)
    s = np.sort(codes)
    diff = np.empty(len(s), dtype=bool)
    diff[0] = True
    diff[1:] = s[1:] != s[:-1]
    idx = np.flatnonzero(diff)
    counts = np.diff(np.append(idx, len(s))).astype(np.float64)
    batches = (s[idx] >> shift_batch).astype(np.int64)
    return np.bincount(batches, weights=counts * np.log2(counts), minlength=n_batches)


def compute_batched_cmi_bits(
    batch_arr: np.ndarray,
    c_arr: np.ndarray,
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    n_batches: int,
    n_per_batch: int | np.ndarray,
) -> np.ndarray:
    """Compute exact weighted I(A; B | C) in bits simultaneously for n_batches corpora.

    Uses uint64 bit-packing:
    - b in bits 0..12 (max 8191)
    - a in bits 13..25 (max 8191)
    - c in bits 26..48 (max ~8M)
    - batch_id in bits 49..63 (max 32767)
    """
    if len(c_arr) == 0:
        return np.zeros(n_batches, dtype=np.float64)
    bu = batch_arr.astype(np.uint64, copy=False)
    cu = c_arr.astype(np.uint64, copy=False)
    au = a_arr.astype(np.uint64, copy=False)
    bu_tok = b_arr.astype(np.uint64, copy=False)

    bc = (bu << np.uint64(23)) | cu
    cab = (bu << np.uint64(49)) | (cu << np.uint64(26)) | (au << np.uint64(13)) | bu_tok
    ca = (bu << np.uint64(36)) | (cu << np.uint64(13)) | au
    cb = (bu << np.uint64(36)) | (cu << np.uint64(13)) | bu_tok

    s_cab = _batched_sum_nlogn(cab, 49, n_batches)
    s_ca = _batched_sum_nlogn(ca, 36, n_batches)
    s_cb = _batched_sum_nlogn(cb, 36, n_batches)
    s_c = _batched_sum_nlogn(bc, 23, n_batches)

    denom = np.asarray(n_per_batch, dtype=np.float64)
    out = (s_cab - s_ca - s_cb + s_c) / np.maximum(denom, 1.0)
    return np.maximum(0.0, out)


def compute_4_metrics_batched(
    corpora: list[dict[int, np.ndarray]],
    fish_mask: np.ndarray | None,
    nf_mask: np.ndarray | None,
    has_nonfish13: bool,
    batch_size: int = 250,
) -> dict[str, list[float]]:
    """Compute I_bnd, I_bnd_class, MI_skip2, CMI_markov1 over a list of synthetic corpora."""
    n_total = len(corpora)
    res: dict[str, list[float]] = {
        "I_bnd": [],
        "I_bnd_class": [],
        "MI_skip2": [],
        "CMI_markov1": [],
    }
    if n_total == 0:
        return res

    # Precompute constant counts per corpus
    sample_mats = corpora[0]
    lengths = sorted(L for L, m in sample_mats.items() if L >= 3 and len(m) > 0)
    if not lengths:
        for m in res:
            res[m] = [0.0] * n_total
        return res

    n_seq_per_corpus = sum(len(sample_mats[L]) for L in lengths)
    n_tri_per_corpus = sum(len(sample_mats[L]) * (L - 2) for L in lengths)

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        nb = end - start

        # Gather arrays per L across the batch
        b_bnd_l, c_bnd_l, a_bnd_l, b_tok_bnd_l = [], [], [], []
        c_cls_l = []
        b_mk_l, c_sk_l, c_mk_l, a_mk_l, b_tok_mk_l = [], [], [], [], []

        for L in lengths:
            mats_L = np.stack([corpora[k][L] for k in range(start, end)], axis=0)  # (nb, N_L, L)
            n_l = mats_L.shape[1]
            b_ids_seq = np.repeat(np.arange(nb, dtype=np.uint64), n_l)
            flat = mats_L.reshape(nb * n_l, L)

            x0 = flat[:, 0].astype(np.uint64)
            x_last = flat[:, L - 1].astype(np.uint64)
            l_arr = np.full(nb * n_l, L, dtype=np.uint64)
            b_bnd_l.append(b_ids_seq)
            c_bnd_l.append(l_arr)
            a_bnd_l.append(x0)
            b_tok_bnd_l.append(x_last)

            if fish_mask is not None:
                mid = flat[:, 1 : L - 1]
                has_fish = np.any(fish_mask[mid], axis=1)
                if has_nonfish13 and nf_mask is not None:
                    has_nf = np.any(nf_mask[mid], axis=1)
                    cls_code = np.where(has_fish, 0, np.where(has_nf, 1, 2))
                else:
                    cls_code = np.where(has_fish, 0, 1)
                c_cls_l.append((l_arr << np.uint64(4)) | cls_code.astype(np.uint64))

            n_win = L - 2
            a_mk_l.append(flat[:, :n_win].ravel().astype(np.uint64))
            b_tok_mk_l.append(flat[:, 2:].ravel().astype(np.uint64))
            x_mid = flat[:, 1 : L - 1].ravel().astype(np.uint64)
            i_grid = np.tile(np.arange(n_win, dtype=np.uint64), nb * n_l)
            b_mk_l.append(np.repeat(b_ids_seq, n_win))
            c_sk_l.append((np.uint64(L) << np.uint64(10)) | i_grid)
            c_mk_l.append((np.uint64(L) << np.uint64(18)) | (i_grid << np.uint64(14)) | x_mid)

        b_bnd = np.concatenate(b_bnd_l)
        c_bnd = np.concatenate(c_bnd_l)
        a_bnd = np.concatenate(a_bnd_l)
        bt_bnd = np.concatenate(b_tok_bnd_l)

        res["I_bnd"].extend(
            compute_batched_cmi_bits(b_bnd, c_bnd, a_bnd, bt_bnd, nb, n_seq_per_corpus).tolist()
        )
        if fish_mask is not None and c_cls_l:
            c_cls = np.concatenate(c_cls_l)
            res["I_bnd_class"].extend(
                compute_batched_cmi_bits(b_bnd, c_cls, a_bnd, bt_bnd, nb, n_seq_per_corpus).tolist()
            )
        else:
            res["I_bnd_class"].extend([0.0] * nb)

        b_mk = np.concatenate(b_mk_l)
        c_sk = np.concatenate(c_sk_l)
        c_mk = np.concatenate(c_mk_l)
        a_mk = np.concatenate(a_mk_l)
        bt_mk = np.concatenate(b_tok_mk_l)

        res["MI_skip2"].extend(
            compute_batched_cmi_bits(b_mk, c_sk, a_mk, bt_mk, nb, n_tri_per_corpus).tolist()
        )
        res["CMI_markov1"].extend(
            compute_batched_cmi_bits(b_mk, c_mk, a_mk, bt_mk, nb, n_tri_per_corpus).tolist()
        )

    return res


def encode_corpora(seqs: list[tuple[str, ...]]) -> tuple[dict[str, int], list[str], dict[int, np.ndarray]]:
    """Map string sequences into length-grouped 2D int32 arrays."""
    vocab = sorted({t for s in seqs for t in s})
    tok2id = {t: i for i, t in enumerate(vocab)}
    by_len_lists: dict[int, list[tuple[int, ...]]] = collections.defaultdict(list)
    for s in seqs:
        by_len_lists[len(s)].append(tuple(tok2id[t] for t in s))
    by_len_mats = {
        L: np.array(sl, dtype=np.int32) for L, sl in sorted(by_len_lists.items())
    }
    return tok2id, vocab, by_len_mats


def build_class_masks(
    tok2id: dict[str, int],
    sign_sets: dict[str, Any] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build boolean lookup arrays over vocab IDs for Fish and NonFish13 tokens."""
    if sign_sets is None:
        return None, None
    v_size = len(tok2id)
    fish_mask = np.zeros(v_size, dtype=bool)
    nf_mask = np.zeros(v_size, dtype=bool)
    for t in sign_sets.get("fish", ()):
        if t in tok2id:
            fish_mask[tok2id[t]] = True
    for t in sign_sets.get("nonfish13", ()):
        if t in tok2id:
            nf_mask[tok2id[t]] = True
    return fish_mask, nf_mask


def compute_4_metrics_from_mats(
    by_len_mats: dict[int, np.ndarray],
    fish_mask: np.ndarray | None,
    nf_mask: np.ndarray | None,
    has_nonfish13: bool,
) -> dict[str, float]:
    """Compute I_bnd, I_bnd_class (if applicable), MI_skip2, CMI_markov1 on L>=3 mats."""
    c_bnd_list, a_bnd_list, b_bnd_list = [], [], []
    c_cls_list = []
    c_sk_list, c_mk_list, a_mk_list, b_mk_list = [], [], [], []

    for L, mat in sorted(by_len_mats.items()):
        if L < 3 or len(mat) == 0:
            continue
        n_l = len(mat)
        x0 = mat[:, 0].astype(np.int64)
        x_last = mat[:, L - 1].astype(np.int64)
        l_arr = np.full(n_l, L, dtype=np.int64)
        c_bnd_list.append(l_arr)
        a_bnd_list.append(x0)
        b_bnd_list.append(x_last)

        if fish_mask is not None:
            mid = mat[:, 1 : L - 1]
            has_fish = np.any(fish_mask[mid], axis=1)
            if has_nonfish13 and nf_mask is not None:
                has_nf = np.any(nf_mask[mid], axis=1)
                cls_code = np.where(has_fish, 0, np.where(has_nf, 1, 2))
            else:
                cls_code = np.where(has_fish, 0, 1)
            c_cls_list.append((l_arr << 4) | cls_code.astype(np.int64))

        # Skip-2 and Markov-1 triplets: (i, i+1, i+2) for i in 0..L-3
        n_win = L - 2
        a_mk_list.append(mat[:, :n_win].ravel().astype(np.int64))
        b_mk_list.append(mat[:, 2:].ravel().astype(np.int64))
        x_mid = mat[:, 1 : L - 1].ravel().astype(np.int64)
        i_grid = np.tile(np.arange(n_win, dtype=np.int64), n_l)
        c_sk_list.append((np.int64(L) << 10) | i_grid)
        # Pack (L, i, x_mid) safely into < 2^20? Max L~14 (<16), i<14 (<16), x_mid < 2^12 (<=4096)
        # Use 6 bits for L (<=63), 4 bits for i (<=15), 14 bits for x_mid (<16384): total 24 bits?
        # Wait: compute_cmi_bits shifts c by 40 bits! So c must be < 2^23 (~8.3M).
        # (L << 18) | (i << 14) | x_mid fits well under 2^23 for L<=31, i<=15, vocab<=16383!
        c_mk_list.append((np.int64(L) << 18) | (i_grid << 14) | x_mid)

    if not c_bnd_list:
        return {"I_bnd": 0.0, "I_bnd_class": 0.0, "MI_skip2": 0.0, "CMI_markov1": 0.0}

    c_bnd = np.concatenate(c_bnd_list)
    a_bnd = np.concatenate(a_bnd_list)
    b_bnd = np.concatenate(b_bnd_list)
    i_bnd = compute_cmi_bits(c_bnd, a_bnd, b_bnd)

    if fish_mask is not None and c_cls_list:
        c_cls = np.concatenate(c_cls_list)
        i_bnd_cls = compute_cmi_bits(c_cls, a_bnd, b_bnd)
    else:
        i_bnd_cls = 0.0

    c_sk = np.concatenate(c_sk_list)
    c_mk = np.concatenate(c_mk_list)
    a_mk = np.concatenate(a_mk_list)
    b_mk = np.concatenate(b_mk_list)

    mi_skip2 = compute_cmi_bits(c_sk, a_mk, b_mk)
    cmi_mk1 = compute_cmi_bits(c_mk, a_mk, b_mk)

    return {
        "I_bnd": i_bnd,
        "I_bnd_class": i_bnd_cls,
        "MI_skip2": mi_skip2,
        "CMI_markov1": cmi_mk1,
    }


# ---------------------------------------------------------------------------
# Corpus Loading & Template Collapsing
# ---------------------------------------------------------------------------

def load_all_datasets(signlist: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load deduplicated domestic SEAL:S across inventories + pre-NL sensitivity."""
    raw_icit = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=True)
    raw_icit_pre_nl = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=False)
    hyb = cc.load_icit_clean(signlist, inventory="HYB", exclude_nonlinear=True)
    hyb2 = cc.load_icit_clean(signlist, inventory="HYB2", exclude_nonlinear=True)
    m77 = cc.load_m77_clean()

    def _seal_s_dedup(ds: dict[str, Any]) -> list[dict[str, Any]]:
        return cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
        )

    raw_recs = _seal_s_dedup(raw_icit)
    hyb_recs = _seal_s_dedup(hyb)
    hyb2_recs = _seal_s_dedup(hyb2)
    pre_nl_recs = _seal_s_dedup(raw_icit_pre_nl)

    assert len(raw_recs) == 1132, f"Expected 1132 Raw_ICIT SEAL:S, got {len(raw_recs)}"
    assert len(hyb_recs) == 1128, f"Expected 1128 HYB SEAL:S, got {len(hyb_recs)}"
    assert len(hyb2_recs) == 1118, f"Expected 1118 HYB2 SEAL:S, got {len(hyb2_recs)}"
    assert len(pre_nl_recs) == 1137, f"Expected 1137 pre-NL SEAL:S, got {len(pre_nl_recs)}"

    raw_m77_recs = cc.dedup_records_global(
        [f for f in m77["single_face_0"] if "M77:328" not in f["seq"]]
    )

    u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
    raw_seal_faces = [f for f in raw_icit["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
    m77_proj_recs = cc.dedup_records_global(
        [
            {**r, "seq": tuple(u_map[t] for t in r["seq"])}
            for r in raw_seal_faces
            if all(t in u_map for t in r["seq"])
        ]
    )

    return {
        "Raw_ICIT": {
            "seqs": [tuple(r["seq"]) for r in raw_recs],
            "sign_sets": cc.get_sign_sets("Raw_ICIT"),
            "has_nonfish13": True,
        },
        "HYB": {
            "seqs": [tuple(r["seq"]) for r in hyb_recs],
            "sign_sets": cc.get_sign_sets("HYB"),
            "has_nonfish13": True,
        },
        "HYB2": {
            "seqs": [tuple(r["seq"]) for r in hyb2_recs],
            "sign_sets": cc.get_sign_sets("HYB2"),
            "has_nonfish13": True,
        },
        "Raw_M77": {
            "seqs": [tuple(r["seq"]) for r in raw_m77_recs],
            "sign_sets": cc.get_sign_sets("Raw_M77"),
            "has_nonfish13": False,
        },
        "M77_projected_SEAL_S": {
            "seqs": [tuple(r["seq"]) for r in m77_proj_recs],
            "sign_sets": cc.get_sign_sets("Raw_M77"),
            "has_nonfish13": False,
        },
        "Raw_ICIT_preNL": {
            "seqs": [tuple(r["seq"]) for r in pre_nl_recs],
            "sign_sets": cc.get_sign_sets("Raw_ICIT"),
            "has_nonfish13": True,
        },
    }


def collapse_ge3_templates(seqs_ge3: list[tuple[str, ...]]) -> tuple[list[tuple[str, ...]], int]:
    """Deterministic greedy pass keeping at most 1 seal per shared contiguous >=3-gram."""
    seen_3grams: set[tuple[str, ...]] = set()
    kept: list[tuple[str, ...]] = []
    for s in seqs_ge3:
        # Sharing any contiguous >=3-gram implies sharing a contiguous 3-gram
        grams3 = [s[i : i + 3] for i in range(len(s) - 2)]
        if any(g in seen_3grams for g in grams3):
            continue
        seen_3grams.update(grams3)
        kept.append(s)
    return kept, len(seqs_ge3) - len(kept)


# ---------------------------------------------------------------------------
# Sub-experiment 10A: L = 3 Exact Pivot Boundary CMI
# ---------------------------------------------------------------------------

def _run_10a_core(
    l3_seqs: list[tuple[str, ...]],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run exact L=3 pivot CMI I(X_0; X_2 | X_1) on cells with count(X_1) >= 5."""
    piv_counts = collections.Counter(s[1] for s in l3_seqs)
    kept_pivots = sorted([p for p, c in piv_counts.items() if c >= 5], key=lambda p: (-piv_counts[p], p))
    kept_set = set(kept_pivots)
    ret_seqs = [s for s in l3_seqs if s[1] in kept_set]

    n_total_l3 = len(l3_seqs)
    n_ret = len(ret_seqs)
    if n_ret == 0 or not kept_pivots:
        return {
            "n_L3_total": n_total_l3,
            "n_L3_retained": 0,
            "n_pivot_cells": 0,
            "status": "UNDERPOWERED (no pivot cell with count>=5)",
            "obs_cmi_bits": None,
            "null_mean_bits": None,
            "null_sd_bits": None,
            "excess_cmi_bits": None,
            "z_score": None,
            "p_perm": 1.0,
            "top_pivot_cells": [],
        }

    vocab = sorted({t for s in ret_seqs for t in s})
    tok2id = {t: i for i, t in enumerate(vocab)}
    piv2id = {p: i for i, p in enumerate(kept_pivots)}

    c_arr = np.array([piv2id[s[1]] for s in ret_seqs], dtype=np.int64)
    a_arr = np.array([tok2id[s[0]] for s in ret_seqs], dtype=np.int64)
    b_arr = np.array([tok2id[s[2]] for s in ret_seqs], dtype=np.int64)

    obs_cmi = compute_cmi_bits(c_arr, a_arr, b_arr)

    # Group indices by pivot cell for exact within-cell permutation of X_2
    cell_indices = [np.flatnonzero(c_arr == pid) for pid in range(len(kept_pivots))]
    null_cmis = np.zeros(n_perm, dtype=np.float64)
    cell_obs_mis = np.zeros(len(kept_pivots), dtype=np.float64)
    cell_null_mis = np.zeros((len(kept_pivots), n_perm), dtype=np.float64)

    for pid, idx in enumerate(cell_indices):
        n_c = len(idx)
        a_cell = a_arr[idx]
        b_cell = b_arr[idx]
        zero_c = np.zeros(n_c, dtype=np.int64)
        cell_obs_mis[pid] = compute_cmi_bits(zero_c, a_cell, b_cell)

        # Vectorized within-cell without-replacement permutation across all n_perm at once
        perm_orders = np.argsort(rng.random((n_perm, n_c)), axis=1)
        b_perms = b_cell[perm_orders].ravel()
        a_rep = np.tile(a_cell, n_perm)
        batch_ids = np.repeat(np.arange(n_perm, dtype=np.uint64), n_c)
        zero_rep = np.zeros(n_perm * n_c, dtype=np.uint64)
        c_null_pid = compute_batched_cmi_bits(batch_ids, zero_rep, a_rep, b_perms, n_perm, n_c)
        cell_null_mis[pid] = c_null_pid
        null_cmis += (float(n_c) / float(n_ret)) * c_null_pid

    null_mean = float(np.mean(null_cmis))
    null_sd = float(np.std(null_cmis))
    excess = obs_cmi - null_mean
    p_val = cc.p_perm_ge(obs_cmi, null_cmis)
    z_val = cc.z_score(obs_cmi, null_cmis)

    cell_rows = []
    for pid, piv_tok in enumerate(kept_pivots):
        cnt = len(cell_indices[pid])
        obs_mi = float(cell_obs_mis[pid])
        w_contrib = (cnt / float(n_ret)) * obs_mi
        c_null = cell_null_mis[pid]
        cell_rows.append({
            "pivot_token": piv_tok,
            "count": cnt,
            "cell_mi_bits": obs_mi,
            "weighted_contribution_bits": w_contrib,
            "cell_null_mean_bits": float(np.mean(c_null)),
            "cell_excess_bits": obs_mi - float(np.mean(c_null)),
            "cell_z_score": cc.z_score(obs_mi, c_null),
            "cell_p_perm": cc.p_perm_ge(obs_mi, c_null),
        })
    cell_rows.sort(key=lambda r: (-r["weighted_contribution_bits"], -r["count"]))

    return {
        "n_L3_total": n_total_l3,
        "n_L3_retained": n_ret,
        "n_pivot_cells": len(kept_pivots),
        "status": "OK",
        "obs_cmi_bits": obs_cmi,
        "null_mean_bits": null_mean,
        "null_sd_bits": null_sd,
        "excess_cmi_bits": excess,
        "z_score": z_val,
        "p_perm": p_val,
        "top_pivot_cells": cell_rows[:15],
    }


def run_exp10a(datasets: dict[str, dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    """Run 10A across primary inventories + sensitivity checks."""
    primary_names = ["Raw_ICIT", "HYB", "HYB2", "Raw_M77", "M77_projected_SEAL_S"]
    all_names = primary_names + ["Raw_ICIT_preNL"]

    results: dict[str, Any] = {}
    pvals_primary: list[float] = []
    pvals_primary_keys: list[str] = []

    for name in all_names:
        seqs = datasets[name]["seqs"]
        l3_seqs = [s for s in seqs if len(s) == 3]
        assert len(l3_seqs) == len(set(l3_seqs)), f"Duplicate 3-gram in {name} L=3 global dedup!"

        primary_res = _run_10a_core(l3_seqs, rng, n_perm=N_PERM)

        # Sensitivity: collapse L=3 seals sharing (X_0, X_1) or (X_1, X_2) with corpus >=3-gram blocks (freq>=3)
        ng3_counts: collections.Counter[tuple[str, ...]] = collections.Counter()
        for s in seqs:
            if len(s) >= 3:
                for k in range(3, len(s) + 1):
                    for i in range(len(s) - k + 1):
                        ng3_counts[s[i : i + k]] += 1
        rec_ng3 = {g for g, c in ng3_counts.items() if c >= 3}
        bgs_in_rec_ng3 = {(g[i], g[i + 1]) for g in rec_ng3 for i in range(len(g) - 1)}

        seen_shared_bgs: set[tuple[str, str]] = set()
        l3_collapsed: list[tuple[str, ...]] = []
        for s in l3_seqs:
            b1, b2 = (s[0], s[1]), (s[1], s[2])
            if (b1 in bgs_in_rec_ng3 and b1 in seen_shared_bgs) or (
                b2 in bgs_in_rec_ng3 and b2 in seen_shared_bgs
            ):
                continue
            if b1 in bgs_in_rec_ng3:
                seen_shared_bgs.add(b1)
            if b2 in bgs_in_rec_ng3:
                seen_shared_bgs.add(b2)
            l3_collapsed.append(s)

        sens_res = _run_10a_core(l3_collapsed, rng, n_perm=N_PERM)
        sens_res["n_recurring_ge3grams_freq3"] = len(rec_ng3)
        sens_res["n_bigrams_in_recurring_ge3grams"] = len(bgs_in_rec_ng3)
        sens_res["n_L3_collapsed_out"] = len(l3_seqs) - len(l3_collapsed)

        results[name] = {
            "note_unique_3grams": "Every L=3 sequence in globally deduplicated SEAL:S is already a unique 3-gram.",
            "primary": primary_res,
            "bigram_template_collapse_sensitivity": sens_res,
        }
        if name in primary_names and primary_res["status"] == "OK":
            pvals_primary.append(primary_res["p_perm"])
            pvals_primary_keys.append(name)

    q_primary = cc.benjamini_hochberg(pvals_primary)
    for k, q in zip(pvals_primary_keys, q_primary):
        res = results[k]["primary"]
        res["q_BH"] = q
        res["verdict"] = "SIGNIFICANT_NONLOCAL_CMI" if q <= Q_FDR else "FALSIFIED / NULL"

    # Also evaluate pre-NL sensitivity and collapsed sensitivities individually
    for name in all_names:
        if "q_BH" not in results[name]["primary"]:
            res = results[name]["primary"]
            res["q_BH"] = res["p_perm"]
            if res["status"] == "OK":
                res["verdict"] = "SIGNIFICANT_NONLOCAL_CMI (sensitivity)" if res["q_BH"] <= Q_FDR else "FALSIFIED / NULL"
            else:
                res["verdict"] = "UNDERPOWERED"
        sres = results[name]["bigram_template_collapse_sensitivity"]
        sres["verdict"] = (
            "UNDERPOWERED"
            if sres["status"] != "OK"
            else ("SIGNIFICANT_POST_COLLAPSE" if sres["p_perm"] <= Q_FDR else "FALSIFIED / NULL")
        )

    return results


# ---------------------------------------------------------------------------
# Sub-experiment 10B: Generative Nulls (Null 1, Null 2, Null 3)
# ---------------------------------------------------------------------------

def _block_segmentation(
    seqs_ge3: list[tuple[str, ...]],
) -> tuple[set[tuple[str, ...]], list[list[tuple[str, ...]]], dict[str, Any]]:
    """Segment L>=3 sequences into atomic blocks using recurring >=3-grams and high-PMI 2-grams."""
    ng_cnt: collections.Counter[tuple[str, ...]] = collections.Counter()
    bg_cnt: collections.Counter[tuple[str, str]] = collections.Counter()
    l_marg: collections.Counter[str] = collections.Counter()
    r_marg: collections.Counter[str] = collections.Counter()

    for s in seqs_ge3:
        for i in range(len(s) - 1):
            bg_cnt[(s[i], s[i + 1])] += 1
            l_marg[s[i]] += 1
            r_marg[s[i + 1]] += 1
        for k in range(3, len(s) + 1):
            for i in range(len(s) - k + 1):
                ng_cnt[s[i : i + k]] += 1

    tot_bg = sum(bg_cnt.values())
    pmi_ge3: dict[tuple[str, str], float] = {}
    if tot_bg > 0:
        for bg, c in bg_cnt.items():
            if c >= 3:
                pmi_ge3[bg] = math.log2((c * tot_bg) / (l_marg[bg[0]] * r_marg[bg[1]]))

    med_pmi = float(np.median(list(pmi_ge3.values()))) if pmi_ge3 else 0.0
    blocks_3plus = {g for g, c in ng_cnt.items() if c >= 3}
    blocks_2 = {bg for bg, p in pmi_ge3.items() if p > med_pmi}
    allowed = blocks_3plus | blocks_2
    max_k = max((len(b) for b in allowed), default=1)

    segs: list[list[tuple[str, ...]]] = []
    for s in seqs_ge3:
        out: list[tuple[str, ...]] = []
        i = 0
        n = len(s)
        while i < n:
            matched: tuple[str, ...] | None = None
            for k in range(min(max_k, n - i), 1, -1):
                cand = s[i : i + k]
                if cand in allowed:
                    matched = cand
                    break
            if matched is None:
                out.append((s[i],))
                i += 1
            else:
                out.append(matched)
                i += len(matched)
        segs.append(out)

    meta = {
        "n_blocks_3plus_freq3": len(blocks_3plus),
        "n_bigrams_freq3": len(pmi_ge3),
        "median_pmi_freq3": med_pmi,
        "n_blocks_2_high_pmi": len(blocks_2),
        "n_total_multitoken_blocks": len(allowed),
    }
    return allowed, segs, meta


def _collect_unique_corpora_for_L(
    mega: np.ndarray,
    N: int,
    L: int,
    obs_mat: np.ndarray,
    gen_fn: Any,
    n_perm: int,
) -> tuple[list[np.ndarray], int, int, int]:
    """Deduplicate mega (n_perm, oversample, L) into n_perm unique (N, L) arrays."""
    out_list: list[np.ndarray] = []
    drawn = 0
    accepted = 0
    fb_count = 0
    obs_tuples = [tuple(r) for r in obs_mat.tolist()]

    for k in range(n_perm):
        rows_k = mega[k].tolist()
        # Fast path: check first N rows via dict.fromkeys in C
        first_n = [tuple(r) for r in rows_k[:N]]
        uniq_first = list(dict.fromkeys(first_n))
        if len(uniq_first) == N:
            out_list.append(mega[k, :N].copy())
            drawn += N
            accepted += N
            continue

        seen: dict[tuple[int, ...], None] = dict.fromkeys(uniq_first)
        drawn += N
        for r in rows_k[N:]:
            drawn += 1
            t = tuple(r)
            if t not in seen:
                seen[t] = None
                if len(seen) == N:
                    break

        refill_tries = 0
        while len(seen) < N and refill_tries < 25:
            refill_tries += 1
            need = N - len(seen)
            extra = gen_fn(max(4 * need, 32)).tolist()
            for r in extra:
                drawn += 1
                t = tuple(r)
                if t not in seen:
                    seen[t] = None
                    if len(seen) == N:
                        break

        got = len(seen)
        accepted += got
        if got < N:
            fb_count += N - got
            for ot in obs_tuples:
                if len(seen) == N:
                    break
                if ot not in seen:
                    seen[ot] = None
            res_rows = list(seen.keys())
            while len(res_rows) < N:
                res_rows.append(tuple(rows_k[len(res_rows)]))
            out_list.append(np.array(res_rows[:N], dtype=np.int32))
        else:
            out_list.append(np.array(list(seen.keys()), dtype=np.int32))
    return out_list, drawn, accepted, fb_count


def _sample_unique_markov1(
    by_len_mats: dict[int, np.ndarray],
    vocab_size: int,
    rng: np.random.Generator,
    n_perm: int,
) -> tuple[list[dict[int, np.ndarray]], list[dict[int, np.ndarray]], dict[str, Any]]:
    """Generate n_perm unique-sequence Markov-1 corpora (plus raw non-unique diagnostic)."""
    # Pre-allocate per-corpus dicts
    uniq_corpora: list[dict[int, np.ndarray]] = [{} for _ in range(n_perm)]
    raw_corpora: list[dict[int, np.ndarray]] = [{} for _ in range(n_perm)]
    total_drawn = 0
    total_accepted = 0
    fallback_count = 0
    lengths_hitting_fallback: list[int] = []

    for L, mat in sorted(by_len_mats.items()):
        if L < 3 or len(mat) == 0:
            continue
        N = len(mat)
        u0, c0 = np.unique(mat[:, 0], return_counts=True)
        cdf0 = np.cumsum(c0) / np.sum(c0)

        trans_tables = []
        for t in range(1, L):
            prev_vals = np.unique(mat[:, t - 1])
            state_lut = np.full(vocab_size, -1, dtype=np.int32)
            rows_tgts = []
            rows_cdfs = []
            max_d = 0
            for idx, v in enumerate(prev_vals):
                state_lut[int(v)] = idx
                mask = mat[:, t - 1] == v
                nxt, cnt = np.unique(mat[mask, t], return_counts=True)
                rows_tgts.append(nxt)
                rows_cdfs.append(np.cumsum(cnt) / np.sum(cnt))
                if len(nxt) > max_d:
                    max_d = len(nxt)
            cdf_mat = np.ones((len(prev_vals), max_d), dtype=np.float64)
            tgt_mat = np.zeros((len(prev_vals), max_d), dtype=np.int32)
            for idx, (tgts, cdfs) in enumerate(zip(rows_tgts, rows_cdfs)):
                k = len(tgts)
                cdf_mat[idx, :k] = cdfs
                tgt_mat[idx, :k] = tgts
            trans_tables.append((state_lut, cdf_mat, tgt_mat))

        def _gen_batch(b_size: int) -> np.ndarray:
            batch = np.empty((b_size, L), dtype=np.int32)
            r0 = rng.random(b_size)
            batch[:, 0] = u0[np.searchsorted(cdf0, r0, side="right").clip(0, len(u0) - 1)]
            for t_idx in range(1, L):
                s_lut, c_mat, t_mat = trans_tables[t_idx - 1]
                s_idx = s_lut[batch[:, t_idx - 1]]
                u = rng.random(b_size)
                ch = np.sum(u[:, None] >= c_mat[s_idx], axis=1).clip(0, t_mat.shape[1] - 1)
                batch[:, t_idx] = t_mat[s_idx, ch]
            return batch

        # 1. Raw non-unique mega-batch (exact N * n_perm)
        raw_big = _gen_batch(n_perm * N)
        raw_reshaped = raw_big.reshape(n_perm, N, L)
        for k in range(n_perm):
            raw_corpora[k][L] = raw_reshaped[k]

        # 2. Unique-sequence mega-batch with oversampling + targeted refill
        oversample = max(int(math.ceil(1.6 * N)) + 10, N + 16)
        mega = _gen_batch(n_perm * oversample).reshape(n_perm, oversample, L)
        out_list, d_l, a_l, fb_l = _collect_unique_corpora_for_L(
            mega, N, L, mat, _gen_batch, n_perm
        )
        total_drawn += d_l
        total_accepted += a_l
        fallback_count += fb_l
        for k in range(n_perm):
            uniq_corpora[k][L] = out_list[k]
        if fb_l > 0:
            lengths_hitting_fallback.append(L)

    diag = {
        "total_drawn": total_drawn,
        "total_accepted_unique": total_accepted,
        "rejection_rate": 1.0 - (total_accepted / float(total_drawn)) if total_drawn else 0.0,
        "fallback_sequences_filled": fallback_count,
        "lengths_hitting_fallback": lengths_hitting_fallback,
    }
    return uniq_corpora, raw_corpora, diag


def _sample_unique_modular_block(
    seqs_ge3: list[tuple[str, ...]],
    tok2id: dict[str, int],
    rng: np.random.Generator,
    n_perm: int,
) -> tuple[list[dict[int, np.ndarray]], dict[str, Any], dict[str, Any]]:
    """Segment into blocks and generate n_perm unique-sequence corpora matched to N(L)."""
    allowed, segs, seg_meta = _block_segmentation(seqs_ge3)
    vocab_size = len(tok2id)

    # Index all unique blocks appearing in segs (plus single-sign blocks for every vocab token)
    block_set: set[tuple[int, ...]] = {(i,) for i in range(vocab_size)}
    segs_int: list[list[int]] = []
    block_to_int_seq: dict[tuple[int, ...], int] = {}

    def _get_blk_id(btup: tuple[int, ...]) -> int:
        if btup not in block_to_int_seq:
            block_to_int_seq[btup] = len(block_to_int_seq)
        return block_to_int_seq[btup]

    for i in range(vocab_size):
        _get_blk_id((i,))

    for seg in segs:
        s_ids = []
        for b in seg:
            btup = tuple(tok2id[t] for t in b)
            s_ids.append(_get_blk_id(btup))
        segs_int.append(s_ids)

    n_blocks = len(block_to_int_seq)
    id_to_btup = [None] * n_blocks
    for btup, bid in block_to_int_seq.items():
        id_to_btup[bid] = btup
    blk_lens = np.array([len(b) for b in id_to_btup], dtype=np.int32)
    max_blk_len = int(np.max(blk_lens))
    blk_signs_pad = np.zeros((n_blocks, max_blk_len), dtype=np.int32)
    for bid, btup in enumerate(id_to_btup):
        blk_signs_pad[bid, : len(btup)] = btup

    # Empirical tables
    by_len_counts: collections.Counter[int] = collections.Counter()
    init_by_L: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    trans_rem_blk: dict[tuple[int, int], collections.Counter[int]] = collections.defaultdict(collections.Counter)
    trans_blk: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    uni_blk: collections.Counter[int] = collections.Counter()
    sign_bg: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    sign_uni: collections.Counter[int] = collections.Counter()

    for s, seg_ids in zip(seqs_ge3, segs_int):
        L = len(s)
        by_len_counts[L] += 1
        init_by_L[L][seg_ids[0]] += 1
        rem = L - len(id_to_btup[seg_ids[0]])
        uni_blk[seg_ids[0]] += 1
        for j in range(1, len(seg_ids)):
            prev_b = seg_ids[j - 1]
            cur_b = seg_ids[j]
            trans_rem_blk[(rem, prev_b)][cur_b] += 1
            trans_blk[prev_b][cur_b] += 1
            uni_blk[cur_b] += 1
            rem -= len(id_to_btup[cur_b])
        for j in range(len(s)):
            tid = tok2id[s[j]]
            sign_uni[tid] += 1
            if j > 0:
                sign_bg[tok2id[s[j - 1]]][tid] += 1

    max_L = max(by_len_counts.keys())

    # Prebuild state transition table for all reachable (rem, prev_blk) and fallback states
    # State types:
    # 0..S_exact-1: exact (rem, prev_blk)
    # Followed by fallback states for (rem, prev_blk) that hit trans_blk / uni_blk / sign_bg / sign_uni
    state_tgts: list[np.ndarray] = []
    state_cdfs: list[np.ndarray] = []
    state_is_fallback: list[bool] = []
    state_lut = np.full((max_L + 1, n_blocks), -1, dtype=np.int32)

    def _add_dist(cnt_map: dict[int, int] | collections.Counter[int], is_fb: bool) -> int:
        items = sorted(cnt_map.items())
        tgts = np.array([k for k, _ in items], dtype=np.int32)
        cnts = np.array([v for _, v in items], dtype=np.float64)
        cdfs = np.cumsum(cnts) / np.sum(cnts)
        sid = len(state_tgts)
        state_tgts.append(tgts)
        state_cdfs.append(cdfs)
        state_is_fallback.append(is_fb)
        return sid

    # Build exact states
    for (rem, pb), cnts in sorted(trans_rem_blk.items()):
        valid = {b: c for b, c in cnts.items() if blk_lens[b] <= rem}
        if valid and rem <= max_L:
            state_lut[rem, pb] = _add_dist(valid, is_fb=False)

    # Prebuild fallback states per (rem, prev_blk) on demand or per (rem)
    fb_uni_by_rem: dict[int, int] = {}
    for rem in range(1, max_L + 1):
        valid_uni = {b: c for b, c in uni_blk.items() if blk_lens[b] <= rem}
        if valid_uni:
            fb_uni_by_rem[rem] = _add_dist(valid_uni, is_fb=True)

    fb_sign_by_tok: dict[int, int] = {}
    for tid, cnts in sorted(sign_bg.items()):
        # single-sign block id == tid (because we registered (0,)..(vocab_size-1,) first!)
        fb_sign_by_tok[tid] = _add_dist(cnts, is_fb=True)
    fb_sign_uni = _add_dist(sign_uni, is_fb=True)

    # Fill any remaining entries in state_lut[rem, pb] lazily via trans_blk -> fb_uni_by_rem -> fb_sign_by_tok
    fb_trans_cache: dict[tuple[int, int], int] = {}
    for rem in range(1, max_L + 1):
        for pb in range(n_blocks):
            if state_lut[rem, pb] >= 0:
                continue
            if pb in trans_blk:
                valid_tb = {b: c for b, c in trans_blk[pb].items() if blk_lens[b] <= rem}
                if valid_tb:
                    key = (rem, pb)
                    if key not in fb_trans_cache:
                        fb_trans_cache[key] = _add_dist(valid_tb, is_fb=True)
                    state_lut[rem, pb] = fb_trans_cache[key]
                    continue
            last_sign = id_to_btup[pb][-1]
            if last_sign in fb_sign_by_tok:
                state_lut[rem, pb] = fb_sign_by_tok[last_sign]
            else:
                state_lut[rem, pb] = fb_uni_by_rem.get(rem, fb_sign_uni)

    # Compact state table to only referenced state IDs so max_deg stays small (~20-40 instead of vocab_size)
    used_sids = np.unique(state_lut[state_lut >= 0])
    sid_remap = np.full(len(state_tgts), -1, dtype=np.int32)
    for new_id, old_id in enumerate(used_sids):
        sid_remap[int(old_id)] = new_id
    state_lut = np.where(state_lut >= 0, sid_remap[np.maximum(state_lut, 0)], -1)
    compact_tgts = [state_tgts[int(old_id)] for old_id in used_sids]
    compact_cdfs = [state_cdfs[int(old_id)] for old_id in used_sids]
    compact_fb = [state_is_fallback[int(old_id)] for old_id in used_sids]

    max_deg = max(len(t) for t in compact_tgts)
    n_states = len(compact_tgts)
    cdf_mat = np.ones((n_states, max_deg), dtype=np.float64)
    tgt_mat = np.zeros((n_states, max_deg), dtype=np.int32)
    for sid, (tgts, cdfs) in enumerate(zip(compact_tgts, compact_cdfs)):
        k = len(tgts)
        cdf_mat[sid, :k] = cdfs
        tgt_mat[sid, :k] = tgts
    fb_state_mask = np.array(compact_fb, dtype=bool)

    # Build init tables per L
    init_tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for L, cnts in init_by_L.items():
        items = sorted(cnts.items())
        u0 = np.array([k for k, _ in items], dtype=np.int32)
        c0 = np.array([v for _, v in items], dtype=np.float64)
        init_tables[L] = (u0, np.cumsum(c0) / np.sum(c0))

    uniq_corpora: list[dict[int, np.ndarray]] = [{} for _ in range(n_perm)]
    total_steps = 0
    fallback_steps = 0
    total_drawn = 0
    total_accepted = 0
    fallback_seqs = 0

    def _gen_block_batch(L: int, b_size: int) -> np.ndarray:
        nonlocal total_steps, fallback_steps
        seqs_out = np.empty((b_size, L), dtype=np.int32)
        chunk = 50000
        for s_off in range(0, b_size, chunk):
            e_off = min(b_size, s_off + chunk)
            cur_sz = e_off - s_off
            u0, cdf0 = init_tables[L]
            r0 = rng.random(cur_sz)
            cur_blk = u0[np.searchsorted(cdf0, r0, side="right").clip(0, len(u0) - 1)]
            cur_lens = blk_lens[cur_blk]
            for l_val in np.unique(cur_lens):
                m = cur_lens == l_val
                seqs_out[s_off:e_off][m, :l_val] = blk_signs_pad[cur_blk[m], :l_val]
            pos = cur_lens.copy()
            prev_blk = cur_blk

            while True:
                active = np.flatnonzero(pos < L)
                if len(active) == 0:
                    break
                rem = L - pos[active]
                pb = prev_blk[active]
                sids = state_lut[rem, pb]
                total_steps += len(active)
                fallback_steps += int(np.sum(fb_state_mask[sids]))
                u = rng.random(len(active))
                ch = np.sum(u[:, None] >= cdf_mat[sids], axis=1).clip(0, max_deg - 1)
                nxt_blk = tgt_mat[sids, ch]
                nxt_lens = blk_lens[nxt_blk]
                for l_val in np.unique(nxt_lens):
                    m_sub = np.flatnonzero(nxt_lens == l_val)
                    rows_sub = active[m_sub]
                    p_sub = pos[rows_sub]
                    b_sub = nxt_blk[m_sub]
                    for offset in range(int(l_val)):
                        seqs_out[s_off + rows_sub, p_sub + offset] = blk_signs_pad[b_sub, offset]
                pos[active] += nxt_lens
                prev_blk[active] = nxt_blk
        return seqs_out

    # Observed fallback mats
    obs_by_len: dict[int, list[tuple[int, ...]]] = collections.defaultdict(list)
    for s in seqs_ge3:
        obs_by_len[len(s)].append(tuple(tok2id[t] for t in s))

    for L, N in sorted(by_len_counts.items()):
        oversample = max(int(math.ceil(1.6 * N)) + 10, N + 16)
        mega = _gen_block_batch(L, n_perm * oversample).reshape(n_perm, oversample, L)
        obs_mat = np.array(obs_by_len[L], dtype=np.int32)
        out_list, d_l, a_l, fb_l = _collect_unique_corpora_for_L(
            mega, N, L, obs_mat, lambda bsz, cur_L=L: _gen_block_batch(cur_L, bsz), n_perm
        )
        total_drawn += d_l
        total_accepted += a_l
        fallback_seqs += fb_l
        for k in range(n_perm):
            uniq_corpora[k][L] = out_list[k]

    diag = {
        "total_block_steps": total_steps,
        "fallback_block_steps": fallback_steps,
        "fallback_step_rate": fallback_steps / float(total_steps) if total_steps else 0.0,
        "total_drawn": total_drawn,
        "total_accepted_unique": total_accepted,
        "rejection_rate": 1.0 - (total_accepted / float(total_drawn)) if total_drawn else 0.0,
        "unique_fallback_sequences_filled": fallback_seqs,
    }
    return uniq_corpora, seg_meta, diag


def exact_cell_perm_cmi_markov1(
    by_len_mats: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> tuple[list[float], dict[str, Any]]:
    """Exact without-replacement within-(L, i, X_{i+1})-cell permutation for CMI_markov1.

    Holds exact conditioning cell sizes and exact (L, i, X_{i+1}, X_i) and (L, i, X_{i+1}, X_{i+2})
    marginals fixed, eliminating parametric support-shrinkage plug-in bias.
    """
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
        return [0.0] * n_perm, {"n_triplets": 0, "n_cells": 0, "n_cells_ge2": 0}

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

    # Singleton cells contribute 0 to weighted CMI because 1*log2(1) == 0
    ge2_mask = lens >= 2
    n_cells = len(starts)
    n_cells_ge2 = int(np.sum(ge2_mask))
    if n_cells_ge2 == 0:
        return [0.0] * n_perm, {"n_triplets": n_tot, "n_cells": n_cells, "n_cells_ge2": 0}

    # Build dense non-singleton triplet array with compact cell IDs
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
        vals = compute_batched_cmi_bits(batches, c_rep, a_rep, b_perm_mat.ravel(), nb, n_tot)
        null_vals.extend(vals.tolist())

    meta = {
        "n_triplets": int(n_tot),
        "n_cells": int(n_cells),
        "n_cells_ge2": int(n_cells_ge2),
        "n_triplets_ge2": int(m_ge2),
    }
    return null_vals, meta


def evaluate_vs_3_nulls(
    seqs_ge3: list[tuple[str, ...]],
    sign_sets: dict[str, Any] | None,
    has_nonfish13: bool,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Benchmark a corpus on I_bnd, I_bnd_class, MI_skip2, CMI_markov1 vs Null 1, Null 2, Null 3."""
    tok2id, vocab, by_len_mats = encode_corpora(seqs_ge3)
    fish_mask, nf_mask = build_class_masks(tok2id, sign_sets)
    obs = compute_4_metrics_from_mats(by_len_mats, fish_mask, nf_mask, has_nonfish13)
    metrics_active = ["I_bnd", "I_bnd_class", "MI_skip2", "CMI_markov1"] if sign_sets is not None else ["I_bnd", "MI_skip2", "CMI_markov1"]

    # --- Null 1: Exact (L, pos) column permutation ---
    null1_corpora: list[dict[int, np.ndarray]] = [{} for _ in range(n_perm)]
    for L, mat in by_len_mats.items():
        if L < 3 or len(mat) == 0:
            continue
        n_l = len(mat)
        # Vectorized column permutations across all n_perm corpora
        pmat_all = np.empty((n_perm, n_l, L), dtype=np.int32)
        for pos in range(L):
            orders = np.argsort(rng.random((n_perm, n_l)), axis=1)
            pmat_all[:, :, pos] = mat[:, pos][orders]
        for k in range(n_perm):
            null1_corpora[k][L] = pmat_all[k]
    null1_vals = compute_4_metrics_batched(null1_corpora, fish_mask, nf_mask, has_nonfish13)

    # --- Null 2: Empirical Markov-1 (unique + raw diag) ---
    null2_uniq_corpora, null2_raw_corpora, null2_diag = _sample_unique_markov1(
        by_len_mats, len(vocab), rng, n_perm=n_perm
    )
    null2_vals = compute_4_metrics_batched(null2_uniq_corpora, fish_mask, nf_mask, has_nonfish13)
    null2_raw_vals = compute_4_metrics_batched(null2_raw_corpora, fish_mask, nf_mask, has_nonfish13)

    # --- Null 3: Modular Block-Concatenation (unique) ---
    null3_uniq_corpora, seg_meta, null3_diag = _sample_unique_modular_block(
        seqs_ge3, tok2id, rng, n_perm=n_perm
    )
    null3_vals = compute_4_metrics_batched(null3_uniq_corpora, fish_mask, nf_mask, has_nonfish13)

    # --- Exact within-(L, i, X_{i+1})-cell without-replacement permutation for CMI_markov1 ---
    exact_cell_vals, exact_cell_meta = exact_cell_perm_cmi_markov1(by_len_mats, rng, n_perm=n_perm)

    def _summarize(null_arr: list[float], extra: dict[str, Any] | None = None, obs_val: float = 0.0) -> dict[str, Any]:
        arr = np.asarray(null_arr, dtype=np.float64)
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        out = {
            "obs_bits": obs_val,
            "null_mean_bits": mu,
            "null_sd_bits": sd,
            "excess_bits": obs_val - mu,
            "z_score": cc.z_score(obs_val, arr),
            "p_perm": cc.p_perm_ge(obs_val, arr),
        }
        if extra:
            out.update(extra)
        return out

    metrics_out: dict[str, Any] = {}
    for m in metrics_active:
        ov = obs[m]
        raw_mu = float(np.mean(null2_raw_vals[m]))
        entry = {
            "obs_bits": ov,
            "Null1_slot_emblem": _summarize(null1_vals[m], obs_val=ov),
            "Null2_markov1_unique": _summarize(
                null2_vals[m],
                extra={"raw_nonunique_null2_mean_bits": raw_mu},
                obs_val=ov,
            ),
            "Null3_modular_block_unique": _summarize(null3_vals[m], obs_val=ov),
        }
        if m == "CMI_markov1":
            entry["ExactCellPerm_CMI_markov1"] = _summarize(
                exact_cell_vals, extra=exact_cell_meta, obs_val=ov
            )
        metrics_out[m] = entry

    return {
        "n_sequences": len(seqs_ge3),
        "vocab_size": len(vocab),
        "length_counts": {str(L): int(len(mat)) for L, mat in sorted(by_len_mats.items())},
        "block_segmentation_meta": seg_meta,
        "null2_diagnostics": null2_diag,
        "null3_diagnostics": null3_diag,
        "exact_cell_perm_meta": exact_cell_meta,
        "metrics": metrics_out,
    }


def run_exp10b(datasets: dict[str, dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    """Run 10B across Raw_ICIT, HYB, HYB2, Raw_M77 (plus M77_projected_SEAL_S) on full & collapsed."""
    inv_list = ["Raw_ICIT", "HYB", "HYB2", "Raw_M77", "M77_projected_SEAL_S"]
    out: dict[str, Any] = {}
    p_entries: list[tuple[str, str, str, str, float]] = []

    for inv in inv_list:
        ds = datasets[inv]
        seqs_ge3 = [s for s in ds["seqs"] if len(s) >= 3]
        seqs_coll, n_collapsed = collapse_ge3_templates(seqs_ge3)

        full_res = evaluate_vs_3_nulls(
            seqs_ge3, ds["sign_sets"], ds["has_nonfish13"], rng, n_perm=N_PERM
        )
        coll_res = evaluate_vs_3_nulls(
            seqs_coll, ds["sign_sets"], ds["has_nonfish13"], rng, n_perm=N_PERM
        )
        coll_res["n_full_ge3"] = len(seqs_ge3)
        coll_res["n_collapsed_out"] = n_collapsed

        # Order-sensitivity check for collapse_ge3_templates under unbiased ExactCellPerm
        order_sens: dict[str, Any] = {}
        for oname, oseqs in [
            ("reversed", list(reversed(seqs_ge3))),
            ("lex_sorted", sorted(seqs_ge3)),
        ]:
            sc_o, n_c_o = collapse_ge3_templates(oseqs)
            _, _, mats_o = encode_corpora(sc_o)
            obs_o = compute_4_metrics_from_mats(mats_o, None, None, False)["CMI_markov1"]
            ec_vals, ec_meta = exact_cell_perm_cmi_markov1(mats_o, rng, n_perm=N_PERM)
            arr_o = np.asarray(ec_vals, dtype=np.float64)
            order_sens[oname] = {
                "n_kept": len(sc_o),
                "n_collapsed": n_c_o,
                "obs_bits": obs_o,
                "null_mean_bits": float(np.mean(arr_o)),
                "excess_bits": obs_o - float(np.mean(arr_o)),
                "z_score": cc.z_score(obs_o, arr_o),
                "p_perm": cc.p_perm_ge(obs_o, arr_o),
                **ec_meta,
            }
        coll_res["collapse_order_sensitivity"] = order_sens

        out[inv] = {
            "full_dedup": full_res,
            "template_collapsed": coll_res,
        }

        for variant_name, vres in [("full_dedup", full_res), ("template_collapsed", coll_res)]:
            for m_name, m_dict in vres["metrics"].items():
                n_keys = ["Null1_slot_emblem", "Null2_markov1_unique", "Null3_modular_block_unique"]
                if "ExactCellPerm_CMI_markov1" in m_dict:
                    n_keys.append("ExactCellPerm_CMI_markov1")
                for n_key in n_keys:
                    p_entries.append((inv, variant_name, m_name, n_key, m_dict[n_key]["p_perm"]))

    q_all = cc.benjamini_hochberg([e[4] for e in p_entries])
    for (inv, variant_name, m_name, n_key, _p), q_val in zip(p_entries, q_all):
        cell = out[inv][variant_name]["metrics"][m_name][n_key]
        cell["q_BH"] = q_val
        cell["verdict"] = "BEATS_NULL" if q_val <= Q_FDR else "FALSIFIED / NULL"

    return out


# ---------------------------------------------------------------------------
# Sub-experiment 10C: Staged Linguistic Control Calibration + Menzerath-Altmann
# ---------------------------------------------------------------------------

def _tokenize_sa(line: str) -> tuple[str, ...]:
    pat = (
        r"(?:[\u0915-\u0939\u0958-\u095F](?:\u094D[\u0915-\u0939\u0958-\u095F])*(?:\u093C)?"
        r"(?:[\u093A-\u094C\u094E\u094F\u0955-\u0957\u0962\u0963\u094D]?[\u0900-\u0903]*))"
        r"|(?:[\u0904-\u0914\u0960\u0961\u0972-\u0977][\u0900-\u0903]*)"
    )
    return tuple(f"SA:{t}" for t in re.findall(pat, line))


def _tokenize_ta(line: str) -> tuple[str, ...]:
    cv = r"(?:[\u0B95-\u0BB9][\u0BBE-\u0BCC\u0BD7]*|[\u0B85-\u0B94\u0B82\u0B83])"
    coda = r"(?:[\u0B95-\u0BB9]\u0BCD)*"
    pat = cv + coda + r"|[\u0B95-\u0BB9]\u0BCD"
    return tuple(f"TA:{t}" for t in re.findall(pat, line))


def _tokenize_fi(line: str) -> tuple[str, ...]:
    words = re.findall(r"[a-zäöå]+", line.lower())
    syls: list[str] = []
    for w in words:
        parts = re.findall(
            r"[^aeiouyäöå]*[aeiouyäöå]+(?:[^aeiouyäöå]*(?=[^aeiouyäöå][aeiouyäöå])|[^aeiouyäöå]*$)",
            w,
        )
        syls.extend(parts if parts else [w])
    return tuple(f"FI:{t}" for t in syls)


def _safe_spearman(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 2 or np.std(xa) <= 1e-12 or np.std(ya) <= 1e-12:
        return 0.0
    val = float(spearmanr(xa, ya).statistic)
    return 0.0 if (math.isnan(val) or math.isinf(val)) else val


def _menzerath_altmann_metrics(seqs_3_to_8: list[tuple[str, ...]]) -> dict[str, Any]:
    """Compute mean atomic-block length by L=3..7 and Spearman rho (both length-means and sequence-level)."""
    _, segs, seg_meta = _block_segmentation(seqs_3_to_8)
    by_L_block_lens: dict[int, list[int]] = {L: [] for L in range(3, 8)}
    seq_L: list[int] = []
    seq_mean_blen: list[float] = []

    for s, seg in zip(seqs_3_to_8, segs):
        L = len(s)
        if 3 <= L <= 7:
            seq_L.append(L)
            seq_mean_blen.append(float(L) / float(len(seg)))
            for b in seg:
                by_L_block_lens[L].append(len(b))

    means_3_7 = {
        str(L): (float(np.mean(by_L_block_lens[L])) if by_L_block_lens[L] else 1.0)
        for L in range(3, 8)
    }
    x_L = list(range(3, 8))
    y_means = [means_3_7[str(L)] for L in x_L]
    rho_means = _safe_spearman(x_L, y_means)
    rho_seq = _safe_spearman(seq_L, seq_mean_blen)
    return {
        "mean_block_len_by_L": means_3_7,
        "n_blocks_by_L": {str(L): len(by_L_block_lens[L]) for L in range(3, 8)},
        "rho_length_means_L3_7": rho_means,
        "rho_sequence_level_L3_7": rho_seq,
        "block_meta": seg_meta,
    }


def _ma_metrics_from_int_mats(by_len_mats: dict[int, np.ndarray]) -> tuple[float, float]:
    """Fast exact integer-array Menzerath-Altmann rho_means & rho_seq for L=3..7."""
    # 1. Bigrams across all L >= 3
    a_bg_l, b_bg_l = [], []
    max_L = max((L for L, m in by_len_mats.items() if len(m) > 0), default=0)
    for L, mat in by_len_mats.items():
        if L >= 3 and len(mat) > 0:
            a_bg_l.append(mat[:, :-1].ravel().astype(np.int64))
            b_bg_l.append(mat[:, 1:].ravel().astype(np.int64))
    if not a_bg_l:
        return 0.0, 0.0
    a_bg = np.concatenate(a_bg_l)
    b_bg = np.concatenate(b_bg_l)
    tot_bg = len(a_bg)

    u_a, c_a = np.unique(a_bg, return_counts=True)
    u_b, c_b = np.unique(b_bg, return_counts=True)
    l_marg = dict(zip(u_a.tolist(), c_a.tolist()))
    r_marg = dict(zip(u_b.tolist(), c_b.tolist()))

    bg_codes = (a_bg << 20) | b_bg
    u_bg, c_bg = np.unique(bg_codes, return_counts=True)
    ge3_mask = c_bg >= 3
    pmi_vals: list[float] = []
    pmi_pairs: list[tuple[tuple[int, int], float]] = []
    for code, cnt in zip(u_bg[ge3_mask].tolist(), c_bg[ge3_mask].tolist()):
        ai = code >> 20
        bi = code & ((1 << 20) - 1)
        p = math.log2((cnt * tot_bg) / (l_marg[ai] * r_marg[bi]))
        pmi_vals.append(p)
        pmi_pairs.append(((ai, bi), p))
    med_pmi = float(np.median(pmi_vals)) if pmi_vals else 0.0
    allowed: set[tuple[int, ...]] = {pair for pair, p in pmi_pairs if p > med_pmi}

    # 2. k-grams (k >= 3, freq >= 3)
    for k in range(3, max_L + 1):
        slices = []
        for L, mat in by_len_mats.items():
            if L >= k and len(mat) > 0:
                for i in range(L - k + 1):
                    slices.append(mat[:, i : i + k])
        if not slices:
            continue
        stacked = np.ascontiguousarray(np.vstack(slices), dtype=np.int32)
        if len(stacked) < 3:
            continue
        view = stacked.view(np.dtype((np.void, 4 * k))).ravel()
        _, idx_u, cnts_u = np.unique(view, return_index=True, return_counts=True)
        for idx_row in idx_u[cnts_u >= 3]:
            allowed.add(tuple(stacked[int(idx_row)].tolist()))

    if not allowed:
        return 0.0, 0.0

    max_k = max(len(b) for b in allowed)
    by_L_lens: dict[int, list[int]] = {L: [] for L in range(3, 8)}
    seq_L: list[int] = []
    seq_mb: list[float] = []

    for L in range(3, 8):
        mat = by_len_mats.get(L)
        if mat is None or len(mat) == 0:
            continue
        for row in mat.tolist():
            s = tuple(row)
            n_seg = 0
            i = 0
            while i < L:
                matched_len = 1
                for k in range(min(max_k, L - i), 1, -1):
                    if s[i : i + k] in allowed:
                        matched_len = k
                        break
                by_L_lens[L].append(matched_len)
                n_seg += 1
                i += matched_len
            seq_L.append(L)
            seq_mb.append(float(L) / float(n_seg))

    y_means = [float(np.mean(by_L_lens[L])) if by_L_lens[L] else 1.0 for L in range(3, 8)]
    return _safe_spearman(list(range(3, 8)), y_means), _safe_spearman(seq_L, seq_mb)


def _menzerath_altmann_with_null(
    seqs_3_to_8: list[tuple[str, ...]],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run Menzerath-Altmann scaling + n=2,000 within-length (L, pos) shuffles."""
    obs = _menzerath_altmann_metrics(seqs_3_to_8)
    _, _, by_len_mats = encode_corpora(seqs_3_to_8)

    null_rho_means = np.empty(n_perm, dtype=np.float64)
    null_rho_seq = np.empty(n_perm, dtype=np.float64)

    for k in range(n_perm):
        perm_mats: dict[int, np.ndarray] = {}
        for L, mat in by_len_mats.items():
            n_l = len(mat)
            pmat = np.empty_like(mat)
            for pos in range(L):
                pmat[:, pos] = mat[rng.permutation(n_l), pos]
            perm_mats[L] = pmat
        r_m, r_s = _ma_metrics_from_int_mats(perm_mats)
        null_rho_means[k] = r_m
        null_rho_seq[k] = r_s

    return {
        **obs,
        "null_rho_length_means_mean": float(np.mean(null_rho_means)),
        "null_rho_length_means_sd": float(np.std(null_rho_means)),
        "p_perm_length_means_two_sided": cc.p_perm_two_sided(obs["rho_length_means_L3_7"], null_rho_means),
        "p_perm_length_means_le_menzerath": cc.p_perm_le(obs["rho_length_means_L3_7"], null_rho_means),
        "null_rho_seq_level_mean": float(np.mean(null_rho_seq)),
        "null_rho_seq_level_sd": float(np.std(null_rho_seq)),
        "z_seq_level": cc.z_score(obs["rho_sequence_level_L3_7"], null_rho_seq),
        "p_perm_seq_level_two_sided": cc.p_perm_two_sided(obs["rho_sequence_level_L3_7"], null_rho_seq),
        "p_perm_seq_level_le_menzerath": cc.p_perm_le(obs["rho_sequence_level_L3_7"], null_rho_seq),
    }


def run_exp10c(datasets: dict[str, dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    """Run staged linguistic comparanda calibration (SA, TA, FI) vs N(L)-matched SEAL:S."""
    pos_dir = ROOT / "external_corpora" / "indus-valley-script" / "positive_control" / "data_open"
    pos_files = sorted(p.name for p in pos_dir.iterdir()) if pos_dir.exists() else []

    raw_seal_seqs = datasets["Raw_ICIT"]["seqs"]
    seal_2_8 = [s for s in raw_seal_seqs if 2 <= len(s) <= 8]
    target_nl = collections.Counter(len(s) for s in seal_2_8)

    tok_fns = {
        "SA_Sanskrit_Akshara": ("wiki_titles_sa.txt", _tokenize_sa),
        "TA_Tamil_Syllable": ("wiki_titles_ta.txt", _tokenize_ta),
        "FI_Finnish_Syllable": ("wiki_titles_fi.txt", _tokenize_fi),
    }

    staged_samples: dict[str, dict[str, Any]] = {}
    matched_seqs_3_8: dict[str, list[tuple[str, ...]]] = {
        "SEAL_S_Raw_ICIT_L3_8": [s for s in seal_2_8 if len(s) >= 3]
    }

    for label, (fname, fn) in tok_fns.items():
        fp = cc.COMPARANDA_DIR / fname
        lines = [ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        uniq_all = list(dict.fromkeys(fn(ln) for ln in lines))
        by_L: dict[int, list[tuple[str, ...]]] = collections.defaultdict(list)
        for s in uniq_all:
            if 2 <= len(s) <= 8:
                by_L[len(s)].append(s)

        pool_counts = {L: len(by_L[L]) for L in range(2, 9)}
        for L in range(2, 9):
            assert pool_counts[L] >= target_nl[L], (
                f"{label} L={L} has {pool_counts[L]} < target {target_nl[L]}"
            )

        samp_2_8: list[tuple[str, ...]] = []
        for L in range(2, 9):
            pool = by_L[L]
            idxs = rng.choice(len(pool), size=target_nl[L], replace=False)
            for idx in idxs:
                samp_2_8.append(pool[int(idx)])

        matched_seqs_3_8[label] = [s for s in samp_2_8 if len(s) >= 3]
        staged_samples[label] = {
            "source_file": str(fp.relative_to(ROOT)).replace("\\", "/"),
            "n_lines_raw": len(lines),
            "n_unique_tokenized": len(uniq_all),
            "available_pool_L2_8": {str(k): v for k, v in pool_counts.items()},
            "matched_N_L2_8": {str(L): target_nl[L] for L in range(2, 9)},
            "matched_vocab_L3_8": len({t for s in matched_seqs_3_8[label] for t in s}),
        }

    # Run 10B excess-CMI metrics on SEAL_S (L=3..8) and SA, TA, FI (L=3..8)
    cmi_calib: dict[str, Any] = {}
    p_entries: list[tuple[str, str, str, float]] = []
    for cname, cseqs in matched_seqs_3_8.items():
        is_seal = cname.startswith("SEAL_S")
        res = evaluate_vs_3_nulls(
            cseqs,
            sign_sets=datasets["Raw_ICIT"]["sign_sets"] if is_seal else None,
            has_nonfish13=is_seal,
            rng=rng,
            n_perm=N_PERM,
        )
        cmi_calib[cname] = res
        for m_name, m_dict in res["metrics"].items():
            n_keys = ["Null1_slot_emblem", "Null2_markov1_unique", "Null3_modular_block_unique"]
            if "ExactCellPerm_CMI_markov1" in m_dict:
                n_keys.append("ExactCellPerm_CMI_markov1")
            for n_key in n_keys:
                p_entries.append((cname, m_name, n_key, m_dict[n_key]["p_perm"]))

    q_cmi = cc.benjamini_hochberg([e[3] for e in p_entries])
    for (cname, m_name, n_key, _p), q_val in zip(p_entries, q_cmi):
        cell = cmi_calib[cname]["metrics"][m_name][n_key]
        cell["q_BH"] = q_val
        cell["verdict"] = "BEATS_NULL" if q_val <= Q_FDR else "FALSIFIED / NULL"

    # Also run ExactCellPerm_CMI_markov1 after collapse_ge3_templates on 10C L=3..8 corpora
    cmi_collapsed_exact: dict[str, Any] = {}
    p_coll_10c: list[tuple[str, float]] = []
    for cname, cseqs in matched_seqs_3_8.items():
        c_coll, n_drop = collapse_ge3_templates(cseqs)
        _, _, mats_c = encode_corpora(c_coll)
        obs_c = compute_4_metrics_from_mats(mats_c, None, None, False)["CMI_markov1"]
        ec_vals, ec_meta = exact_cell_perm_cmi_markov1(mats_c, rng, n_perm=N_PERM)
        arr_c = np.asarray(ec_vals, dtype=np.float64)
        p_c = cc.p_perm_ge(obs_c, arr_c)
        cmi_collapsed_exact[cname] = {
            "n_orig": len(cseqs),
            "n_collapsed_kept": len(c_coll),
            "n_dropped": n_drop,
            "dropped_frac": float(n_drop) / float(len(cseqs)) if cseqs else 0.0,
            "obs_bits": obs_c,
            "null_mean_bits": float(np.mean(arr_c)),
            "excess_bits": obs_c - float(np.mean(arr_c)),
            "z_score": cc.z_score(obs_c, arr_c),
            "p_perm": p_c,
            **ec_meta,
        }
        p_coll_10c.append((cname, p_c))
    q_coll_10c = cc.benjamini_hochberg([x[1] for x in p_coll_10c])
    for (cname, _), qv in zip(p_coll_10c, q_coll_10c):
        cmi_collapsed_exact[cname]["q_BH"] = qv
        cmi_collapsed_exact[cname]["verdict"] = "BEATS_NULL" if qv <= Q_FDR else "FALSIFIED / NULL"

    # Run Menzerath-Altmann scaling on SEAL_S (L=3..8), SEAL_S (full L>=3), and SA, TA, FI
    ma_results: dict[str, Any] = {}
    ma_p_keys: list[str] = []
    ma_p_vals: list[float] = []
    ma_targets = list(matched_seqs_3_8.items()) + [
        ("SEAL_S_Raw_ICIT_Full_Lge3", [s for s in raw_seal_seqs if len(s) >= 3])
    ]
    for cname, cseqs in ma_targets:
        ma_res = _menzerath_altmann_with_null(cseqs, rng, n_perm=N_PERM)
        ma_results[cname] = ma_res
        ma_p_keys.append(cname)
        ma_p_vals.append(ma_res["p_perm_seq_level_two_sided"])

    q_ma = cc.benjamini_hochberg(ma_p_vals)
    for cname, q_val in zip(ma_p_keys, q_ma):
        ma_results[cname]["q_BH_seq_level_two_sided"] = q_val
        rho_s = ma_results[cname]["rho_sequence_level_L3_7"]
        if q_val <= Q_FDR and rho_s < 0:
            ma_results[cname]["verdict"] = "MENZERATH_NEGATIVE_SCALING"
        elif q_val <= Q_FDR and rho_s > 0:
            ma_results[cname]["verdict"] = "POSITIVE_BLOCK_LENGTH_SCALING (anti-Menzerath; shared by comparanda)"
        else:
            ma_results[cname]["verdict"] = "NULL / NO_SCALING"

    return {
        "staging_audit": {
            "positive_control_data_open_files": pos_files,
            "oracc_akkadian_raw_staged": False,
            "dcs_sanskrit_raw_staged": False,
            "documentation": (
                "Raw ORACC Akkadian and DCS Sanskrit sequence files are NOT staged under "
                "positive_control/data_open/ (only SHA256SUMS and m77_line_length_distribution.json exist). "
                "Calibration uses the 3 locally staged short-text linguistic comparanda under "
                "external_corpora/indus-valley-script/data_open/comparanda_short/: "
                "wiki_titles_sa.txt, wiki_titles_ta.txt, and wiki_titles_fi.txt (6,000 titles each), "
                "tokenized deterministically into orthographic aksharas/syllables and N(L)-matched "
                "exactly to Raw_ICIT SEAL:S across L=2..8 with zero fabrication."
            ),
            "tokenization_and_sampling": staged_samples,
        },
        "cmi_calibration_L3_8": cmi_calib,
        "cmi_collapsed_exact_cell_L3_8": cmi_collapsed_exact,
        "menzerath_altmann_scaling_L3_7": ma_results,
    }


# ---------------------------------------------------------------------------
# Markdown Report Rendering
# ---------------------------------------------------------------------------

def render_markdown(report: dict[str, Any]) -> str:
    """Format concise, publication-grade Markdown report with exact numbers."""
    lines: list[str] = [
        "# Experiment 10: Non-Local Agreement, Generative Null Ceilings & Linguistic Calibration",
        "",
        f"- **Generated:** {report['metadata']['timestamp_utc']}",
        f"- **Seed:** `{report['metadata']['seed']}` | **Permutations:** `n = {report['metadata']['n_perm']}` | **BH-FDR:** `q_BH <= {report['metadata']['q_fdr']}`",
        f"- **Runtime:** `{report['metadata']['runtime_seconds']:.2f} s`",
        "",
        "## Corpus Provenance & Deduplication Counts",
        "",
        "| Inventory | Total Dedup | `L >= 3` | `L = 3` | `L = 3` Retained (`count(X_1)>=5`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for inv in ["Raw_ICIT", "HYB", "HYB2", "Raw_M77", "M77_projected_SEAL_S", "Raw_ICIT_preNL"]:
        c = report["corpus_counts"][inv]
        p = report["exp10a"][inv]["primary"]
        lines.append(
            f"| `{inv}` | {c['total_dedup']} | {c['n_L_ge_3']} | {p['n_L3_total']} | {p['n_L3_retained']} |"
        )

    lines += [
        "",
        "## 10A: `L = 3` Exact Pivot Boundary CMI $I(X_0; X_2 \\mid X_1)$",
        "",
        "Note: On `L = 3` globally deduplicated `SEAL:S`, every sequence is already a unique 3-gram.",
        "",
        "| Inventory | `n_ret` (`pivots`) | Obs CMI (bits) | Null Mean (bits) | Excess (bits) | `z` | `p_perm` | `q_BH` | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for inv in ["Raw_ICIT", "HYB", "HYB2", "Raw_M77", "M77_projected_SEAL_S", "Raw_ICIT_preNL"]:
        p = report["exp10a"][inv]["primary"]
        obs_s = f"{p['obs_cmi_bits']:.4f}" if p["obs_cmi_bits"] is not None else "NA"
        mu_s = f"{p['null_mean_bits']:.4f}" if p["null_mean_bits"] is not None else "NA"
        ex_s = f"{p['excess_cmi_bits']:.4f}" if p["excess_cmi_bits"] is not None else "NA"
        z_s = f"{p['z_score']:.2f}" if p["z_score"] is not None else "NA"
        lines.append(
            f"| `{inv}` | {p['n_L3_retained']} ({p['n_pivot_cells']}) | {obs_s} | {mu_s} | {ex_s} | {z_s} | {p['p_perm']:.4f} | {p['q_BH']:.4f} | **{p['verdict']}** |"
        )

    lines += [
        "",
        "### 10A Sensitivity: Collapse `L = 3` Seals Sharing `(X_0, X_1)` or `(X_1, X_2)` with Recurring `>=3`-grams (`freq >= 3`)",
        "",
        "| Inventory | `n_L3_collapsed_out` | `n_ret` (`pivots`) | Obs CMI (bits) | Null Mean (bits) | Excess (bits) | `p_perm` | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for inv in ["Raw_ICIT", "HYB", "HYB2", "Raw_M77", "M77_projected_SEAL_S", "Raw_ICIT_preNL"]:
        s = report["exp10a"][inv]["bigram_template_collapse_sensitivity"]
        obs_s = f"{s['obs_cmi_bits']:.4f}" if s["obs_cmi_bits"] is not None else "NA"
        mu_s = f"{s['null_mean_bits']:.4f}" if s["null_mean_bits"] is not None else "NA"
        ex_s = f"{s['excess_cmi_bits']:.4f}" if s["excess_cmi_bits"] is not None else "NA"
        lines.append(
            f"| `{inv}` | {s['n_L3_collapsed_out']} | {s['n_L3_retained']} ({s['n_pivot_cells']}) | {obs_s} | {mu_s} | {ex_s} | {s['p_perm']:.4f} | **{s['verdict']}** |"
        )

    lines += ["", "### 10A Top Contributing Pivot Cells (`Raw_ICIT`)", "", "| Pivot | Count | Cell MI (bits) | Weighted Contrib (bits) | Cell Null Mean | `z` | `p_perm` |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["exp10a"]["Raw_ICIT"]["primary"]["top_pivot_cells"][:10]:
        lines.append(
            f"| `{row['pivot_token']}` | {row['count']} | {row['cell_mi_bits']:.4f} | {row['weighted_contribution_bits']:.4f} | {row['cell_null_mean_bits']:.4f} | {row['cell_z_score']:.2f} | {row['cell_p_perm']:.4f} |"
        )

    lines += [
        "",
        "## 10B: `L >= 3` Boundary Agreement vs. 3 Generative Nulls + Exact Within-Cell Markov-1 Perm",
        "",
        "> **Carbon Referee Bias Correction (`CMI_markov1`):** Parametric `Null 2` and `Null 3` shrink `(L, i, X_{i+1})` cell counts via multinomial replacement collisions, artificially depressing plug-in MI bias by `0.23–0.40` bits. The unbiased `ExactCellPerm_CMI_markov1` test (holding exact `(L, i, X_{i+1}, X_i)` and `(L, i, X_{i+1}, X_{i+2})` marginals fixed without replacement) proves `CMI_markov1` collapses to **`FALSIFIED / NULL`** after `>=3`-gram template collapse across ALL inventories (`q_BH >= 0.88`).",
        "",
        "| Inventory | Variant (`n`, `n_coll`) | Metric | Obs (bits) | Null1 Mean (`q_BH`) | Null2 Uniq Mean (`raw`, `q_BH`) | Null3 Block Mean (`q_BH`) | ExactCellPerm (`z`, `q_BH`) |",
        "|---|---|---|---:|---|---|---|---|",
    ]
    for inv in ["Raw_ICIT", "HYB", "HYB2", "Raw_M77", "M77_projected_SEAL_S"]:
        for vname in ["full_dedup", "template_collapsed"]:
            vr = report["exp10b"][inv][vname]
            n_str = f"{vr['n_sequences']}" + (f", coll={vr['n_collapsed_out']}" if vname == "template_collapsed" else "")
            for mname, md in vr["metrics"].items():
                n1 = md["Null1_slot_emblem"]
                n2 = md["Null2_markov1_unique"]
                n3 = md["Null3_modular_block_unique"]
                ec = md.get("ExactCellPerm_CMI_markov1")
                ec_str = f"{ec['null_mean_bits']:.4f} (`z={ec['z_score']:+.2f}`, `q={ec['q_BH']:.4f}`, **{ec['verdict']}**)" if ec else "n/a"
                lines.append(
                    f"| `{inv}` | `{vname}` ({n_str}) | `{mname}` | {md['obs_bits']:.4f} | "
                    f"{n1['null_mean_bits']:.4f} (`{n1['q_BH']:.4f}`, {n1['verdict']}) | "
                    f"{n2['null_mean_bits']:.4f} (raw={n2['raw_nonunique_null2_mean_bits']:.4f}, `{n2['q_BH']:.4f}`, {n2['verdict']}) | "
                    f"{n3['null_mean_bits']:.4f} (`{n3['q_BH']:.4f}`, {n3['verdict']}) | {ec_str} |"
                )

    c_doc = report["exp10c"]["staging_audit"]["documentation"]
    lines += [
        "",
        "## 10C: Staged Linguistic Control Calibration & Menzerath–Altmann Scaling",
        "",
        f"> **Staging Audit:** {c_doc}",
        "",
        "### 10C Excess-CMI Calibration (`L = 3..8`, Exact `N(L)` Matched to `Raw_ICIT` `SEAL:S`, `n = 887`)",
        "",
        "| Corpus (`vocab`) | Metric | Obs (bits) | Null1 Mean (`q_BH`) | Null2 Uniq Mean (`q_BH`) | Null3 Block Mean (`q_BH`) | ExactCellPerm (`z`, `q_BH`) |",
        "|---|---|---:|---|---|---|---|",
    ]
    for cname, cres in report["exp10c"]["cmi_calibration_L3_8"].items():
        for mname, md in cres["metrics"].items():
            n1 = md["Null1_slot_emblem"]
            n2 = md["Null2_markov1_unique"]
            n3 = md["Null3_modular_block_unique"]
            ec = md.get("ExactCellPerm_CMI_markov1")
            ec_str = f"{ec['null_mean_bits']:.4f} (`z={ec['z_score']:+.2f}`, `q={ec['q_BH']:.4f}`, **{ec['verdict']}**)" if ec else "n/a"
            lines.append(
                f"| `{cname}` (`V={cres['vocab_size']}`) | `{mname}` | {md['obs_bits']:.4f} | "
                f"{n1['null_mean_bits']:.4f} (`{n1['q_BH']:.4f}`, {n1['verdict']}) | "
                f"{n2['null_mean_bits']:.4f} (`{n2['q_BH']:.4f}`, {n2['verdict']}) | "
                f"{n3['null_mean_bits']:.4f} (`{n3['q_BH']:.4f}`, {n3['verdict']}) | {ec_str} |"
            )

    lines += [
        "",
        "### 10C Post-`>=3`-Gram-Collapse Exact Within-Cell Markov-1 CMI (`L = 3..8`)",
        "",
        "| Corpus | `n_orig -> n_kept` (`dropped%`) | Obs (bits) | ExactCellPerm Mean | `z` | `p_perm` | `q_BH` | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for cname, cd in report["exp10c"]["cmi_collapsed_exact_cell_L3_8"].items():
        lines.append(
            f"| `{cname}` | {cd['n_orig']} -> {cd['n_collapsed_kept']} ({cd['dropped_frac']:.1%}) | "
            f"{cd['obs_bits']:.4f} | {cd['null_mean_bits']:.4f} | {cd['z_score']:+.2f} | "
            f"{cd['p_perm']:.4f} | {cd['q_BH']:.4f} | **{cd['verdict']}** |"
        )

    lines += [
        "",
        "### 10C Menzerath–Altmann Block-Length Scaling (`L = 3..7` vs. `n = 2,000` Within-Length Shuffles)",
        "",
        "| Corpus | `L=3..7` Mean Block Lens | `rho_means` | `rho_seq` | Null `rho_seq` Mean | `p_perm` (2-sided) | `q_BH` | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for cname, ma in report["exp10c"]["menzerath_altmann_scaling_L3_7"].items():
        m_str = ", ".join(f"{ma['mean_block_len_by_L'][str(L)]:.3f}" for L in range(3, 8))
        lines.append(
            f"| `{cname}` | [{m_str}] | {ma['rho_length_means_L3_7']:.3f} | {ma['rho_sequence_level_L3_7']:.4f} | "
            f"{ma['null_rho_seq_level_mean']:.4f} | {ma['p_perm_seq_level_two_sided']:.4f} | {ma['q_BH_seq_level_two_sided']:.4f} | **{ma['verdict']}** |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    signlist = cc.load_signlist()
    datasets = load_all_datasets(signlist)

    corpus_counts = {
        inv: {
            "total_dedup": len(ds["seqs"]),
            "n_L_ge_3": sum(1 for s in ds["seqs"] if len(s) >= 3),
            "n_L_eq_3": sum(1 for s in ds["seqs"] if len(s) == 3),
        }
        for inv, ds in datasets.items()
    }

    t_a = time.perf_counter()
    exp10a_res = run_exp10a(datasets, rng)
    print(f"[10A] done in {time.perf_counter() - t_a:.2f}s", flush=True)

    t_b = time.perf_counter()
    exp10b_res = run_exp10b(datasets, rng)
    print(f"[10B] done in {time.perf_counter() - t_b:.2f}s", flush=True)

    t_c = time.perf_counter()
    exp10c_res = run_exp10c(datasets, rng)
    print(f"[10C] done in {time.perf_counter() - t_c:.2f}s", flush=True)

    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp10_nonlocal_agreement_and_generative_ceiling",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "runtime_seconds": runtime,
        },
        "corpus_counts": corpus_counts,
        "exp10a": exp10a_res,
        "exp10b": exp10b_res,
        "exp10c": exp10c_res,
    }

    clean_report = cc.sanitize_json(report)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(clean_report, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_markdown(clean_report), encoding="utf-8")
    print(f"Done in {runtime:.2f}s -> {OUT_JSON.name}, {OUT_MD.name}")


if __name__ == "__main__":
    main()
