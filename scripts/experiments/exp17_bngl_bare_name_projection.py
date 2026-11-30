#!/usr/bin/env python3
"""
Experiment 17: Stoneware Bangle (BNGL) Bare-Name Projection Into SEAL:S & SEAL:R (Phase 8)

Tests whether BNGL inscriptions (47/51 shared vocab with SEAL:S, 0/17 740-final in
Mohenjo-daro) project systematically onto internal personal/entity slots inside
SEAL:S and SEAL:R and whether SEAL:S wraps BNGL cores inside [Prefix]? + Core + [740/Top5].

Runs across Raw_ICIT, HYB, and HYB2 with frequency-matched stratified sign-set
permutations (n_perm = 2,000, BH-FDR q_BH <= 0.01, TOL = 1e-12).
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
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

SEED = 20261717
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12

OUT_JSON = ROOT / "reports" / "exp17_bngl_bare_name_projection.json"
OUT_MD = ROOT / "reports" / "exp17_bngl_bare_name_projection.md"

POS_METRICS = [
    "pos_0_initial",
    "medial_strict",
    "pos_minus2_penultimate",
    "imm_before_740",
    "pos_minus1_final",
    "mean_rel_pos",
]


def p_perm_two_sided_safe(obs: float, arr: np.ndarray) -> tuple[float, float, str]:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - mu) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_val = float((int(np.sum(np.abs(arr - mu) >= abs(obs - mu) - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - mu) / sd) if sd > TOL else 0.0
    return p_val, z, "OK"


def p_perm_ge_safe(obs: float, arr: np.ndarray) -> tuple[float, float, str]:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - mu) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_val = float((int(np.sum(arr >= obs - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - mu) / sd) if sd > TOL else 0.0
    return p_val, z, "OK"


def compute_sign_pos_profiles(recs_ge2: list[dict[str, Any]], jar_tok: str) -> dict[str, dict[str, float]]:
    """Compute exact positional counts and rates per sign type in a dedup L>=2 corpus."""
    acc: dict[str, dict[str, float]] = collections.defaultdict(
        lambda: {
            "tok_cnt": 0.0,
            "pos_0_initial": 0.0,
            "medial_strict": 0.0,
            "medial_denom": 0.0,
            "pos_minus2_penultimate": 0.0,
            "imm_before_740": 0.0,
            "imm_before_740_denom": 0.0,
            "pos_minus1_final": 0.0,
            "rel_pos_sum": 0.0,
        }
    )
    for r in recs_ge2:
        seq = r["seq"]
        L = len(seq)
        for i, tok in enumerate(seq):
            d = acc[tok]
            d["tok_cnt"] += 1.0
            if i == 0:
                d["pos_0_initial"] += 1.0
            if L >= 3 and 1 <= i <= L - 2:
                d["medial_strict"] += 1.0
            if i == L - 2:
                d["pos_minus2_penultimate"] += 1.0
            if i < L - 1:
                d["imm_before_740_denom"] += 1.0
                if seq[i + 1] == jar_tok:
                    d["imm_before_740"] += 1.0
            if i == L - 1:
                d["pos_minus1_final"] += 1.0
            d["rel_pos_sum"] += float(i) / float(L - 1)

    profiles: dict[str, dict[str, float]] = {}
    for tok, d in acc.items():
        n = d["tok_cnt"]
        profiles[tok] = {
            "tok_cnt": n,
            "pos_0_initial": d["pos_0_initial"] / n,
            "medial_strict": d["medial_strict"] / n,
            "pos_minus2_penultimate": d["pos_minus2_penultimate"] / n,
            "imm_before_740": d["imm_before_740"] / n,
            "pos_minus1_final": d["pos_minus1_final"] / n,
            "mean_rel_pos": d["rel_pos_sum"] / n,
            "raw_pos_0": d["pos_0_initial"],
            "raw_medial_strict": d["medial_strict"],
            "raw_pos_minus2": d["pos_minus2_penultimate"],
            "raw_imm_before_740": d["imm_before_740"],
            "raw_pos_minus1": d["pos_minus1_final"],
            "raw_rel_pos_sum": d["rel_pos_sum"],
        }
    return profiles


def freq_bin(cnt: float) -> int:
    c = int(cnt)
    if c <= 1:
        return 0
    if c <= 3:
        return 1
    if c <= 7:
        return 2
    if c <= 15:
        return 3
    if c <= 31:
        return 4
    if c <= 63:
        return 5
    if c <= 127:
        return 6
    return 7


def build_stratified_bins(
    profiles: dict[str, dict[str, float]],
    target_set: set[str],
) -> list[tuple[int, list[str]]]:
    """Group corpus sign types into frequency bins, merging bins that lack non-target controls."""
    bin_map: dict[int, list[str]] = collections.defaultdict(list)
    for tok, pr in profiles.items():
        bin_map[freq_bin(pr["tok_cnt"])].append(tok)

    ordered_bins = sorted(bin_map.keys())
    # Merge downward/adjacent any bin where all members are in target_set (no controls)
    merged: list[list[str]] = [sorted(bin_map[b]) for b in ordered_bins]
    i = len(merged) - 1
    while i >= 0 and len(merged) > 1:
        toks = merged[i]
        n_tgt = sum(1 for t in toks if t in target_set)
        if n_tgt > 0 and n_tgt == len(toks):
            if i > 0:
                merged[i - 1].extend(toks)
                merged.pop(i)
            else:
                merged[1].extend(toks)
                merged.pop(0)
        i -= 1

    # Also drop empty-target bins? Keep only bins with >= 1 target sign
    out: list[tuple[int, list[str]]] = []
    for toks in merged:
        k = sum(1 for t in toks if t in target_set)
        if k > 0:
            out.append((k, toks))
    return out


def eval_signset_projection(
    profiles: dict[str, dict[str, float]],
    target_tokens: set[str],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    target_in_corpus = sorted(t for t in target_tokens if t in profiles)
    if len(target_in_corpus) < 3:
        return {"n_target_types": len(target_in_corpus), "status": "UNDERPOWERED", "type_weighted": [], "token_weighted": []}

    tset = set(target_in_corpus)
    bins = build_stratified_bins(profiles, tset)

    # Pre-build arrays per bin for fast sampling
    vocab_list = sorted(profiles.keys())
    tok2idx = {t: i for i, t in enumerate(vocab_list)}
    n_v = len(vocab_list)

    mat_rates = np.zeros((n_v, len(POS_METRICS)), dtype=np.float64)
    mat_raw = np.zeros((n_v, len(POS_METRICS) + 1), dtype=np.float64)  # last col = tok_cnt
    for i, t in enumerate(vocab_list):
        pr = profiles[t]
        for j, m in enumerate(POS_METRICS):
            mat_rates[i, j] = pr[m]
        mat_raw[i, 0] = pr["raw_pos_0"]
        mat_raw[i, 1] = pr["raw_medial_strict"]
        mat_raw[i, 2] = pr["raw_pos_minus2"]
        mat_raw[i, 3] = pr["raw_imm_before_740"]
        mat_raw[i, 4] = pr["raw_pos_minus1"]
        mat_raw[i, 5] = pr["raw_rel_pos_sum"]
        mat_raw[i, 6] = pr["tok_cnt"]

    tgt_idx = np.array([tok2idx[t] for t in target_in_corpus], dtype=np.int32)
    obs_type = np.mean(mat_rates[tgt_idx], axis=0)
    obs_raw_sum = np.sum(mat_raw[tgt_idx], axis=0)
    obs_tok = obs_raw_sum[:-1] / max(1.0, obs_raw_sum[-1])

    # Non-target control baseline across the SAME stratified pool (all non-target tokens in active bins)
    pool_idx_all = [tok2idx[t] for _, toks in bins for t in toks]
    non_tgt_pool = [i for i in pool_idx_all if vocab_list[i] not in tset]
    ctrl_type = np.mean(mat_rates[non_tgt_pool], axis=0) if non_tgt_pool else np.zeros(len(POS_METRICS))
    ctrl_raw_sum = np.sum(mat_raw[non_tgt_pool], axis=0) if non_tgt_pool else np.ones(len(POS_METRICS) + 1)
    ctrl_tok = ctrl_raw_sum[:-1] / max(1.0, ctrl_raw_sum[-1])

    null_type = np.zeros((n_perm, len(POS_METRICS)), dtype=np.float64)
    null_tok_raw = np.zeros((n_perm, len(POS_METRICS) + 1), dtype=np.float64)
    tot_k = sum(k for k, _ in bins)

    for k, toks in bins:
        b_idx = np.array([tok2idx[t] for t in toks], dtype=np.int32)
        m_len = len(b_idx)
        if k == m_len:
            null_type += np.sum(mat_rates[b_idx], axis=0)
            null_tok_raw += np.sum(mat_raw[b_idx], axis=0)
        else:
            rand_keys = rng.random((n_perm, m_len))
            sel = b_idx[np.argpartition(rand_keys, k - 1, axis=1)[:, :k]]  # (n_perm, k)
            null_type += np.sum(mat_rates[sel], axis=1)
            null_tok_raw += np.sum(mat_raw[sel], axis=1)

    null_type /= float(tot_k)
    null_tok = null_tok_raw[:, :-1] / np.maximum(1.0, null_tok_raw[:, -1:])

    tw_rows = []
    kw_rows = []
    for j, m in enumerate(POS_METRICS):
        p1, z1, f1 = p_perm_two_sided_safe(float(obs_type[j]), null_type[:, j])
        tw_rows.append({
            "metric": m,
            "obs": float(obs_type[j]),
            "null_mean": float(np.mean(null_type[:, j])),
            "null_sd": float(np.std(null_type[:, j])),
            "non_target_pool_mean": float(ctrl_type[j]),
            "z_score": z1,
            "p_perm": p1,
            "flag": f1,
        })
        p2, z2, f2 = p_perm_two_sided_safe(float(obs_tok[j]), null_tok[:, j])
        kw_rows.append({
            "metric": m,
            "obs": float(obs_tok[j]),
            "null_mean": float(np.mean(null_tok[:, j])),
            "null_sd": float(np.std(null_tok[:, j])),
            "non_target_pool_mean": float(ctrl_tok[j]),
            "z_score": z2,
            "p_perm": p2,
            "flag": f2,
        })

    for rows in (tw_rows, kw_rows):
        qs = cc.benjamini_hochberg([r["p_perm"] for r in rows])
        for r, q in zip(rows, qs):
            r["q_BH"] = q
            r["sig"] = q <= Q_FDR

    return {
        "status": "OK",
        "n_target_types": len(target_in_corpus),
        "target_tokens_in_corpus": target_in_corpus,
        "total_target_tokens": int(obs_raw_sum[-1]),
        "n_freq_bins": len(bins),
        "bin_summary": [{"k_target": k, "pool_size": len(toks)} for k, toks in bins],
        "type_weighted": tw_rows,
        "token_weighted": kw_rows,
    }


def find_subsequence_positions(host: tuple[str, ...], sub: tuple[str, ...]) -> list[int]:
    m = len(sub)
    return [i for i in range(len(host) - m + 1) if host[i : i + m] == sub]


def eval_wrapper_anatomy(
    bngl_ded: list[dict[str, Any]],
    bngl_raw: list[dict[str, Any]],
    class_ded: dict[str, list[dict[str, Any]]],
    jar_tok: str,
    top5_s_fin: set[str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    seals_ge2 = [r for r in class_ded["SEAL:S"] if len(r["seq"]) >= 2]
    sealr_ge2 = [r for r in class_ded["SEAL:R"] if len(r["seq"]) >= 2]
    bngl_ge2 = [r for r in bngl_ded if len(r["seq"]) >= 2]
    bngl_l1 = [r for r in bngl_ded if len(r["seq"]) == 1]

    # 1. All contiguous substring hits of L>=2 BNGL inside SEAL:S, SEAL:R, TAB:I, TAB:B, TAB:C
    ge2_hits: list[dict[str, Any]] = []
    for cls in ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B", "TAB:C"]:
        for hr in class_ded[cls]:
            hseq = tuple(hr["seq"])
            for br in bngl_ge2:
                bseq = tuple(br["seq"])
                if len(hseq) < len(bseq):
                    continue
                for pos in find_subsequence_positions(hseq, bseq):
                    left_w = list(hseq[:pos])
                    right_w = list(hseq[pos + len(bseq) :])
                    ge2_hits.append({
                        "bngl_id": br["id"],
                        "bngl_seq": list(bseq),
                        "host_class": cls,
                        "host_id": hr["id"],
                        "host_site": hr["site"],
                        "host_symbol": hr["symbol"],
                        "host_seq": list(hseq),
                        "match_start": pos,
                        "is_exact_match": len(hseq) == len(bseq),
                        "is_strict_superstring": len(hseq) > len(bseq),
                        "left_wrapper": left_w,
                        "right_wrapper": right_w,
                        "has_left_wrapper": len(left_w) > 0,
                        "has_right_wrapper": len(right_w) > 0,
                        "right_starts_740": bool(right_w and right_w[0] == jar_tok),
                        "right_ends_740": bool(right_w and right_w[-1] == jar_tok),
                        "right_ends_top5": bool(right_w and right_w[-1] in top5_s_fin),
                    })

    strict_s_hits = [h for h in ge2_hits if h["host_class"] == "SEAL:S" and h["is_strict_superstring"]]
    ge2_wrap_summary = {
        "total_hits_all_classes": len(ge2_hits),
        "strict_superstrings_SEAL_S_n": len(strict_s_hits),
        "power_flag": "POWERED (n >= 15)" if len(strict_s_hits) >= 15 else "UNDERPOWERED/DESCRIPTIVE (n < 15)",
        "strict_SEAL_S_has_right_wrapper": sum(1 for h in strict_s_hits if h["has_right_wrapper"]),
        "strict_SEAL_S_right_ends_top5": sum(1 for h in strict_s_hits if h["right_ends_top5"]),
        "strict_SEAL_S_right_starts_740": sum(1 for h in strict_s_hits if h["right_starts_740"]),
        "strict_SEAL_S_has_left_wrapper": sum(1 for h in strict_s_hits if h["has_left_wrapper"]),
    }

    # 2. L=1 BNGL monograms (especially 840, 790, and all L=1 BNGL tokens excluding 740/002? report both all L=1 & non-framing L=1)
    pfx = jar_tok.split(":")[0]
    t840 = f"{pfx}:840"
    t790 = f"{pfx}:790"
    l1_tokens_all = sorted({r["seq"][0] for r in bngl_l1})
    l1_tokens_non_frame = sorted({t for t in l1_tokens_all if t not in {jar_tok, f"{pfx}:002"}})

    def scan_token_wrappers(toks: set[str], host_recs: list[dict[str, Any]]) -> dict[str, Any]:
        occ_rows = []
        for hr in host_recs:
            hseq = hr["seq"]
            L = len(hseq)
            for pos, t in enumerate(hseq):
                if t in toks:
                    lw = list(hseq[:pos])
                    rw = list(hseq[pos + 1 :])
                    occ_rows.append({
                        "tok": t,
                        "host_id": hr["id"],
                        "host_site": hr["site"],
                        "host_symbol": hr["symbol"],
                        "host_seq": list(hseq),
                        "pos": pos,
                        "left_wrapper": lw,
                        "right_wrapper": rw,
                        "has_left_wrapper": len(lw) > 0,
                        "has_right_wrapper": len(rw) > 0,
                        "wrapped_both_sides": len(lw) > 0 and len(rw) > 0,
                        "right_starts_740": bool(rw and rw[0] == jar_tok),
                        "right_ends_740": bool(rw and rw[-1] == jar_tok),
                        "right_ends_top5": bool(rw and rw[-1] in top5_s_fin),
                        "imm_before_top5": bool(pos + 1 < L and hseq[pos + 1] in top5_s_fin),
                    })
        n = len(occ_rows)
        return {
            "n_occurrences": n,
            "rates": {
                "has_left_wrapper": float(np.mean([o["has_left_wrapper"] for o in occ_rows])) if n else 0.0,
                "has_right_wrapper": float(np.mean([o["has_right_wrapper"] for o in occ_rows])) if n else 0.0,
                "wrapped_both_sides": float(np.mean([o["wrapped_both_sides"] for o in occ_rows])) if n else 0.0,
                "right_starts_740": float(np.mean([o["right_starts_740"] for o in occ_rows])) if n else 0.0,
                "right_ends_740": float(np.mean([o["right_ends_740"] for o in occ_rows])) if n else 0.0,
                "right_ends_top5": float(np.mean([o["right_ends_top5"] for o in occ_rows])) if n else 0.0,
                "imm_before_top5": float(np.mean([o["imm_before_top5"] for o in occ_rows])) if n else 0.0,
            },
            "examples": occ_rows[:12],
        }

    # Frequency-matched occurrence permutation benchmark inside SEAL:S for L=1 target tokens
    # Precompute all token-positions in SEAL:S
    seal_s_occs_by_tok: dict[str, list[dict[str, float]]] = collections.defaultdict(list)
    for hr in seals_ge2:
        hseq = hr["seq"]
        L = len(hseq)
        for pos, t in enumerate(hseq):
            rw = hseq[pos + 1 :]
            lw = hseq[:pos]
            seal_s_occs_by_tok[t].append({
                "has_left_wrapper": float(len(lw) > 0),
                "has_right_wrapper": float(len(rw) > 0),
                "wrapped_both_sides": float(len(lw) > 0 and len(rw) > 0),
                "right_starts_740": float(bool(rw and rw[0] == jar_tok)),
                "right_ends_740": float(bool(rw and rw[-1] == jar_tok)),
                "right_ends_top5": float(bool(rw and rw[-1] in top5_s_fin)),
            })

    wrap_metrics = ["has_left_wrapper", "has_right_wrapper", "wrapped_both_sides", "right_starts_740", "right_ends_740", "right_ends_top5"]

    def benchmark_l1_wrappers_in_seals(label: str, toks: set[str]) -> dict[str, Any]:
        active = sorted(t for t in toks if t in seal_s_occs_by_tok)
        obs_occs = [o for t in active for o in seal_s_occs_by_tok[t]]
        if not obs_occs:
            return {"label": label, "n_occ": 0, "tests": []}
        # Pool all occurrences of frequency-matched control tokens (within +/- 50% freq, or same log2 bin)
        obs_bins = collections.Counter(freq_bin(len(seal_s_occs_by_tok[t])) for t in active)
        pool_by_bin: dict[int, list[dict[str, float]]] = collections.defaultdict(list)
        for t, olist in seal_s_occs_by_tok.items():
            if t not in active:
                pool_by_bin[freq_bin(len(olist))].extend(olist)

        # Draw occurrence-level stratified samples matching exact token count per bin
        n_obs = len(obs_occs)
        strata_draws = []
        for t in active:
            b = freq_bin(len(seal_s_occs_by_tok[t]))
            k = len(seal_s_occs_by_tok[t])
            pool = pool_by_bin.get(b, [])
            if len(pool) < k:
                # Fallback to all non-target occurrences
                pool = [o for tt, ol in seal_s_occs_by_tok.items() if tt not in active for o in ol]
            arr = np.array([[o[m] for m in wrap_metrics] for o in pool], dtype=np.float64)
            strata_draws.append((k, arr))

        null_means = np.zeros((N_PERM, len(wrap_metrics)), dtype=np.float64)
        for k, arr in strata_draws:
            m_len = len(arr)
            rand_keys = rng.random((N_PERM, m_len))
            sel = np.argpartition(rand_keys, k - 1, axis=1)[:, :k]
            null_means += np.sum(arr[sel], axis=1)
        null_means /= float(n_obs)

        obs_vec = np.mean([[o[m] for m in wrap_metrics] for o in obs_occs], axis=0)
        tests = []
        for j, m in enumerate(wrap_metrics):
            p_v, z_v, flg = p_perm_two_sided_safe(float(obs_vec[j]), null_means[:, j])
            tests.append({
                "metric": m,
                "obs": float(obs_vec[j]),
                "null_mean": float(np.mean(null_means[:, j])),
                "null_sd": float(np.std(null_means[:, j])),
                "z_score": z_v,
                "p_perm": p_v,
                "flag": flg,
            })
        qs = cc.benjamini_hochberg([x["p_perm"] for x in tests])
        for x, q in zip(tests, qs):
            x["q_BH"] = q
            x["sig"] = q <= Q_FDR
        return {"label": label, "tokens": active, "n_occ": n_obs, "tests": tests}

    l1_scans = {
        "ICIT_840_in_SEAL_S": scan_token_wrappers({t840}, seals_ge2),
        "ICIT_790_in_SEAL_S": scan_token_wrappers({t790}, seals_ge2),
        "BNGL_L1_all_in_SEAL_S": scan_token_wrappers(set(l1_tokens_all), seals_ge2),
        "BNGL_L1_nonframe_in_SEAL_S": scan_token_wrappers(set(l1_tokens_non_frame), seals_ge2),
        "ICIT_840_in_SEAL_R": scan_token_wrappers({t840}, sealr_ge2),
        "ICIT_790_in_SEAL_R": scan_token_wrappers({t790}, sealr_ge2),
    }
    l1_benchmarks = {
        "ICIT_840_vs_freq_matched_SEAL_S": benchmark_l1_wrappers_in_seals("840", {t840}),
        "ICIT_790_vs_freq_matched_SEAL_S": benchmark_l1_wrappers_in_seals("790", {t790}),
        "BNGL_L1_nonframe_vs_freq_matched_SEAL_S": benchmark_l1_wrappers_in_seals("L1_nonframe", set(l1_tokens_non_frame)),
        "BNGL_L1_all_vs_freq_matched_SEAL_S": benchmark_l1_wrappers_in_seals("L1_all", set(l1_tokens_all)),
    }

    # 3. 31-row cross-register monogram overlap
    all_regs = ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B", "TAB:C", "POT:T:g", "POT:T:s", "TAG", "BEAD", "MISC"]
    raw_bngl_by_seq: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for br in bngl_raw:
        raw_bngl_by_seq[tuple(br["seq"])].append(br)

    exact_by_reg: dict[str, set[tuple[str, ...]]] = {
        c: {tuple(r["seq"]) for r in class_ded[c]} for c in all_regs
    }

    inventory_31 = []
    for br in sorted(bngl_ded, key=lambda x: (-len(x["seq"]), -len(raw_bngl_by_seq[tuple(x["seq"])]), tuple(x["seq"]))):
        bseq = tuple(br["seq"])
        occs = raw_bngl_by_seq[bseq]
        exact_matches = [c for c in all_regs if bseq in exact_by_reg[c]]
        substr_matches: dict[str, int] = {}
        if len(bseq) >= 2:
            for c in all_regs:
                cnt_sub = sum(1 for hr in class_ded[c] if len(hr["seq"]) > len(bseq) and find_subsequence_positions(tuple(hr["seq"]), bseq))
                if cnt_sub > 0:
                    substr_matches[c] = cnt_sub
        inventory_31.append({
            "bngl_id": br["id"],
            "seq": list(bseq),
            "L": len(bseq),
            "raw_count": len(occs),
            "sites": dict(collections.Counter(o["site"] for o in occs)),
            "exact_matches": exact_matches,
            "strict_superstring_counts": substr_matches,
        })

    return {
        "Lge2_substring_hits": ge2_hits,
        "Lge2_wrapper_summary": ge2_wrap_summary,
        "L1_wrapper_scans": l1_scans,
        "L1_wrapper_benchmarks_in_SEAL_S": l1_benchmarks,
        "cross_register_inventory_31": inventory_31,
    }


def run_for_inventory(inventory: str, sl: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    dom = cc.load_icit_clean(sl, inventory, exclude_nonlinear=True)["faces_domestic_linear"]
    pfx = cc.inventory_prefix(inventory)
    jar_tok = cc.get_sign_sets(inventory)["jar"]
    stroke_002 = f"{pfx}002"

    bngl_raw = [r for r in dom if r["artifact_class"] == "BNGL"]
    bngl_ded = cc.dedup_records_global(bngl_raw)

    class_ded: dict[str, list[dict[str, Any]]] = {}
    for cls in ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B", "TAB:C", "TAG", "BEAD", "MISC"]:
        class_ded[cls] = cc.dedup_records_global([r for r in dom if r["artifact_class"] == cls])
    class_ded["POT:T:g"] = cc.dedup_records_global([r for r in dom if r["artifact_class"] == "POT" and r["raw_type"] == "POT:T:g"])
    class_ded["POT:T:s"] = cc.dedup_records_global([r for r in dom if r["artifact_class"] == "POT" and r["raw_type"] == "POT:T:s"])

    seals_ge2 = [r for r in class_ded["SEAL:S"] if len(r["seq"]) >= 2]
    sealr_ge2 = [r for r in class_ded["SEAL:R"] if len(r["seq"]) >= 2]
    top5_s_fin = {s for s, _ in collections.Counter(r["seq"][-1] for r in seals_ge2).most_common(5)}

    prof_s = compute_sign_pos_profiles(seals_ge2, jar_tok)
    prof_r = compute_sign_pos_profiles(sealr_ge2, jar_tok)

    bngl_all_types = {t for r in bngl_ded for t in r["seq"]}
    tok_raw_bngl_cnt = collections.Counter(t for r in bngl_raw for t in r["seq"])
    repeated_bngl_toks = {t for r in bngl_ded if sum(1 for o in bngl_raw if tuple(o["seq"]) == tuple(r["seq"])) >= 2 for t in r["seq"]}
    bngl_multi_core = {t for t, c in tok_raw_bngl_cnt.items() if c >= 2} | repeated_bngl_toks
    bngl_no_frame = bngl_all_types - {jar_tok, stroke_002}

    proj_17a = {
        "SEAL_S": {
            "BNGL_ALL_SHARED": eval_signset_projection(prof_s, bngl_all_types, rng),
            "BNGL_MULTI_OR_CORE": eval_signset_projection(prof_s, bngl_multi_core, rng),
            "BNGL_NO_FRAMING": eval_signset_projection(prof_s, bngl_no_frame, rng),
        },
        "SEAL_R": {
            "BNGL_ALL_SHARED": eval_signset_projection(prof_r, bngl_all_types, rng),
            "BNGL_MULTI_OR_CORE": eval_signset_projection(prof_r, bngl_multi_core, rng),
            "BNGL_NO_FRAMING": eval_signset_projection(prof_r, bngl_no_frame, rng),
        },
    }

    key_codes = ["840", "790", "511", "130", "920", "631", "405", "798", "175", "090", "595", "705", "326", "252", "268", "360", "741", "290"]
    key_profiles = {}
    for code in key_codes:
        tok = f"{pfx}{code}"
        key_profiles[tok] = {
            "bngl_raw_freq": int(tok_raw_bngl_cnt.get(tok, 0)),
            "in_SEAL_S": prof_s.get(tok),
            "in_SEAL_R": prof_r.get(tok),
        }

    wrap_17bc = eval_wrapper_anatomy(bngl_ded, bngl_raw, class_ded, jar_tok, top5_s_fin, rng)

    return {
        "n_SEAL_S_ge2": len(seals_ge2),
        "n_SEAL_R_ge2": len(sealr_ge2),
        "n_BNGL_dedup": len(bngl_ded),
        "n_BNGL_types": len(bngl_all_types),
        "top5_S_final": sorted(top5_s_fin),
        "exp17A_positional_projection": proj_17a,
        "key_bngl_sign_profiles": key_profiles,
        "exp17BC_wrapper_and_overlap": wrap_17bc,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()

    res = {inv: run_for_inventory(inv, sl, rng) for inv in ["Raw_ICIT", "HYB", "HYB2"]}
    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp17_bngl_bare_name_projection",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "tie_tolerance": TOL,
            "runtime_seconds": runtime,
        },
        "inventories": res,
    }
    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Exp 17 completed in {runtime:.2f}s -> {OUT_MD}", flush=True)


def render_md(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    r = rep["inventories"]["Raw_ICIT"]
    lines = [
        "# Experiment 17: Stoneware Bangle (`BNGL`) Bare-Name Projection Into `SEAL:S` & `SEAL:R`",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}` | **Runtime:** `{m['runtime_seconds']:.2f} s`",
        f"- **Corpus Sizes (`Raw_ICIT`):** `SEAL:S (L>=2) = {r['n_SEAL_S_ge2']}`, `SEAL:R (L>=2) = {r['n_SEAL_R_ge2']}`, `BNGL dedup = {r['n_BNGL_dedup']}` (`{r['n_BNGL_types']}` sign types).",
        "",
        "## 1. Frequency-Matched Positional Slot Projection (`17A`, `Raw_ICIT`)",
        "",
    ]
    for seal_cls in ["SEAL_S", "SEAL_R"]:
        for set_name, blk in r["exp17A_positional_projection"][seal_cls].items():
            lines.append(f"### `{seal_cls}` — `{set_name}` (`n_types = {blk['n_target_types']}`, `n_tokens = {blk.get('total_target_tokens', 0)}`)")
            if blk["status"] != "OK":
                lines.append(f"- Status: `{blk['status']}`\n")
                continue
            lines.append("| Metric | Type-Wt Obs | Type-Wt Null | `z_type` | `q_type` | Token-Wt Obs | Token-Wt Null | `z_tok` | `q_tok` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for tw, kw in zip(blk["type_weighted"], blk["token_weighted"]):
                st = " **SIG**" if tw["sig"] else ""
                sk = " **SIG**" if kw["sig"] else ""
                lines.append(
                    f"| `{tw['metric']}` | {tw['obs']:.4f} | {tw['null_mean']:.4f} | {tw['z_score']:+.2f} | {tw['q_BH']:.4f}{st} | "
                    f"{kw['obs']:.4f} | {kw['null_mean']:.4f} | {kw['z_score']:+.2f} | {kw['q_BH']:.4f}{sk} |"
                )
            lines.append("")

    w = r["exp17BC_wrapper_and_overlap"]
    ws = w["Lge2_wrapper_summary"]
    lines.extend([
        "## 2. Exact Substring & Emblem Wrapper Anatomy (`17B`)",
        "",
        f"- **`L >= 2` `BNGL` Substring Hits Across Registers:** `{ws['total_hits_all_classes']}` total | **`SEAL:S` strict superstrings:** `{ws['strict_superstrings_SEAL_S_n']}` (`{ws['power_flag']}`)",
        f"  - Strict `SEAL:S` superstrings with `right_wrapper`: `{ws['strict_SEAL_S_has_right_wrapper']}/{ws['strict_superstrings_SEAL_S_n']}`, `right_ends_top5`: `{ws['strict_SEAL_S_right_ends_top5']}/{ws['strict_superstrings_SEAL_S_n']}`, `right_starts_740`: `{ws['strict_SEAL_S_right_starts_740']}/{ws['strict_superstrings_SEAL_S_n']}`, `has_left_wrapper`: `{ws['strict_SEAL_S_has_left_wrapper']}/{ws['strict_superstrings_SEAL_S_n']}`",
        "",
        "| `BNGL` Substring | Host Class | Host ID (`Site`, `Symbol`) | Full Host Sequence | Left Wrapper | Right Wrapper |",
        "|---|---|---|---|---|---|",
    ])
    for h in w["Lge2_substring_hits"]:
        lines.append(
            f"| `{' '.join(h['bngl_seq'])}` | `{h['host_class']}` | `{h['host_id']}` ({h['host_site']}, `{h['host_symbol']}`) | `{' '.join(h['host_seq'])}` | `{' '.join(h['left_wrapper']) or '-'}` | `{' '.join(h['right_wrapper']) or '-'}` |"
        )

    lines.extend(["", "### `L = 1` `BNGL` Monogram Wrapper Benchmark Inside `SEAL:S` (vs Frequency-Matched Controls)", ""])
    for bname, bblk in w["L1_wrapper_benchmarks_in_SEAL_S"].items():
        lines.append(f"#### `{bname}` (`n_occ = {bblk['n_occ']}`, tokens=`{bblk.get('tokens', [])}`)")
        if not bblk["tests"]:
            continue
        lines.append("| Wrapper Metric | Obs | Null Mean | `z` | `p_perm` | `q_BH` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for t in bblk["tests"]:
            sig = " **SIG**" if t["sig"] else ""
            lines.append(f"| `{t['metric']}` | {t['obs']:.4f} | {t['null_mean']:.4f} | {t['z_score']:+.2f} | {t['p_perm']:.4f} | {t['q_BH']:.4f}{sig} |")
        lines.append("")

    lines.extend(["## 3. Full `31`-Row Cross-Register `BNGL` Overlap Inventory (`17C`)", ""])
    lines.append("| `BNGL` ID | `L` | Raw | Sequence | Exact Matches | Strict Superstrings (`L>=2`) |")
    lines.append("|---|---:|---:|---|---|---|")
    for row in w["cross_register_inventory_31"]:
        lines.append(
            f"| `{row['bngl_id']}` | {row['L']} | {row['raw_count']} | `{' '.join(row['seq'])}` | `{row['exact_matches']}` | `{row['strict_superstring_counts']}` |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
