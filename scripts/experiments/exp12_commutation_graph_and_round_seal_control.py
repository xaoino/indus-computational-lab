"""Experiment 12: Minimal-Pair / Frame Commutation Graph Topology & Rule-2-Compliant
Geometry-Controlled Gulf Circular Seal Test.

Mandatory Protocol (GEMINI.md Rules 1-5):
- Zero prose decipherment: never propose phonetic readings, etymologies, or translations.
  Ignore `sanskrit` and `translation` columns in CSVs.
- Strict catalog prefix isolation (`ICIT:`, `HYB:`, `HYB2:`, `M77:`, `Parpola:`).
- Import `scripts/corpus_clean.py` (`cc`) for all corpus loading, mapping, global dedup,
  LM scoring, and BH-FDR utilities.
- Fixed seed = 20261312, n_perm = 2,000, BH-FDR threshold q_BH <= 0.01.
- Honest reporting of FALSIFIED / NULL, CONFOUNDED, or UNDERPOWERED outcomes.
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
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import corpus_clean as cc  # noqa: E402

SEED = 20261312
N_PERM = 2000
Q_FDR = 0.01

OUT_JSON = ROOT / "reports" / "exp12_commutation_graph_and_round_seal_control.json"
OUT_MD = ROOT / "reports" / "exp12_commutation_graph_and_round_seal_control.md"

INVENTORIES_12A = ["Raw_ICIT", "HYB", "HYB2"]
INVENTORIES_12B = ["Raw_ICIT", "HYB", "HYB2"]
M77_EXT_CIRCULAR_IDS = {"9801.0", "9832.0", "9846.0", "9852.0", "9901.0", "9902.0"}
M77_EXT_SQUARE_IDS = {"9822.0", "9851.0"}


# ---------------------------------------------------------------------------
# Shared Graph Topology & Modularity Helpers (Vectorized NumPy)
# ---------------------------------------------------------------------------

def _transitivity_and_clustering(A: np.ndarray) -> tuple[float, float, float]:
    """Compute global triangle transitivity T, active-node mean clustering C, and fixed-N mean C."""
    n = A.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0
    deg = A.sum(axis=1)
    active = deg > 0.0
    n_act = int(np.sum(active))
    if n_act < 3:
        return 0.0, 0.0, 0.0
    A_act = A[np.ix_(active, active)]
    deg_act = deg[active]
    triad_vec = deg_act * (deg_act - 1.0)
    triads = 0.5 * float(np.sum(triad_vec))
    if triads <= 0.0:
        return 0.0, 0.0, 0.0
    A2 = A_act @ A_act
    twice_tris_per_node = np.sum(A2 * A_act, axis=1)
    T = float(0.5 * np.sum(twice_tris_per_node) / triads)
    local_c = np.zeros(n_act, dtype=np.float64)
    mask_ge2 = triad_vec > 0.0
    local_c[mask_ge2] = twice_tris_per_node[mask_ge2] / triad_vec[mask_ge2]
    c_active = float(np.mean(local_c))
    c_all = float(np.sum(local_c) / n)
    return T, c_active, c_all


def _modularity(W: np.ndarray, labels: np.ndarray, n_comm: int) -> float:
    """Compute Newman-Girvan modularity Q for symmetric matrix W (binary or weighted)."""
    k = W.sum(axis=1)
    two_m = float(np.sum(k))
    if two_m <= 0.0:
        return 0.0
    act = k > 0.0
    W_act = W[np.ix_(act, act)]
    k_act = k[act]
    lab_act = labels[act]
    q = 0.0
    for c in range(n_comm):
        mask = lab_act == c
        if not np.any(mask):
            continue
        e_cc2 = float(np.sum(W_act[np.ix_(mask, mask)]))
        k_c = float(np.sum(k_act[mask]))
        q += (e_cc2 / two_m) - (k_c / two_m) ** 2
    return float(q)


def _largest_connected_component_indices(A: np.ndarray) -> list[int]:
    """Return indices of the largest connected component in binary undirected matrix A."""
    n = A.shape[0]
    if n == 0:
        return []
    seen = [False] * n
    best: list[int] = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(A[u] > 0):
                vi = int(v)
                if not seen[vi]:
                    seen[vi] = True
                    stack.append(vi)
        if len(comp) > len(best):
            best = comp
    return best


def compute_graph_metrics(
    A: np.ndarray,
    fish_idx: np.ndarray,
    nf_idx: np.ndarray,
    rest_idx: np.ndarray,
    W_weighted: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute full + Fish/NonFish-13 topology, edge densities, and modularities."""
    T_full, C_full, C_full_all = _transitivity_and_clustering(A)

    fnf_idx = np.concatenate([fish_idx, nf_idx])
    A_fnf = A[np.ix_(fnf_idx, fnf_idx)]
    T_fnf, C_fnf, C_fnf_all = _transitivity_and_clustering(A_fnf)

    n_f = len(fish_idx)
    n_nf = len(nf_idx)
    e_ff = 0.5 * float(np.sum(A[np.ix_(fish_idx, fish_idx)])) if n_f >= 2 else 0.0
    e_nn = 0.5 * float(np.sum(A[np.ix_(nf_idx, nf_idx)])) if n_nf >= 2 else 0.0
    e_fn = float(np.sum(A[np.ix_(fish_idx, nf_idx)])) if (n_f >= 1 and n_nf >= 1) else 0.0

    den_ff = e_ff / (n_f * (n_f - 1) / 2.0) if n_f >= 2 else 0.0
    den_nn = e_nn / (n_nf * (n_nf - 1) / 2.0) if n_nf >= 2 else 0.0
    den_fn = e_fn / (n_f * n_nf) if (n_f >= 1 and n_nf >= 1) else 0.0

    # Modularities: 3-way (Fish=0, NonFish=1, Rest=2) and 2-way slot vs rest
    n = A.shape[0]
    labels_3 = np.full(n, 2, dtype=np.int32)
    labels_3[fish_idx] = 0
    labels_3[nf_idx] = 1
    Q_3way = _modularity(A, labels_3, 3)

    labels_slot = np.ones(n, dtype=np.int32)
    labels_slot[fish_idx] = 0
    labels_slot[nf_idx] = 0
    Q_slot_vs_rest = _modularity(A, labels_slot, 2)

    # 2-way modularity (Fish vs NonFish-13) on induced non-isolated subgraph & on GCC
    deg_fnf = A_fnf.sum(axis=1)
    active_fnf = deg_fnf > 0
    labels_fnf = np.concatenate([
        np.zeros(n_f, dtype=np.int32),
        np.ones(n_nf, dtype=np.int32),
    ])
    if np.any(active_fnf):
        Q_2way_fnf = _modularity(A_fnf[np.ix_(active_fnf, active_fnf)], labels_fnf[active_fnf], 2)
    else:
        Q_2way_fnf = 0.0

    gcc = _largest_connected_component_indices(A_fnf)
    if len(gcc) >= 2:
        gcc_arr = np.array(gcc, dtype=np.int32)
        Q_2way_fnf_gcc = _modularity(A_fnf[np.ix_(gcc_arr, gcc_arr)], labels_fnf[gcc_arr], 2)
    else:
        Q_2way_fnf_gcc = 0.0

    out = {
        "n_active_nodes": float(np.sum(A.sum(axis=1) > 0)),
        "n_edges": 0.5 * float(np.sum(A)),
        "T_full": T_full,
        "C_full": C_full,
        "C_full_all_vocab": C_full_all,
        "T_fnf": T_fnf,
        "C_fnf": C_fnf,
        "C_fnf_all_vocab": C_fnf_all,
        "edges_within_fish": e_ff,
        "edges_within_nonfish": e_nn,
        "edges_cross_fish_nonfish": e_fn,
        "density_within_fish": den_ff,
        "density_within_nonfish": den_nn,
        "density_cross_fish_nonfish": den_fn,
        "Q_3way": Q_3way,
        "Q_2way_fnf": Q_2way_fnf,
        "Q_2way_fnf_gcc": Q_2way_fnf_gcc,
        "Q_slot_vs_rest": Q_slot_vs_rest,
        "fnf_gcc_size": float(len(gcc)),
    }

    if W_weighted is not None:
        w_ff = 0.5 * float(np.sum(W_weighted[np.ix_(fish_idx, fish_idx)])) if n_f >= 2 else 0.0
        w_nn = 0.5 * float(np.sum(W_weighted[np.ix_(nf_idx, nf_idx)])) if n_nf >= 2 else 0.0
        w_fn = float(np.sum(W_weighted[np.ix_(fish_idx, nf_idx)])) if (n_f >= 1 and n_nf >= 1) else 0.0
        W_fnf = W_weighted[np.ix_(fnf_idx, fnf_idx)]
        w_active_fnf = W_fnf.sum(axis=1) > 0
        out.update({
            "w_density_within_fish": w_ff / (n_f * (n_f - 1) / 2.0) if n_f >= 2 else 0.0,
            "w_density_within_nonfish": w_nn / (n_nf * (n_nf - 1) / 2.0) if n_nf >= 2 else 0.0,
            "w_density_cross_fish_nonfish": w_fn / (n_f * n_nf) if (n_f >= 1 and n_nf >= 1) else 0.0,
            "w_Q_3way": _modularity(W_weighted, labels_3, 3),
            "w_Q_2way_fnf": _modularity(W_fnf[np.ix_(w_active_fnf, w_active_fnf)], labels_fnf[w_active_fnf], 2)
            if np.any(w_active_fnf) else 0.0,
            "w_Q_slot_vs_rest": _modularity(W_weighted, labels_slot, 2),
        })
    return out


# ---------------------------------------------------------------------------
# Sub-Experiment 12A: Commutation Graph Topology
# ---------------------------------------------------------------------------

def _build_g1_bipartite(
    seqs_l3: list[tuple[str, ...]],
    fish_set: frozenset[str],
    s2i: dict[str, int],
) -> tuple[list[set[int]], int, int]:
    """Build Graph (i) Sign x Frame bipartite adjacency (deg>=2 frames first)."""
    frames_dict: dict[tuple[tuple[str, ...], tuple[str, ...]], set[int]] = collections.defaultdict(set)
    for s in seqs_l3:
        L = len(s)
        for p in range(L):
            if (p > 0 and s[p - 1] in fish_set) or (p + 1 < L and s[p + 1] in fish_set):
                continue
            frames_dict[(s[:p], s[p + 1 :])].add(s2i[s[p]])
    frames_ge2 = [us for us in frames_dict.values() if len(us) >= 2]
    frames_eq1 = [us for us in frames_dict.values() if len(us) == 1]
    all_frames = frames_ge2 + frames_eq1
    adj: list[set[int]] = [set() for _ in range(len(s2i))]
    for fi, us in enumerate(all_frames):
        for u in us:
            adj[u].add(fi)
    return adj, len(frames_ge2), len(all_frames)


def _adj_list_to_projection(
    adj: list[set[int]],
    n_signs: int,
    n_f2: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project bipartite adj (using only deg>=2 frames 0..n_f2-1) to W = B @ B.T and binary A."""
    by_f: list[list[int]] = [[] for _ in range(n_f2)]
    for u, fs in enumerate(adj):
        for f in fs:
            if f < n_f2:
                by_f[f].append(u)
    W = np.zeros((n_signs, n_signs), dtype=np.float64)
    if n_f2 == 0:
        return W, W
    B = np.zeros((n_signs, n_f2), dtype=np.float64)
    for fi, us in enumerate(by_f):
        if us:
            B[us, fi] = 1.0
    W = B @ B.T
    np.fill_diagonal(W, 0.0)
    A = (W > 0.0).astype(np.float64)
    return A, W


def _g1_adj_from_len_mats(
    by_L_mats: dict[int, np.ndarray],
    fish_mask: np.ndarray,
    n_signs: int,
) -> np.ndarray:
    """Fast vectorized Graph (i) adjacency from integer length-stratified sequence matrices."""
    A = np.zeros((n_signs, n_signs), dtype=np.float64)
    for L, mat in by_L_mats.items():
        n_rows = mat.shape[0]
        for p in range(L):
            valid = np.ones(n_rows, dtype=bool)
            if p > 0:
                valid &= ~fish_mask[mat[:, p - 1]]
            if p + 1 < L:
                valid &= ~fish_mask[mat[:, p + 1]]
            if np.sum(valid) < 2:
                continue
            sub = mat[valid]
            u_col = sub[:, p]
            cols = [i for i in range(L) if i != p]
            fmat = np.ascontiguousarray(sub[:, cols], dtype=np.uint16)
            keys = fmat.view(f"S{2 * (L - 1)}").ravel()
            order = np.argsort(keys)
            ks = keys[order]
            us = u_col[order]
            diff = np.flatnonzero(ks[1:] != ks[:-1]) + 1
            starts = np.concatenate(([0], diff))
            ends = np.concatenate((diff, [len(ks)]))
            for a_idx, b_idx in zip(starts, ends):
                if b_idx - a_idx >= 2:
                    grp = np.unique(us[a_idx:b_idx])
                    if grp.size >= 2:
                        A[np.ix_(grp, grp)] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def _build_g2_bipartite(
    seqs_l2: list[tuple[str, ...]],
    fish_set: frozenset[str],
    v2i: dict[str, int],
) -> tuple[list[set[int]], int, int]:
    """Build Graph (ii) Sign x [L1 _ R1] bipartite adjacency (deg>=2 frames first)."""
    frames_dict: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
    for s in seqs_l2:
        L = len(s)
        for i, u in enumerate(s):
            if u not in v2i:
                continue
            l1 = s[i - 1] if i > 0 else "<START>"
            r1 = s[i + 1] if i + 1 < L else "<END>"
            if (l1 == "<START>" and r1 == "<END>") or (l1 in fish_set) or (r1 in fish_set):
                continue
            frames_dict[(l1, r1)].add(v2i[u])
    frames_ge2 = [us for us in frames_dict.values() if len(us) >= 2]
    frames_eq1 = [us for us in frames_dict.values() if len(us) == 1]
    all_frames = frames_ge2 + frames_eq1
    adj: list[set[int]] = [set() for _ in range(len(v2i))]
    for fi, us in enumerate(all_frames):
        for u in us:
            adj[u].add(fi)
    return adj, len(frames_ge2), len(all_frames)


def _g2_proj_from_len_mats(
    by_L_mats: dict[int, np.ndarray],
    fish_mask: np.ndarray,
    vocab_keep_mask: np.ndarray,
    start_id: int,
    end_id: int,
    full_to_v2i: np.ndarray,
    n_vocab: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Graph (ii) projection from integer length-stratified sequence matrices."""
    pair_codes: list[np.ndarray] = []
    for L, mat in by_L_mats.items():
        n_rows = mat.shape[0]
        for p in range(L):
            u_raw = mat[:, p]
            valid = vocab_keep_mask[u_raw]
            if p > 0:
                l_col = mat[:, p - 1].astype(np.uint64)
                valid &= ~fish_mask[mat[:, p - 1]]
            else:
                l_col = np.full(n_rows, start_id, dtype=np.uint64)
            if p + 1 < L:
                r_col = mat[:, p + 1].astype(np.uint64)
                valid &= ~fish_mask[mat[:, p + 1]]
            else:
                r_col = np.full(n_rows, end_id, dtype=np.uint64)
            if p == 0 and L == 1:
                continue
            if not np.any(valid):
                continue
            u_idx = full_to_v2i[u_raw[valid]].astype(np.uint64)
            l_v = l_col[valid]
            r_v = r_col[valid]
            f_code = (l_v << 16) | r_v
            # Encode (frame_code, u_idx) -> unique distinct incidences
            inc = (f_code << 16) | u_idx
            pair_codes.append(inc)

    if not pair_codes:
        z = np.zeros((n_vocab, n_vocab), dtype=np.float64)
        return z, z

    all_inc = np.unique(np.concatenate(pair_codes))
    f_all = all_inc >> 16
    u_all = (all_inc & 0xFFFF).astype(np.int32)

    # Keep only frames with >= 2 distinct signs
    uniq_f, f_inv, f_cnt = np.unique(f_all, return_inverse=True, return_counts=True)
    keep_f = f_cnt[f_inv] >= 2
    if not np.any(keep_f):
        z = np.zeros((n_vocab, n_vocab), dtype=np.float64)
        return z, z

    u_keep = u_all[keep_f]
    f_keep_raw = f_inv[keep_f]
    _, f_compact = np.unique(f_keep_raw, return_inverse=True)
    n_f2 = int(f_compact.max()) + 1

    B = np.zeros((n_vocab, n_f2), dtype=np.float64)
    B[u_keep, f_compact] = 1.0
    W = B @ B.T
    np.fill_diagonal(W, 0.0)
    A = (W > 0.0).astype(np.float64)
    return A, W


def _curveball_steps(
    cur: list[set[int]],
    active_sign_ids: list[int],
    n_steps: int,
    py_rng: random.Random,
) -> None:
    """Perform n_steps Curveball degree-preserving bipartite edge trades in-place."""
    n_act = len(active_sign_ids)
    if n_act < 2:
        return
    randrange = py_rng.randrange
    rand = py_rng.random
    shuffle = py_rng.shuffle
    for _ in range(n_steps):
        u = active_sign_ids[randrange(n_act)]
        v = active_sign_ids[randrange(n_act)]
        if u == v:
            continue
        nu = cur[u]
        nv = cur[v]
        if len(nu) == 1 and len(nv) == 1:
            if nu != nv and rand() < 0.5:
                cur[u], cur[v] = nv, nu
            continue
        du = nu - nv
        if not du:
            continue
        dv = nv - nu
        if not dv:
            continue
        a = len(du)
        if a == 1 and len(dv) == 1:
            if rand() < 0.5:
                x = next(iter(du))
                y = next(iter(dv))
                nu.remove(x)
                nu.add(y)
                nv.remove(y)
                nv.add(x)
        else:
            pool = list(du | dv)
            shuffle(pool)
            inter = nu & nv
            cur[u] = inter | set(pool[:a])
            cur[v] = inter | set(pool[a:])


def _permute_len_mats(
    orig_mats: dict[int, np.ndarray],
    rng: np.random.Generator,
) -> dict[int, np.ndarray]:
    """Exact without-replacement (L, pos) column permutation across length matrices."""
    out: dict[int, np.ndarray] = {}
    for L, mat in orig_mats.items():
        n_rows = mat.shape[0]
        if n_rows <= 1:
            out[L] = mat
            continue
        perm_mat = np.empty_like(mat)
        for p in range(L):
            perm_mat[:, p] = rng.permutation(mat[:, p])
        out[L] = perm_mat
    return out


def _summarize_null_comparison(
    obs: dict[str, float],
    null_draws: dict[str, list[float]],
    metric_specs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Compute p-values, z-scores, and BH-FDR across a family of graph metrics."""
    raw_ps = []
    for key, alt in metric_specs:
        arr = null_draws[key]
        if alt == "greater":
            raw_ps.append(cc.p_perm_ge(obs[key], arr))
        elif alt == "less":
            raw_ps.append(cc.p_perm_le(obs[key], arr))
        else:
            raw_ps.append(cc.p_perm_two_sided(obs[key], arr))
    q_bhs = cc.benjamini_hochberg(raw_ps)
    res: dict[str, Any] = {}
    for (key, alt), pv, qv in zip(metric_specs, raw_ps, q_bhs):
        arr = np.asarray(null_draws[key], dtype=np.float64)
        sig = bool(qv <= Q_FDR)
        res[key] = {
            "alternative": alt,
            "observed": round(float(obs[key]), 6),
            "null_mean": round(float(np.mean(arr)), 6),
            "null_sd": round(float(np.std(arr)), 6),
            "z_score": round(cc.z_score(obs[key], arr), 4),
            "p_perm": round(float(pv), 6),
            "q_bh": round(float(qv), 6),
            "significant_q01": sig,
            "verdict": "PASS" if sig else "FALSIFIED / NULL",
        }
    return res


def _extract_sheet08_commutation_export(
    inv: str,
    records_l2: list[dict[str, Any]],
    fish_set: frozenset[str],
    nf_set: frozenset[str],
) -> dict[str, Any]:
    """Extract exact minimal-pair frames and triangles connecting Fish & NonFish-13."""
    records_l3 = [r for r in records_l2 if len(r["seq"]) >= 3]
    freq_l2 = collections.Counter(t for r in records_l2 for t in r["seq"])
    vocab_10 = {t for t, c in freq_l2.items() if c >= 10}

    # Graph (i) exact minimal-pair frames (L >= 3, non-Fish adjacent)
    g1_frames: dict[tuple[tuple[str, ...], tuple[str, ...]], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records_l3:
        s = rec["seq"]
        L = len(s)
        for p in range(L):
            pref, suff = s[:p], s[p + 1 :]
            if (pref and pref[-1] in fish_set) or (suff and suff[0] in fish_set):
                continue
            g1_frames[(pref, suff)].append({
                "slot_sign": s[p],
                "id": f"ICIT:{rec['id']}",
                "site": rec["site"],
                "seq": list(s),
            })

    fnf_set = fish_set | nf_set
    cross_g1_frames = []
    g1_fnf_adj: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for (pref, suff), items in g1_frames.items():
        signs_here = {it["slot_sign"] for it in items}
        fnf_here = sorted(signs_here & fnf_set)
        if len(fnf_here) >= 2:
            for a_i in range(len(fnf_here)):
                for b_i in range(a_i + 1, len(fnf_here)):
                    ua, ub = fnf_here[a_i], fnf_here[b_i]
                    g1_fnf_adj[ua][ub].append({"prefix": list(pref), "suffix": list(suff)})
                    g1_fnf_adj[ub][ua].append({"prefix": list(pref), "suffix": list(suff)})
        if (signs_here & fish_set) and (signs_here & nf_set):
            cross_g1_frames.append({
                "prefix": list(pref),
                "suffix": list(suff),
                "n_signs": len(signs_here),
                "fish_signs": sorted(signs_here & fish_set),
                "nonfish13_signs": sorted(signs_here & nf_set),
                "other_signs": sorted(signs_here - fnf_set),
                "attested_seals": sorted(items, key=lambda x: (x["slot_sign"], x["id"])),
            })
    cross_g1_frames.sort(key=lambda x: (-len(x["fish_signs"]) - len(x["nonfish13_signs"]), -x["n_signs"], x["prefix"], x["suffix"]))

    g1_triangles = []
    nodes_g1 = sorted(g1_fnf_adj.keys())
    for i, a in enumerate(nodes_g1):
        for j in range(i + 1, len(nodes_g1)):
            b = nodes_g1[j]
            if b not in g1_fnf_adj[a]:
                continue
            for k in range(j + 1, len(nodes_g1)):
                c = nodes_g1[k]
                if c in g1_fnf_adj[a] and c in g1_fnf_adj[b]:
                    tri = [a, b, c]
                    f_cnt = sum(1 for x in tri if x in fish_set)
                    nf_cnt = sum(1 for x in tri if x in nf_set)
                    g1_triangles.append({
                        "triangle": tri,
                        "is_mixed_fish_nonfish": (f_cnt > 0 and nf_cnt > 0),
                        "n_fish": f_cnt,
                        "n_nonfish13": nf_cnt,
                        "edge_ab_frames": g1_fnf_adj[a][b],
                        "edge_ac_frames": g1_fnf_adj[a][c],
                        "edge_bc_frames": g1_fnf_adj[b][c],
                    })
    g1_triangles.sort(key=lambda x: (not x["is_mixed_fish_nonfish"], x["triangle"]))

    # Graph (ii) [L1 _ R1] shared-frame triangles connecting Fish & NonFish-13
    g2_frames: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for rec in records_l2:
        s = rec["seq"]
        L = len(s)
        for p, u in enumerate(s):
            if u not in vocab_10:
                continue
            l1 = s[p - 1] if p > 0 else "<START>"
            r1 = s[p + 1] if p + 1 < L else "<END>"
            if (l1 == "<START>" and r1 == "<END>") or (l1 in fish_set) or (r1 in fish_set):
                continue
            g2_frames[(l1, r1)][u].append({"id": f"ICIT:{rec['id']}", "seq": list(s)})

    g2_fnf_edges: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for (l1, r1), by_u in g2_frames.items():
        fnf_here = sorted(set(by_u.keys()) & fnf_set)
        for i in range(len(fnf_here)):
            for j in range(i + 1, len(fnf_here)):
                ua, ub = fnf_here[i], fnf_here[j]
                g2_fnf_edges[(ua, ub)].append({
                    "frame": [l1, r1],
                    "examples_a": by_u[ua][:2],
                    "examples_b": by_u[ub][:2],
                })

    fnf_g2_nodes = sorted(vocab_10 & fnf_set)
    g2_mixed_tris = []
    for i, a in enumerate(fnf_g2_nodes):
        for j in range(i + 1, len(fnf_g2_nodes)):
            b = fnf_g2_nodes[j]
            if (a, b) not in g2_fnf_edges:
                continue
            for k in range(j + 1, len(fnf_g2_nodes)):
                c = fnf_g2_nodes[k]
                if (a, c) in g2_fnf_edges and (b, c) in g2_fnf_edges:
                    tri = [a, b, c]
                    f_cnt = sum(1 for x in tri if x in fish_set)
                    nf_cnt = sum(1 for x in tri if x in nf_set)
                    if f_cnt > 0 and nf_cnt > 0:
                        w_tot = len(g2_fnf_edges[(a, b)]) + len(g2_fnf_edges[(a, c)]) + len(g2_fnf_edges[(b, c)])
                        g2_mixed_tris.append({
                            "triangle": tri,
                            "n_fish": f_cnt,
                            "n_nonfish13": nf_cnt,
                            "total_shared_frames": w_tot,
                            "w_ab": len(g2_fnf_edges[(a, b)]),
                            "w_ac": len(g2_fnf_edges[(a, c)]),
                            "w_bc": len(g2_fnf_edges[(b, c)]),
                            "sample_ab_frames": g2_fnf_edges[(a, b)][:2],
                            "sample_ac_frames": g2_fnf_edges[(a, c)][:2],
                            "sample_bc_frames": g2_fnf_edges[(b, c)][:2],
                        })
    g2_mixed_tris.sort(key=lambda x: (-x["total_shared_frames"], x["triangle"]))

    return {
        "inventory": inv,
        "graph1_cross_fish_nonfish_minimal_pair_frames": cross_g1_frames,
        "graph1_fish_nonfish_triangles": g1_triangles,
        "graph2_top15_mixed_fish_nonfish_triangles": g2_mixed_tris[:15],
        "graph2_total_mixed_fish_nonfish_triangles": len(g2_mixed_tris),
    }


def run_12a(signlist: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Run Sub-Experiment 12A across Raw_ICIT, HYB, and HYB2."""
    g1_metric_specs = [
        ("T_full", "greater"),
        ("C_full", "greater"),
        ("T_fnf", "greater"),
        ("C_fnf", "greater"),
        ("density_within_fish", "greater"),
        ("density_within_nonfish", "greater"),
        ("density_cross_fish_nonfish", "greater"),
        ("Q_3way", "two_sided"),
        ("Q_2way_fnf", "two_sided"),
    ]
    g2_metric_specs = g1_metric_specs + [
        ("w_density_within_fish", "greater"),
        ("w_density_within_nonfish", "greater"),
        ("w_density_cross_fish_nonfish", "greater"),
        ("w_Q_3way", "two_sided"),
        ("w_Q_2way_fnf", "two_sided"),
    ]
    all_keys_g1 = ["T_full", "C_full", "C_full_all_vocab", "T_fnf", "C_fnf", "C_fnf_all_vocab",
                   "density_within_fish", "density_within_nonfish", "density_cross_fish_nonfish",
                   "Q_3way", "Q_2way_fnf", "Q_2way_fnf_gcc", "Q_slot_vs_rest", "n_active_nodes", "n_edges"]
    all_keys_g2 = all_keys_g1 + [
        "w_density_within_fish", "w_density_within_nonfish", "w_density_cross_fish_nonfish",
        "w_Q_3way", "w_Q_2way_fnf", "w_Q_slot_vs_rest",
    ]

    results: dict[str, Any] = {}
    sheet08: dict[str, Any] = {}

    for inv in INVENTORIES_12A:
        t_inv0 = time.time()
        ds = cc.load_icit_clean(signlist, inventory=inv, exclude_nonlinear=True)
        seal_s = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
        )
        seqs_all = [r["seq"] for r in seal_s]
        seqs_l2 = [s for s in seqs_all if len(s) >= 2]
        seqs_l3 = [s for s in seqs_all if len(s) >= 3]
        recs_l2 = [r for r in seal_s if len(r["seq"]) >= 2]

        sets = cc.get_sign_sets(inv)
        fish_set = sets["fish"]
        nf_set = sets["nonfish13"]

        # ---------------- Graph (i): L >= 3 Exact Minimal Pairs ----------------
        g1_vocab = sorted({t for s in seqs_l3 for t in s})
        g1_s2i = {s: i for i, s in enumerate(g1_vocab)}
        g1_n = len(g1_vocab)
        g1_fish_mask = np.array([s in fish_set for s in g1_vocab], dtype=bool)
        g1_fish_idx = np.array([i for i, s in enumerate(g1_vocab) if s in fish_set], dtype=np.int32)
        g1_nf_idx = np.array([i for i, s in enumerate(g1_vocab) if s in nf_set], dtype=np.int32)
        g1_rest_idx = np.array([i for i, s in enumerate(g1_vocab) if (s not in fish_set and s not in nf_set)], dtype=np.int32)

        g1_adj, g1_nf2, g1_nftot = _build_g1_bipartite(seqs_l3, fish_set, g1_s2i)
        A1_obs, _ = _adj_list_to_projection(g1_adj, g1_n, g1_nf2)
        obs_g1 = compute_graph_metrics(A1_obs, g1_fish_idx, g1_nf_idx, g1_rest_idx)

        # G1 Null 1: Corpus (L, pos) Column Permutation
        by_L_g1: dict[int, list[list[int]]] = collections.defaultdict(list)
        for s in seqs_l3:
            by_L_g1[len(s)].append([g1_s2i[t] for t in s])
        mats_g1 = {L: np.array(rows, dtype=np.uint16) for L, rows in by_L_g1.items()}
        A1_check = _g1_adj_from_len_mats(mats_g1, g1_fish_mask, g1_n)
        assert np.array_equal(A1_obs, A1_check), f"G1 fast matrix mismatch in {inv}"

        g1_col_null: dict[str, list[float]] = {k: [] for k in all_keys_g1}
        for _ in range(N_PERM):
            pm = _permute_len_mats(mats_g1, rng)
            Ap = _g1_adj_from_len_mats(pm, g1_fish_mask, g1_n)
            m = compute_graph_metrics(Ap, g1_fish_idx, g1_nf_idx, g1_rest_idx)
            for k in all_keys_g1:
                g1_col_null[k].append(m[k])

        # G1 Null 2: Bipartite Degree-Preserving Curveball
        py_rng_g1 = random.Random(int(rng.integers(0, 2**31 - 1)))
        cur_g1 = [s.copy() for s in g1_adj]
        act_g1 = [i for i, s in enumerate(cur_g1) if s]
        _curveball_steps(cur_g1, act_g1, 10 * len(act_g1), py_rng_g1)
        g1_bip_null: dict[str, list[float]] = {k: [] for k in all_keys_g1}
        step_g1 = max(1, 2 * len(act_g1))
        for _ in range(N_PERM):
            _curveball_steps(cur_g1, act_g1, step_g1, py_rng_g1)
            Ab, _ = _adj_list_to_projection(cur_g1, g1_n, g1_nf2)
            m = compute_graph_metrics(Ab, g1_fish_idx, g1_nf_idx, g1_rest_idx)
            for k in all_keys_g1:
                g1_bip_null[k].append(m[k])

        # ---------------- Graph (ii): L >= 2, freq >= 10 [L1 _ R1] ----------------
        freq_l2 = collections.Counter(t for s in seqs_l2 for t in s)
        g2_vocab = sorted(t for t, c in freq_l2.items() if c >= 10)
        g2_v2i = {s: i for i, s in enumerate(g2_vocab)}
        g2_n = len(g2_vocab)
        g2_fish_idx = np.array([i for i, s in enumerate(g2_vocab) if s in fish_set], dtype=np.int32)
        g2_nf_idx = np.array([i for i, s in enumerate(g2_vocab) if s in nf_set], dtype=np.int32)
        g2_rest_idx = np.array([i for i, s in enumerate(g2_vocab) if (s not in fish_set and s not in nf_set)], dtype=np.int32)

        g2_adj, g2_nf2, g2_nftot = _build_g2_bipartite(seqs_l2, fish_set, g2_v2i)
        A2_obs, W2_obs = _adj_list_to_projection(g2_adj, g2_n, g2_nf2)
        obs_g2 = compute_graph_metrics(A2_obs, g2_fish_idx, g2_nf_idx, g2_rest_idx, W_weighted=W2_obs)

        # G2 Null 1: Corpus (L, pos) Column Permutation
        all_l2_vocab = sorted({t for s in seqs_l2 for t in s})
        full_s2i = {s: i for i, s in enumerate(all_l2_vocab)}
        start_id = len(all_l2_vocab)
        end_id = len(all_l2_vocab) + 1
        g2_fish_mask = np.array([s in fish_set for s in all_l2_vocab], dtype=bool)
        g2_keep_mask = np.array([s in g2_v2i for s in all_l2_vocab], dtype=bool)
        full_to_v2i = np.array([g2_v2i.get(s, 0) for s in all_l2_vocab], dtype=np.int32)

        by_L_g2: dict[int, list[list[int]]] = collections.defaultdict(list)
        for s in seqs_l2:
            by_L_g2[len(s)].append([full_s2i[t] for t in s])
        mats_g2 = {L: np.array(rows, dtype=np.uint16) for L, rows in by_L_g2.items()}
        A2_check, W2_check = _g2_proj_from_len_mats(
            mats_g2, g2_fish_mask, g2_keep_mask, start_id, end_id, full_to_v2i, g2_n
        )
        assert np.array_equal(W2_obs, W2_check), f"G2 fast matrix mismatch in {inv}"

        g2_col_null: dict[str, list[float]] = {k: [] for k in all_keys_g2}
        for _ in range(N_PERM):
            pm = _permute_len_mats(mats_g2, rng)
            Ap, Wp = _g2_proj_from_len_mats(
                pm, g2_fish_mask, g2_keep_mask, start_id, end_id, full_to_v2i, g2_n
            )
            m = compute_graph_metrics(Ap, g2_fish_idx, g2_nf_idx, g2_rest_idx, W_weighted=Wp)
            for k in all_keys_g2:
                g2_col_null[k].append(m[k])

        # G2 Null 2: Bipartite Degree-Preserving Curveball
        py_rng_g2 = random.Random(int(rng.integers(0, 2**31 - 1)))
        cur_g2 = [s.copy() for s in g2_adj]
        act_g2 = [i for i, s in enumerate(cur_g2) if s]
        _curveball_steps(cur_g2, act_g2, 10 * len(act_g2), py_rng_g2)
        g2_bip_null: dict[str, list[float]] = {k: [] for k in all_keys_g2}
        step_g2 = max(1, 2 * len(act_g2))
        for _ in range(N_PERM):
            _curveball_steps(cur_g2, act_g2, step_g2, py_rng_g2)
            Ab, Wb = _adj_list_to_projection(cur_g2, g2_n, g2_nf2)
            m = compute_graph_metrics(Ab, g2_fish_idx, g2_nf_idx, g2_rest_idx, W_weighted=Wb)
            for k in all_keys_g2:
                g2_bip_null[k].append(m[k])

        results[inv] = {
            "corpus_counts": {
                "seal_s_dedup_total": len(seqs_all),
                "seal_s_dedup_L2_plus": len(seqs_l2),
                "seal_s_dedup_L3_plus": len(seqs_l3),
                "g1_vocab_L3": g1_n,
                "g1_frames_total": g1_nftot,
                "g1_frames_deg_ge2": g1_nf2,
                "g1_n_fish_L3": len(g1_fish_idx),
                "g1_n_nonfish13_L3": len(g1_nf_idx),
                "g2_vocab_freq_ge10": g2_n,
                "g2_frames_total": g2_nftot,
                "g2_frames_deg_ge2": g2_nf2,
                "g2_n_fish_ge10": len(g2_fish_idx),
                "g2_n_nonfish13_ge10": len(g2_nf_idx),
            },
            "graph1_exact_minimal_pairs": {
                "observed": {k: round(float(v), 6) for k, v in obs_g1.items()},
                "null_1_corpus_L_pos_perm": _summarize_null_comparison(obs_g1, g1_col_null, g1_metric_specs),
                "null_2_bipartite_curveball": _summarize_null_comparison(obs_g1, g1_bip_null, g1_metric_specs),
                "aux_slot_vs_rest_null1": _summarize_null_comparison(
                    obs_g1, g1_col_null, [("Q_slot_vs_rest", "two_sided"), ("Q_2way_fnf_gcc", "two_sided")]
                ),
                "aux_slot_vs_rest_null2": _summarize_null_comparison(
                    obs_g1, g1_bip_null, [("Q_slot_vs_rest", "two_sided"), ("Q_2way_fnf_gcc", "two_sided")]
                ),
            },
            "graph2_window_frames": {
                "observed": {k: round(float(v), 6) for k, v in obs_g2.items()},
                "null_1_corpus_L_pos_perm": _summarize_null_comparison(obs_g2, g2_col_null, g2_metric_specs),
                "null_2_bipartite_curveball": _summarize_null_comparison(obs_g2, g2_bip_null, g2_metric_specs),
                "aux_slot_vs_rest_null1": _summarize_null_comparison(
                    obs_g2, g2_col_null, [("Q_slot_vs_rest", "two_sided"), ("w_Q_slot_vs_rest", "two_sided")]
                ),
                "aux_slot_vs_rest_null2": _summarize_null_comparison(
                    obs_g2, g2_bip_null, [("Q_slot_vs_rest", "two_sided"), ("w_Q_slot_vs_rest", "two_sided")]
                ),
            },
        }
        if inv in {"Raw_ICIT", "HYB"}:
            sheet08[inv] = _extract_sheet08_commutation_export(inv, recs_l2, fish_set, nf_set)
        print(f"12A {inv} done in {time.time() - t_inv0:.2f}s")

    return {"by_inventory": results, "sheet08_panel_a_commutation": sheet08}


# ---------------------------------------------------------------------------
# Sub-Experiment 12B: Rule-2-Compliant Geometry-Controlled Gulf Circular Test
# ---------------------------------------------------------------------------

def _shannon_entropy(tokens: list[str]) -> float:
    """Empirical Shannon entropy in bits."""
    n = len(tokens)
    if n == 0:
        return 0.0
    c = collections.Counter(tokens)
    return float(-sum((v / n) * math.log2(v / n) for v in c.values()))


def _kl_bits(
    tokens: list[str],
    ref_counts: collections.Counter[str],
    ref_n: int,
    vocab_size: int,
    alpha: float = 0.1,
) -> float:
    """KL divergence D_KL(P_emp || P_ref_smoothed) in bits with Lidstone alpha=0.1."""
    m = len(tokens)
    if m == 0:
        return 0.0
    emp = collections.Counter(tokens)
    denom = ref_n + alpha * vocab_size
    kl = 0.0
    for tok, cnt in emp.items():
        p = cnt / m
        q = (ref_counts.get(tok, 0) + alpha) / denom
        kl += p * math.log2(p / q)
    return float(kl)


def _score_corpus_against_lm(
    seqs: list[tuple[str, ...]],
    counts: dict[str, Any],
    train_set: set[tuple[str, ...]],
) -> list[dict[str, float]]:
    """Score each sequence against counts using exact LOO if sequence is in train_set."""
    return [
        cc.score_sequence(s, counts, is_loo=(s in train_set), alpha=0.1)
        for s in seqs
    ]


def _run_group_comparison(
    label: str,
    target_seqs: list[tuple[str, ...]],
    control_seqs: list[tuple[str, ...]],
    lm_s: dict[str, Any],
    lm_r: dict[str, Any],
    train_s_set: set[tuple[str, ...]],
    train_r_set: set[tuple[str, ...]],
    top5_s: set[str],
    top5_r: set[str],
    control_label: str,
    rng: np.random.Generator,
    alt_lm_r: str = "greater",
    alt_top5_r: str = "less",
    alt_h_final: str = "greater",
) -> dict[str, Any]:
    """Run n=2,000 length-stratified permutation comparison between target and control."""
    if len(target_seqs) < 5:
        return {
            "label": label,
            "status": f"UNDERPOWERED (n={len(target_seqs)} < 5)",
            "n_target": len(target_seqs),
            "n_control": len(control_seqs),
        }

    # Score both target and control under BOTH LM_S and LM_R
    t_sc_s = _score_corpus_against_lm(target_seqs, lm_s, train_s_set)
    c_sc_s = _score_corpus_against_lm(control_seqs, lm_s, train_s_set)
    t_sc_r = _score_corpus_against_lm(target_seqs, lm_r, train_r_set)
    c_sc_r = _score_corpus_against_lm(control_seqs, lm_r, train_r_set)

    # Group by length for stratified permutation
    def _group_metric(seqs: list[tuple[str, ...]], vals: list[float]) -> dict[int, list[float]]:
        out: dict[int, list[float]] = collections.defaultdict(list)
        for s, v in zip(seqs, vals):
            out[len(s)].append(float(v))
        return out

    tests_spec = [
        ("bg_int_S", [x["bigram_surprisal_internal_bits"] for x in t_sc_s],
         [x["bigram_surprisal_internal_bits"] for x in c_sc_s], "greater"),
        ("bg_bnd_S", [x["bigram_surprisal_boundary_bits"] for x in t_sc_s],
         [x["bigram_surprisal_boundary_bits"] for x in c_sc_s], "greater"),
        ("bg_int_R", [x["bigram_surprisal_internal_bits"] for x in t_sc_r],
         [x["bigram_surprisal_internal_bits"] for x in c_sc_r], alt_lm_r),
        ("bg_bnd_R", [x["bigram_surprisal_boundary_bits"] for x in t_sc_r],
         [x["bigram_surprisal_boundary_bits"] for x in c_sc_r], alt_lm_r),
        ("top5_ret_S", [1.0 if s[-1] in top5_s else 0.0 for s in target_seqs],
         [1.0 if s[-1] in top5_s else 0.0 for s in control_seqs], "less"),
        ("top5_ret_R", [1.0 if s[-1] in top5_r else 0.0 for s in target_seqs],
         [1.0 if s[-1] in top5_r else 0.0 for s in control_seqs], alt_top5_r),
    ]

    strat_res: dict[str, Any] = {}
    for mkey, tv, cv, alt in tests_spec:
        t_by_l = _group_metric(target_seqs, tv)
        c_by_l = _group_metric(control_seqs, cv)
        r = cc.stratified_permutation_test(t_by_l, c_by_l, rng, n_perm=N_PERM, alternative=alt)
        r["alternative"] = alt
        strat_res[mkey] = r

    # Matched-sample-size P1 H_final & P3 D_KL (initial & final vs control distribution)
    ctrl_init_cnt = collections.Counter(s[0] for s in control_seqs)
    ctrl_fin_cnt = collections.Counter(s[-1] for s in control_seqs)
    ctrl_vocab = {t for s in control_seqs for t in s} | {"<END>", "<UNK>"}
    ctrl_vsize = len(ctrl_vocab)
    ctrl_n = len(control_seqs)

    obs_h_fin = _shannon_entropy([s[-1] for s in target_seqs])
    obs_kl_init = _kl_bits([s[0] for s in target_seqs], ctrl_init_cnt, ctrl_n, ctrl_vsize)
    obs_kl_fin = _kl_bits([s[-1] for s in target_seqs], ctrl_fin_cnt, ctrl_n, ctrl_vsize)

    # Bin lengths >= 10 if needed so len(ctrl_pool) >= len(target_pool) in every stratum
    t_len_raw = collections.Counter(len(s) for s in target_seqs)
    c_by_l_raw: dict[int, list[tuple[str, ...]]] = collections.defaultdict(list)
    for s in control_seqs:
        c_by_l_raw[len(s)].append(s)

    need_bin10 = any(k > len(c_by_l_raw.get(L, [])) for L, k in t_len_raw.items())
    if need_bin10:
        t_len_counts = collections.Counter(min(10, len(s)) for s in target_seqs)
        c_pools: dict[int, list[tuple[str, ...]]] = collections.defaultdict(list)
        for s in control_seqs:
            c_pools[min(10, len(s))].append(s)
    else:
        t_len_counts = t_len_raw
        c_pools = c_by_l_raw

    null_h = np.empty(N_PERM, dtype=np.float64)
    null_kl_i = np.empty(N_PERM, dtype=np.float64)
    null_kl_f = np.empty(N_PERM, dtype=np.float64)
    for idx in range(N_PERM):
        samp_inits: list[str] = []
        samp_fins: list[str] = []
        for L_bin, k in t_len_counts.items():
            pool = c_pools.get(L_bin, [])
            if not pool:
                continue
            k_draw = min(k, len(pool))
            chosen = rng.choice(len(pool), size=k_draw, replace=False)
            for ci in chosen:
                seq = pool[int(ci)]
                samp_inits.append(seq[0])
                samp_fins.append(seq[-1])
        null_h[idx] = _shannon_entropy(samp_fins)
        null_kl_i[idx] = _kl_bits(samp_inits, ctrl_init_cnt, ctrl_n, ctrl_vsize)
        null_kl_f[idx] = _kl_bits(samp_fins, ctrl_fin_cnt, ctrl_n, ctrl_vsize)

    p_h = cc.p_perm_two_sided(obs_h_fin, null_h) if alt_h_final == "two_sided" else cc.p_perm_ge(obs_h_fin, null_h)
    p_kl_i = cc.p_perm_ge(obs_kl_init, null_kl_i)
    p_kl_f = cc.p_perm_ge(obs_kl_fin, null_kl_f)

    # BH-FDR across the 9 metrics in this comparison
    raw_ps = [
        strat_res["bg_int_S"]["p_perm"],
        strat_res["bg_bnd_S"]["p_perm"],
        strat_res["bg_int_R"]["p_perm"],
        strat_res["bg_bnd_R"]["p_perm"],
        strat_res["top5_ret_S"]["p_perm"],
        strat_res["top5_ret_R"]["p_perm"],
        p_h,
        p_kl_i,
        p_kl_f,
    ]
    q_bhs = cc.benjamini_hochberg(raw_ps)
    keys_order = [
        "bg_int_S", "bg_bnd_S", "bg_int_R", "bg_bnd_R",
        "top5_ret_S", "top5_ret_R", "p1_h_final", "p3_d_kl_init", "p3_d_kl_final",
    ]
    for i, k in enumerate(keys_order[:6]):
        strat_res[k]["q_bh"] = float(q_bhs[i])
        strat_res[k]["significant_q01"] = bool(q_bhs[i] <= Q_FDR)
        strat_res[k]["verdict"] = "PASS" if q_bhs[i] <= Q_FDR else "FALSIFIED / NULL"

    h_max = math.log2(len(target_seqs)) if len(target_seqs) > 1 else 1.0
    return {
        "label": label,
        "status": "POWERED",
        "control_group": control_label,
        "n_target": len(target_seqs),
        "n_control": len(control_seqs),
        "length_bin10_used": need_bin10,
        "stratified_tests": strat_res,
        "p1_h_final": {
            "obs_bits": round(obs_h_fin, 4),
            "h_max_bits": round(h_max, 4),
            "h_norm": round(obs_h_fin / h_max, 4),
            "null_mean_bits": round(float(np.mean(null_h)), 4),
            "null_sd_bits": round(float(np.std(null_h)), 4),
            "z_score": round(cc.z_score(obs_h_fin, null_h), 3),
            "alternative": alt_h_final,
            "p_perm": round(p_h, 6),
            "q_bh": round(float(q_bhs[6]), 6),
            "significant_q01": bool(q_bhs[6] <= Q_FDR),
            "verdict": "PASS" if q_bhs[6] <= Q_FDR else "FALSIFIED / NULL",
        },
        "p3_d_kl_init": {
            "obs_bits": round(obs_kl_init, 4),
            "null_mean_bits": round(float(np.mean(null_kl_i)), 4),
            "null_sd_bits": round(float(np.std(null_kl_i)), 4),
            "z_score": round(cc.z_score(obs_kl_init, null_kl_i), 3),
            "p_perm": round(p_kl_i, 6),
            "q_bh": round(float(q_bhs[7]), 6),
            "significant_q01": bool(q_bhs[7] <= Q_FDR),
            "verdict": "PASS" if q_bhs[7] <= Q_FDR else "FALSIFIED / NULL",
        },
        "p3_d_kl_final": {
            "obs_bits": round(obs_kl_fin, 4),
            "null_mean_bits": round(float(np.mean(null_kl_f)), 4),
            "null_sd_bits": round(float(np.std(null_kl_f)), 4),
            "z_score": round(cc.z_score(obs_kl_fin, null_kl_f), 3),
            "p_perm": round(p_kl_f, 6),
            "q_bh": round(float(q_bhs[8]), 6),
            "significant_q01": bool(q_bhs[8] <= Q_FDR),
            "verdict": "PASS" if q_bhs[8] <= Q_FDR else "FALSIFIED / NULL",
        },
    }


def _audit_rule2_gulf_dossier(raw_icit_df: pd.DataFrame, raw_m77_df: pd.DataFrame) -> dict[str, Any]:
    """Cross-link seals_gulf_expanded.json to raw ICIT & M77, enforcing Rule 2 & purging pseudo_script."""
    gulf_records = json.loads(cc.SEALS_GULF_JSON.read_text(encoding="utf-8"))["records"]
    icit_rows = {row["id"].strip(): row for _, row in raw_icit_df.iterrows()}
    m77_rows = {row["inscription_id"].strip(): row for _, row in raw_m77_df.iterrows()}

    by_icit_id: dict[str, dict[str, Any]] = {}
    by_m77_id: dict[str, dict[str, Any]] = {}
    purged_pseudo: list[dict[str, Any]] = []
    verified_audit: list[dict[str, Any]] = []
    tier1_intact_circular: list[dict[str, Any]] = []

    for rec in gulf_records:
        cid = rec.get("corpus_icit_id")
        mid = rec.get("corpus_m77_id")
        if cid:
            by_icit_id[cid.replace("ICIT:", "")] = rec
        if mid:
            by_m77_id[mid.replace("M77:", "")] = rec

        if rec.get("syntax_norm") == "pseudo_script":
            purged_pseudo.append({
                "catalog_ref": rec["Catalog_Ref"],
                "corpus_icit_id": cid,
                "audit_status": rec["audit_status"],
                "reason": "syntax_norm == pseudo_script",
            })

        if rec.get("audit_status") == "verified":
            icit_key = cid.replace("ICIT:", "") if cid else None
            m77_key = mid.replace("M77:", "") if mid else None
            irow = icit_rows.get(icit_key) if icit_key else None
            mrow = m77_rows.get(m77_key) if m77_key else None

            icit_intact = False
            if irow is not None:
                txt = irow["text"].strip()
                icit_intact = (
                    irow["complete"].strip() == "Y"
                    and "/" not in txt
                    and not any(x in txt for x in ("000", "999", "[", "]"))
                    and irow["dir."].strip().upper() not in cc.NONLINEAR_DIRS
                )
            m77_intact = False
            if mrow is not None:
                toks = mrow["sign_sequence"].split()
                m77_intact = (mrow["damaged"].strip() != "True") and ("MSg0" not in toks) and len(toks) >= 2

            is_circ = rec.get("seal_morphology") in {"round_gulf", "cylinder", "hybrid_round"}
            is_pseudo = rec.get("syntax_norm") == "pseudo_script"
            has_corpus_seq = bool(icit_intact or m77_intact)

            entry = {
                "catalog_ref": rec["Catalog_Ref"],
                "seal_morphology": rec.get("seal_morphology"),
                "syntax_norm": rec.get("syntax_norm"),
                "corpus_icit_id": cid,
                "corpus_m77_id": mid,
                "raw_icit_complete": irow["complete"].strip() if irow is not None else None,
                "raw_icit_text": irow["text"].strip() if irow is not None else None,
                "icit_intact_linear": icit_intact,
                "m77_intact_L2_plus": m77_intact,
                "included_in_tier1": bool(is_circ and (not is_pseudo) and has_corpus_seq),
            }
            verified_audit.append(entry)
            if entry["included_in_tier1"]:
                tier1_intact_circular.append(entry)

    return {
        "by_icit_id": by_icit_id,
        "by_m77_id": by_m77_id,
        "purged_pseudo_script": purged_pseudo,
        "verified_records_audit": verified_audit,
        "tier1_intact_circular_records": tier1_intact_circular,
        "tier1_n": len(tier1_intact_circular),
        "tier1_power_status": (
            f"UNDERPOWERED (n < 5; observed n={len(tier1_intact_circular)})"
            if len(tier1_intact_circular) < 5
            else f"POWERED (n={len(tier1_intact_circular)})"
        ),
    }


def _describe_single_seal(
    rec_id: str,
    seq: tuple[str, ...],
    lm_s: dict[str, Any],
    lm_r: dict[str, Any],
    dom_s_seqs: list[tuple[str, ...]],
    dom_r_seqs: list[tuple[str, ...]],
    top5_s: set[str],
    top5_r: set[str],
) -> dict[str, Any]:
    """Compute descriptive scores (zero confirmatory p-values) for an underpowered Tier 1 seal."""
    sc_s = cc.score_sequence(seq, lm_s, is_loo=False, alpha=0.1)
    sc_r = cc.score_sequence(seq, lm_r, is_loo=False, alpha=0.1)
    L = len(seq)
    s_same = [cc.score_sequence(x, lm_s, is_loo=True, alpha=0.1) for x in dom_s_seqs if len(x) == L]
    r_same = [cc.score_sequence(x, lm_r, is_loo=True, alpha=0.1) for x in dom_r_seqs if len(x) == L]
    return {
        "id": rec_id,
        "length": L,
        "seq": list(seq),
        "top5_S_terminal": seq[-1] in top5_s,
        "top5_R_terminal": seq[-1] in top5_r,
        "bg_int_S_bits": round(sc_s["bigram_surprisal_internal_bits"], 4),
        "bg_bnd_S_bits": round(sc_s["bigram_surprisal_boundary_bits"], 4),
        "dom_S_len_matched_bg_int_mean": round(float(np.mean([x["bigram_surprisal_internal_bits"] for x in s_same])), 4) if s_same else None,
        "dom_S_len_matched_bg_bnd_mean": round(float(np.mean([x["bigram_surprisal_boundary_bits"] for x in s_same])), 4) if s_same else None,
        "bg_int_R_bits": round(sc_r["bigram_surprisal_internal_bits"], 4),
        "bg_bnd_R_bits": round(sc_r["bigram_surprisal_boundary_bits"], 4),
        "dom_R_len_matched_bg_int_mean": round(float(np.mean([x["bigram_surprisal_internal_bits"] for x in r_same])), 4) if r_same else None,
        "dom_R_len_matched_bg_bnd_mean": round(float(np.mean([x["bigram_surprisal_boundary_bits"] for x in r_same])), 4) if r_same else None,
        "note": "Descriptive only (Tier 1 n < 5 UNDERPOWERED; zero confirmatory p-values).",
    }


def run_12b(signlist: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Run Sub-Experiment 12B across Raw_ICIT, HYB, HYB2, and M77."""
    raw_icit_df = pd.read_csv(cc.RAW_ICIT, dtype=str, keep_default_na=False)
    raw_m77_df = pd.read_csv(cc.RAW_M77, dtype=str, keep_default_na=False)
    audit = _audit_rule2_gulf_dossier(raw_icit_df, raw_m77_df)
    by_icit_id = audit["by_icit_id"]
    by_m77_id = audit["by_m77_id"]

    icit_results: dict[str, Any] = {}
    for inv in INVENTORIES_12B:
        ds = cc.load_icit_clean(signlist, inventory=inv, exclude_nonlinear=True)
        dom_s_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S" and len(f["seq"]) >= 2]
        )
        dom_r_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] in {"SEAL:R", "SEAL:C", "SEAL:CY"} and len(f["seq"]) >= 2]
        )
        dom_s_seqs = [r["seq"] for r in dom_s_recs]
        dom_r_seqs = [r["seq"] for r in dom_r_recs]
        train_s_set = set(dom_s_seqs)
        train_r_set = set(dom_r_seqs)

        lm_s = cc.build_lm_counts(dom_s_seqs)
        lm_r = cc.build_lm_counts(dom_r_seqs)
        top5_s = {k for k, _ in collections.Counter(s[-1] for s in dom_s_seqs).most_common(5)}
        top5_r = {k for k, _ in collections.Counter(s[-1] for s in dom_r_seqs).most_common(5)}

        # External intact L >= 2 linear seals, purging pseudo_script
        ext_circ_raw = []
        ext_sq_raw = []
        purged_ext_pseudo = []
        for f in ds["faces_external_linear"]:
            if len(f["seq"]) < 2:
                continue
            d_rec = by_icit_id.get(f["id"])
            if d_rec and d_rec.get("syntax_norm") == "pseudo_script":
                purged_ext_pseudo.append(f["id"])
                continue
            f_aug = dict(f)
            f_aug["dossier_audit_status"] = d_rec["audit_status"] if d_rec else "unlinked"
            f_aug["dossier_syntax_norm"] = d_rec["syntax_norm"] if d_rec else "unlinked"
            if f["artifact_class"] in {"SEAL:C", "SEAL:CY", "SEAL:R"}:
                ext_circ_raw.append(f_aug)
            elif f["artifact_class"] == "SEAL:S":
                ext_sq_raw.append(f_aug)

        ext_circ = cc.dedup_records_global(ext_circ_raw)
        ext_circ_conf = [r for r in ext_circ if r["dossier_audit_status"] != "not_confirmed"]
        ext_circ_strict = [
            r for r in ext_circ if r["dossier_audit_status"] not in {"not_confirmed", "needs_primary_check"}
        ]
        ext_circ_prov = [r for r in ext_circ if r["site"] != "Unknown"]
        ext_circ_strict_prov = [r for r in ext_circ_strict if r["site"] != "Unknown"]
        ext_sq = cc.dedup_records_global(ext_sq_raw)

        # Tier 1 descriptive (n = 1: ICIT:3882.1)
        tier1_rec = next((r for r in ext_circ if r["id"] == "3882.1"), None)
        tier1_desc = (
            _describe_single_seal("ICIT:3882.1", tier1_rec["seq"], lm_s, lm_r, dom_s_seqs, dom_r_seqs, top5_s, top5_r)
            if tier1_rec else None
        )

        # Comparisons (1), (2), (3) + Positive Control
        comp1 = _run_group_comparison(
            f"{inv}: (1) Domestic SEAL:R/C/CY vs Domestic SEAL:S",
            dom_r_seqs, dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:S", rng, alt_lm_r="less", alt_top5_r="greater", alt_h_final="two_sided",
        )
        comp2_all = _run_group_comparison(
            f"{inv}: (2) ICIT_Ext_Circular vs Domestic SEAL:R/C/CY",
            [r["seq"] for r in ext_circ], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:R/C/CY", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        comp2_conf = _run_group_comparison(
            f"{inv}: (2b) ICIT_Ext_Circular_NoNotConfirmed vs Domestic SEAL:R/C/CY",
            [r["seq"] for r in ext_circ_conf], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:R/C/CY", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        comp2_strict = _run_group_comparison(
            f"{inv}: (2c) ICIT_Ext_Circular_NoNotConfirmed_NoNeedsCheck vs Domestic SEAL:R/C/CY",
            [r["seq"] for r in ext_circ_strict], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:R/C/CY", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        comp2_strict_prov = _run_group_comparison(
            f"{inv}: (2d) ICIT_Ext_Circular_Strict_KnownSiteOnly vs Domestic SEAL:R/C/CY",
            [r["seq"] for r in ext_circ_strict_prov], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:R/C/CY", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        comp2_prov = _run_group_comparison(
            f"{inv}: (2e) ICIT_Ext_Circular_KnownSiteOnly vs Domestic SEAL:R/C/CY",
            [r["seq"] for r in ext_circ_prov], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:R/C/CY", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        comp3_all = _run_group_comparison(
            f"{inv}: (3) ICIT_Ext_Circular vs Domestic SEAL:S",
            [r["seq"] for r in ext_circ], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:S", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        comp3_conf = _run_group_comparison(
            f"{inv}: (3b) ICIT_Ext_Circular_NoNotConfirmed vs Domestic SEAL:S",
            [r["seq"] for r in ext_circ_conf], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:S", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )
        pos_ctrl_s = _run_group_comparison(
            f"{inv}: (PosCtrl) ICIT_Ext_Square vs Domestic SEAL:S",
            [r["seq"] for r in ext_sq], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:S", rng, alt_lm_r="two_sided", alt_top5_r="two_sided", alt_h_final="greater",
        )
        pos_ctrl_r = _run_group_comparison(
            f"{inv}: (PosCtrl) ICIT_Ext_Square vs Domestic SEAL:R/C/CY",
            [r["seq"] for r in ext_sq], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
            "Domestic SEAL:R/C/CY", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
        )

        icit_results[inv] = {
            "counts": {
                "dom_seal_s_L2_plus": len(dom_s_seqs),
                "dom_seal_r_c_cy_L2_plus": len(dom_r_seqs),
                "dom_seal_r_c_cy_breakdown": dict(collections.Counter(r["artifact_class"] for r in dom_r_recs)),
                "dom_s_r_exact_seq_overlap": len(train_s_set & train_r_set),
                "icit_ext_circular_L2_plus": len(ext_circ),
                "icit_ext_circular_no_not_confirmed": len(ext_circ_conf),
                "icit_ext_circular_strict_no_needs_check": len(ext_circ_strict),
                "icit_ext_circular_known_site_only": len(ext_circ_prov),
                "icit_ext_circular_strict_known_site_only": len(ext_circ_strict_prov),
                "icit_ext_square_L2_plus": len(ext_sq),
                "purged_ext_pseudo_script": purged_ext_pseudo,
            },
            "top5_terminals_S": collections.Counter(s[-1] for s in dom_s_seqs).most_common(5),
            "top5_terminals_R": collections.Counter(s[-1] for s in dom_r_seqs).most_common(5),
            "ext_circular_records": [
                {
                    "id": f"ICIT:{r['id']}",
                    "site": r["site"],
                    "artifact_class": r["artifact_class"],
                    "dossier_audit_status": r["dossier_audit_status"],
                    "length": len(r["seq"]),
                    "seq": list(r["seq"]),
                }
                for r in ext_circ
            ],
            "tier1_descriptive": tier1_desc,
            "comparisons": {
                "1_dom_R_vs_dom_S": comp1,
                "2_ext_circ_vs_dom_R": comp2_all,
                "2b_ext_circ_no_not_confirmed_vs_dom_R": comp2_conf,
                "2c_ext_circ_strict_vs_dom_R": comp2_strict,
                "2d_ext_circ_strict_known_site_vs_dom_R": comp2_strict_prov,
                "2e_ext_circ_known_site_vs_dom_R": comp2_prov,
                "3_ext_circ_vs_dom_S": comp3_all,
                "3b_ext_circ_no_not_confirmed_vs_dom_S": comp3_conf,
                "pos_ctrl_ext_square_vs_dom_S": pos_ctrl_s,
                "pos_ctrl_ext_square_vs_dom_R": pos_ctrl_r,
            },
        }

    # ---------------- M77 Projected & Native Sensitivity ----------------
    u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
    raw_ds = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=True)
    raw_dom_s = cc.dedup_records_global(
        [f for f in raw_ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S" and len(f["seq"]) >= 2]
    )
    raw_dom_r = cc.dedup_records_global(
        [f for f in raw_ds["faces_domestic_linear"] if f["artifact_class"] in {"SEAL:R", "SEAL:C", "SEAL:CY"} and len(f["seq"]) >= 2]
    )
    m77_proj_s = cc.dedup_records_global([
        {**r, "seq": tuple(u_map[t] for t in r["seq"])}
        for r in raw_dom_s if all(t in u_map for t in r["seq"])
    ])
    m77_proj_r = cc.dedup_records_global([
        {**r, "seq": tuple(u_map[t] for t in r["seq"])}
        for r in raw_dom_r if all(t in u_map for t in r["seq"])
    ])
    m77_s_seqs = [r["seq"] for r in m77_proj_s]
    m77_r_seqs = [r["seq"] for r in m77_proj_r]
    m77_s_set = set(m77_s_seqs)
    m77_r_set = set(m77_r_seqs)

    lm_m77_s = cc.build_lm_counts(m77_s_seqs)
    lm_m77_r = cc.build_lm_counts(m77_r_seqs)
    top5_m77_s = {k for k, _ in collections.Counter(s[-1] for s in m77_s_seqs).most_common(5)}
    top5_m77_r = {k for k, _ in collections.Counter(s[-1] for s in m77_r_seqs).most_common(5)}

    m77_clean = cc.load_m77_clean()
    m77_ext_circ_recs = [
        f for f in m77_clean["external_intact"]
        if f["id"] in M77_EXT_CIRCULAR_IDS and len(f["seq"]) >= 2
    ]
    m77_ext_circ_seqs = [f["seq"] for f in m77_ext_circ_recs]

    # Native M77 single-face L >= 2 reference LM (avoids projection OOVs, though object_type=unknown)
    m77_nat_sf = cc.dedup_records_global([f for f in m77_clean["single_face_0"] if len(f["seq"]) >= 2])
    m77_nat_seqs = [f["seq"] for f in m77_nat_sf]
    m77_nat_set = set(m77_nat_seqs)
    lm_m77_nat = cc.build_lm_counts(m77_nat_seqs)
    top5_m77_nat = {k for k, _ in collections.Counter(s[-1] for s in m77_nat_seqs).most_common(5)}

    # Check M77_Ext_Circular OOV rate in M77_proj_R
    proj_r_vocab = {t for s in m77_r_seqs for t in s}
    n_tok_ext = sum(len(s) for s in m77_ext_circ_seqs)
    n_oov_proj_r = sum(1 for s in m77_ext_circ_seqs for t in s if t not in proj_r_vocab)

    m77_res = {
        "counts": {
            "m77_projected_seal_s_L2_plus": len(m77_s_seqs),
            "m77_projected_seal_r_L2_plus": len(m77_r_seqs),
            "m77_native_singleface_L2_plus": len(m77_nat_seqs),
            "m77_ext_circular_n": len(m77_ext_circ_recs),
            "m77_ext_circular_ids": [f"M77:{f['id']}" for f in m77_ext_circ_recs],
            "m77_ext_circular_oov_tokens_in_proj_R": f"{n_oov_proj_r}/{n_tok_ext}",
            "projection_oov_note": (
                f"M77_projected_SEAL_R retains only n={len(m77_r_seqs)} seals whose every sign is in "
                f"icit_to_m77_unambiguous, leaving {n_oov_proj_r}/{n_tok_ext} tokens in M77_Ext_Circular OOV. "
                "M77_native_singleface (object_type=unknown) is included alongside projected controls."
            ),
        },
        "tier1_m77_9801_descriptive": _describe_single_seal(
            "M77:9801.0",
            next(f["seq"] for f in m77_ext_circ_recs if f["id"] == "9801.0"),
            lm_m77_s, lm_m77_r, m77_s_seqs, m77_r_seqs, top5_m77_s, top5_m77_r,
        ),
        "comparisons": {
            "1_m77_proj_R_vs_proj_S": _run_group_comparison(
                "M77_projected: (1) SEAL:R/C/CY vs SEAL:S",
                m77_r_seqs, m77_s_seqs, lm_m77_s, lm_m77_r, m77_s_set, m77_r_set, top5_m77_s, top5_m77_r,
                "M77_projected_SEAL_S", rng, alt_lm_r="less", alt_top5_r="greater", alt_h_final="two_sided",
            ),
            "2_m77_ext_circ_vs_proj_R": _run_group_comparison(
                "M77: (2) M77_Ext_Circular vs M77_projected_SEAL_R",
                m77_ext_circ_seqs, m77_r_seqs, lm_m77_s, lm_m77_r, m77_s_set, m77_r_set, top5_m77_s, top5_m77_r,
                "M77_projected_SEAL_R", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
            ),
            "3_m77_ext_circ_vs_proj_S": _run_group_comparison(
                "M77: (3) M77_Ext_Circular vs M77_projected_SEAL_S",
                m77_ext_circ_seqs, m77_s_seqs, lm_m77_s, lm_m77_r, m77_s_set, m77_r_set, top5_m77_s, top5_m77_r,
                "M77_projected_SEAL_S", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
            ),
            "4_m77_ext_circ_vs_native_singleface": _run_group_comparison(
                "M77: (4) M77_Ext_Circular vs M77_native_singleface (object_type=unknown)",
                m77_ext_circ_seqs, m77_nat_seqs, lm_m77_nat, lm_m77_r, m77_nat_set, m77_r_set, top5_m77_nat, top5_m77_r,
                "M77_native_singleface", rng, alt_lm_r="greater", alt_top5_r="less", alt_h_final="greater",
            ),
        },
    }

    return {
        "rule2_dossier_audit": {
            "purged_pseudo_script": audit["purged_pseudo_script"],
            "verified_records_audit": audit["verified_records_audit"],
            "tier1_intact_circular_records": audit["tier1_intact_circular_records"],
            "tier1_n": audit["tier1_n"],
            "tier1_power_status": audit["tier1_power_status"],
            "icit_5225_1_check": next(
                (r for r in audit["verified_records_audit"] if r["corpus_icit_id"] == "ICIT:5225.1"), None
            ),
            "icit_3882_1_check": next(
                (r for r in audit["verified_records_audit"] if r["corpus_icit_id"] == "ICIT:3882.1"), None
            ),
        },
        "by_icit_inventory": icit_results,
        "m77_projected_and_native": m77_res,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generation
# ---------------------------------------------------------------------------

def generate_markdown(payload: dict[str, Any]) -> str:
    """Generate concise, strictly prefix-isolated Markdown report with zero prose decipherment."""
    meta = payload["metadata"]
    r12a = payload["exp12a"]["by_inventory"]
    r12b = payload["exp12b"]

    lines = [
        "# Experiment 12: Minimal-Pair / Frame Commutation Graph Topology & Rule-2-Compliant Geometry-Controlled Gulf Circular Seal Test",
        "",
        f"- **Generated (UTC):** `{meta['generated_utc']}`",
        f"- **Seed:** `{meta['seed']}` | **Permutations:** `n = {meta['n_perm']}` | **BH-FDR:** `q_BH <= {meta['q_fdr']}`",
        "- **Protocol:** Strict catalog prefix isolation (`ICIT:`, `HYB:`, `HYB2:`, `M77:`, `Parpola:`), zero phonetic/translation claims, strict `GEMINI.md` Rule 2 provenance filtering.",
        "",
        "---",
        "## 1. Sub-Experiment 12A: Commutation Graph Topology (`SEAL:S`, `L=1` & `Fish`-Adjacent Frames Excluded)",
        "",
        "### Graph (i): Exact Minimal-Pair Graph (`L >= 3`, `(Full_Prefix, Full_Suffix)` frames)",
        "",
        "| Inventory | Metric | Observed | Null 1 `(L,pos)` Mean ± SD (`z`, `q_BH`) | Null 2 Bipartite Curveball Mean ± SD (`z`, `q_BH`) | Verdict |",
        "|---|---|---:|---|---|---|",
    ]

    key_metrics_g1 = [
        "T_full", "C_full", "T_fnf", "C_fnf",
        "density_within_fish", "density_within_nonfish", "density_cross_fish_nonfish",
        "Q_3way", "Q_2way_fnf",
    ]
    for inv in INVENTORIES_12A:
        g1 = r12a[inv]["graph1_exact_minimal_pairs"]
        n1 = g1["null_1_corpus_L_pos_perm"]
        n2 = g1["null_2_bipartite_curveball"]
        for mk in key_metrics_g1:
            v1, v2 = n1[mk], n2[mk]
            both_pass = v1["significant_q01"] and v2["significant_q01"]
            verd = "PASS (BOTH NULLS)" if both_pass else ("PASS (NULL1 ONLY)" if v1["significant_q01"] else ("PASS (NULL2 ONLY)" if v2["significant_q01"] else "FALSIFIED / NULL"))
            lines.append(
                f"| `{inv}` | `{mk}` | {v1['observed']:.4f} | "
                f"{v1['null_mean']:.4f} ± {v1['null_sd']:.4f} (`z={v1['z_score']:+.2f}`, `q={v1['q_bh']:.4f}`) | "
                f"{v2['null_mean']:.4f} ± {v2['null_sd']:.4f} (`z={v2['z_score']:+.2f}`, `q={v2['q_bh']:.4f}`) | `{verd}` |"
            )

    lines.extend([
        "",
        "### Graph (ii): Immediate `[L_1 _ R_1]` Window Frame Graph (`L >= 2`, `freq >= 10` signs)",
        "",
        "| Inventory | Metric | Observed | Null 1 `(L,pos)` Mean ± SD (`z`, `q_BH`) | Null 2 Bipartite Curveball Mean ± SD (`z`, `q_BH`) | Verdict |",
        "|---|---|---:|---|---|---|",
    ])
    key_metrics_g2 = key_metrics_g1 + [
        "w_density_within_fish", "w_density_within_nonfish", "w_density_cross_fish_nonfish",
        "w_Q_3way", "w_Q_2way_fnf",
    ]
    for inv in INVENTORIES_12A:
        g2 = r12a[inv]["graph2_window_frames"]
        n1 = g2["null_1_corpus_L_pos_perm"]
        n2 = g2["null_2_bipartite_curveball"]
        for mk in key_metrics_g2:
            v1, v2 = n1[mk], n2[mk]
            both_pass = v1["significant_q01"] and v2["significant_q01"]
            verd = "PASS (BOTH NULLS)" if both_pass else ("PASS (NULL1 ONLY)" if v1["significant_q01"] else ("PASS (NULL2 ONLY)" if v2["significant_q01"] else "FALSIFIED / NULL"))
            lines.append(
                f"| `{inv}` | `{mk}` | {v1['observed']:.4f} | "
                f"{v1['null_mean']:.4f} ± {v1['null_sd']:.4f} (`z={v1['z_score']:+.2f}`, `q={v1['q_bh']:.4f}`) | "
                f"{v2['null_mean']:.4f} ± {v2['null_sd']:.4f} (`z={v2['z_score']:+.2f}`, `q={v2['q_bh']:.4f}`) | `{verd}` |"
            )

    # Export summary for sheet08
    s08 = payload["exp12a"]["sheet08_panel_a_commutation"]["Raw_ICIT"]
    lines.extend([
        "",
        "### Attested Cross `Fish <-> NonFish-13` Exact Minimal-Pair Frames (`Raw_ICIT`, `L >= 3`)",
        "",
        "| Frame (`Prefix _ Suffix`) | `Fish` Signs | `NonFish-13` Signs | Example `SEAL:S` IDs |",
        "|---|---|---|---|",
    ])
    for fr in s08["graph1_cross_fish_nonfish_minimal_pair_frames"]:
        ex_ids = ", ".join(f"`{x['id']}`(`{x['slot_sign']}`)" for x in fr["attested_seals"][:5])
        lines.append(
            f"| `{' '.join(fr['prefix']) or '<START>'} _ {' '.join(fr['suffix']) or '<END>'}` | "
            f"`{', '.join(fr['fish_signs'])}` | `{', '.join(fr['nonfish13_signs'])}` | {ex_ids} |"
        )

    lines.extend([
        "",
        "---",
        "## 2. Sub-Experiment 12B: Rule-2-Compliant Geometry-Controlled Gulf Circular Seal Test",
        "",
        f"- **Tier 1 Primary Status:** **`{r12b['rule2_dossier_audit']['tier1_power_status']}`**",
        f"  - `ICIT:3882.1` (`M77:9801.0`, Susa Cylinder Seal): `audit_status == verified`, intact `L=8` -> **INCLUDED (`n = 1`)**.",
        f"  - `ICIT:5225.1` (`Laursen No. 19`): `audit_status == verified` in dossier, **BUT raw ICIT CSV has `complete = {r12b['rule2_dossier_audit']['icit_5225_1_check']['raw_icit_complete']}`, `text = {r12b['rule2_dossier_audit']['icit_5225_1_check']['raw_icit_text']}`** -> **PURGED** (damaged/incomplete).",
        f"  - `ICIT:5228.1` (`Laursen No. 11`) & `ICIT:5230.1` (`Laursen No. 56`): `syntax_norm == pseudo_script` -> **PURGED**.",
        "",
    ])

    raw_b = r12b["by_icit_inventory"]["Raw_ICIT"]
    t1d = raw_b["tier1_descriptive"]
    if t1d:
        lines.extend([
            f"- **Tier 1 Descriptive Scores (`{t1d['id']}`, `L={t1d['length']}`, zero confirmatory p-values):** "
            f"`bg_int_S={t1d['bg_int_S_bits']}` (dom `S` L=8 mean `{t1d['dom_S_len_matched_bg_int_mean']}`), "
            f"`bg_bnd_S={t1d['bg_bnd_S_bits']}` (dom `S` L=8 mean `{t1d['dom_S_len_matched_bg_bnd_mean']}`), "
            f"`bg_int_R={t1d['bg_int_R_bits']}` (dom `R` L=8 mean `{t1d['dom_R_len_matched_bg_int_mean']}`), "
            f"`bg_bnd_R={t1d['bg_bnd_R_bits']}` (dom `R` L=8 mean `{t1d['dom_R_len_matched_bg_bnd_mean']}`).",
            "",
        ])

    lines.extend([
        "### Tier 2 & Geometry-Control Permutation Comparisons (`n_perm = 2,000`, `q_BH <= 0.01`)",
        "",
        "> **Rule-2 Tier 2 Provenance Breakdown (Exploratory Only):** In `ICIT_Ext_Circular` (`n = 11`), `1` is `verified` (`ICIT:3882.1`), `2` are `needs_primary_check` (`ICIT:2153.1`, `3863.1`), `2` are `not_confirmed` (`ICIT:5232.1`, `6000.1`), and `6` are unlinked to the Gulf dossier (`3889.1`, `3897.1`, `3898.1`, `5227.1`, `5229.1`, `5586.1`, including `2` `site=Unknown` seals `3889.1`, `5586.1`). Thus `2b_no_not_confirmed` (`n = 9`) retains `needs_primary_check` + unlinked; `2c_strict` (`n = 7`) excludes both `not_confirmed` and `needs_primary_check`; `2d_strict_known_site` (`n = 5`) also excludes `site=Unknown`. In `M77` Tier 2 (`n = 6`), `1` is `verified` (`M77:9801.0`), `1` is `needs_primary_check` (`M77:9832.0`), and `4` are `not_confirmed` (`M77:9846.0`, `9852.0`, `9901.0`, `9902.0`, with `M77:9852.0` matching raw ICIT `5222.1` `complete=N`), and `16/33` tokens (`48.5%`) are OOV in `M77_projected_SEAL_R`.",
        "",
        "| Inventory & Comparison (`n_t` vs `n_c`) | `bg_int_S` (`q_BH`) | `bg_bnd_S` (`q_BH`) | `bg_int_R` (`q_BH`) | `bg_bnd_R` (`q_BH`) | `top5_S` (`q_BH`) | `top5_R` (`q_BH`) | `P1 H_fin` (`q_BH`) | `P3 D_KL(init)` (`q_BH`) | `P3 D_KL(fin)` (`q_BH`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _fmt_strat(d: dict[str, Any]) -> str:
        return f"{d['obs_target_mean']:.3f} vs {d['obs_control_mean']:.3f} (`{d['q_bh']:.4f}`)"

    def _fmt_dist(d: dict[str, Any]) -> str:
        return f"{d['obs_bits']:.3f} vs {d['null_mean_bits']:.3f} (`{d['q_bh']:.4f}`)"

    for inv in INVENTORIES_12B:
        comps = r12b["by_icit_inventory"][inv]["comparisons"]
        for ckey in [
            "1_dom_R_vs_dom_S",
            "2_ext_circ_vs_dom_R",
            "2b_ext_circ_no_not_confirmed_vs_dom_R",
            "2c_ext_circ_strict_vs_dom_R",
            "2d_ext_circ_strict_known_site_vs_dom_R",
            "2e_ext_circ_known_site_vs_dom_R",
            "3_ext_circ_vs_dom_S",
            "3b_ext_circ_no_not_confirmed_vs_dom_S",
            "pos_ctrl_ext_square_vs_dom_S",
            "pos_ctrl_ext_square_vs_dom_R",
        ]:
            c = comps[ckey]
            st = c["stratified_tests"]
            lines.append(
                f"| `{inv}` `{ckey}` ({c['n_target']} vs {c['n_control']}) | "
                f"{_fmt_strat(st['bg_int_S'])} | {_fmt_strat(st['bg_bnd_S'])} | "
                f"{_fmt_strat(st['bg_int_R'])} | {_fmt_strat(st['bg_bnd_R'])} | "
                f"{_fmt_strat(st['top5_ret_S'])} | {_fmt_strat(st['top5_ret_R'])} | "
                f"{_fmt_dist(c['p1_h_final'])} | {_fmt_dist(c['p3_d_kl_init'])} | {_fmt_dist(c['p3_d_kl_final'])} |"
            )

    m77_comps = r12b["m77_projected_and_native"]["comparisons"]
    for ckey in [
        "1_m77_proj_R_vs_proj_S",
        "2_m77_ext_circ_vs_proj_R",
        "3_m77_ext_circ_vs_proj_S",
        "4_m77_ext_circ_vs_native_singleface",
    ]:
        c = m77_comps[ckey]
        st = c["stratified_tests"]
        lines.append(
            f"| `M77` `{ckey}` ({c['n_target']} vs {c['n_control']}) | "
            f"{_fmt_strat(st['bg_int_S'])} | {_fmt_strat(st['bg_bnd_S'])} | "
            f"{_fmt_strat(st['bg_int_R'])} | {_fmt_strat(st['bg_bnd_R'])} | "
            f"{_fmt_strat(st['top5_ret_S'])} | {_fmt_strat(st['top5_ret_R'])} | "
            f"{_fmt_dist(c['p1_h_final'])} | {_fmt_dist(c['p3_d_kl_init'])} | {_fmt_dist(c['p3_d_kl_final'])} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    signlist = cc.load_signlist()

    print("Running Sub-Experiment 12A...")
    res_12a = run_12a(signlist, rng)
    print("Running Sub-Experiment 12B...")
    res_12b = run_12b(signlist, rng)

    payload = {
        "metadata": {
            "experiment": "Exp 12: Minimal-Pair / Frame Commutation Graph Topology & Rule-2-Compliant Geometry-Controlled Gulf Circular Seal Test",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "exp12a": res_12a,
        "exp12b": res_12b,
    }

    clean_payload = cc.sanitize_json(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(clean_payload, indent=2, allow_nan=False), encoding="utf-8")
    OUT_MD.write_text(generate_markdown(clean_payload), encoding="utf-8")
    print(f"Completed Exp 12 in {time.time() - t0:.2f}s. Saved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
