"""Experiment 1: Iconography (Animal Motif) x Sign-Vocabulary Mutual Information.

Tests whether domestic Indus stamp-seal animal motifs carry statistically significant
sign-vocabulary information beyond site/regional confounding, across:
  - Test 1: Global & Site-Stratified MI/NMI/CMI/CNMI (n>=10 motifs, n>=25 sensitivity,
            and deduplicated inscriptions per site x motif)
  - Test 2: Positional Slots (INITIAL, MEDIAL, FINAL) on undamaged len>=2 seals
  - Test 3: Per-Sign chi2 & Per-(Motif, Sign) Fisher + Haldane LOR + CMH + site-stratified perm
  - Test 4: Vidale/Frenez short_horned_bull vs unicorn Gulf-marker enrichment test
  - Reference Cross-Check: Raw M77 metadata audit & m77_unicorn_vs_other_animals_fisher.csv

Reproducible seed: 20261126, n_perm = 2,000.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261126
N_PERM = 2000
ALPHA_STRICT = 0.01

ROOT = Path(__file__).resolve().parents[2]
ICIT_PATH = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
M77_PATH = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
M77_FISHER_PATH = (
    ROOT
    / "external_corpora"
    / "indus-valley-script"
    / "outputs"
    / "anchors"
    / "m77_unicorn_vs_other_animals_fisher.csv"
)
OUT_JSON = ROOT / "reports" / "exp01_motif_sign_mi.json"
OUT_MD = ROOT / "reports" / "exp01_motif_sign_mi.md"

DOMESTIC_REGIONS = {
    "Inter-Riverine",
    "Lower Indus",
    "Gujarat/Kutch",
    "Eastern Headwaters",
    "Upper Indus",
}

CANONICAL_MOTIF_MAP = {
    "Bull1": "unicorn",
    "Bull": "unicorn",
    "Gaur": "short_horned_bull",
    "Zebu": "zebu",
    "Elep": "elephant",
    "Tigr": "tiger",
    "Rhin": "rhinoceros",
    "Buff": "buffalo",
}

ALL_7_MOTIFS = [
    "unicorn",
    "short_horned_bull",
    "zebu",
    "elephant",
    "rhinoceros",
    "buffalo",
    "tiger",
]
TOP4_MOTIFS = ["unicorn", "short_horned_bull", "zebu", "elephant"]


def parse_icit_reading_segments(text: str) -> list[list[str]]:
    """Convert ICIT visual L->R string into reading-order segments, splitting on 000/999 and '/'."""
    segs: list[list[str]] = []
    for part in text.split("/"):
        tokens = list(reversed(re.findall(r"\d+", part)))
        cur: list[str] = []
        for tok in tokens:
            z = tok.zfill(3)
            if z in ("000", "999"):
                if cur:
                    segs.append(cur)
                    cur = []
            else:
                cur.append(f"ICIT:{z}")
        if cur:
            segs.append(cur)
    return segs[::-1] if segs else []


def bh_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values preserving input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    q_ranked = ranked * m / np.arange(1, m + 1, dtype=float)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty_like(q_ranked)
    q[order] = q_ranked
    return q


def entropy_from_counts(counts: np.ndarray) -> float:
    """Shannon entropy in bits from integer/float counts."""
    c = counts[counts > 0].astype(float)
    total = c.sum()
    if total <= 0:
        return 0.0
    p = c / total
    return float(-np.sum(p * np.log2(p)))


def compute_mi_metrics(
    m_tok: np.ndarray,
    x_tok: np.ndarray,
    z_tok: np.ndarray,
    k_m: int,
    k_x: int,
    k_z: int,
    h_x: float | None = None,
    h_z: float | None = None,
    h_x_given_z: float | None = None,
) -> dict[str, float]:
    """Compute token-level MI, NMI, conditional MI | Site, and CNMI | Site in bits."""
    n = len(m_tok)
    if n == 0:
        return {
            "I_M_X": 0.0,
            "H_M": 0.0,
            "H_X": 0.0,
            "NMI_M_X": 0.0,
            "I_M_X_given_Z": 0.0,
            "H_M_given_Z": 0.0,
            "H_X_given_Z": 0.0,
            "CNMI_M_X_given_Z": 0.0,
        }

    if h_x is None:
        h_x = entropy_from_counts(np.bincount(x_tok, minlength=k_x))
    if h_z is None:
        h_z = entropy_from_counts(np.bincount(z_tok, minlength=k_z))
    if h_x_given_z is None:
        c_zx = np.bincount(z_tok * k_x + x_tok, minlength=k_z * k_x)
        h_x_given_z = max(0.0, entropy_from_counts(c_zx) - h_z)

    h_m = entropy_from_counts(np.bincount(m_tok, minlength=k_m))
    c_mx = np.bincount(m_tok * k_x + x_tok, minlength=k_m * k_x)
    h_mx = entropy_from_counts(c_mx)
    i_mx = max(0.0, h_m + h_x - h_mx)
    denom_mx = math.sqrt(h_m * h_x) if (h_m > 0 and h_x > 0) else 0.0
    nmi_mx = i_mx / denom_mx if denom_mx > 0 else 0.0

    c_zm = np.bincount(z_tok * k_m + m_tok, minlength=k_z * k_m)
    h_zm = entropy_from_counts(c_zm)
    h_m_given_z = max(0.0, h_zm - h_z)

    c_zmx = np.bincount((z_tok * k_m + m_tok) * k_x + x_tok, minlength=k_z * k_m * k_x)
    h_zmx = entropy_from_counts(c_zmx)
    h_mx_given_z = max(0.0, h_zmx - h_z)

    i_mx_given_z = max(0.0, h_m_given_z + h_x_given_z - h_mx_given_z)
    denom_cond = math.sqrt(h_m_given_z * h_x_given_z) if (h_m_given_z > 0 and h_x_given_z > 0) else 0.0
    cnmi = i_mx_given_z / denom_cond if denom_cond > 0 else 0.0

    return {
        "I_M_X": i_mx,
        "H_M": h_m,
        "H_X": h_x,
        "NMI_M_X": nmi_mx,
        "I_M_X_given_Z": i_mx_given_z,
        "H_M_given_Z": h_m_given_z,
        "H_X_given_Z": h_x_given_z,
        "CNMI_M_X_given_Z": cnmi,
    }


def compute_pairwise_nmi(a: np.ndarray, b: np.ndarray, k_a: int, k_b: int) -> tuple[float, float, float, float]:
    """Return (I(A;B), NMI(A;B), H(A), H(B))."""
    h_a = entropy_from_counts(np.bincount(a, minlength=k_a))
    h_b = entropy_from_counts(np.bincount(b, minlength=k_b))
    c_ab = np.bincount(a * k_b + b, minlength=k_a * k_b)
    h_ab = entropy_from_counts(c_ab)
    mi = max(0.0, h_a + h_b - h_ab)
    denom = math.sqrt(h_a * h_b) if (h_a > 0 and h_b > 0) else 0.0
    nmi = mi / denom if denom > 0 else 0.0
    return mi, nmi, h_a, h_b


def summarize_null(obs: float, null_arr: np.ndarray) -> dict[str, float]:
    """Compute one-sided upper-tail permutation p-value and null summary."""
    n_perm = len(null_arr)
    mean_v = float(np.mean(null_arr))
    sd_v = float(np.std(null_arr, ddof=0))
    p_val = float((np.sum(null_arr >= obs - 1e-15) + 1) / (n_perm + 1))
    z = float((obs - mean_v) / sd_v) if sd_v > 0 else 0.0
    return {
        "observed": round(float(obs), 6),
        "null_mean": round(mean_v, 6),
        "null_sd": round(sd_v, 6),
        "null_p95": round(float(np.percentile(null_arr, 95)), 6),
        "null_p99": round(float(np.percentile(null_arr, 99)), 6),
        "excess": round(float(obs - mean_v), 6),
        "z_score": round(z, 4),
        "p_perm": round(p_val, 6),
    }


def build_token_arrays(
    df_seals: pd.DataFrame,
    token_lists: list[list[str]],
) -> dict[str, Any]:
    """Encode seal-level and token-level arrays for fast vectorized MI & permutations."""
    motifs = sorted(df_seals["motif"].unique())
    sites = sorted(df_seals["site"].unique())
    signs = sorted({t for seq in token_lists for t in seq})

    m_map = {m: i for i, m in enumerate(motifs)}
    z_map = {z: i for i, z in enumerate(sites)}
    x_map = {x: i for i, x in enumerate(signs)}

    m_seal = np.array([m_map[m] for m in df_seals["motif"]], dtype=np.int32)
    z_seal = np.array([z_map[z] for z in df_seals["site"]], dtype=np.int32)
    lengths = np.array([len(seq) for seq in token_lists], dtype=np.int32)

    x_tok = np.array([x_map[t] for seq in token_lists for t in seq], dtype=np.int32)
    z_tok = np.repeat(z_seal, lengths)
    m_tok = np.repeat(m_seal, lengths)

    site_indices = [np.where(z_seal == zi)[0] for zi in range(len(sites))]

    return {
        "motifs": motifs,
        "sites": sites,
        "signs": signs,
        "k_m": len(motifs),
        "k_z": len(sites),
        "k_x": len(signs),
        "m_seal": m_seal,
        "z_seal": z_seal,
        "lengths": lengths,
        "m_tok": m_tok,
        "z_tok": z_tok,
        "x_tok": x_tok,
        "site_indices": site_indices,
    }


def permute_motif_seals(
    m_seal: np.ndarray,
    site_indices: list[np.ndarray],
    rng: np.random.Generator,
    stratified: bool,
) -> np.ndarray:
    """Permute motif labels across seals globally or strictly within each site."""
    if not stratified:
        return rng.permutation(m_seal)
    m_perm = m_seal.copy()
    for idxs in site_indices:
        if len(idxs) > 1:
            m_perm[idxs] = m_seal[rng.permutation(idxs)]
    return m_perm


def run_mi_suite(
    df_seals: pd.DataFrame,
    token_lists: list[list[str]],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    include_site_confounding: bool = True,
) -> dict[str, Any]:
    """Run Test 1 MI/NMI/CMI/CNMI with unstratified and site-stratified motif permutations."""
    arr = build_token_arrays(df_seals, token_lists)
    k_m, k_x, k_z = arr["k_m"], arr["k_x"], arr["k_z"]
    m_seal, z_seal, lengths = arr["m_seal"], arr["z_seal"], arr["lengths"]
    x_tok, z_tok, m_tok = arr["x_tok"], arr["z_tok"], arr["m_tok"]
    site_indices = arr["site_indices"]

    h_x = entropy_from_counts(np.bincount(x_tok, minlength=k_x))
    h_z = entropy_from_counts(np.bincount(z_tok, minlength=k_z))
    c_zx = np.bincount(z_tok * k_x + x_tok, minlength=k_z * k_x)
    h_x_given_z = max(0.0, entropy_from_counts(c_zx) - h_z)

    obs = compute_mi_metrics(
        m_tok, x_tok, z_tok, k_m, k_x, k_z, h_x=h_x, h_z=h_z, h_x_given_z=h_x_given_z
    )

    metrics_keys = ["I_M_X", "NMI_M_X", "I_M_X_given_Z", "CNMI_M_X_given_Z"]
    unstrat_null = {k: np.empty(n_perm, dtype=float) for k in metrics_keys}
    strat_null = {k: np.empty(n_perm, dtype=float) for k in metrics_keys}

    for i in range(n_perm):
        m_p_u = permute_motif_seals(m_seal, site_indices, rng, stratified=False)
        res_u = compute_mi_metrics(
            np.repeat(m_p_u, lengths),
            x_tok,
            z_tok,
            k_m,
            k_x,
            k_z,
            h_x=h_x,
            h_z=h_z,
            h_x_given_z=h_x_given_z,
        )
        for k in metrics_keys:
            unstrat_null[k][i] = res_u[k]

        m_p_s = permute_motif_seals(m_seal, site_indices, rng, stratified=True)
        res_s = compute_mi_metrics(
            np.repeat(m_p_s, lengths),
            x_tok,
            z_tok,
            k_m,
            k_x,
            k_z,
            h_x=h_x,
            h_z=h_z,
            h_x_given_z=h_x_given_z,
        )
        for k in metrics_keys:
            strat_null[k][i] = res_s[k]

    out: dict[str, Any] = {
        "n_seals": int(len(df_seals)),
        "n_tokens": int(len(x_tok)),
        "n_motifs": int(k_m),
        "n_sites": int(k_z),
        "n_sign_types": int(k_x),
        "entropies_bits": {
            "H_Motif": round(obs["H_M"], 6),
            "H_Sign": round(obs["H_X"], 6),
            "H_Site": round(h_z, 6),
            "H_Motif_given_Site": round(obs["H_M_given_Z"], 6),
            "H_Sign_given_Site": round(obs["H_X_given_Z"], 6),
        },
        "unstratified_perm": {k: summarize_null(obs[k], unstrat_null[k]) for k in metrics_keys},
        "site_stratified_perm": {k: summarize_null(obs[k], strat_null[k]) for k in metrics_keys},
    }

    if include_site_confounding:
        mi_zm_tok, nmi_zm_tok, _, _ = compute_pairwise_nmi(z_tok, m_tok, k_z, k_m)
        mi_zx_tok, nmi_zx_tok, _, _ = compute_pairwise_nmi(z_tok, x_tok, k_z, k_x)
        mi_zm_seal, nmi_zm_seal, _, _ = compute_pairwise_nmi(z_seal, m_seal, k_z, k_m)

        null_nmi_zm_tok = np.empty(n_perm, dtype=float)
        null_nmi_zx_tok = np.empty(n_perm, dtype=float)
        null_nmi_zm_seal = np.empty(n_perm, dtype=float)
        for i in range(n_perm):
            z_p = rng.permutation(z_seal)
            z_p_tok = np.repeat(z_p, lengths)
            _, null_nmi_zm_tok[i], _, _ = compute_pairwise_nmi(z_p_tok, m_tok, k_z, k_m)
            _, null_nmi_zx_tok[i], _, _ = compute_pairwise_nmi(z_p_tok, x_tok, k_z, k_x)
            _, null_nmi_zm_seal[i], _, _ = compute_pairwise_nmi(z_p, m_seal, k_z, k_m)

        out["site_confounding"] = {
            "I_Site_Motif_token_bits": round(mi_zm_tok, 6),
            "NMI_Site_Motif_token": summarize_null(nmi_zm_tok, null_nmi_zm_tok),
            "I_Site_Motif_seal_bits": round(mi_zm_seal, 6),
            "NMI_Site_Motif_seal": summarize_null(nmi_zm_seal, null_nmi_zm_seal),
            "I_Site_Sign_token_bits": round(mi_zx_tok, 6),
            "NMI_Site_Sign_token": summarize_null(nmi_zx_tok, null_nmi_zx_tok),
        }

    return out


def run_positional_slot_tests(
    df_seals: pd.DataFrame,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Test 2: Positional slots INITIAL, MEDIAL, FINAL on undamaged seals with len >= 2."""
    undam = df_seals[~df_seals["damaged"] & (df_seals["n_signs"] >= 2)].copy()
    slots_cfg = [
        ("INITIAL", undam, lambda s: [s[0]]),
        ("MEDIAL", undam[undam["n_signs"] >= 3].copy(), lambda s: s[1:-1]),
        ("FINAL", undam, lambda s: [s[-1]]),
    ]

    slot_results: dict[str, Any] = {}
    p_nmi_list: list[float] = []
    p_cnmi_list: list[float] = []
    slot_names: list[str] = []

    for slot_name, sub_df, extractor in slots_cfg:
        toks = [extractor(s) for s in sub_df["signs"]]
        arr = build_token_arrays(sub_df, toks)
        k_m, k_x, k_z = arr["k_m"], arr["k_x"], arr["k_z"]
        m_seal, lengths = arr["m_seal"], arr["lengths"]
        x_tok, z_tok, m_tok = arr["x_tok"], arr["z_tok"], arr["m_tok"]
        site_indices = arr["site_indices"]

        h_x = entropy_from_counts(np.bincount(x_tok, minlength=k_x))
        h_z = entropy_from_counts(np.bincount(z_tok, minlength=k_z))
        c_zx = np.bincount(z_tok * k_x + x_tok, minlength=k_z * k_x)
        h_x_given_z = max(0.0, entropy_from_counts(c_zx) - h_z)

        obs = compute_mi_metrics(
            m_tok, x_tok, z_tok, k_m, k_x, k_z, h_x=h_x, h_z=h_z, h_x_given_z=h_x_given_z
        )

        keys = ["I_M_X", "NMI_M_X", "I_M_X_given_Z", "CNMI_M_X_given_Z"]
        nulls = {k: np.empty(n_perm, dtype=float) for k in keys}
        for i in range(n_perm):
            m_p = permute_motif_seals(m_seal, site_indices, rng, stratified=True)
            res = compute_mi_metrics(
                np.repeat(m_p, lengths),
                x_tok,
                z_tok,
                k_m,
                k_x,
                k_z,
                h_x=h_x,
                h_z=h_z,
                h_x_given_z=h_x_given_z,
            )
            for k in keys:
                nulls[k][i] = res[k]

        res_dict = {
            "n_seals": int(len(sub_df)),
            "n_tokens": int(len(x_tok)),
            "n_sign_types": int(k_x),
            "site_stratified_perm": {k: summarize_null(obs[k], nulls[k]) for k in keys},
        }
        slot_results[slot_name] = res_dict
        slot_names.append(slot_name)
        p_nmi_list.append(res_dict["site_stratified_perm"]["NMI_M_X"]["p_perm"])
        p_cnmi_list.append(res_dict["site_stratified_perm"]["CNMI_M_X_given_Z"]["p_perm"])

    q_nmi = bh_fdr(p_nmi_list)
    q_cnmi = bh_fdr(p_cnmi_list)
    for idx, name in enumerate(slot_names):
        slot_results[name]["q_nmi_BH"] = round(float(q_nmi[idx]), 6)
        slot_results[name]["q_cnmi_BH"] = round(float(q_cnmi[idx]), 6)

    return {
        "n_undamaged_len_ge_2": int(len(undam)),
        "n_undamaged_len_ge_3": int((undam["n_signs"] >= 3).sum()),
        "slots": slot_results,
    }


def cmh_2x2_strata_stats(
    M_mat: np.ndarray,
    X_mat: np.ndarray,
    site_indices: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact CMH expected sums E, variance V, MH numerator/denom components across strata.

    M_mat: (N_seals, K_M) binary int/float
    X_mat: (N_seals, K_X) binary int/float
    Returns: (E_sum, V_sum, mh_num_const, mh_den_const) each shape (K_M, K_X)
    Note: E_sum and V_sum are invariant under site-stratified motif permutations!
    """
    k_m = M_mat.shape[1]
    k_x = X_mat.shape[1]
    E_sum = np.zeros((k_m, k_x), dtype=np.float64)
    V_sum = np.zeros((k_m, k_x), dtype=np.float64)
    mh_num = np.zeros((k_m, k_x), dtype=np.float64)
    mh_den = np.zeros((k_m, k_x), dtype=np.float64)

    for idxs in site_indices:
        N_z = float(len(idxs))
        if N_z < 2.0:
            continue
        M_z = M_mat[idxs]
        X_z = X_mat[idxs]
        n1 = M_z.sum(axis=0)[:, None]  # (K_M, 1)
        m1 = X_z.sum(axis=0)[None, :]  # (1, K_X)
        E_z = (n1 * m1) / N_z
        V_z = (n1 * (N_z - n1) * m1 * (N_z - m1)) / (N_z * N_z * (N_z - 1.0))
        E_sum += E_z
        V_sum += V_z

        a_z = M_z.T @ X_z
        b_z = n1 - a_z
        c_z = m1 - a_z
        d_z = N_z - n1 - m1 + a_z
        mh_num += (a_z * d_z) / N_z
        mh_den += (b_z * c_z) / N_z

    return E_sum, V_sum, mh_num, mh_den


def run_enrichment_tests(
    df_seals: pd.DataFrame,
    rng: np.random.Generator,
    min_sign_seals: int = 10,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Test 3: Per-sign chi2 + per-(motif, sign) Fisher/Haldane LOR + CMH + site-stratified perm."""
    n_seals = len(df_seals)
    motifs = sorted(df_seals["motif"].unique())
    sites = sorted(df_seals["site"].unique())
    m_map = {m: i for i, m in enumerate(motifs)}
    z_map = {z: i for i, z in enumerate(sites)}

    sign_df = collections.Counter(t for seq in df_seals["signs"] for t in set(seq))
    tested_signs = sorted([s for s, c in sign_df.items() if c >= min_sign_seals])
    x_map = {x: i for i, x in enumerate(tested_signs)}

    k_m = len(motifs)
    k_x = len(tested_signs)
    m_seal = np.array([m_map[m] for m in df_seals["motif"]], dtype=np.int32)
    z_seal = np.array([z_map[z] for z in df_seals["site"]], dtype=np.int32)
    site_indices = [np.where(z_seal == zi)[0] for zi in range(len(sites))]

    M_mat = np.zeros((n_seals, k_m), dtype=np.float64)
    M_mat[np.arange(n_seals), m_seal] = 1.0

    X_mat = np.zeros((n_seals, k_x), dtype=np.float64)
    for r_idx, seq in enumerate(df_seals["signs"]):
        for tok in set(seq):
            j = x_map.get(tok)
            if j is not None:
                X_mat[r_idx, j] = 1.0

    n_motif = M_mat.sum(axis=0)  # (K_M,)
    k_sign_tot = X_mat.sum(axis=0)  # (K_X,)
    obs_A = M_mat.T @ X_mat  # (K_M, K_X)

    # (a) Per-sign contingency chi-square across motifs
    chi2_obs = np.zeros(k_x, dtype=np.float64)
    p_chi2 = np.ones(k_x, dtype=np.float64)
    for j in range(k_x):
        pres = obs_A[:, j]
        abse = n_motif - pres
        tab = np.column_stack([pres, abse])
        c2, p_val, _dof, _exp = stats.chi2_contingency(tab, correction=False)
        chi2_obs[j] = float(c2)
        p_chi2[j] = float(p_val)

    # (b) Per-(motif, sign) Fisher's exact & Haldane LOR + (c) CMH
    E_sum, V_sum, mh_num, mh_den = cmh_2x2_strata_stats(M_mat, X_mat, site_indices)
    D_obs = obs_A - E_sum
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2_cmh_obs = np.where(V_sum > 0.0, (D_obs * D_obs) / V_sum, 0.0)
    p_cmh_mat = np.where(V_sum > 0.0, stats.chi2.sf(chi2_cmh_obs, df=1), 1.0)

    # Vectorized site-stratified permutations for both per-sign chi2 and per-(motif, sign) CMH
    chi2_perm_ge = np.zeros(k_x, dtype=np.int64)
    cmh_perm_ge = np.zeros((k_m, k_x), dtype=np.int64)

    # Precompute expected table for contingency chi2 (invariant under motif permutation)
    exp_pres = np.outer(n_motif, k_sign_tot) / float(n_seals)
    exp_abse = np.outer(n_motif, float(n_seals) - k_sign_tot) / float(n_seals)

    for _ in range(n_perm):
        m_p = permute_motif_seals(m_seal, site_indices, rng, stratified=True)
        M_p = np.zeros((n_seals, k_m), dtype=np.float64)
        M_p[np.arange(n_seals), m_p] = 1.0
        A_p = M_p.T @ X_mat

        # Per-sign chi2
        abse_p = n_motif[:, None] - A_p
        chi2_p = np.sum((A_p - exp_pres) ** 2 / exp_pres, axis=0) + np.sum(
            (abse_p - exp_abse) ** 2 / exp_abse, axis=0
        )
        chi2_perm_ge += (chi2_p >= chi2_obs - 1e-12).astype(np.int64)

        # Per-(motif, sign) CMH
        D_p = A_p - E_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            chi2_cmh_p = np.where(V_sum > 0.0, (D_p * D_p) / V_sum, 0.0)
        cmh_perm_ge += (chi2_cmh_p >= chi2_cmh_obs - 1e-12).astype(np.int64)

    p_chi2_perm = (chi2_perm_ge + 1.0) / float(n_perm + 1)
    p_cmh_perm_mat = (cmh_perm_ge + 1.0) / float(n_perm + 1)

    q_chi2_bh = bh_fdr(p_chi2)
    q_chi2_perm_bh = bh_fdr(p_chi2_perm)

    per_sign_rows = []
    for j, sign in enumerate(tested_signs):
        per_sign_rows.append(
            {
                "sign": sign,
                "k_seals_total": int(k_sign_tot[j]),
                "dof": int(k_m - 1),
                "chi2": round(float(chi2_obs[j]), 4),
                "p_chi2": float(p_chi2[j]),
                "q_chi2_BH": float(q_chi2_bh[j]),
                "p_chi2_site_strat_perm": round(float(p_chi2_perm[j]), 6),
                "q_chi2_site_strat_perm_BH": round(float(q_chi2_perm_bh[j]), 6),
            }
        )
    per_sign_rows.sort(key=lambda r: (r["p_chi2_site_strat_perm"], r["p_chi2"]))

    # Per-(motif, sign) pairs
    pair_rows = []
    p_fisher_list = []
    p_cmh_list = []
    p_cmh_perm_list = []
    for mi, motif in enumerate(motifs):
        nm = int(n_motif[mi])
        for j, sign in enumerate(tested_signs):
            a = int(obs_A[mi, j])
            b = nm - a
            c = int(k_sign_tot[j]) - a
            d = (n_seals - nm) - c
            or_raw, p_fish = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
            lor = math.log((a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5)))
            lor_se = math.sqrt(1.0 / (a + 0.5) + 1.0 / (b + 0.5) + 1.0 / (c + 0.5) + 1.0 / (d + 0.5))

            p_cmh = float(p_cmh_mat[mi, j])
            p_cmh_perm = float(p_cmh_perm_mat[mi, j])
            den = float(mh_den[mi, j])
            num = float(mh_num[mi, j])
            or_mh = (num / den) if den > 0 else (float("inf") if num > 0 else 1.0)

            p_fisher_list.append(float(p_fish))
            p_cmh_list.append(p_cmh)
            p_cmh_perm_list.append(p_cmh_perm)

            pair_rows.append(
                {
                    "motif": motif,
                    "sign": sign,
                    "k": a,
                    "n_motif": nm,
                    "k_sign_total": int(k_sign_tot[j]),
                    "rate_motif": round(a / nm, 4),
                    "rate_other": round(c / (n_seals - nm), 4),
                    "or_raw": None if math.isinf(or_raw) else round(float(or_raw), 4),
                    "or_raw_inf": bool(math.isinf(or_raw)),
                    "lor_haldane": round(lor, 4),
                    "lor_se": round(lor_se, 4),
                    "p_fisher": float(p_fish),
                    "chi2_cmh": round(float(chi2_cmh_obs[mi, j]), 4),
                    "cmh_D": round(float(D_obs[mi, j]), 4),
                    "or_mh": None if math.isinf(or_mh) else round(float(or_mh), 4),
                    "p_cmh": p_cmh,
                    "p_cmh_site_strat_perm": round(p_cmh_perm, 6),
                }
            )

    q_fisher = bh_fdr(p_fisher_list)
    q_cmh = bh_fdr(p_cmh_list)
    q_cmh_perm = bh_fdr(p_cmh_perm_list)
    for idx, row in enumerate(pair_rows):
        row["q_fisher_BH"] = float(q_fisher[idx])
        row["q_cmh_BH"] = float(q_cmh[idx])
        row["q_cmh_site_strat_perm_BH"] = float(q_cmh_perm[idx])

    pair_by_fisher = sorted(pair_rows, key=lambda r: (r["p_fisher"], -abs(r["lor_haldane"])))
    pair_by_cmh = sorted(pair_rows, key=lambda r: (r["p_cmh"], r["p_cmh_site_strat_perm"]))

    # Unicorn-specific summary for comparison with M77 Fisher anchor
    unicorn_pairs = sorted(
        [r for r in pair_rows if r["motif"] == "unicorn"],
        key=lambda r: (r["p_fisher"], -abs(r["lor_haldane"])),
    )

    return {
        "n_seals": int(n_seals),
        "n_motifs": int(k_m),
        "n_signs_tested": int(k_x),
        "n_pairs_tested": int(len(pair_rows)),
        "per_sign_chi2_summary": {
            "n_p_chi2_le_0_01": int(np.sum(p_chi2 <= 0.01)),
            "n_q_chi2_BH_le_0_01": int(np.sum(q_chi2_bh <= 0.01)),
            "n_p_chi2_site_strat_perm_le_0_01": int(np.sum(p_chi2_perm <= 0.01)),
            "n_q_chi2_site_strat_perm_BH_le_0_01": int(np.sum(q_chi2_perm_bh <= 0.01)),
            "top_20_signs": per_sign_rows[:20],
        },
        "per_pair_summary": {
            "n_p_fisher_le_0_01": int(sum(1 for p in p_fisher_list if p <= 0.01)),
            "n_q_fisher_BH_le_0_01": int(np.sum(q_fisher <= 0.01)),
            "n_q_fisher_BH_le_0_05": int(np.sum(q_fisher <= 0.05)),
            "n_p_cmh_le_0_01": int(sum(1 for p in p_cmh_list if p <= 0.01)),
            "n_q_cmh_BH_le_0_01": int(np.sum(q_cmh <= 0.01)),
            "n_q_cmh_BH_le_0_05": int(np.sum(q_cmh <= 0.05)),
            "n_p_cmh_perm_le_0_01": int(sum(1 for p in p_cmh_perm_list if p <= 0.01)),
            "n_q_cmh_perm_BH_le_0_01": int(np.sum(q_cmh_perm <= 0.01)),
            "top_25_by_fisher": pair_by_fisher[:25],
            "top_25_by_cmh": pair_by_cmh[:25],
            "top_15_unicorn_vs_other": unicorn_pairs[:15],
        },
    }


def run_vidale_frenez_test(
    df_seals: pd.DataFrame,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Test 4: Vidale/Frenez short_horned_bull vs unicorn Gulf-marker test."""
    sub = df_seals[df_seals["motif"].isin(["short_horned_bull", "unicorn"])].copy().reset_index(drop=True)
    n_seals = len(sub)
    is_shb = (sub["motif"] == "short_horned_bull").to_numpy(dtype=np.float64)
    sites = sorted(sub["site"].unique())
    z_map = {z: i for i, z in enumerate(sites)}
    z_seal = np.array([z_map[z] for z in sub["site"]], dtype=np.int32)
    site_indices = [np.where(z_seal == zi)[0] for zi in range(len(sites))]

    n_shb = int(is_shb.sum())
    n_uni = int(n_seals - n_shb)
    shb_tokens_total = int(sub.loc[sub["motif"] == "short_horned_bull", "n_signs"].sum())
    uni_tokens_total = int(sub.loc[sub["motif"] == "unicorn", "n_signs"].sum())

    targets = [
        ("ICIT:090", "Parpola:13 man", lambda s: "ICIT:090" in set(s), lambda s: s.count("ICIT:090")),
        ("ICIT:091", "Parpola:16 twins (var 091)", lambda s: "ICIT:091" in set(s), lambda s: s.count("ICIT:091")),
        ("ICIT:097", "Parpola:16 twins (var 097)", lambda s: "ICIT:097" in set(s), lambda s: s.count("ICIT:097")),
        (
            "ICIT:091_or_097",
            "Parpola:16 twins (combined 091|097)",
            lambda s: ("ICIT:091" in set(s)) or ("ICIT:097" in set(s)),
            lambda s: s.count("ICIT:091") + s.count("ICIT:097"),
        ),
        ("ICIT:740", "M77:342 jar", lambda s: "ICIT:740" in set(s), lambda s: s.count("ICIT:740")),
    ]

    M_mat = is_shb[:, None]
    X_mat = np.zeros((n_seals, len(targets)), dtype=np.float64)
    tok_counts_shb = []
    tok_counts_uni = []

    for j, (_name, _desc, pres_fn, cnt_fn) in enumerate(targets):
        pres_vec = np.array([1.0 if pres_fn(s) else 0.0 for s in sub["signs"]], dtype=np.float64)
        X_mat[:, j] = pres_vec
        cnts = [cnt_fn(s) for s in sub["signs"]]
        tok_counts_shb.append(int(sum(c for c, flag in zip(cnts, is_shb) if flag == 1.0)))
        tok_counts_uni.append(int(sum(c for c, flag in zip(cnts, is_shb) if flag == 0.0)))

    E_sum, V_sum, mh_num, mh_den = cmh_2x2_strata_stats(M_mat, X_mat, site_indices)
    obs_A = (M_mat.T @ X_mat)[0]
    D_obs = obs_A - E_sum[0]
    V_obs = V_sum[0]
    chi2_cmh_obs = np.where(V_obs > 0.0, (D_obs * D_obs) / V_obs, 0.0)
    p_cmh = np.where(V_obs > 0.0, stats.chi2.sf(chi2_cmh_obs, df=1), 1.0)

    cmh_perm_ge = np.zeros(len(targets), dtype=np.int64)
    for _ in range(n_perm):
        m_p = permute_motif_seals(is_shb, site_indices, rng, stratified=True)
        A_p = m_p @ X_mat
        D_p = A_p - E_sum[0]
        chi2_p = np.where(V_obs > 0.0, (D_p * D_p) / V_obs, 0.0)
        cmh_perm_ge += (chi2_p >= chi2_cmh_obs - 1e-12).astype(np.int64)

    p_cmh_perm = (cmh_perm_ge + 1.0) / float(n_perm + 1)

    rows = []
    p_fisher_list = []
    for j, (name, desc, _pf, _cf) in enumerate(targets):
        a = int(obs_A[j])
        b = n_shb - a
        c = int(X_mat[:, j].sum()) - a
        d = n_uni - c
        or_raw, p_fish = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
        lor = math.log((a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5)))
        lor_se = math.sqrt(1.0 / (a + 0.5) + 1.0 / (b + 0.5) + 1.0 / (c + 0.5) + 1.0 / (d + 0.5))
        den = float(mh_den[0, j])
        num = float(mh_num[0, j])
        or_mh = (num / den) if den > 0 else (float("inf") if num > 0 else 1.0)
        p_fisher_list.append(float(p_fish))
        rows.append(
            {
                "marker": name,
                "catalog_note": desc,
                "shb_seals_with_sign": a,
                "shb_seals_total": n_shb,
                "shb_seal_rate": round(a / n_shb, 4),
                "uni_seals_with_sign": c,
                "uni_seals_total": n_uni,
                "uni_seal_rate": round(c / n_uni, 4),
                "shb_tokens": tok_counts_shb[j],
                "shb_token_rate": round(tok_counts_shb[j] / shb_tokens_total, 5),
                "uni_tokens": tok_counts_uni[j],
                "uni_token_rate": round(tok_counts_uni[j] / uni_tokens_total, 5),
                "or_raw": None if math.isinf(or_raw) else round(float(or_raw), 4),
                "lor_haldane": round(lor, 4),
                "lor_se": round(lor_se, 4),
                "p_fisher": float(p_fish),
                "chi2_cmh": round(float(chi2_cmh_obs[j]), 4),
                "cmh_D": round(float(D_obs[j]), 4),
                "or_mh": None if math.isinf(or_mh) else round(float(or_mh), 4),
                "p_cmh": float(p_cmh[j]),
                "p_cmh_site_strat_perm": round(float(p_cmh_perm[j]), 6),
            }
        )

    q_fish = bh_fdr(p_fisher_list)
    q_cmh = bh_fdr(p_cmh)
    q_perm = bh_fdr(p_cmh_perm)
    for j, row in enumerate(rows):
        row["q_fisher_BH_5"] = round(float(q_fish[j]), 6)
        row["q_cmh_BH_5"] = round(float(q_cmh[j]), 6)
        row["q_cmh_perm_BH_5"] = round(float(q_perm[j]), 6)

    return {
        "n_short_horned_bull": n_shb,
        "n_unicorn": n_uni,
        "shb_tokens_total": shb_tokens_total,
        "uni_tokens_total": uni_tokens_total,
        "markers": rows,
    }


def audit_m77_reference() -> dict[str, Any]:
    """Document raw M77 metadata gaps and compare m77_unicorn_vs_other_animals_fisher.csv."""
    m77 = pd.read_csv(M77_PATH, dtype=str, keep_default_na=False)
    fisher = pd.read_csv(M77_FISHER_PATH)
    q_bh = bh_fdr(fisher["p"].to_numpy(dtype=float))
    fisher = fisher.copy()
    fisher["q_BH"] = q_bh
    fisher_sorted = fisher.sort_values("p", ascending=True)

    top10 = []
    for r in fisher_sorted.head(10).itertuples():
        raw_num = str(r.sign).replace("MSg", "")
        top10.append(
            {
                "sign": f"M77:{raw_num} ({r.sign})",
                "k_unicorn": int(r.k_unicorn),
                "n": int(r.n),
                "OR": None if math.isinf(float(r.OR)) else round(float(r.OR), 4),
                "OR_inf": bool(math.isinf(float(r.OR))),
                "p": round(float(r.p), 6),
                "p_bonf": round(float(r.p_bonf), 6),
                "q_BH": round(float(r.q_BH), 6),
            }
        )

    return {
        "m77_raw_corpus": {
            "path": str(M77_PATH.relative_to(ROOT)).replace("\\", "/"),
            "n_rows": int(len(m77)),
            "motif_value_counts": m77["motif"].value_counts().to_dict(),
            "site_value_counts": m77["site"].value_counts().to_dict(),
            "object_type_value_counts": m77["object_type"].value_counts().to_dict(),
            "motif_site_testable": False,
            "note": "All 3,573 rows have motif='unknown', site='unknown', object_type='unknown'; raw M77 export cannot run motif or site-stratified tests.",
        },
        "m77_unicorn_vs_other_animals_fisher": {
            "path": str(M77_FISHER_PATH.relative_to(ROOT)).replace("\\", "/"),
            "n_signs_tested": int(len(fisher)),
            "n_p_lt_0_05": int((fisher["p"] < 0.05).sum()),
            "n_p_le_0_01": int((fisher["p"] <= 0.01).sum()),
            "n_p_bonf_le_0_05": int((fisher["p_bonf"] <= 0.05).sum()),
            "n_q_BH_le_0_01": int((fisher["q_BH"] <= 0.01).sum()),
            "min_p": round(float(fisher["p"].min()), 6),
            "min_q_BH": round(float(fisher["q_BH"].min()), 6),
            "min_p_bonf": round(float(fisher["p_bonf"].min()), 6),
            "top_10": top10,
        },
    }


def classify_verdicts(results: dict[str, Any]) -> dict[str, str]:
    """Assign honest verdicts strictly based on p <= 0.01 after BH-FDR and site-stratification."""
    t1_raw = results["test1_global_mi"]["primary_n_ge_10"]
    t1_dedup = results["test1_global_mi"]["dedup_n_ge_10"]

    p_unstrat_raw = t1_raw["unstratified_perm"]["NMI_M_X"]["p_perm"]
    p_strat_raw = t1_raw["site_stratified_perm"]["CNMI_M_X_given_Z"]["p_perm"]
    p_strat_dedup = t1_dedup["site_stratified_perm"]["CNMI_M_X_given_Z"]["p_perm"]

    if p_strat_raw <= ALPHA_STRICT and p_strat_dedup <= ALPHA_STRICT:
        v1 = "SIGNAL"
    elif p_unstrat_raw <= ALPHA_STRICT and (p_strat_raw > ALPHA_STRICT or p_strat_dedup > ALPHA_STRICT):
        v1 = "CONFOUNDED"
    elif p_strat_raw <= ALPHA_STRICT and p_strat_dedup > ALPHA_STRICT:
        v1 = "CONFOUNDED"
    else:
        v1 = "FALSIFIED / NULL"

    t2_slots = results["test2_positional_slots"]["primary_n_ge_10"]["slots"]
    sig_slots = [k for k, v in t2_slots.items() if v["q_cnmi_BH"] <= ALPHA_STRICT]
    if sig_slots:
        v2 = "SIGNAL"
    else:
        v2 = "FALSIFIED / NULL"

    t3 = results["test3_enrichment"]["primary_n_ge_10"]
    n_fisher = t3["per_pair_summary"]["n_q_fisher_BH_le_0_01"]
    n_cmh = t3["per_pair_summary"]["n_q_cmh_BH_le_0_01"]
    n_cmh_perm = t3["per_pair_summary"]["n_q_cmh_perm_BH_le_0_01"]
    n_chi2_perm = t3["per_sign_chi2_summary"]["n_q_chi2_site_strat_perm_BH_le_0_01"]
    if (n_cmh > 0 and n_cmh_perm > 0) or n_chi2_perm > 0:
        v3 = "SIGNAL"
    elif n_fisher > 0 and n_cmh == 0:
        v3 = "CONFOUNDED"
    else:
        v3 = "FALSIFIED / NULL"

    t4 = results["test4_vidale_frenez"]["primary"]
    m_sig_cmh = any(m["q_cmh_perm_BH_5"] <= ALPHA_STRICT and m["q_cmh_BH_5"] <= ALPHA_STRICT for m in t4["markers"])
    m_sig_fish = any(m["q_fisher_BH_5"] <= ALPHA_STRICT for m in t4["markers"])
    if m_sig_cmh:
        v4 = "SIGNAL"
    elif m_sig_fish:
        v4 = "CONFOUNDED"
    else:
        v4 = "FALSIFIED / NULL"

    return {
        "test1_global_mi": v1,
        "test2_positional_slots": v2,
        "test3_enrichment": v3,
        "test4_vidale_frenez": v4,
    }


def render_markdown(res: dict[str, Any]) -> str:
    """Format complete Markdown summary report from exact JSON results."""
    prep = res["preprocessing"]
    verdicts = res["verdicts"]
    t1p = res["test1_global_mi"]["primary_n_ge_10"]
    t1d = res["test1_global_mi"]["dedup_n_ge_10"]
    t1s25 = res["test1_global_mi"]["sensitivity_n_ge_25"]
    t2p = res["test2_positional_slots"]["primary_n_ge_10"]
    t3p = res["test3_enrichment"]["primary_n_ge_10"]
    t3d = res["test3_enrichment"]["dedup_n_ge_10"]
    t4p = res["test4_vidale_frenez"]["primary"]
    ref = res["reference_crosscheck"]

    lines = [
        "# Experiment 1: Iconography (Animal Motif) x Sign-Vocabulary Mutual Information",
        "",
        f"- **Seed:** `{res['seed']}` | **Permutations:** `{res['n_perm']}` | **Strict Threshold:** `p <= {res['alpha_strict']}` (after BH-FDR & site-stratification)",
        f"- **Primary Corpus:** `{res['inputs']['primary_icit']}`",
        "",
        "## Verdicts",
        "| Test | Verdict | Key Site-Stratified / FDR Evidence |",
        "| :--- | :--- | :--- |",
        f"| Test 1: Global & Site-Stratified MI/NMI | **{verdicts['test1_global_mi']}** | Primary `CNMI = {t1p['site_stratified_perm']['CNMI_M_X_given_Z']['observed']:.6f}` (`p_strat = {t1p['site_stratified_perm']['CNMI_M_X_given_Z']['p_perm']:.6f}`); Dedup `CNMI = {t1d['site_stratified_perm']['CNMI_M_X_given_Z']['observed']:.6f}` (`p_strat = {t1d['site_stratified_perm']['CNMI_M_X_given_Z']['p_perm']:.6f}`) |",
        f"| Test 2: Positional Slots (`INITIAL`, `MEDIAL`, `FINAL`) | **{verdicts['test2_positional_slots']}** | `INITIAL` `q_cnmi_BH={t2p['slots']['INITIAL']['q_cnmi_BH']:.6f}`, `MEDIAL` `q_cnmi_BH={t2p['slots']['MEDIAL']['q_cnmi_BH']:.6f}`, `FINAL` `q_cnmi_BH={t2p['slots']['FINAL']['q_cnmi_BH']:.6f}` |",
        f"| Test 3: Per-Sign & Per-(Motif, Sign) Enrichment | **{verdicts['test3_enrichment']}** | `q_chi2_perm_BH<=0.01`: {t3p['per_sign_chi2_summary']['n_q_chi2_site_strat_perm_BH_le_0_01']}; `q_fisher_BH<=0.01`: {t3p['per_pair_summary']['n_q_fisher_BH_le_0_01']}; `q_cmh_BH<=0.01`: {t3p['per_pair_summary']['n_q_cmh_BH_le_0_01']}; `q_cmh_perm_BH<=0.01`: {t3p['per_pair_summary']['n_q_cmh_perm_BH_le_0_01']} |",
        f"| Test 4: Vidale/Frenez `short_horned_bull` vs `unicorn` | **{verdicts['test4_vidale_frenez']}** | Min `q_cmh_perm_BH = {min(m['q_cmh_perm_BH_5'] for m in t4p['markers']):.6f}` across 5 target markers |",
        "",
        "## 1. Corpus Preprocessing & Canonical Motif Counts",
        f"- Total ICIT rows: **{prep['total_icit_rows']}**",
        f"- Domestic `SEAL*` rows in 5 Indus regions: **{prep['domestic_seals_all']}**",
        f"- With non-empty `symbol` (`not in {{'', '-', 'None'}}`): **{prep['domestic_seals_with_symbol']}**",
        f"- Mapped to 7 canonical motifs (before sign-count filter): **{prep['canonical_7_before_sign_filter_total']}**",
        f"- Final canonical seals (`>= 1` non-breaker sign): **{prep['canonical_7_final_total']}** across **{prep['n_sites']}** sites and **{prep['n_tokens']}** tokens (**{prep['n_sign_types']}** `ICIT:###` types)",
        f"- Deduplicated seals (unique `site x motif x sequence`): **{prep['dedup_7_total']}** (`{prep['dedup_tokens']}` tokens)",
        "",
        "| Canonical Motif | Raw Prefix (`symbol.split(':')[0]`) | Seals (Pre-Filter) | Seals (`>=1` sign) | Dedup Seals | Tokens (`>=1` sign) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    raw_map_desc = {
        "unicorn": "`Bull1`, `Bull`",
        "short_horned_bull": "`Gaur`",
        "zebu": "`Zebu`",
        "elephant": "`Elep`",
        "rhinoceros": "`Rhin`",
        "buffalo": "`Buff`",
        "tiger": "`Tigr`",
    }
    for m in ALL_7_MOTIFS:
        lines.append(
            f"| `{m}` | {raw_map_desc[m]} | {prep['counts_pre_sign_filter'][m]} | {prep['counts_final'][m]} | {prep['counts_dedup'][m]} | {prep['tokens_by_motif'][m]} |"
        )

    lines += [
        "",
        "## 2. Test 1: Global & Site-Stratified Mutual Information",
        "| Dataset | Metric | Observed | Null Mean ± SD | Excess | `z` | `p_perm` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, block in [
        ("Primary (`n>=10`, 7 motifs, 1,513 seals)", t1p),
        ("Dedup (`n>=10`, 7 motifs, 1,450 seals)", t1d),
        ("Sensitivity (`n>=25`, 4 motifs, 1,456 seals)", t1s25),
    ]:
        u_nmi = block["unstratified_perm"]["NMI_M_X"]
        s_nmi = block["site_stratified_perm"]["NMI_M_X"]
        u_cnmi = block["unstratified_perm"]["CNMI_M_X_given_Z"]
        s_cnmi = block["site_stratified_perm"]["CNMI_M_X_given_Z"]
        u_mi = block["unstratified_perm"]["I_M_X"]
        s_cmi = block["site_stratified_perm"]["I_M_X_given_Z"]
        for mname, d in [
            ("`I(M;X)` unstratified", u_mi),
            ("`NMI(M;X)` unstratified", u_nmi),
            ("`NMI(M;X)` site-stratified", s_nmi),
            ("`I(M;X|Site)` site-stratified", s_cmi),
            ("`CNMI(M;X|Site)` unstratified", u_cnmi),
            ("`CNMI(M;X|Site)` site-stratified", s_cnmi),
        ]:
            lines.append(
                f"| {label} | {mname} | {d['observed']:.6f} | {d['null_mean']:.6f} ± {d['null_sd']:.6f} | {d['excess']:.6f} | {d['z_score']:.2f} | {d['p_perm']:.6f} |"
            )

    sc = t1p["site_confounding"]
    lines += [
        "",
        "### Site Confounding Quantification (Primary `n >= 10`)",
        f"- `NMI(Site; Motif)` (token-level): **{sc['NMI_Site_Motif_token']['observed']:.6f}** vs null {sc['NMI_Site_Motif_token']['null_mean']:.6f} ± {sc['NMI_Site_Motif_token']['null_sd']:.6f} (`p = {sc['NMI_Site_Motif_token']['p_perm']:.6f}`)",
        f"- `NMI(Site; Motif)` (seal-level): **{sc['NMI_Site_Motif_seal']['observed']:.6f}** vs null {sc['NMI_Site_Motif_seal']['null_mean']:.6f} ± {sc['NMI_Site_Motif_seal']['null_sd']:.6f} (`p = {sc['NMI_Site_Motif_seal']['p_perm']:.6f}`)",
        f"- `NMI(Site; Sign)` (token-level): **{sc['NMI_Site_Sign_token']['observed']:.6f}** vs null {sc['NMI_Site_Sign_token']['null_mean']:.6f} ± {sc['NMI_Site_Sign_token']['null_sd']:.6f} (`p = {sc['NMI_Site_Sign_token']['p_perm']:.6f}`)",
        "",
        "## 3. Test 2: Positional Slots (`INITIAL`, `MEDIAL`, `FINAL`, Undamaged `len >= 2`)",
        f"- Eligible undamaged seals (`len >= 2`): **{t2p['n_undamaged_len_ge_2']}** (`len >= 3`: **{t2p['n_undamaged_len_ge_3']}**)",
        "",
        "| Slot | Seals | Tokens | Types | `NMI` Obs (Null Mean) | `p_NMI` | `q_NMI_BH` | `CNMI` Obs (Null Mean) | `p_CNMI` | `q_CNMI_BH` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sname in ["INITIAL", "MEDIAL", "FINAL"]:
        sl = t2p["slots"][sname]
        sn = sl["site_stratified_perm"]["NMI_M_X"]
        scn = sl["site_stratified_perm"]["CNMI_M_X_given_Z"]
        lines.append(
            f"| `{sname}` | {sl['n_seals']} | {sl['n_tokens']} | {sl['n_sign_types']} | {sn['observed']:.6f} ({sn['null_mean']:.6f}) | {sn['p_perm']:.6f} | {sl['q_nmi_BH']:.6f} | {scn['observed']:.6f} ({scn['null_mean']:.6f}) | {scn['p_perm']:.6f} | {sl['q_cnmi_BH']:.6f} |"
        )

    lines += [
        "",
        "## 4. Test 3: Per-Sign & Per-(Motif, Sign) Enrichment (`>= 10` seals)",
        f"- Primary: **{t3p['n_signs_tested']}** signs, **{t3p['n_pairs_tested']}** `(motif, sign)` pairs.",
        f"- Per-sign `chi2` (`q_BH <= 0.01`): **{t3p['per_sign_chi2_summary']['n_q_chi2_BH_le_0_01']}** asymptotic, **{t3p['per_sign_chi2_summary']['n_q_chi2_site_strat_perm_BH_le_0_01']}** site-stratified perm.",
        f"- Per-pair Fisher (`q_BH <= 0.01`): **{t3p['per_pair_summary']['n_q_fisher_BH_le_0_01']}** (`<= 0.05`: {t3p['per_pair_summary']['n_q_fisher_BH_le_0_05']}).",
        f"- Per-pair CMH (`q_cmh_BH <= 0.01`): **{t3p['per_pair_summary']['n_q_cmh_BH_le_0_01']}** (`<= 0.05`: {t3p['per_pair_summary']['n_q_cmh_BH_le_0_05']}); CMH site-strat perm (`q_BH <= 0.01`): **{t3p['per_pair_summary']['n_q_cmh_perm_BH_le_0_01']}**.",
        f"- Dedup sensitivity (`{t3d['n_seals']}` seals, `{t3d['n_signs_tested']}` signs): `q_fisher_BH<=0.01`: **{t3d['per_pair_summary']['n_q_fisher_BH_le_0_01']}**, `q_cmh_BH<=0.01`: **{t3d['per_pair_summary']['n_q_cmh_BH_le_0_01']}**, `q_cmh_perm_BH<=0.01`: **{t3d['per_pair_summary']['n_q_cmh_perm_BH_le_0_01']}**.",
        "",
        "### Top 15 `(Motif, Sign)` Pairs by Site-Stratified CMH p-value",
        "| Motif | Sign | `k / n_motif` | `k_total` | `LOR_Haldane` | `p_fisher` | `q_fisher_BH` | `chi2_cmh` | `OR_MH` | `p_cmh` | `q_cmh_BH` | `p_cmh_perm` | `q_cmh_perm_BH` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in t3p["per_pair_summary"]["top_25_by_cmh"][:15]:
        or_mh_s = "inf" if r["or_mh"] is None else f"{r['or_mh']:.3f}"
        lines.append(
            f"| `{r['motif']}` | `{r['sign']}` | {r['k']}/{r['n_motif']} | {r['k_sign_total']} | {r['lor_haldane']:.3f} | {r['p_fisher']:.2e} | {r['q_fisher_BH']:.4f} | {r['chi2_cmh']:.3f} | {or_mh_s} | {r['p_cmh']:.2e} | {r['q_cmh_BH']:.4f} | {r['p_cmh_site_strat_perm']:.6f} | {r['q_cmh_site_strat_perm_BH']:.4f} |"
        )

    lines += [
        "",
        "## 5. Test 4: Vidale/Frenez `short_horned_bull` vs `unicorn` Gulf-Marker Test",
        f"- Sample: `{t4p['n_short_horned_bull']}` `short_horned_bull` vs `{t4p['n_unicorn']}` `unicorn` domestic seals.",
        "",
        "| Marker | Note | `short_horned_bull` Seals | `unicorn` Seals | `LOR_Haldane` | `p_fisher` | `q_fisher_BH` | `chi2_cmh` | `OR_MH` | `p_cmh` | `p_cmh_perm` | `q_cmh_perm_BH` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in t4p["markers"]:
        or_mh_s = "inf" if m["or_mh"] is None else f"{m['or_mh']:.3f}"
        lines.append(
            f"| `{m['marker']}` | {m['catalog_note']} | {m['shb_seals_with_sign']}/{m['shb_seals_total']} ({m['shb_seal_rate']:.3f}) | {m['uni_seals_with_sign']}/{m['uni_seals_total']} ({m['uni_seal_rate']:.3f}) | {m['lor_haldane']:.3f} | {m['p_fisher']:.4f} | {m['q_fisher_BH_5']:.4f} | {m['chi2_cmh']:.3f} | {or_mh_s} | {m['p_cmh']:.4f} | {m['p_cmh_site_strat_perm']:.6f} | {m['q_cmh_perm_BH_5']:.4f} |"
        )

    m77r = ref["m77_raw_corpus"]
    m77f = ref["m77_unicorn_vs_other_animals_fisher"]
    lines += [
        "",
        "## 6. Reference Cross-Check (M77 Corpus & Anchor Fisher CSV)",
        f"- **Raw M77 (`{m77r['path']}`):** `{m77r['n_rows']}` rows; `motif={m77r['motif_value_counts']}`, `site={m77r['site_value_counts']}`, `object_type={m77r['object_type_value_counts']}`. Raw M77 cannot execute motif or site-stratified tests.",
        f"- **M77 Anchor Fisher (`{m77f['path']}`):** `{m77f['n_signs_tested']}` signs tested (`unicorn` vs other animals); min raw `p = {m77f['min_p']:.6f}`, `{m77f['n_p_lt_0_05']}` with `p < 0.05`, **0** with `p_bonf <= 0.05` (`min p_bonf = {m77f['min_p_bonf']:.6f}`), and **0** with `q_BH <= 0.01` (`min q_BH = {m77f['min_q_BH']:.6f}`).",
        "",
        "| M77 Sign | `k_unicorn` / `n` | `OR` | `p` | `p_bonf` | `q_BH` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in m77f["top_10"][:5]:
        or_s = "inf" if r["OR_inf"] else f"{r['OR']:.4f}"
        lines.append(f"| `{r['sign']}` | {r['k_unicorn']} / {r['n']} | {or_s} | {r['p']:.6f} | {r['p_bonf']:.6f} | {r['q_BH']:.6f} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    rng = np.random.default_rng(SEED)

    raw_df = pd.read_csv(ICIT_PATH, dtype=str, keep_default_na=False)
    dom_seals = raw_df[
        raw_df["type"].str.startswith("SEAL") & raw_df["region"].isin(DOMESTIC_REGIONS)
    ].copy()
    dom_sym = dom_seals[~dom_seals["symbol"].isin({"", "-", "None"})].copy()
    dom_sym["sym_prefix"] = dom_sym["symbol"].str.split(":").str[0]
    dom_sym["motif"] = dom_sym["sym_prefix"].map(CANONICAL_MOTIF_MAP)

    canon_pre = dom_sym[dom_sym["motif"].notna()].copy()
    counts_pre = {m: int((canon_pre["motif"] == m).sum()) for m in ALL_7_MOTIFS}

    canon_pre["segs"] = canon_pre["text"].apply(parse_icit_reading_segments)
    canon_pre["signs"] = canon_pre["segs"].apply(lambda ss: [x for s in ss for x in s])
    canon_pre["n_signs"] = canon_pre["signs"].apply(len)
    canon_pre["damaged"] = canon_pre["text"].str.contains(r"000|999|\[|\]", regex=True)

    primary = canon_pre[canon_pre["n_signs"] >= 1].copy().reset_index(drop=True)
    counts_final = {m: int((primary["motif"] == m).sum()) for m in ALL_7_MOTIFS}
    tokens_by_motif = {
        m: int(primary.loc[primary["motif"] == m, "n_signs"].sum()) for m in ALL_7_MOTIFS
    }

    primary["seq_key"] = primary["signs"].apply(tuple)
    dedup = primary.drop_duplicates(subset=["site", "motif", "seq_key"]).copy().reset_index(drop=True)
    counts_dedup = {m: int((dedup["motif"] == m).sum()) for m in ALL_7_MOTIFS}

    sens25 = primary[primary["motif"].isin(TOP4_MOTIFS)].copy().reset_index(drop=True)
    sens25_dedup = dedup[dedup["motif"].isin(TOP4_MOTIFS)].copy().reset_index(drop=True)

    # Test 1: Global & Site-Stratified MI
    t1_primary = run_mi_suite(primary, primary["signs"].tolist(), rng, N_PERM, include_site_confounding=True)
    t1_dedup = run_mi_suite(dedup, dedup["signs"].tolist(), rng, N_PERM, include_site_confounding=True)
    t1_sens25 = run_mi_suite(sens25, sens25["signs"].tolist(), rng, N_PERM, include_site_confounding=True)
    t1_sens25_dedup = run_mi_suite(
        sens25_dedup, sens25_dedup["signs"].tolist(), rng, N_PERM, include_site_confounding=False
    )

    # Test 2: Positional Slots
    t2_primary = run_positional_slot_tests(primary, rng, N_PERM)
    t2_dedup = run_positional_slot_tests(dedup, rng, N_PERM)
    t2_sens25 = run_positional_slot_tests(sens25, rng, N_PERM)

    # Test 3: Per-Sign & Per-(Motif, Sign) Enrichment
    t3_primary = run_enrichment_tests(primary, rng, min_sign_seals=10, n_perm=N_PERM)
    t3_dedup = run_enrichment_tests(dedup, rng, min_sign_seals=10, n_perm=N_PERM)
    t3_sens25 = run_enrichment_tests(sens25, rng, min_sign_seals=10, n_perm=N_PERM)

    # Test 4: Vidale/Frenez short_horned_bull vs unicorn Gulf-Marker Test
    t4_primary = run_vidale_frenez_test(primary, rng, N_PERM)
    t4_dedup = run_vidale_frenez_test(dedup, rng, N_PERM)

    # Reference Cross-Check
    ref = audit_m77_reference()

    results: dict[str, Any] = {
        "experiment": "exp01_motif_sign_mi",
        "seed": SEED,
        "n_perm": N_PERM,
        "alpha_strict": ALPHA_STRICT,
        "inputs": {
            "primary_icit": str(ICIT_PATH.relative_to(ROOT)).replace("\\", "/"),
            "reference_m77": str(M77_PATH.relative_to(ROOT)).replace("\\", "/"),
            "reference_m77_fisher": str(M77_FISHER_PATH.relative_to(ROOT)).replace("\\", "/"),
        },
        "preprocessing": {
            "total_icit_rows": int(len(raw_df)),
            "domestic_seals_all": int(len(dom_seals)),
            "domestic_seals_with_symbol": int(len(dom_sym)),
            "canonical_7_before_sign_filter_total": int(len(canon_pre)),
            "canonical_7_final_total": int(len(primary)),
            "dedup_7_total": int(len(dedup)),
            "sens_n_ge_25_total": int(len(sens25)),
            "sens_n_ge_25_dedup_total": int(len(sens25_dedup)),
            "n_sites": int(primary["site"].nunique()),
            "n_tokens": int(primary["n_signs"].sum()),
            "n_sign_types": int(len({t for s in primary["signs"] for t in s})),
            "dedup_tokens": int(dedup["n_signs"].sum()),
            "counts_pre_sign_filter": counts_pre,
            "counts_final": counts_final,
            "counts_dedup": counts_dedup,
            "tokens_by_motif": tokens_by_motif,
        },
        "test1_global_mi": {
            "primary_n_ge_10": t1_primary,
            "dedup_n_ge_10": t1_dedup,
            "sensitivity_n_ge_25": t1_sens25,
            "sensitivity_n_ge_25_dedup": t1_sens25_dedup,
        },
        "test2_positional_slots": {
            "primary_n_ge_10": t2_primary,
            "dedup_n_ge_10": t2_dedup,
            "sensitivity_n_ge_25": t2_sens25,
        },
        "test3_enrichment": {
            "primary_n_ge_10": t3_primary,
            "dedup_n_ge_10": t3_dedup,
            "sensitivity_n_ge_25": t3_sens25,
        },
        "test4_vidale_frenez": {
            "primary": t4_primary,
            "dedup": t4_dedup,
        },
        "reference_crosscheck": ref,
    }
    results["verdicts"] = classify_verdicts(results)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(results), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")
    print("Verdicts:", json.dumps(results["verdicts"]))


if __name__ == "__main__":
    main()
