"""Experiment 6: Powered Bronze Age Onomastics & Gulf Contact-Fit Audit.

Strict Provenance & Statistical Protocol (per GEMINI.md):
- Zero phonetic readings, etymologies, or translations anywhere in code or output.
- Strict sign-system isolation: every token retains its catalog prefix
  (M77:, Parpola:, ICIT:, HYB:). Raw integer IDs are never merged across catalogs.
- Strict provenance tiers:
  * Onomastics Primary: audit_status == "verified" and is_damaged == False (n = 47).
  * Onomastics Sensitivity A: Primary + museum_catalog_verified Failaka KM rows (n = 50).
  * Onomastics Sensitivity B: All undamaged complete records (n = 60).
  * Seals Primary: Undamaged L >= 2 external objects in Raw M77, Raw ICIT, and HYB
    cross-linked to data/parsed/seals_gulf_expanded.json, partitioning circular/cylinder
    (gulf_round_susa) vs classic_square Harappan exports.
  * Seals Secondary Sensitivity: Adding tentative/needs_primary_check Laursen records
    (Laursen No. 10 tentative Parpola L = 6 mapped to M77/ICIT/HYB; Laursen Nos. 6, 13
    reported sign counts).
- Fixed seed = 20261131, n_perm = 2,000 Monte Carlo permutations, Benjamini-Hochberg
  FDR correction (q <= 0.01). Honest reporting of FALSIFIED / NULL results.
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
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
SEALS_EXP_JSON = ROOT / "data" / "parsed" / "seals_gulf_expanded.json"
ANOMALOUS_JSON = ROOT / "data" / "parsed" / "anomalous_signs_contact.json"
ONOMASTICS_JSON = ROOT / "data" / "parsed" / "onomastics_bronze_age.json"
HYBRID_JSON = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
OUT_JSON = ROOT / "reports" / "exp06_powered_onomastics_and_contact_fit.json"
OUT_MD = ROOT / "reports" / "exp06_powered_onomastics_and_contact_fit.md"

SEED = 20261131
N_PERM = 2000
ALPHA = 0.1
W_TG, W_BG, W_UNI = 0.70, 0.25, 0.05
FDR_Q = 0.01

GULF_SITES = {
    "Failaka", "Qala'at al-Bahrain", "Saar", "Karzakan", "Janabiyah",
    "Dilmun", "Hajar", "Ra's al-Junayz", "Salut", "Kalba",
}
MESO_IRAN_SITES = {
    "Kish", "Nippur", "Tell Umma", "Tello", "Girsu", "Ur", "Susa",
    "Luristan", "Tepe Yahya", "Murda Sang",
}
CENTRAL_ASIA_SITES = {"Altyn Depe", "Gonur Depe"}
EXTERNAL_ICIT_SITES = GULF_SITES | MESO_IRAN_SITES | CENTRAL_ASIA_SITES

CORPUS_CONFIGS = {
    "Raw_M77": {
        "jar_sign": "M77:342",
        "openers": {"M77:001", "M77:002"},
    },
    "Raw_ICIT": {
        "jar_sign": "ICIT:740",
        "openers": {"ICIT:090", "ICIT:091", "ICIT:097"},
    },
    "HYB": {
        "jar_sign": "HYB:740",
        "openers": {"HYB:090", "HYB:091", "HYB:097"},
    },
}

TARGET_COHORTS = [
    "Meluhhan_Native",
    "Early_Dilmunite",
    "Amorite",
    "Elamite",
    "Sumerian_Akkadian",
]
EXTRA_COHORTS = ["Meluhhan_Assimilated", "Magan_Other"]

# Laursen No. 10 tentative Parpola reading (Laursen 2010: 98 n. 2):
# Parpola:053? — Parpola:364 — Parpola:145 — Parpola:126? — Parpola:016? — Parpola:145
LAURSEN10_TENTATIVE_PARPOLA = [
    "Parpola:053", "Parpola:364", "Parpola:145",
    "Parpola:126", "Parpola:016", "Parpola:145",
]
LAURSEN10_TENTATIVE_M77 = ["M77:062", "M77:387", "M77:087", "M77:108", "M77:002", "M77:087"]
LAURSEN10_TENTATIVE_ICIT = ["ICIT:222", "ICIT:803", "ICIT:032", "ICIT:006", "ICIT:091", "ICIT:032"]


def parse_m77_tokens(raw_seq: str) -> list[str]:
    """Convert raw M77 sequence string to prefixed tokens, preserving MSg0 as breaker."""
    out = []
    for tok in raw_seq.split():
        if tok == "MSg0":
            out.append("MSg0")
        else:
            out.append(f"M77:{tok[3:].zfill(3)}")
    return out


def parse_icit_reading_segments(text: str) -> list[list[str]]:
    """Convert ICIT visual L->R string into reading-order segments, reversed per '/' and split on 000/999."""
    segs = []
    for part in text.split("/"):
        tokens = list(reversed(re.findall(r"\d+", part)))
        cur = []
        for tok in tokens:
            if tok in ("000", "999"):
                if cur:
                    segs.append(cur)
                    cur = []
            else:
                cur.append(f"ICIT:{tok.zfill(3)}")
        if cur:
            segs.append(cur)
    return segs[::-1] if segs else []


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    raw_q = [0.0] * m
    for rank_idx, (orig_idx, p) in enumerate(indexed, start=1):
        raw_q[orig_idx] = min(1.0, (m / rank_idx) * p)
    q_adj = [0.0] * m
    running_min = 1.0
    for orig_idx, _p in reversed(indexed):
        running_min = min(running_min, raw_q[orig_idx])
        q_adj[orig_idx] = running_min
    return q_adj


def build_lm_counts(seqs: list[list[str]]) -> dict[str, Any]:
    """Build exact unigram, bigram, and trigram counts with <START> and <END>."""
    uni = collections.Counter()
    bg = collections.Counter()
    bg_ctx = collections.Counter()
    tg = collections.Counter()
    tg_ctx = collections.Counter()
    vocab = set()

    for s in seqs:
        for w in s:
            vocab.add(w)
        for w in s + ["<END>"]:
            uni[w] += 1
        bg_seq = ["<START>"] + s + ["<END>"]
        for a, b in zip(bg_seq, bg_seq[1:]):
            bg[(a, b)] += 1
            bg_ctx[a] += 1
        tg_seq = ["<START>", "<START>"] + s + ["<END>"]
        for a, b, c in zip(tg_seq, tg_seq[1:], tg_seq[2:]):
            tg[(a, b, c)] += 1
            tg_ctx[(a, b)] += 1

    vocab.add("<END>")
    vocab.add("<UNK>")
    return {
        "uni": uni,
        "n1": sum(uni.values()),
        "bg": bg,
        "bg_ctx": bg_ctx,
        "tg": tg,
        "tg_ctx": tg_ctx,
        "vocab": vocab,
        "vocab_size": len(vocab),
    }


def score_sequence(seq: list[str], counts: dict[str, Any], is_loo: bool = False) -> dict[str, float]:
    """Compute bigram (internal & boundary), interpolated trigram surprisals, and unseen rates."""
    uni = counts["uni"]
    n1 = counts["n1"]
    bg = counts["bg"]
    bg_ctx = counts["bg_ctx"]
    tg = counts["tg"]
    tg_ctx = counts["tg_ctx"]
    v_size = counts["vocab_size"]

    if is_loo:
        s_uni = collections.Counter(seq + ["<END>"])
        s_n1 = len(seq) + 1
        s_bg = collections.Counter(zip(["<START>"] + seq, seq + ["<END>"]))
        s_bg_ctx = collections.Counter(["<START>"] + seq)
        s_tg = collections.Counter(zip(["<START>", "<START>"] + seq, ["<START>"] + seq, seq + ["<END>"]))
        s_tg_ctx = collections.Counter(zip(["<START>", "<START>"] + seq, ["<START>"] + seq))
    else:
        s_uni = s_bg = s_bg_ctx = s_tg = s_tg_ctx = {}
        s_n1 = 0

    def p1(w: str) -> float:
        return (uni.get(w, 0) - s_uni.get(w, 0) + ALPHA) / (n1 - s_n1 + ALPHA * v_size)

    def p2(b: str, a: str) -> float:
        return (bg.get((a, b), 0) - s_bg.get((a, b), 0) + ALPHA) / (
            bg_ctx.get(a, 0) - s_bg_ctx.get(a, 0) + ALPHA * v_size
        )

    def p3(c: str, a: str, b: str) -> float:
        return (tg.get((a, b, c), 0) - s_tg.get((a, b, c), 0) + ALPHA) / (
            tg_ctx.get((a, b), 0) - s_tg_ctx.get((a, b), 0) + ALPHA * v_size
        )

    bg_int_surps = [-math.log2(p2(b, a)) for a, b in zip(seq, seq[1:])]
    unseen_bg_int = sum(
        1 for a, b in zip(seq, seq[1:]) if (bg.get((a, b), 0) - s_bg.get((a, b), 0)) == 0
    )

    bg_seq = ["<START>"] + seq + ["<END>"]
    bg_bnd_surps = [-math.log2(p2(b, a)) for a, b in zip(bg_seq, bg_seq[1:])]
    unseen_bg_bnd = sum(
        1 for a, b in zip(bg_seq, bg_seq[1:]) if (bg.get((a, b), 0) - s_bg.get((a, b), 0)) == 0
    )

    tg_seq = ["<START>", "<START>"] + seq + ["<END>"]
    tg_surps = []
    unseen_tg = 0
    for a, b, c in zip(tg_seq, tg_seq[1:], tg_seq[2:]):
        prob = W_TG * p3(c, a, b) + W_BG * p2(c, b) + W_UNI * p1(c)
        tg_surps.append(-math.log2(prob))
        if (tg.get((a, b, c), 0) - s_tg.get((a, b, c), 0)) == 0:
            unseen_tg += 1

    return {
        "bigram_surprisal_internal_bits": float(sum(bg_int_surps) / len(bg_int_surps)),
        "bigram_surprisal_boundary_bits": float(sum(bg_bnd_surps) / len(bg_bnd_surps)),
        "trigram_surprisal_bits": float(sum(tg_surps) / len(tg_surps)),
        "unseen_bigram_rate": float(unseen_bg_int / len(bg_int_surps)),
        "unseen_bigram_boundary_rate": float(unseen_bg_bnd / len(bg_bnd_surps)),
        "unseen_trigram_rate": float(unseen_tg / len(tg_surps)),
    }


def stratified_permutation_test(
    target_by_len: dict[int, list[float]],
    control_by_len: dict[int, list[float]],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    alternative: str = "greater",
) -> dict[str, Any]:
    """Exact length-stratified Monte Carlo permutation test comparing target vs control."""
    target_vals = []
    control_vals = []
    strata = []
    for length, t_list in sorted(target_by_len.items()):
        c_list = control_by_len.get(length, [])
        if not t_list or not c_list:
            continue
        target_vals.extend(t_list)
        control_vals.extend(c_list)
        pooled = np.array(t_list + c_list, dtype=float)
        strata.append((len(t_list), pooled))

    if not target_vals or not control_vals:
        return {
            "n_target": len(target_vals),
            "n_control": len(control_vals),
            "target_mean": None,
            "control_mean": None,
            "diff": None,
            "p_value": 1.0,
        }

    obs_target_mean = float(np.mean(target_vals))
    obs_ctrl_mean = float(np.mean(control_vals))
    obs_diff = obs_target_mean - obs_ctrl_mean
    n_target = len(target_vals)
    n_ctrl = len(control_vals)
    total_sum_all = sum(float(p.sum()) for _, p in strata)

    extreme = 0
    perm_diffs = np.empty(n_perm, dtype=float)
    for idx in range(n_perm):
        t_sum = 0.0
        for m_l, pooled in strata:
            chosen = rng.choice(len(pooled), size=m_l, replace=False)
            t_sum += float(pooled[chosen].sum())
        c_sum = total_sum_all - t_sum
        diff = (t_sum / n_target) - (c_sum / n_ctrl)
        perm_diffs[idx] = diff
        if alternative == "greater" and diff >= obs_diff - 1e-12:
            extreme += 1
        elif alternative == "less" and diff <= obs_diff + 1e-12:
            extreme += 1
        elif alternative == "two-sided" and abs(diff) >= abs(obs_diff) - 1e-12:
            extreme += 1

    return {
        "n_target": n_target,
        "n_control": n_ctrl,
        "target_mean": round(obs_target_mean, 4),
        "control_mean": round(obs_ctrl_mean, 4),
        "diff": round(obs_diff, 4),
        "perm_null_mean": round(float(perm_diffs.mean()), 4),
        "perm_null_sd": round(float(perm_diffs.std()), 4),
        "p_value": float((extreme + 1) / (n_perm + 1)),
    }


def two_group_permutation_test(
    group_a: list[float],
    group_b: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Two-group mean-difference Monte Carlo permutation test (A vs B)."""
    a_arr = np.array(group_a, dtype=float)
    b_arr = np.array(group_b, dtype=float)
    if len(a_arr) == 0 or len(b_arr) == 0:
        return {"n_a": len(a_arr), "n_b": len(b_arr), "p_value": 1.0}
    obs_diff = float(a_arr.mean() - b_arr.mean())
    pooled = np.concatenate([a_arr, b_arr])
    n_a = len(a_arr)

    extreme = 0
    perm_diffs = np.empty(n_perm, dtype=float)
    for idx in range(n_perm):
        perm = rng.permutation(pooled)
        diff = float(perm[:n_a].mean() - perm[n_a:].mean())
        perm_diffs[idx] = diff
        if alternative == "greater" and diff >= obs_diff - 1e-12:
            extreme += 1
        elif alternative == "less" and diff <= obs_diff + 1e-12:
            extreme += 1
        elif alternative == "two-sided" and abs(diff) >= abs(obs_diff) - 1e-12:
            extreme += 1

    return {
        "n_a": n_a,
        "n_b": len(b_arr),
        "mean_a": round(float(a_arr.mean()), 4),
        "sd_a": round(float(a_arr.std()), 4),
        "mean_b": round(float(b_arr.mean()), 4),
        "sd_b": round(float(b_arr.std()), 4),
        "diff": round(obs_diff, 4),
        "perm_null_mean": round(float(perm_diffs.mean()), 4),
        "perm_null_sd": round(float(perm_diffs.std()), 4),
        "p_value": float((extreme + 1) / (n_perm + 1)),
    }


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sample Kolmogorov-Smirnov distance sup_x |F_a(x) - F_b(x)|."""
    vals = np.sort(np.unique(np.concatenate([a, b])))
    cdf_a = np.searchsorted(np.sort(a), vals, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), vals, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_permutation_test(
    group_a: list[float],
    group_b: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Exact permutation test for two-sample KS distance (discrete-tie safe)."""
    a_arr = np.array(group_a, dtype=float)
    b_arr = np.array(group_b, dtype=float)
    if len(a_arr) == 0 or len(b_arr) == 0:
        return {"n_a": len(a_arr), "n_b": len(b_arr), "ks_stat": None, "p_value": 1.0}
    obs_ks = ks_distance(a_arr, b_arr)
    pooled = np.concatenate([a_arr, b_arr])
    n_a = len(a_arr)

    extreme = 0
    perm_ks = np.empty(n_perm, dtype=float)
    for idx in range(n_perm):
        perm = rng.permutation(pooled)
        d = ks_distance(perm[:n_a], perm[n_a:])
        perm_ks[idx] = d
        if d >= obs_ks - 1e-12:
            extreme += 1

    return {
        "n_a": n_a,
        "n_b": len(b_arr),
        "ks_stat": round(obs_ks, 4),
        "perm_null_mean": round(float(perm_ks.mean()), 4),
        "perm_null_sd": round(float(perm_ks.std()), 4),
        "p_value": float((extreme + 1) / (n_perm + 1)),
    }


def shannon_entropy_bits(tokens: list[str]) -> float:
    """Empirical Shannon entropy in bits."""
    n = len(tokens)
    if n == 0:
        return 0.0
    counts = collections.Counter(tokens)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def kl_divergence_bits(
    tokens: list[str],
    dom_init_counts: collections.Counter[str],
    dom_n: int,
    vocab_size: int,
) -> float:
    """KL divergence D_KL(P_emp || P_dom_init_smoothed) in bits (Lidstone alpha=0.1)."""
    m = len(tokens)
    if m == 0:
        return 0.0
    emp = collections.Counter(tokens)
    denom = dom_n + ALPHA * vocab_size
    kl = 0.0
    for tok, c in emp.items():
        p = c / m
        q = (dom_init_counts.get(tok, 0) + ALPHA) / denom
        kl += p * math.log2(p / q)
    return kl


def compute_structural_features(
    seq: list[str],
    jar_sign: str,
    top5_finals: set[str],
    opener_set: set[str],
) -> dict[str, Any]:
    """Compute strictly non-phonetic structural features for a sequence."""
    has_opener = seq[0] in opener_set
    aa_adj = any(seq[i] == seq[i + 1] for i in range(len(seq) - 1))
    aba_pat = any(seq[i] == seq[i + 2] and seq[i] != seq[i + 1] for i in range(len(seq) - 2))
    within_rep = len(set(seq)) < len(seq)
    return {
        "length": len(seq),
        "l_core": len(seq) - 1 if has_opener else len(seq),
        "has_opener": int(has_opener),
        "aa_adjacent": int(aa_adj),
        "aba_patterned": int(aba_pat),
        "within_seal_repeat": int(within_rep),
        "jar_final": int(seq[-1] == jar_sign),
        "top5_final": int(seq[-1] in top5_finals),
    }


def load_inputs() -> dict[str, Any]:
    """Load all parsed JSONs, hybrid signlist, and raw M77/ICIT CSVs."""
    seals_exp = json.loads(SEALS_EXP_JSON.read_text(encoding="utf-8"))
    anom_data = json.loads(ANOMALOUS_JSON.read_text(encoding="utf-8"))
    ono_data = json.loads(ONOMASTICS_JSON.read_text(encoding="utf-8"))
    hyb_data = json.loads(HYBRID_JSON.read_text(encoding="utf-8"))
    m77_df = pd.read_csv(RAW_M77, dtype=str).fillna("")
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)
    return {
        "seals_exp": seals_exp,
        "anomalous": anom_data,
        "onomastics": ono_data,
        "hybrid": hyb_data,
        "m77_df": m77_df,
        "icit_df": icit_df,
    }


def build_corpus_datasets(inputs: dict[str, Any]) -> dict[str, Any]:
    """Extract undamaged domestic & external sequences for Raw_M77, Raw_ICIT, and HYB."""
    seals_recs = inputs["seals_exp"]["records"]
    icit_to_hyb: dict[str, str] = inputs["hybrid"]["icit_to_hyb"]
    m77_df = inputs["m77_df"]
    icit_df = inputs["icit_df"]

    by_m77_id = {r["corpus_m77_id"]: r for r in seals_recs if r["corpus_m77_id"]}
    by_icit_id = {r["corpus_icit_id"]: r for r in seals_recs if r["corpus_icit_id"]}

    # --- Raw M77 ---
    is_ext_m77 = m77_df["inscription_id"].str.match(r"^(98|99)\d+")
    m77_dom_seqs: list[list[str]] = []
    for _, r in m77_df[~is_ext_m77].iterrows():
        toks = parse_m77_tokens(r["sign_sequence"])
        if toks and "MSg0" not in toks and r["damaged"] != "True":
            m77_dom_seqs.append(toks)

    m77_ext: list[dict[str, Any]] = []
    for _, r in m77_df[is_ext_m77].iterrows():
        toks = parse_m77_tokens(r["sign_sequence"])
        if "MSg0" in toks or r["damaged"] == "True" or len(toks) < 2:
            continue
        cid = f"M77:{r['inscription_id']}"
        dossier = by_m77_id.get(cid)
        if dossier:
            morph = dossier["seal_morphology"]
            syn = dossier["syntax_norm"]
            manger = dossier["Manger_Status"]
            cat_ref = dossier["Catalog_Ref"]
            audit = dossier["audit_status"]
            if morph in ("round_gulf", "hybrid_round", "cylinder"):
                group_role = "gulf_round_susa"
            elif morph == "classic_square":
                group_role = "classic_square"
            else:
                group_role = "sealing"
        else:
            morph = "unlinked_external"
            syn = "unlinked_external"
            manger = "unknown"
            cat_ref = None
            audit = None
            group_role = "unlinked_external"

        m77_ext.append({
            "corpus_id": cid,
            "catalog_ref": cat_ref,
            "dossier_audit_status": audit,
            "seal_morphology": morph,
            "syntax_norm": syn,
            "manger_status": manger,
            "is_linked": dossier is not None,
            "group_role": group_role,
            "sign_sequence": toks,
        })

    # --- Raw ICIT & HYB ---
    icit_dom_seqs: list[list[str]] = []
    for _, r in icit_df.iterrows():
        if r["site"] in EXTERNAL_ICIT_SITES or r["region"] == "Other" or r["site"] == "Shortughai":
            continue
        if r["complete"] == "Y" and not re.search(r"000|999|\[|\]", r["text"]):
            for seg in parse_icit_reading_segments(r["text"]):
                if seg:
                    icit_dom_seqs.append(seg)

    icit_ext: list[dict[str, Any]] = []
    for _, r in icit_df[icit_df["site"].isin(EXTERNAL_ICIT_SITES)].iterrows():
        if r["complete"] != "Y" or re.search(r"000|999|\[|\]", r["text"]):
            continue
        segs = parse_icit_reading_segments(r["text"])
        cid = f"ICIT:{r['id']}"
        dossier = by_icit_id.get(cid)
        for seg_idx, seg in enumerate(segs):
            if len(seg) < 2:
                continue
            if dossier:
                morph = dossier["seal_morphology"]
                syn = dossier["syntax_norm"]
                manger = dossier["Manger_Status"]
                cat_ref = dossier["Catalog_Ref"]
                audit = dossier["audit_status"]
            else:
                morph = "cylinder" if r["type"] == "SEAL:CY" else (
                    "round_gulf" if r["type"] == "SEAL:C" else (
                        "classic_square" if r["type"] == "SEAL:S" else r["type"]
                    )
                )
                syn = "unlinked_external"
                manger = "unknown"
                cat_ref = None
                audit = None

            if r["type"] in ("SEAL:C", "SEAL:CY"):
                group_role = "gulf_round_susa"
            elif r["type"] == "SEAL:S":
                group_role = "classic_square"
            else:
                group_role = "other_object"

            icit_ext.append({
                "corpus_id": cid if len(segs) == 1 else f"{cid}#seg{seg_idx + 1}",
                "site": r["site"],
                "icit_type": r["type"],
                "catalog_ref": cat_ref,
                "dossier_audit_status": audit,
                "seal_morphology": morph,
                "syntax_norm": syn,
                "manger_status": manger,
                "is_linked": dossier is not None,
                "group_role": group_role,
                "sign_sequence": seg,
            })

    hyb_dom_seqs = [[icit_to_hyb[t] for t in s] for s in icit_dom_seqs]
    hyb_ext = []
    for rec in icit_ext:
        hyb_ext.append({
            **rec,
            "sign_sequence": [icit_to_hyb[t] for t in rec["sign_sequence"]],
        })

    return {
        "Raw_M77": {"dom_seqs": m77_dom_seqs, "ext_records": m77_ext, **CORPUS_CONFIGS["Raw_M77"]},
        "Raw_ICIT": {"dom_seqs": icit_dom_seqs, "ext_records": icit_ext, **CORPUS_CONFIGS["Raw_ICIT"]},
        "HYB": {"dom_seqs": hyb_dom_seqs, "ext_records": hyb_ext, **CORPUS_CONFIGS["HYB"]},
    }


def evaluate_corpus_for_test61(
    corpus_name: str,
    corpus_data: dict[str, Any],
    icit_to_hyb: dict[str, str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Test 6.1 (LOO surprisals, top-5 retention, P1 entropy, P3 KL & opener rate)."""
    dom_seqs: list[list[str]] = corpus_data["dom_seqs"]
    ext_records: list[dict[str, Any]] = corpus_data["ext_records"]
    jar_sign: str = corpus_data["jar_sign"]
    openers: set[str] = corpus_data["openers"]

    counts = build_lm_counts(dom_seqs)
    dom_l2 = [s for s in dom_seqs if len(s) >= 2]
    loo_by_len: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    dom_seqs_by_len: dict[int, list[list[str]]] = collections.defaultdict(list)
    for s in dom_l2:
        sc = score_sequence(s, counts, is_loo=True)
        sc["seq"] = s
        loo_by_len[len(s)].append(sc)
        dom_seqs_by_len[len(s)].append(s)

    fin_counter = collections.Counter(s[-1] for s in dom_l2)
    top5_finals_list = fin_counter.most_common(5)
    top5_finals = {sig for sig, _ in top5_finals_list}
    dom_init_counter = collections.Counter(s[0] for s in dom_l2)
    dom_init_n = len(dom_l2)

    # Score every external undamaged L >= 2 object
    scored_ext = []
    for rec in ext_records:
        seq = rec["sign_sequence"]
        length = len(seq)
        sc = score_sequence(seq, counts, is_loo=False)
        ctrls = loo_by_len[length]
        n_ctrl = len(ctrls)
        bg_int_vals = [c["bigram_surprisal_internal_bits"] for c in ctrls]
        bg_bnd_vals = [c["bigram_surprisal_boundary_bits"] for c in ctrls]
        tg_vals = [c["trigram_surprisal_bits"] for c in ctrls]

        p_bg_int = float((sum(1 for v in bg_int_vals if v >= sc["bigram_surprisal_internal_bits"]) + 1) / (n_ctrl + 1))
        p_bg_bnd = float((sum(1 for v in bg_bnd_vals if v >= sc["bigram_surprisal_boundary_bits"]) + 1) / (n_ctrl + 1))
        p_tg = float((sum(1 for v in tg_vals if v >= sc["trigram_surprisal_bits"]) + 1) / (n_ctrl + 1))

        def zscore(val: float, arr: list[float]) -> float:
            sd = float(np.std(arr))
            return float((val - float(np.mean(arr))) / sd) if sd > 0 else 0.0

        feats = compute_structural_features(seq, jar_sign, top5_finals, openers)
        scored_ext.append({
            **rec,
            **feats,
            "n_loo_controls": n_ctrl,
            "bigram_surprisal_internal_bits": round(sc["bigram_surprisal_internal_bits"], 4),
            "bigram_surprisal_boundary_bits": round(sc["bigram_surprisal_boundary_bits"], 4),
            "trigram_surprisal_bits": round(sc["trigram_surprisal_bits"], 4),
            "unseen_bigram_rate": round(sc["unseen_bigram_rate"], 4),
            "unseen_bigram_boundary_rate": round(sc["unseen_bigram_boundary_rate"], 4),
            "unseen_trigram_rate": round(sc["unseen_trigram_rate"], 4),
            "p_bigram_internal": round(p_bg_int, 6),
            "p_bigram": round(p_bg_bnd, 6),
            "p_trigram": round(p_tg, 6),
            "z_bigram_internal": round(zscore(sc["bigram_surprisal_internal_bits"], bg_int_vals), 4),
            "z_bigram_boundary": round(zscore(sc["bigram_surprisal_boundary_bits"], bg_bnd_vals), 4),
            "z_trigram": round(zscore(sc["trigram_surprisal_bits"], tg_vals), 4),
        })

    q_bg_int = benjamini_hochberg([r["p_bigram_internal"] for r in scored_ext])
    q_bg = benjamini_hochberg([r["p_bigram"] for r in scored_ext])
    q_tg = benjamini_hochberg([r["p_trigram"] for r in scored_ext])
    for i, r in enumerate(scored_ext):
        r["q_bigram_internal"] = round(q_bg_int[i], 6)
        r["q_bigram"] = round(q_bg[i], 6)
        r["q_trigram"] = round(q_tg[i], 6)
        r["classification"] = (
            "Statistically Foreign-Syntax"
            if (r["p_bigram"] <= 0.05 or r["p_trigram"] <= 0.05)
            else "Indus-Internal Diaspora"
        )
        r["strict_q01"] = bool(r["q_bigram"] <= FDR_Q or r["q_trigram"] <= FDR_Q)

    dom_feats_by_len: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for s in dom_l2:
        dom_feats_by_len[len(s)].append(compute_structural_features(s, jar_sign, top5_finals, openers))

    def eval_partition(target_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        m = len(target_rows)
        if m == 0:
            return {"label": label, "n": 0}

        # Surprisals vs length-matched domestic LOO
        surp_res = {}
        for mk in ("bigram_surprisal_internal_bits", "bigram_surprisal_boundary_bits", "trigram_surprisal_bits"):
            t_by_l = collections.defaultdict(list)
            for r in target_rows:
                t_by_l[r["length"]].append(r[mk])
            c_by_l = {l: [c[mk] for c in items] for l, items in loo_by_len.items() if l in t_by_l}
            surp_res[mk] = stratified_permutation_test(t_by_l, c_by_l, rng, N_PERM, "greater")

        # Top-5 terminal retention & initial opener rate vs length-matched domestic
        t_top5 = collections.defaultdict(list)
        t_open = collections.defaultdict(list)
        len_counts = collections.Counter()
        for r in target_rows:
            t_top5[r["length"]].append(float(r["top5_final"]))
            t_open[r["length"]].append(float(r["has_opener"]))
            len_counts[r["length"]] += 1

        c_top5 = {l: [float(f["top5_final"]) for f in dom_feats_by_len[l]] for l in t_top5}
        c_open = {l: [float(f["has_opener"]) for f in dom_feats_by_len[l]] for l in t_open}
        top5_res = stratified_permutation_test(t_top5, c_top5, rng, N_PERM, "less")
        opener_res = stratified_permutation_test(t_open, c_open, rng, N_PERM, "greater")

        # P1 final-position entropy & P3 initial-position KL divergence vs length-matched domestic null
        target_finals = [r["sign_sequence"][-1] for r in target_rows]
        target_inits = [r["sign_sequence"][0] for r in target_rows]
        obs_h_fin = shannon_entropy_bits(target_finals)
        obs_kl_init = kl_divergence_bits(target_inits, dom_init_counter, dom_init_n, counts["vocab_size"])

        null_h = np.empty(N_PERM, dtype=float)
        null_kl = np.empty(N_PERM, dtype=float)
        for idx in range(N_PERM):
            sampled_fin = []
            sampled_init = []
            for l, k in len_counts.items():
                pool = dom_seqs_by_len[l]
                chosen = rng.choice(len(pool), size=k, replace=False)
                for ci in chosen:
                    sampled_fin.append(pool[ci][-1])
                    sampled_init.append(pool[ci][0])
            null_h[idx] = shannon_entropy_bits(sampled_fin)
            null_kl[idx] = kl_divergence_bits(sampled_init, dom_init_counter, dom_init_n, counts["vocab_size"])

        p_h_fin = float((np.sum(null_h >= obs_h_fin - 1e-12) + 1) / (N_PERM + 1))
        p_kl_init = float((np.sum(null_kl >= obs_kl_init - 1e-12) + 1) / (N_PERM + 1))
        h_max = math.log2(m) if m > 1 else 1.0

        p_list = [
            surp_res["bigram_surprisal_internal_bits"]["p_value"],
            surp_res["bigram_surprisal_boundary_bits"]["p_value"],
            surp_res["trigram_surprisal_bits"]["p_value"],
            top5_res["p_value"],
            p_h_fin,
            p_kl_init,
            opener_res["p_value"],
        ]
        q_list = benjamini_hochberg(p_list)

        return {
            "label": label,
            "n": m,
            "corpus_ids": [r["corpus_id"] for r in target_rows],
            "surprisals_vs_dom_loo": {
                **{k: {**v, "q_bh": round(q_list[i], 6)} for i, (k, v) in enumerate(surp_res.items())},
            },
            "top5_terminal_retention": {**top5_res, "q_bh": round(q_list[3], 6)},
            "p1_final_entropy": {
                "h_final_obs_bits": round(obs_h_fin, 4),
                "h_final_max_bits": round(h_max, 4),
                "h_final_norm": round(obs_h_fin / h_max, 4) if h_max > 0 else 0.0,
                "unique_finals": len(set(target_finals)),
                "null_mean_bits": round(float(null_h.mean()), 4),
                "null_sd_bits": round(float(null_h.std()), 4),
                "p_value": p_h_fin,
                "q_bh": round(q_list[4], 6),
            },
            "p3_initial_kl_divergence": {
                "kl_init_obs_bits": round(obs_kl_init, 4),
                "null_mean_bits": round(float(null_kl.mean()), 4),
                "null_sd_bits": round(float(null_kl.std()), 4),
                "unique_initials": len(set(target_inits)),
                "p_value": p_kl_init,
                "q_bh": round(q_list[5], 6),
            },
            "p3_initial_opener_rate": {**opener_res, "q_bh": round(q_list[6], 6)},
        }

    gulf_round_susa = [r for r in scored_ext if r["group_role"] == "gulf_round_susa"]
    gulf_linked_only = [r for r in gulf_round_susa if r["is_linked"]]
    gulf_incl_unlinked = [
        r for r in scored_ext if r["group_role"] in ("gulf_round_susa", "unlinked_external")
    ]
    classic_square = [r for r in scored_ext if r["group_role"] == "classic_square"]

    partitions = {
        "gulf_round_susa_primary": eval_partition(gulf_round_susa, f"{corpus_name}: Gulf/Round/Susa Primary"),
        "gulf_linked_to_dossier_only": eval_partition(gulf_linked_only, f"{corpus_name}: Linked Gulf/Round/Susa Only"),
        "classic_square_exports_control": eval_partition(classic_square, f"{corpus_name}: Classic Square Exports (Negative Control)"),
    }
    if len(gulf_incl_unlinked) != len(gulf_round_susa):
        partitions["sensitivity_incl_unlinked_98xx_99xx"] = eval_partition(
            gulf_incl_unlinked, f"{corpus_name}: Sensitivity incl. Unlinked 98xx/99xx"
        )

    # Secondary sensitivity: score Laursen No. 10 tentative Parpola L=6 mapped to corpus
    if corpus_name == "Raw_M77":
        l10_seq = LAURSEN10_TENTATIVE_M77
    elif corpus_name == "Raw_ICIT":
        l10_seq = LAURSEN10_TENTATIVE_ICIT
    else:
        l10_seq = [icit_to_hyb[t] for t in LAURSEN10_TENTATIVE_ICIT]
    l10_sc = score_sequence(l10_seq, counts, is_loo=False)
    l10_ctrls = loo_by_len[len(l10_seq)]
    l10_p_bg = float((sum(1 for c in l10_ctrls if c["bigram_surprisal_boundary_bits"] >= l10_sc["bigram_surprisal_boundary_bits"]) + 1) / (len(l10_ctrls) + 1))
    l10_p_tg = float((sum(1 for c in l10_ctrls if c["trigram_surprisal_bits"] >= l10_sc["trigram_surprisal_bits"]) + 1) / (len(l10_ctrls) + 1))

    return {
        "corpus": corpus_name,
        "domestic_total_sequences": len(dom_seqs),
        "domestic_l_ge_2_sequences": len(dom_l2),
        "domestic_vocab_size_incl_specials": counts["vocab_size"],
        "top5_domestic_finals": [{"sign": s, "count": c} for s, c in top5_finals_list],
        "scored_external_objects": scored_ext,
        "partitions": partitions,
        "secondary_sensitivity_laursen10_tentative_l6": {
            "sequence": l10_seq,
            "length": len(l10_seq),
            "within_seal_repeat": len(set(l10_seq)) < len(l10_seq),
            "bigram_surprisal_internal_bits": round(l10_sc["bigram_surprisal_internal_bits"], 4),
            "bigram_surprisal_boundary_bits": round(l10_sc["bigram_surprisal_boundary_bits"], 4),
            "trigram_surprisal_bits": round(l10_sc["trigram_surprisal_bits"], 4),
            "p_bigram_loo": round(l10_p_bg, 6),
            "p_trigram_loo": round(l10_p_tg, 6),
        },
        "_internals": {
            "counts": counts,
            "dom_l2": dom_l2,
            "dom_feats_by_len": dom_feats_by_len,
            "top5_finals": top5_finals,
            "openers": openers,
            "jar_sign": jar_sign,
        },
    }


def build_onomastic_tiers(ono_records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Construct the three strict provenance tiers for onomastic cohorts."""
    return {
        "Primary_verified": [
            r for r in ono_records
            if r["audit_status"] == "verified" and not r["is_damaged"]
        ],
        "Sensitivity_A_incl_KM": [
            r for r in ono_records
            if (r["audit_status"] == "verified" or r["museum_catalog_verified"]) and not r["is_damaged"]
        ],
        "Sensitivity_B_all_undamaged": [
            r for r in ono_records if not r["is_damaged"]
        ],
    }


def build_dedup_seal_sets(test61_res: dict[str, Any], seals_exp_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build deduplicated Gulf circular/foreign seal sets across ICIT and M77 plus Secondary Sensitivity."""
    icit_ext = test61_res["Raw_ICIT"]["scored_external_objects"]
    m77_ext = test61_res["Raw_M77"]["scored_external_objects"]

    # Primary deduplicated Gulf/Round/Susa: 10 ICIT SEAL:C/CY + 4 M77-only round_gulf (9832, 9852, 9901, 9902)
    icit_gulf = [r for r in icit_ext if r["group_role"] == "gulf_round_susa"]
    linked_icit_refs = {r["catalog_ref"] for r in icit_gulf if r["catalog_ref"]}
    m77_only_gulf = [
        r for r in m77_ext
        if r["group_role"] == "gulf_round_susa" and r["catalog_ref"] not in linked_icit_refs
    ]
    dedup_gulf = icit_gulf + m77_only_gulf

    # Subset: strictly cross-linked to seals_gulf_expanded.json (excluding unlinked ICIT SEAL:C)
    dedup_linked = [r for r in dedup_gulf if r["is_linked"]]

    # Subset: Statistically Foreign-Syntax deduplicated
    foreign_refs_or_ids = []
    seen_refs = set()
    for r in icit_ext + m77_ext:
        if r["classification"] == "Statistically Foreign-Syntax":
            key = r["catalog_ref"] or r["corpus_id"]
            if key not in seen_refs:
                seen_refs.add(key)
                foreign_refs_or_ids.append(r)

    # Secondary Sensitivity: replace Laursen No. 10 L=7 with tentative Parpola L=6, and add Laursen Nos. 6 (L=2), 13 (L=4)
    sens_records = []
    for r in dedup_gulf:
        if r["catalog_ref"] == "Laursen No. 10":
            l10_seq = LAURSEN10_TENTATIVE_ICIT
            sens_records.append({
                **r,
                "sign_sequence": l10_seq,
                "length": len(l10_seq),
                "l_core": len(l10_seq),  # starts with ICIT:222, not opener
                "aa_adjacent": 0,
                "aba_patterned": 0,
                "within_seal_repeat": int(len(set(l10_seq)) < len(l10_seq)),
                "note": "Laursen No. 10 tentative Parpola L=6 sequence",
            })
        else:
            sens_records.append(r)
    for ref, l_val in (("Laursen No. 6", 2), ("Laursen No. 13", 4)):
        match = [x for x in seals_exp_records if x["Catalog_Ref"] == ref]
        if match:
            sens_records.append({
                "corpus_id": f"Dossier:{ref}",
                "catalog_ref": ref,
                "dossier_audit_status": match[0]["audit_status"],
                "length": l_val,
                "l_core": l_val,  # initial sign unknown
                "aa_adjacent": None,
                "aba_patterned": None,
                "within_seal_repeat": None,
                "note": "Reported sign count only (sequence unconfirmed)",
            })

    return {
        "Dedup_Gulf_Circular_n14": dedup_gulf,
        "Dedup_Gulf_Linked_n10": dedup_linked,
        "Dedup_Foreign_Syntax": foreign_refs_or_ids,
        "Raw_ICIT_Gulf_n10": icit_gulf,
        "Raw_M77_Gulf_n6": [r for r in m77_ext if r["group_role"] == "gulf_round_susa"],
        "Secondary_Sens_Incl_Tentative_Laursen": sens_records,
    }


def run_test_6_2(
    dedup_sets: dict[str, Any],
    ono_tiers: dict[str, list[dict[str, Any]]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Test 6.2: Non-1:1 Opener-Stripped Core Length (L_core) & Raw L vs Onomastic Cohorts."""
    seal_groups = {
        "Dedup_Gulf_Circular_n14": dedup_sets["Dedup_Gulf_Circular_n14"],
        "Dedup_Foreign_Syntax": dedup_sets["Dedup_Foreign_Syntax"],
        "Raw_ICIT_Gulf_n10": dedup_sets["Raw_ICIT_Gulf_n10"],
        "Raw_M77_Gulf_n6": dedup_sets["Raw_M77_Gulf_n6"],
        "Secondary_Sens_Incl_Tentative_Laursen": dedup_sets["Secondary_Sens_Incl_Tentative_Laursen"],
    }

    # Cohort summary stats per tier
    cohort_summaries: dict[str, Any] = {}
    for tier_name, rows in ono_tiers.items():
        tier_map: dict[str, Any] = {}
        for cohort in TARGET_COHORTS + EXTRA_COHORTS:
            c_rows = [r for r in rows if r["analysis_cohort"] == cohort]
            syls = [float(r["Syllable_Count"]) for r in c_rows if r["Syllable_Count"] is not None]
            cuns = [float(r["cuneiform_sign_count"]) for r in c_rows if r["cuneiform_sign_count"] is not None]
            tier_map[cohort] = {
                "n": len(c_rows),
                "syllable_mean": round(float(np.mean(syls)), 4) if syls else None,
                "syllable_sd": round(float(np.std(syls)), 4) if syls else None,
                "cuneiform_n": len(cuns),
                "cuneiform_mean": round(float(np.mean(cuns)), 4) if cuns else None,
                "cuneiform_sd": round(float(np.std(cuns)), 4) if cuns else None,
            }
        cohort_summaries[tier_name] = tier_map

    comparisons: dict[str, Any] = {}
    for sg_name, s_rows in seal_groups.items():
        raw_l = [float(r["length"]) for r in s_rows]
        core_l = [float(r["l_core"]) for r in s_rows]
        sg_res: dict[str, Any] = {
            "n_seals": len(s_rows),
            "raw_L_mean": round(float(np.mean(raw_l)), 4),
            "raw_L_sd": round(float(np.std(raw_l)), 4),
            "L_core_mean": round(float(np.mean(core_l)), 4),
            "L_core_sd": round(float(np.std(core_l)), 4),
            "by_tier": {},
        }

        for tier_name, rows in ono_tiers.items():
            tier_tests = []
            for cohort in TARGET_COHORTS:
                c_rows = [r for r in rows if r["analysis_cohort"] == cohort]
                syls = [float(r["Syllable_Count"]) for r in c_rows if r["Syllable_Count"] is not None]
                cuns = [float(r["cuneiform_sign_count"]) for r in c_rows if r["cuneiform_sign_count"] is not None]
                for seal_metric_name, seal_vals in (("raw_L", raw_l), ("L_core", core_l)):
                    for ono_metric_name, ono_vals in (("Syllable_Count", syls), ("cuneiform_sign_count", cuns)):
                        if not ono_vals:
                            tier_tests.append({
                                "cohort": cohort,
                                "seal_metric": seal_metric_name,
                                "onomastic_metric": ono_metric_name,
                                "n_ono": 0,
                                "status": "UNTESTABLE_N0",
                                "mean_perm": None,
                                "ks_perm": None,
                            })
                            continue
                        mean_res = two_group_permutation_test(seal_vals, ono_vals, rng, N_PERM, "two-sided")
                        ks_res = ks_permutation_test(seal_vals, ono_vals, rng, N_PERM)
                        tier_tests.append({
                            "cohort": cohort,
                            "seal_metric": seal_metric_name,
                            "onomastic_metric": ono_metric_name,
                            "n_ono": len(ono_vals),
                            "status": "TESTED",
                            "mean_perm": mean_res,
                            "ks_perm": ks_res,
                        })

            # BH-FDR within each (seal_group, tier) over all tested comparisons
            tested_idx = [i for i, t in enumerate(tier_tests) if t["status"] == "TESTED"]
            p_means = [tier_tests[i]["mean_perm"]["p_value"] for i in tested_idx]
            p_kss = [tier_tests[i]["ks_perm"]["p_value"] for i in tested_idx]
            q_means = benjamini_hochberg(p_means)
            q_kss = benjamini_hochberg(p_kss)
            for pos, i in enumerate(tested_idx):
                tier_tests[i]["mean_perm"]["q_bh"] = round(q_means[pos], 6)
                tier_tests[i]["mean_perm"]["pass_q01"] = bool(q_means[pos] <= FDR_Q)
                tier_tests[i]["ks_perm"]["q_bh"] = round(q_kss[pos], 6)
                tier_tests[i]["ks_perm"]["pass_q01"] = bool(q_kss[pos] <= FDR_Q)

            sg_res["by_tier"][tier_name] = tier_tests
        comparisons[sg_name] = sg_res

    # Inter-cohort baseline discrimination check (does length discriminate between the non-Meluhhan cohorts?)
    inter_cohort_checks = {}
    for tier_name, rows in ono_tiers.items():
        pairs = []
        avail = [c for c in TARGET_COHORTS if any(r["analysis_cohort"] == c for r in rows)]
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                ca, cb = avail[i], avail[j]
                sa = [float(r["Syllable_Count"]) for r in rows if r["analysis_cohort"] == ca and r["Syllable_Count"] is not None]
                sb = [float(r["Syllable_Count"]) for r in rows if r["analysis_cohort"] == cb and r["Syllable_Count"] is not None]
                ca_cun = [float(r["cuneiform_sign_count"]) for r in rows if r["analysis_cohort"] == ca and r["cuneiform_sign_count"] is not None]
                cb_cun = [float(r["cuneiform_sign_count"]) for r in rows if r["analysis_cohort"] == cb and r["cuneiform_sign_count"] is not None]
                pairs.append({
                    "pair": f"{ca}_vs_{cb}",
                    "syllable_mean_perm": two_group_permutation_test(sa, sb, rng, N_PERM, "two-sided"),
                    "cuneiform_mean_perm": two_group_permutation_test(ca_cun, cb_cun, rng, N_PERM, "two-sided"),
                })
        q_syl = benjamini_hochberg([p["syllable_mean_perm"]["p_value"] for p in pairs])
        q_cun = benjamini_hochberg([p["cuneiform_mean_perm"]["p_value"] for p in pairs])
        for idx, p in enumerate(pairs):
            p["syllable_mean_perm"]["q_bh"] = round(q_syl[idx], 6)
            p["cuneiform_mean_perm"]["q_bh"] = round(q_cun[idx], 6)
        inter_cohort_checks[tier_name] = pairs

    return {
        "cohort_length_summaries": cohort_summaries,
        "seal_vs_cohort_tests": comparisons,
        "inter_cohort_length_discrimination": inter_cohort_checks,
    }


def run_test_6_3(
    test61_res: dict[str, Any],
    dedup_sets: dict[str, Any],
    ono_tiers: dict[str, list[dict[str, Any]]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Test 6.3: Sign-reduplication fit (AA, ABA, within-seal repeat) vs domestic & onomastic cohorts."""
    # (a) Seals vs length-matched domestic baselines in Raw_M77, Raw_ICIT, HYB
    vs_domestic: dict[str, Any] = {}
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        cres = test61_res[cname]
        dom_feats_by_len = cres["_internals"]["dom_feats_by_len"]
        scored_ext = cres["scored_external_objects"]
        gulf_rows = [r for r in scored_ext if r["group_role"] == "gulf_round_susa"]
        foreign_rows = [r for r in scored_ext if r["classification"] == "Statistically Foreign-Syntax"]

        c_out = {}
        for sub_name, sub_rows in (("gulf_round_susa", gulf_rows), ("statistically_foreign_syntax", foreign_rows)):
            if not sub_rows:
                continue
            p_list = []
            metrics_out = {}
            for mkey in ("aa_adjacent", "aba_patterned", "within_seal_repeat"):
                t_by_l = collections.defaultdict(list)
                for r in sub_rows:
                    t_by_l[r["length"]].append(float(r[mkey]))
                c_by_l = {l: [float(f[mkey]) for f in dom_feats_by_len[l]] for l in t_by_l}
                res = stratified_permutation_test(t_by_l, c_by_l, rng, N_PERM, "greater")
                metrics_out[mkey] = res
                p_list.append(res["p_value"])
            q_list = benjamini_hochberg(p_list)
            for idx, mkey in enumerate(("aa_adjacent", "aba_patterned", "within_seal_repeat")):
                metrics_out[mkey]["q_bh"] = round(q_list[idx], 6)
                metrics_out[mkey]["pass_q01"] = bool(q_list[idx] <= FDR_Q)
            c_out[sub_name] = {"n": len(sub_rows), "metrics": metrics_out}
        vs_domestic[cname] = c_out

    # (b) Seals vs bronze age onomastic cohorts' Reduplicated rates
    seal_redup_groups = {
        "Dedup_Gulf_Circular_n14": [r for r in dedup_sets["Dedup_Gulf_Circular_n14"] if r["within_seal_repeat"] is not None],
        "Dedup_Foreign_Syntax": [r for r in dedup_sets["Dedup_Foreign_Syntax"] if r["within_seal_repeat"] is not None],
        "Raw_ICIT_Gulf_n10": dedup_sets["Raw_ICIT_Gulf_n10"],
        "Raw_M77_Gulf_n6": dedup_sets["Raw_M77_Gulf_n6"],
        "Sens_Dedup_With_Laursen10_L6": [
            r for r in dedup_sets["Secondary_Sens_Incl_Tentative_Laursen"] if r["within_seal_repeat"] is not None
        ],
    }

    cohort_redup_rates: dict[str, Any] = {}
    for tier_name, rows in ono_tiers.items():
        tier_rates = {}
        for cohort in TARGET_COHORTS + EXTRA_COHORTS:
            cr = [r for r in rows if r["analysis_cohort"] == cohort]
            k = sum(1 for r in cr if r["Reduplicated"])
            tier_rates[cohort] = {
                "n": len(cr),
                "reduplicated_count": k,
                "reduplication_rate": round(k / len(cr), 4) if cr else None,
            }
        cohort_redup_rates[tier_name] = tier_rates

    vs_cohorts: dict[str, Any] = {}
    for sg_name, s_rows in seal_redup_groups.items():
        n_s = len(s_rows)
        s_metrics = {
            mkey: [float(r[mkey]) for r in s_rows]
            for mkey in ("aa_adjacent", "aba_patterned", "within_seal_repeat")
        }
        sg_out = {
            "n_seals": n_s,
            "rates": {k: round(float(np.mean(v)), 4) for k, v in s_metrics.items()},
            "counts": {k: int(sum(v)) for k, v in s_metrics.items()},
            "by_tier": {},
        }
        for tier_name, rows in ono_tiers.items():
            tests = []
            for cohort in TARGET_COHORTS:
                cr = [r for r in rows if r["analysis_cohort"] == cohort]
                if not cr:
                    tests.append({
                        "cohort": cohort,
                        "n_ono": 0,
                        "status": "UNTESTABLE_N0",
                    })
                    continue
                ono_vec = [1.0 if r["Reduplicated"] else 0.0 for r in cr]
                k_ono = int(sum(ono_vec))
                n_ono = len(ono_vec)
                for mkey, s_vec in s_metrics.items():
                    k_s = int(sum(s_vec))
                    _, p_fisher = fisher_exact([[k_s, n_s - k_s], [k_ono, n_ono - k_ono]], alternative="two-sided")
                    perm_res = two_group_permutation_test(s_vec, ono_vec, rng, N_PERM, "two-sided")
                    tests.append({
                        "cohort": cohort,
                        "seal_metric": mkey,
                        "seal_k_of_n": f"{k_s}/{n_s}",
                        "ono_k_of_n": f"{k_ono}/{n_ono}",
                        "status": "TESTED",
                        "fisher_two_sided_p": round(float(p_fisher), 6),
                        "perm_two_sided": perm_res,
                    })
            tested_idx = [i for i, t in enumerate(tests) if t["status"] == "TESTED"]
            q_fish = benjamini_hochberg([tests[i]["fisher_two_sided_p"] for i in tested_idx])
            q_perm = benjamini_hochberg([tests[i]["perm_two_sided"]["p_value"] for i in tested_idx])
            for pos, i in enumerate(tested_idx):
                tests[i]["fisher_q_bh"] = round(q_fish[pos], 6)
                tests[i]["fisher_pass_q01"] = bool(q_fish[pos] <= FDR_Q)
                tests[i]["perm_two_sided"]["q_bh"] = round(q_perm[pos], 6)
                tests[i]["perm_two_sided"]["pass_q01"] = bool(q_perm[pos] <= FDR_Q)
            sg_out["by_tier"][tier_name] = tests
        vs_cohorts[sg_name] = sg_out

    return {
        "vs_length_matched_domestic": vs_domestic,
        "cohort_reduplication_rates": cohort_redup_rates,
        "vs_onomastic_cohorts": vs_cohorts,
    }


def run_test_6_4(
    test61_res: dict[str, Any],
    anom_data: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Test 6.4: Manger-omitted circular/foreign seals vs present/classic_square exports + anomalous signs summary."""
    metrics_spec = [
        ("length", "two-sided"),
        ("bigram_surprisal_internal_bits", "greater"),
        ("bigram_surprisal_boundary_bits", "greater"),
        ("trigram_surprisal_bits", "greater"),
        ("unseen_bigram_rate", "greater"),
        ("top5_final", "less"),
    ]

    def compare_groups(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if not a_rows or not b_rows:
            return {"label": label, "n_a": len(a_rows), "n_b": len(b_rows), "status": "EMPTY_GROUP"}
        res_metrics = {}
        p_vals = []
        keys = []
        for mkey, alt in metrics_spec:
            r = two_group_permutation_test(
                [float(x[mkey]) for x in a_rows],
                [float(x[mkey]) for x in b_rows],
                rng,
                N_PERM,
                alt,
            )
            res_metrics[mkey] = r
            p_vals.append(r["p_value"])
            keys.append(mkey)
        q_vals = benjamini_hochberg(p_vals)
        for idx, mkey in enumerate(keys):
            res_metrics[mkey]["q_bh"] = round(q_vals[idx], 6)
            res_metrics[mkey]["pass_q01"] = bool(q_vals[idx] <= FDR_Q)
        return {
            "label": label,
            "n_a": len(a_rows),
            "n_b": len(b_rows),
            "ids_a": [x["corpus_id"] for x in a_rows],
            "ids_b": [x["corpus_id"] for x in b_rows],
            "metrics": res_metrics,
        }

    corpus_contrasts: dict[str, Any] = {}
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        ext = test61_res[cname]["scored_external_objects"]
        linked = [r for r in ext if r["is_linked"]]
        omitted_circ_for = [
            r for r in linked
            if r["manger_status"] == "omitted"
            and r["seal_morphology"] in ("round_gulf", "cylinder")
            and r["syntax_norm"] in ("foreign", "hybrid_anomalous", "pseudo_script")
        ]
        omitted_strict_no_pseudo = [
            r for r in omitted_circ_for if r["syntax_norm"] != "pseudo_script"
        ]
        classic_sq_all = [r for r in linked if r["seal_morphology"] == "classic_square"]
        manger_present_all = [r for r in linked if r["manger_status"] == "present"]
        classic_sq_present = [
            r for r in linked
            if r["seal_morphology"] == "classic_square" and r["manger_status"] == "present"
        ]

        c_res = {
            "omitted_circular_vs_classic_square": compare_groups(
                omitted_circ_for, classic_sq_all, f"{cname}: Manger Omitted Circular vs Classic Square Exports"
            ),
            "omitted_circular_vs_manger_present_all": compare_groups(
                omitted_circ_for, manger_present_all, f"{cname}: Manger Omitted Circular vs All Manger Present"
            ),
            "omitted_circular_vs_classic_square_present": compare_groups(
                omitted_circ_for, classic_sq_present, f"{cname}: Manger Omitted Circular vs Classic Square Present"
            ),
        }
        if len(omitted_strict_no_pseudo) != len(omitted_circ_for):
            c_res["omitted_foreign_no_pseudo_vs_classic_square"] = compare_groups(
                omitted_strict_no_pseudo, classic_sq_all,
                f"{cname}: Manger Omitted Foreign (excl. pseudo_script) vs Classic Square Exports",
            )
        corpus_contrasts[cname] = c_res

    # Standardized deduplicated cross-corpus contrast (z-scores + unseen_bigram_rate + top5_final + length)
    icit_linked = [r for r in test61_res["Raw_ICIT"]["scored_external_objects"] if r["is_linked"]]
    m77_linked = [r for r in test61_res["Raw_M77"]["scored_external_objects"] if r["is_linked"]]
    seen_refs = {r["catalog_ref"] for r in icit_linked if r["catalog_ref"]}
    dedup_linked = icit_linked + [r for r in m77_linked if r["catalog_ref"] not in seen_refs]

    d_omitted = [
        r for r in dedup_linked
        if r["manger_status"] == "omitted" and r["seal_morphology"] in ("round_gulf", "cylinder")
    ]
    d_sq = [r for r in dedup_linked if r["seal_morphology"] == "classic_square"]
    d_present = [r for r in dedup_linked if r["manger_status"] == "present"]

    std_specs = [
        ("length", "two-sided"),
        ("z_bigram_internal", "greater"),
        ("z_bigram_boundary", "greater"),
        ("z_trigram", "greater"),
        ("unseen_bigram_rate", "greater"),
        ("top5_final", "less"),
    ]

    def compare_std(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        res_m = {}
        p_vals = []
        keys = []
        for mkey, alt in std_specs:
            r = two_group_permutation_test([float(x[mkey]) for x in a_rows], [float(x[mkey]) for x in b_rows], rng, N_PERM, alt)
            res_m[mkey] = r
            p_vals.append(r["p_value"])
            keys.append(mkey)
        q_vals = benjamini_hochberg(p_vals)
        for idx, mkey in enumerate(keys):
            res_m[mkey]["q_bh"] = round(q_vals[idx], 6)
            res_m[mkey]["pass_q01"] = bool(q_vals[idx] <= FDR_Q)
        return {
            "label": label,
            "n_a": len(a_rows),
            "n_b": len(b_rows),
            "refs_a": [x["catalog_ref"] for x in a_rows],
            "refs_b": [x["catalog_ref"] for x in b_rows],
            "metrics": res_m,
        }

    dedup_std_contrasts = {
        "dedup_omitted_circular_vs_classic_square": compare_std(
            d_omitted, d_sq, "Deduplicated Standardized: Manger Omitted Circular vs Classic Square Exports"
        ),
        "dedup_omitted_circular_vs_manger_present": compare_std(
            d_omitted, d_present, "Deduplicated Standardized: Manger Omitted Circular vs Manger Present"
        ),
    }

    # Summarize anomalous_signs_contact.json (n = 11)
    anom_recs = anom_data["records"]
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    sign_mentions = collections.Counter()
    for r in anom_recs:
        by_cat[r["deviation_category"]].append({
            "Seal_Ref": r["Seal_Ref"],
            "mentioned_signs": r["mentioned_signs"],
            "audit_status": r["audit_status"],
        })
        for s in r["mentioned_signs"]:
            sign_mentions[s] += 1

    anom_summary = {
        "total_records": len(anom_recs),
        "verified_count": sum(1 for r in anom_recs if r["audit_status"] == "verified"),
        "counts_by_deviation_category": {k: len(v) for k, v in sorted(by_cat.items())},
        "mentioned_signs_frequency": dict(sorted(sign_mentions.items())),
        "records_by_category": dict(sorted(by_cat.items())),
    }

    return {
        "per_corpus_contrasts": corpus_contrasts,
        "deduplicated_standardized_contrasts": dedup_std_contrasts,
        "anomalous_signs_contact_summary": anom_summary,
    }


def write_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    """Render concise, zero-phonetics Markdown report with strict catalog prefixes."""
    lines: list[str] = []
    lines.append("# Experiment 6: Powered Bronze Age Onomastics & Gulf Contact-Fit Audit")
    lines.append("")
    lines.append(
        f"**Parameters:** `seed = {SEED}`, `n_perm = {N_PERM}`, Lidstone `alpha = {ALPHA}`, "
        f"Trigram interpolation `0.70*P3 + 0.25*P2 + 0.05*P1`, BH-FDR `q <= {FDR_Q}`."
    )
    lines.append("")
    lines.append("> **Protocol:** Zero phonetic speculation or decipherment. Strict provenance tiers and sign-system prefixes (`M77:`, `Parpola:`, `ICIT:`, `HYB:`) enforced throughout.")
    lines.append("")

    # Section 1: Provenance Tiers
    lines.append("## 1. Provenance & Corpus Tiers")
    t61 = report["test_6_1_gulf_syntax_and_p1_p3"]
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        c = t61[cname]
        p = c["partitions"]["gulf_round_susa_primary"]
        sq = c["partitions"]["classic_square_exports_control"]
        lines.append(
            f"- **`{cname}`:** {c['domestic_total_sequences']} domestic undamaged sequences "
            f"({c['domestic_l_ge_2_sequences']} with `L >= 2`, vocab `{c['domestic_vocab_size_incl_specials']}`); "
            f"{len(c['scored_external_objects'])} external `L >= 2` objects "
            f"(`gulf_round_susa n = {p['n']}`, `classic_square n = {sq['n']}`)."
        )
    lines.append("- **Onomastics (`onomastics_bronze_age.json`, `n = 61`, 1 damaged excluded):**")
    t62 = report["test_6_2_core_length_vs_cohorts"]
    for tier_name, label in (
        ("Primary_verified", "Primary (`verified` only, `n = 47`)"),
        ("Sensitivity_A_incl_KM", "Sensitivity A (`verified` + Failaka `KM`, `n = 50`)"),
        ("Sensitivity_B_all_undamaged", "Sensitivity B (all undamaged, `n = 60`)"),
    ):
        cmap = t62["cohort_length_summaries"][tier_name]
        parts = [f"{k}: `n={v['n']}`" for k, v in cmap.items() if v["n"] > 0]
        lines.append(f"  - {label}: " + ", ".join(parts))
    lines.append("")

    # Section 2: Test 6.1
    lines.append("## 2. Test 6.1 — Expanded Gulf Foreign-Syntax & Predictions P1 / P3")
    lines.append("| Corpus | Partition (`n`) | BG Int (bits) | BG Bnd (bits) | TG (bits) | Top-5 Final | P1 `H_final` (bits) | P3 `D_KL` (bits) | P3 Opener Rate |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        for pk in ("gulf_round_susa_primary", "gulf_linked_to_dossier_only", "classic_square_exports_control"):
            part = t61[cname]["partitions"].get(pk)
            if not part or part["n"] == 0:
                continue
            s = part["surprisals_vs_dom_loo"]
            bi = s["bigram_surprisal_internal_bits"]
            bb = s["bigram_surprisal_boundary_bits"]
            tg = s["trigram_surprisal_bits"]
            t5 = part["top5_terminal_retention"]
            p1 = part["p1_final_entropy"]
            p3k = part["p3_initial_kl_divergence"]
            p3o = part["p3_initial_opener_rate"]
            lines.append(
                f"| `{cname}` | {pk} (`n={part['n']}`) | "
                f"{bi['target_mean']:.3f} vs {bi['control_mean']:.3f} (`p={bi['p_value']:.4f}, q={bi['q_bh']:.4f}`) | "
                f"{bb['target_mean']:.3f} vs {bb['control_mean']:.3f} (`p={bb['p_value']:.4f}, q={bb['q_bh']:.4f}`) | "
                f"{tg['target_mean']:.3f} vs {tg['control_mean']:.3f} (`p={tg['p_value']:.4f}, q={tg['q_bh']:.4f}`) | "
                f"{t5['target_mean']:.3f} vs {t5['control_mean']:.3f} (`p={t5['p_value']:.4f}, q={t5['q_bh']:.4f}`) | "
                f"{p1['h_final_obs_bits']:.3f} vs {p1['null_mean_bits']:.3f} (`p={p1['p_value']:.4f}, q={p1['q_bh']:.4f}`) | "
                f"{p3k['kl_init_obs_bits']:.3f} vs {p3k['null_mean_bits']:.3f} (`p={p3k['p_value']:.4f}, q={p3k['q_bh']:.4f}`) | "
                f"{p3o['target_mean']:.3f} vs {p3o['control_mean']:.3f} (`p={p3o['p_value']:.4f}, q={p3o['q_bh']:.4f}`) |"
            )
    lines.append("")
    lines.append("**Secondary Sensitivity — `Laursen No. 10` tentative Parpola `L = 6` sequence:**")
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        l10 = t61[cname]["secondary_sensitivity_laursen10_tentative_l6"]
        lines.append(
            f"- `{cname}` (`{' '.join(l10['sequence'])}`): BG_bnd={l10['bigram_surprisal_boundary_bits']:.3f} "
            f"(`p={l10['p_bigram_loo']:.4f}`), TG={l10['trigram_surprisal_bits']:.3f} (`p={l10['p_trigram_loo']:.4f}`), "
            f"within-seal repeat=`{l10['within_seal_repeat']}`."
        )
    lines.append("")

    # Section 3: Test 6.2
    lines.append("## 3. Test 6.2 — Raw `L` & Opener-Stripped `L_core` vs Onomastic Cohorts")
    dedup_sg = t62["seal_vs_cohort_tests"]["Dedup_Gulf_Circular_n14"]
    lines.append(
        f"Primary deduplicated Gulf circular/cylinder seals (`n = {dedup_sg['n_seals']}`): "
        f"`L` mean = `{dedup_sg['raw_L_mean']:.3f}` (SD `{dedup_sg['raw_L_sd']:.3f}`), "
        f"`L_core` mean = `{dedup_sg['L_core_mean']:.3f}` (SD `{dedup_sg['L_core_sd']:.3f}`)."
    )
    lines.append("")
    lines.append("| Tier | Cohort (`n`) | Seal Metric | Ono Metric | Seal Mean vs Ono Mean | Mean `p` (`q_BH`) | KS `D` (`p`, `q_BH`) | Verdict (`q<=0.01`) |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |")
    for tier_name in ("Primary_verified", "Sensitivity_A_incl_KM", "Sensitivity_B_all_undamaged"):
        for t in dedup_sg["by_tier"][tier_name]:
            if t["status"] == "UNTESTABLE_N0":
                lines.append(
                    f"| {tier_name} | {t['cohort']} (`n=0`) | {t['seal_metric']} | {t['onomastic_metric']} | — | — | — | UNTESTABLE (`n=0`) |"
                )
                continue
            mp = t["mean_perm"]
            kp = t["ks_perm"]
            verdict = "DIFF (PASS q<=0.01)" if (mp["pass_q01"] or kp["pass_q01"]) else "NULL (indistinguishable)"
            lines.append(
                f"| {tier_name} | {t['cohort']} (`n={t['n_ono']}`) | {t['seal_metric']} | {t['onomastic_metric']} | "
                f"{mp['mean_a']:.2f} vs {mp['mean_b']:.2f} | {mp['p_value']:.4f} ({mp['q_bh']:.4f}) | "
                f"{kp['ks_stat']:.3f} ({kp['p_value']:.4f}, {kp['q_bh']:.4f}) | {verdict} |"
            )
    lines.append("")
    lines.append("**Honest Length-Confound Assessment:** Comparing `Amorite`, `Elamite`, `Sumerian_Akkadian`, and `Early_Dilmunite` directly against each other in `inter_cohort_length_discrimination` shows whether length alone can separate Bronze Age cohorts (see JSON for all pairwise tests).")
    lines.append("")

    # Section 4: Test 6.3
    lines.append("## 4. Test 6.3 — Sign-Reduplication Fit (`AA`, `ABA`, Within-Seal Repeat)")
    t63 = report["test_6_3_sign_reduplication"]
    lines.append("### 4A. Gulf Foreign-Syntax Seals vs Length-Matched Domestic Baselines")
    lines.append("| Corpus | Subset (`n`) | Metric | Target Rate | Domestic Rate | `p_perm` (`q_BH`) | Verdict (`q<=0.01`) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :--- |")
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        for sub_name, sdata in t63["vs_length_matched_domestic"][cname].items():
            for mk, mv in sdata["metrics"].items():
                verd = "PASS (q<=0.01)" if mv["pass_q01"] else "FALSIFIED / NULL"
                lines.append(
                    f"| `{cname}` | {sub_name} (`n={sdata['n']}`) | {mk} | "
                    f"{mv['target_mean']:.3f} | {mv['control_mean']:.3f} | {mv['p_value']:.4f} ({mv['q_bh']:.4f}) | {verd} |"
                )
    lines.append("")
    lines.append("### 4B. Deduplicated Gulf Circular (`n = 14`) vs Onomastic Cohort `Reduplicated` Rates")
    sg_red = t63["vs_onomastic_cohorts"]["Dedup_Gulf_Circular_n14"]
    lines.append(
        f"Rates in `Dedup_Gulf_Circular_n14`: `AA_adjacent = {sg_red['counts']['aa_adjacent']}/14 ({sg_red['rates']['aa_adjacent']:.3f})`, "
        f"`ABA_patterned = {sg_red['counts']['aba_patterned']}/14 ({sg_red['rates']['aba_patterned']:.3f})`, "
        f"`within_seal_repeat = {sg_red['counts']['within_seal_repeat']}/14 ({sg_red['rates']['within_seal_repeat']:.3f})`."
    )
    lines.append("")
    lines.append("| Tier | Cohort | Seal Metric | Seal `k/n` | Ono `k/n` | Fisher `p` (`q_BH`) | Perm `p` (`q_BH`) | Verdict (`q<=0.01`) |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | ---: | ---: | :--- |")
    for tier_name in ("Primary_verified", "Sensitivity_A_incl_KM", "Sensitivity_B_all_undamaged"):
        for t in sg_red["by_tier"][tier_name]:
            if t["status"] == "UNTESTABLE_N0":
                lines.append(f"| {tier_name} | {t['cohort']} | — | — | 0/0 | — | — | UNTESTABLE (`n=0`) |")
                continue
            if t["seal_metric"] != "within_seal_repeat":
                continue
            verd = "DIFF (q<=0.01)" if (t["fisher_pass_q01"] or t["perm_two_sided"]["pass_q01"]) else "NULL / INDISTINGUISHABLE"
            lines.append(
                f"| {tier_name} | {t['cohort']} | {t['seal_metric']} | {t['seal_k_of_n']} | {t['ono_k_of_n']} | "
                f"{t['fisher_two_sided_p']:.4f} ({t['fisher_q_bh']:.4f}) | "
                f"{t['perm_two_sided']['p_value']:.4f} ({t['perm_two_sided']['q_bh']:.4f}) | {verd} |"
            )
    lines.append("")

    # Section 5: Test 6.4
    lines.append("## 5. Test 6.4 — Manger-Omitted Circular Seals vs Harappan Exports & Anomalous Signs Summary")
    t64 = report["test_6_4_manger_and_anomalies"]
    lines.append("| Corpus | Contrast (`n_A` vs `n_B`) | Metric | Mean A vs Mean B | `p_perm` (`q_BH`) | Verdict (`q<=0.01`) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | :--- |")
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        for ck in ("omitted_circular_vs_classic_square", "omitted_circular_vs_manger_present_all"):
            c = t64["per_corpus_contrasts"][cname][ck]
            if c.get("status") == "EMPTY_GROUP":
                continue
            for mk, mv in c["metrics"].items():
                verd = "PASS (q<=0.01)" if mv["pass_q01"] else "FALSIFIED / NULL"
                lines.append(
                    f"| `{cname}` | {ck} (`{c['n_a']}` vs `{c['n_b']}`) | {mk} | "
                    f"{mv['mean_a']:.3f} vs {mv['mean_b']:.3f} | {mv['p_value']:.4f} ({mv['q_bh']:.4f}) | {verd} |"
                )
    lines.append("")
    anom = t64["anomalous_signs_contact_summary"]
    lines.append(f"### 5B. `anomalous_signs_contact.json` Summary (`n = {anom['total_records']}`, `verified = {anom['verified_count']}`)")
    lines.append("- **By `deviation_category`:** " + ", ".join(f"`{k}` ({v})" for k, v in anom["counts_by_deviation_category"].items()))
    lines.append("- **Mentioned Sign Tokens (strict prefixes):** " + ", ".join(f"`{k}` ({v})" for k, v in anom["mentioned_signs_frequency"].items()))
    lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    rng = np.random.default_rng(SEED)
    inputs = load_inputs()
    corpora = build_corpus_datasets(inputs)
    icit_to_hyb = inputs["hybrid"]["icit_to_hyb"]

    test61_res = {}
    for cname in ("Raw_M77", "Raw_ICIT", "HYB"):
        test61_res[cname] = evaluate_corpus_for_test61(cname, corpora[cname], icit_to_hyb, rng)

    ono_tiers = build_onomastic_tiers(inputs["onomastics"]["records"])
    dedup_sets = build_dedup_seal_sets(test61_res, inputs["seals_exp"]["records"])

    test62_res = run_test_6_2(dedup_sets, ono_tiers, rng)
    test63_res = run_test_6_3(test61_res, dedup_sets, ono_tiers, rng)
    test64_res = run_test_6_4(test61_res, inputs["anomalous"], rng)

    # Strip non-serializable _internals before saving JSON
    test61_clean = {
        cname: {k: v for k, v in cdata.items() if k != "_internals"}
        for cname, cdata in test61_res.items()
    }

    report = {
        "experiment": "Experiment 6: Powered Bronze Age Onomastics & Gulf Contact-Fit Audit",
        "parameters": {
            "seed": SEED,
            "n_permutations": N_PERM,
            "lidstone_alpha": ALPHA,
            "trigram_interpolation_weights": {"P3": W_TG, "P2": W_BG, "P1": W_UNI},
            "fdr_threshold_q": FDR_Q,
        },
        "test_6_1_gulf_syntax_and_p1_p3": test61_clean,
        "test_6_2_core_length_vs_cohorts": test62_res,
        "test_6_3_sign_reduplication": test63_res,
        "test_6_4_manger_and_anomalies": test64_res,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(report, OUT_MD)
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
