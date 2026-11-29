"""Experiment 4: Functional Anatomy of Openers & Dropped Finals in Gulf Seals.

Enforces GEMINI.md strictly:
- Zero prose decipherment, zero phonetic readings, zero etymologies, zero translations.
- Strict sign-system prefixes (ICIT:, HYB:, M77:, Parpola:) never merged raw.
- Strict provenance filtering (primary domestic undamaged complete L >= 2 segments;
  primary foreign Gulf/Round/Susa seals filtered on audit_status == "verified" or
  corpus_sequence_verified == True excluding tentative Laursen No. 10 & pseudo-script,
  plus clearly labeled sensitivity runs).
- Fixed random seed (20261129), n = 2,000 Monte Carlo permutations, BH-FDR (q <= 0.01).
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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
HYB_JSON = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
GULF_JSON = ROOT / "data" / "parsed" / "seals_gulf_expanded.json"
OUT_JSON = ROOT / "reports" / "exp04_openers_and_dropped_finals.json"
OUT_MD = ROOT / "reports" / "exp04_openers_and_dropped_finals.md"

SEED = 20261129
N_PERM = 2000
FDR_ALPHA = 0.01
K_MATCH_4A = 40
K_MATCH_4B = 20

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

MAJOR_SITES = ["Mohenjo-daro", "Harappa", "Dholavira", "Kalibangan", "Lothal", "Chanhu-daro"]
SITE_BUCKETS = MAJOR_SITES + ["Other_Domestic"]
ARTIFACT_BUCKETS = [
    "Seals", "Mini_Tablets", "Copper_Tablets",
    "Pottery_Graffiti", "Tags_Sealings", "Other",
]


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


def parse_m77_tokens(raw_seq: str) -> list[str]:
    """Convert raw M77 sequence string to prefixed tokens, preserving MSg0 as breaker."""
    out = []
    for tok in raw_seq.split():
        if tok == "MSg0":
            out.append("MSg0")
        else:
            out.append(f"M77:{tok[3:].zfill(3)}")
    return out


def map_icit_site(site: str) -> str:
    """Map ICIT domestic site to one of the 7 site buckets."""
    return site if site in MAJOR_SITES else "Other_Domestic"


def map_icit_artifact(row_type: str, row_material: str) -> str:
    """Map ICIT artifact type & material to one of the 6 artifact-class buckets."""
    if row_type == "TAB:C" or (row_type.startswith("TAB:") and row_material == "Copper"):
        return "Copper_Tablets"
    if row_type in ("SEAL:S", "SEAL:R", "SEAL:C", "SEAL", "SEAL:CY", "SEAL:L"):
        return "Seals"
    if row_type in ("TAB:I", "TAB:B"):
        return "Mini_Tablets"
    if row_type.startswith("POT:") or row_type == "POsT:T:g":
        return "Pottery_Graffiti"
    if row_type.startswith("TAG") or row_type == "IMPL":
        return "Tags_Sealings"
    return "Other"


def shannon_entropy_bits(counts: list[int] | collections.Counter) -> float:
    """Compute Shannon entropy in bits (base 2)."""
    vals = list(counts.values()) if isinstance(counts, collections.Counter) else counts
    total = sum(vals)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in vals:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return float(h)


def jsd_bits(p_counts: dict[str, int], q_counts: dict[str, int], keys: list[str]) -> float:
    """Compute Jensen-Shannon divergence in bits (base 2, bounded [0, 1])."""
    p_tot = sum(p_counts.get(k, 0) for k in keys)
    q_tot = sum(q_counts.get(k, 0) for k in keys)
    if p_tot == 0 or q_tot == 0:
        return 0.0
    div = 0.0
    for k in keys:
        p = p_counts.get(k, 0) / p_tot
        q = q_counts.get(k, 0) / q_tot
        m = 0.5 * (p + q)
        if p > 0:
            div += 0.5 * p * math.log2(p / m)
        if q > 0:
            div += 0.5 * q * math.log2(q / m)
    return float(div)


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


def exact_fisher_2x2(a: int, b: int, c: int, d: int) -> dict:
    """Exact Fisher 2x2 test for table [[a, b], [c, d]] (row1=foreign, row2=domestic)."""
    n_row1 = a + b
    n_col1 = a + c
    n_tot = a + b + c + d
    if n_row1 == 0 or (c + d) == 0:
        return {"p_greater": 1.0, "p_two_sided": 1.0, "odds_ratio": None}

    def hyper_p(k: int) -> float:
        return (math.comb(n_col1, k) * math.comb(n_tot - n_col1, n_row1 - k)) / math.comb(n_tot, n_row1)

    lo = max(0, n_row1 - (n_tot - n_col1))
    hi = min(n_row1, n_col1)
    p_obs = hyper_p(a)
    p_greater = sum(hyper_p(k) for k in range(a, hi + 1))
    p_two = sum(hyper_p(k) for k in range(lo, hi + 1) if hyper_p(k) <= p_obs + 1e-12)
    odds_ratio = (a * d) / (b * c) if (b * c) > 0 else (math.inf if (a * d) > 0 else 0.0)
    return {
        "p_greater": float(min(1.0, p_greater)),
        "p_two_sided": float(min(1.0, p_two)),
        "odds_ratio": None if math.isinf(odds_ratio) else round(float(odds_ratio), 4),
    }


def binary_two_group_perm(
    n_a_hit: int,
    n_a_tot: int,
    n_b_hit: int,
    n_b_tot: int,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    alternative: str = "greater",
) -> float:
    """Exact Monte Carlo permutation test for difference in binary rates (group A vs group B)."""
    if n_a_tot == 0 or n_b_tot == 0:
        return 1.0
    obs_diff = (n_a_hit / n_a_tot) - (n_b_hit / n_b_tot)
    total_hits = n_a_hit + n_b_hit
    total_n = n_a_tot + n_b_tot
    # Hypergeometric sampling is exact for permuting binary labels
    a_perm_hits = rng.hypergeometric(total_hits, total_n - total_hits, n_a_tot, size=n_perm)
    b_perm_hits = total_hits - a_perm_hits
    diffs = (a_perm_hits / n_a_tot) - (b_perm_hits / n_b_tot)
    if alternative == "greater":
        extreme = int(np.sum(diffs >= obs_diff - 1e-12))
    elif alternative == "less":
        extreme = int(np.sum(diffs <= obs_diff + 1e-12))
    else:
        extreme = int(np.sum(np.abs(diffs) >= abs(obs_diff) - 1e-12))
    return float((extreme + 1) / (n_perm + 1))


def build_occurrence_index(
    records: list[dict],
    has_meta: bool,
) -> tuple[dict[str, list[tuple]], collections.Counter, collections.Counter]:
    """Index every sign occurrence in L >= 2 records for fast metric & subsample calculations."""
    occ_by_sign: dict[str, list[tuple]] = collections.defaultdict(list)
    site_bg = collections.Counter()
    art_bg = collections.Counter()

    for rec in records:
        seq = rec["seq"]
        L = len(seq)
        if L < 2:
            continue
        site = rec.get("site_bucket")
        art = rec.get("artifact_bucket")
        if has_meta:
            site_bg[site] += L
            art_bg[art] += L
        for i, s in enumerate(seq):
            pos_cat = "init" if i == 0 else ("fin" if i == L - 1 else "med")
            left_tok = seq[i - 1] if i > 0 else "<START>"
            right_tok = seq[i + 1] if i + 1 < L else "<END>"
            occ_by_sign[s].append((pos_cat, left_tok, right_tok, site, art))
    return occ_by_sign, site_bg, art_bg


def compute_occ_metrics(
    occs: list[tuple],
    n_seqs_l2: int,
    has_meta: bool,
    site_bg: collections.Counter,
    art_bg: collections.Counter,
) -> dict:
    """Compute positional, neighbor branching, and site/artifact metrics for a list of occurrences."""
    freq = len(occs)
    pos_c = collections.Counter()
    left_c = collections.Counter()
    right_c = collections.Counter()
    site_c = collections.Counter()
    art_c = collections.Counter()

    for pos_cat, ltok, rtok, site, art in occs:
        pos_c[pos_cat] += 1
        left_c[ltok] += 1
        right_c[rtok] += 1
        if has_meta:
            site_c[site] += 1
            art_c[art] += 1

    init_cnt = pos_c["init"]
    med_cnt = pos_c["med"]
    fin_cnt = pos_c["fin"]

    res = {
        "freq": freq,
        "initial_count": init_cnt,
        "initial_share": float(init_cnt / freq) if freq else 0.0,
        "initial_rate": float(init_cnt / n_seqs_l2) if n_seqs_l2 else 0.0,
        "medial_count": med_cnt,
        "medial_share": float(med_cnt / freq) if freq else 0.0,
        "final_count": fin_cnt,
        "final_share": float(fin_cnt / freq) if freq else 0.0,
        "H_pos_bits": shannon_entropy_bits([init_cnt, med_cnt, fin_cnt]),
        "H_right_bits": shannon_entropy_bits(right_c),
        "unique_right_neighbors": len(right_c),
        "unique_right_non_end": len([k for k in right_c if k != "<END>"]),
        "H_left_bits": shannon_entropy_bits(left_c),
        "start_share": float(left_c["<START>"] / freq) if freq else 0.0,
        "unique_left_neighbors": len(left_c),
        "unique_left_non_start": len([k for k in left_c if k != "<START>"]),
    }
    if has_meta:
        res["artifact_counts"] = {k: int(art_c[k]) for k in ARTIFACT_BUCKETS}
        res["artifact_shares"] = {k: round(art_c[k] / freq, 4) if freq else 0.0 for k in ARTIFACT_BUCKETS}
        res["jsd_artifact_bits"] = jsd_bits(art_c, art_bg, ARTIFACT_BUCKETS)
        res["site_counts"] = {k: int(site_c[k]) for k in SITE_BUCKETS}
        res["site_shares"] = {k: round(site_c[k] / freq, 4) if freq else 0.0 for k in SITE_BUCKETS}
        res["n_major_sites_ge1"] = sum(1 for k in MAJOR_SITES if site_c[k] >= 1)
        res["jsd_site_bits"] = jsd_bits(site_c, site_bg, SITE_BUCKETS)
    return res


def subsample_occurrences(occs: list[tuple], size: int, rng: np.random.Generator) -> list[tuple]:
    """Subsample `size` occurrences without replacement."""
    if len(occs) <= size:
        return occs
    idx = rng.choice(len(occs), size=size, replace=False)
    return [occs[int(i)] for i in idx]


def nearest_frequency_pool(
    target_freq: int,
    candidate_signs: list[str],
    freq_map: dict[str, int],
    k_pool: int,
) -> list[str]:
    """Pick the K nearest-frequency control signs by |log(f_c) - log(f_target)|."""
    log_t = math.log(max(1, target_freq))
    ranked = sorted(
        candidate_signs,
        key=lambda s: (abs(math.log(max(1, freq_map[s])) - log_t), abs(freq_map[s] - target_freq), s),
    )
    return ranked[:k_pool]


def test_target_against_matched_controls(
    target_occs: list[tuple],
    target_full_metrics: dict,
    ctrl_pool: list[str],
    occ_by_sign: dict[str, list[tuple]],
    n_seqs_l2: int,
    has_meta: bool,
    site_bg: collections.Counter,
    art_bg: collections.Counter,
    metric_specs: list[tuple[str, str]],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict:
    """Test a single target sign against a frequency-matched control pool with size-matched subsampling."""
    # Precompute full sign-level rank inside ctrl_pool for transparency
    pool_full = {
        c: compute_occ_metrics(occ_by_sign[c], n_seqs_l2, has_meta, site_bg, art_bg)
        for c in ctrl_pool
    }

    extremes = {m: 0 for m, _ in metric_specs}
    ctrl_vals_perm: dict[str, list[float]] = {m: [] for m, _ in metric_specs}
    diff_vals_perm: dict[str, list[float]] = {m: [] for m, _ in metric_specs}

    n_target = len(target_occs)
    pool_arr = list(ctrl_pool)

    for _ in range(n_perm):
        c_sign = pool_arr[int(rng.integers(0, len(pool_arr)))]
        c_occs = occ_by_sign[c_sign]
        n_min = min(n_target, len(c_occs))
        t_sub = subsample_occurrences(target_occs, n_min, rng) if n_target > n_min else target_occs
        c_sub = subsample_occurrences(c_occs, n_min, rng) if len(c_occs) > n_min else c_occs

        t_m = target_full_metrics if len(t_sub) == n_target else compute_occ_metrics(t_sub, n_seqs_l2, has_meta, site_bg, art_bg)
        c_m = pool_full[c_sign] if len(c_sub) == len(c_occs) else compute_occ_metrics(c_sub, n_seqs_l2, has_meta, site_bg, art_bg)

        for m, alt in metric_specs:
            tv = t_m[m]
            cv = c_m[m]
            ctrl_vals_perm[m].append(cv)
            diff_vals_perm[m].append(tv - cv)
            if alt == "greater":
                if cv >= tv - 1e-12:
                    extremes[m] += 1
            elif alt == "less":
                if cv <= tv + 1e-12:
                    extremes[m] += 1
            else:
                # two-sided relative to pool mean
                pass

    results = {}
    for m, alt in metric_specs:
        obs_v = target_full_metrics[m]
        pool_vals = [pool_full[c][m] for c in ctrl_pool]
        if alt == "greater":
            rank_more_extreme = sum(1 for v in pool_vals if v >= obs_v - 1e-12)
            p_val = float((extremes[m] + 1) / (n_perm + 1))
        elif alt == "less":
            rank_more_extreme = sum(1 for v in pool_vals if v <= obs_v + 1e-12)
            p_val = float((extremes[m] + 1) / (n_perm + 1))
        else:
            pool_mean = float(np.mean(ctrl_vals_perm[m]))
            obs_dev = abs(obs_v - pool_mean)
            extreme_2 = sum(1 for cv in ctrl_vals_perm[m] if abs(cv - pool_mean) >= obs_dev - 1e-12)
            rank_more_extreme = sum(1 for v in pool_vals if abs(v - float(np.mean(pool_vals))) >= abs(obs_v - float(np.mean(pool_vals))) - 1e-12)
            p_val = float((extreme_2 + 1) / (n_perm + 1))

        results[m] = {
            "observed": round(float(obs_v), 4),
            "control_pool_mean": round(float(np.mean(pool_vals)), 4),
            "control_pool_median": round(float(np.median(pool_vals)), 4),
            "matched_perm_ctrl_mean": round(float(np.mean(ctrl_vals_perm[m])), 4),
            "matched_perm_diff_mean": round(float(np.mean(diff_vals_perm[m])), 4),
            "pool_extreme_count": f"{rank_more_extreme}/{len(ctrl_pool)}",
            "p_value": round(p_val, 6),
        }
    return results


def test_pooled_group_against_matched_controls(
    target_signs: list[str],
    target_pool_metrics: dict,
    candidate_pool: list[str],
    occ_by_sign: dict[str, list[tuple]],
    freq_map: dict[str, int],
    n_seqs_l2: int,
    has_meta: bool,
    site_bg: collections.Counter,
    art_bg: collections.Counter,
    metric_specs: list[tuple[str, str]],
    k_per_member: int,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict:
    """Test a multi-sign group (e.g. {090,091,097} or Top-5) by drawing frequency-matched tuples."""
    member_pools = [
        nearest_frequency_pool(freq_map[s], candidate_pool, freq_map, k_per_member)
        for s in target_signs
    ]
    target_total_occs = [occ for s in target_signs for occ in occ_by_sign[s]]
    n_target_tot = len(target_total_occs)

    # Also compute mean-across-members observed & null
    member_full = {
        s: compute_occ_metrics(occ_by_sign[s], n_seqs_l2, has_meta, site_bg, art_bg)
        for s in target_signs
    }
    obs_member_mean = {
        m: float(np.mean([member_full[s][m] for s in target_signs]))
        for m, _ in metric_specs
    }

    extremes_pooled = {m: 0 for m, _ in metric_specs}
    extremes_mean = {m: 0 for m, _ in metric_specs}
    perm_pooled_vals: dict[str, list[float]] = {m: [] for m, _ in metric_specs}
    perm_mean_vals: dict[str, list[float]] = {m: [] for m, _ in metric_specs}
    perm_pooled_diffs: dict[str, list[float]] = {m: [] for m, _ in metric_specs}

    for _ in range(n_perm):
        chosen = []
        used = set()
        for mp in member_pools:
            avail = [c for c in mp if c not in used] or mp
            pick = avail[int(rng.integers(0, len(avail)))]
            chosen.append(pick)
            used.add(pick)

        # Member-wise size-matched metrics
        m_vals = {m: [] for m, _ in metric_specs}
        t_m_vals = {m: [] for m, _ in metric_specs}
        for t_s, c_s in zip(target_signs, chosen):
            t_o = occ_by_sign[t_s]
            c_o = occ_by_sign[c_s]
            n_min = min(len(t_o), len(c_o))
            t_sub = subsample_occurrences(t_o, n_min, rng) if len(t_o) > n_min else t_o
            c_sub = subsample_occurrences(c_o, n_min, rng) if len(c_o) > n_min else c_o
            t_met = member_full[t_s] if len(t_sub) == len(t_o) else compute_occ_metrics(t_sub, n_seqs_l2, has_meta, site_bg, art_bg)
            c_met = compute_occ_metrics(c_sub, n_seqs_l2, has_meta, site_bg, art_bg)
            for m, _ in metric_specs:
                t_m_vals[m].append(t_met[m])
                m_vals[m].append(c_met[m])

        # Pooled-occurrence metrics (matched to min total size)
        ctrl_tot_occs = [occ for c_s in chosen for occ in occ_by_sign[c_s]]
        n_min_tot = min(n_target_tot, len(ctrl_tot_occs))
        t_tot_sub = subsample_occurrences(target_total_occs, n_min_tot, rng) if n_target_tot > n_min_tot else target_total_occs
        c_tot_sub = subsample_occurrences(ctrl_tot_occs, n_min_tot, rng) if len(ctrl_tot_occs) > n_min_tot else ctrl_tot_occs
        t_pool_m = target_pool_metrics if len(t_tot_sub) == n_target_tot else compute_occ_metrics(t_tot_sub, n_seqs_l2, has_meta, site_bg, art_bg)
        c_pool_m = compute_occ_metrics(c_tot_sub, n_seqs_l2, has_meta, site_bg, art_bg)

        for m, alt in metric_specs:
            tv_p = t_pool_m[m]
            cv_p = c_pool_m[m]
            tv_m = float(np.mean(t_m_vals[m]))
            cv_m = float(np.mean(m_vals[m]))
            perm_pooled_vals[m].append(cv_p)
            perm_mean_vals[m].append(cv_m)
            perm_pooled_diffs[m].append(tv_p - cv_p)
            if alt == "greater":
                if cv_p >= tv_p - 1e-12:
                    extremes_pooled[m] += 1
                if cv_m >= tv_m - 1e-12:
                    extremes_mean[m] += 1
            elif alt == "less":
                if cv_p <= tv_p + 1e-12:
                    extremes_pooled[m] += 1
                if cv_m <= tv_m + 1e-12:
                    extremes_mean[m] += 1

    out = {}
    for m, alt in metric_specs:
        obs_p = target_pool_metrics[m]
        obs_m = obs_member_mean[m]
        if alt == "two-sided":
            pm_p = float(np.mean(perm_pooled_vals[m]))
            pm_m = float(np.mean(perm_mean_vals[m]))
            p_p = float((sum(1 for v in perm_pooled_vals[m] if abs(v - pm_p) >= abs(obs_p - pm_p) - 1e-12) + 1) / (n_perm + 1))
            p_m = float((sum(1 for v in perm_mean_vals[m] if abs(v - pm_m) >= abs(obs_m - pm_m) - 1e-12) + 1) / (n_perm + 1))
        else:
            p_p = float((extremes_pooled[m] + 1) / (n_perm + 1))
            p_m = float((extremes_mean[m] + 1) / (n_perm + 1))
        out[m] = {
            "pooled_observed": round(float(obs_p), 4),
            "pooled_ctrl_null_mean": round(float(np.mean(perm_pooled_vals[m])), 4),
            "pooled_diff_mean": round(float(np.mean(perm_pooled_diffs[m])), 4),
            "pooled_p_value": round(p_p, 6),
            "member_mean_observed": round(float(obs_m), 4),
            "member_mean_ctrl_null_mean": round(float(np.mean(perm_mean_vals[m])), 4),
            "member_mean_p_value": round(p_m, 6),
        }
    return out


def analyze_inventory_4a(
    inv_name: str,
    dom_records: list[dict],
    ext_groups: dict[str, list[dict]],
    targets: list[dict],
    has_meta: bool,
    rng: np.random.Generator,
) -> dict:
    """Run Part 4A opener functional anatomy and domestic vs external initial rate tests."""
    dom_l2 = [r for r in dom_records if len(r["seq"]) >= 2]
    n_dom_l2 = len(dom_l2)
    occ_by_sign, site_bg, art_bg = build_occurrence_index(dom_l2, has_meta)
    freq_map = {s: len(v) for s, v in occ_by_sign.items()}
    signs_ge5 = sorted([s for s, f in freq_map.items() if f >= 5])

    # Identify all individual target tokens to exclude from domestic control pools
    all_target_tokens = {tok for t in targets for tok in t["tokens"]}
    ctrl_candidates = [s for s in signs_ge5 if s not in all_target_tokens]

    metric_specs = [
        ("initial_share", "greater"),
        ("H_right_bits", "greater"),
        ("H_left_bits", "less"),
    ]
    if has_meta:
        metric_specs.extend([
            ("jsd_artifact_bits", "greater"),
            ("jsd_site_bits", "greater"),
        ])

    target_results = []
    # Collect p-values for BH-FDR across tested targets (freq >= 5) per metric
    p_buckets: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    ext_p_buckets: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)

    for idx, t in enumerate(targets):
        tokens = t["tokens"]
        t_occs = [occ for tok in tokens for occ in occ_by_sign.get(tok, [])]
        freq = len(t_occs)

        entry = {
            "target_id": t["label"],
            "tokens": tokens,
            "parpola_note": t["parpola_note"],
            "domestic_l2_freq": freq,
            "tested": freq >= 5,
        }
        if freq == 0:
            entry["status"] = "ABSENT_IN_DOMESTIC_L_GE_2"
            target_results.append(entry)
            continue

        full_m = compute_occ_metrics(t_occs, n_dom_l2, has_meta, site_bg, art_bg)
        # Round float metrics cleanly for JSON
        metrics_clean = {}
        for k, v in full_m.items():
            metrics_clean[k] = round(v, 4) if isinstance(v, float) else v
        entry["domestic_metrics"] = metrics_clean

        if freq < 5:
            entry["status"] = "LOW_FREQ_LT_5_EXCLUDED_FROM_PERM"
            target_results.append(entry)
            continue

        entry["status"] = "TESTED"
        if len(tokens) == 1:
            pool = nearest_frequency_pool(freq, ctrl_candidates, freq_map, K_MATCH_4A)
            perm_res = test_target_against_matched_controls(
                t_occs, full_m, pool, occ_by_sign, n_dom_l2,
                has_meta, site_bg, art_bg, metric_specs, rng, N_PERM,
            )
            entry["control_pool_size"] = len(pool)
            entry["control_pool_freq_range"] = [min(freq_map[c] for c in pool), max(freq_map[c] for c in pool)]
            entry["perm_vs_freq_matched_controls"] = perm_res
            for m, _ in metric_specs:
                p_buckets[m].append((idx, perm_res[m]["p_value"]))
        else:
            # Multi-token pooled target (e.g. {090, 091, 097})
            active_tokens = [tok for tok in tokens if freq_map.get(tok, 0) >= 1]
            perm_res = test_pooled_group_against_matched_controls(
                active_tokens, full_m, ctrl_candidates, occ_by_sign, freq_map,
                n_dom_l2, has_meta, site_bg, art_bg, metric_specs, K_MATCH_4A, rng, N_PERM,
            )
            entry["perm_vs_freq_matched_controls"] = perm_res
            for m, _ in metric_specs:
                p_buckets[m].append((idx, perm_res[m]["pooled_p_value"]))

        # Domestic vs Gulf / Near East initial rate comparisons
        dom_init_hits = sum(1 for r in dom_l2 if r["seq"][0] in tokens)
        ext_cmp = {}
        for g_key, g_recs in ext_groups.items():
            g_n = len(g_recs)
            g_hits = sum(1 for r in g_recs if r["seq"][0] in tokens)
            fisher = exact_fisher_2x2(g_hits, g_n - g_hits, dom_init_hits, n_dom_l2 - dom_init_hits)
            p_perm_ext = binary_two_group_perm(g_hits, g_n, dom_init_hits, n_dom_l2, rng, N_PERM, "greater")
            ext_cmp[g_key] = {
                "foreign_init_hits": g_hits,
                "foreign_n": g_n,
                "foreign_init_rate": round(g_hits / g_n, 4) if g_n else 0.0,
                "domestic_init_hits": dom_init_hits,
                "domestic_n": n_dom_l2,
                "domestic_init_rate": round(dom_init_hits / n_dom_l2, 6),
                "rate_ratio": round((g_hits / g_n) / (dom_init_hits / n_dom_l2), 2) if (g_n and dom_init_hits) else None,
                "fisher_p_greater": round(fisher["p_greater"], 6),
                "fisher_p_two_sided": round(fisher["p_two_sided"], 6),
                "fisher_odds_ratio": fisher["odds_ratio"],
                "perm_p_greater": round(p_perm_ext, 6),
            }
            ext_p_buckets[f"{g_key}_fisher"].append((idx, fisher["p_greater"]))
            ext_p_buckets[f"{g_key}_perm"].append((idx, p_perm_ext))
        entry["domestic_vs_external_initial_rate"] = ext_cmp
        target_results.append(entry)

    # Apply BH-FDR across tested targets per metric
    for m, items in p_buckets.items():
        q_vals = benjamini_hochberg([p for _, p in items])
        for (idx, _), q in zip(items, q_vals):
            target_results[idx]["perm_vs_freq_matched_controls"][m]["q_bh"] = round(q, 6)
            target_results[idx]["perm_vs_freq_matched_controls"][m]["significant_q01"] = bool(q <= FDR_ALPHA)

    for k, items in ext_p_buckets.items():
        g_key, test_type = k.rsplit("_", 1)
        q_vals = benjamini_hochberg([p for _, p in items])
        for (idx, _), q in zip(items, q_vals):
            target_results[idx]["domestic_vs_external_initial_rate"][g_key][f"q_bh_{test_type}"] = round(q, 6)

    return {
        "inventory": inv_name,
        "domestic_l_ge_2_sequences": n_dom_l2,
        "domestic_total_tokens_l2": sum(freq_map.values()),
        "domestic_vocab_size_l2": len(freq_map),
        "domestic_signs_freq_ge_5": len(signs_ge5),
        "has_site_and_artifact_metadata": has_meta,
        "background_distributions": {
            "site": dict(site_bg),
            "artifact": dict(art_bg),
        } if has_meta else None,
        "targets": target_results,
    }


def analyze_inventory_4b(
    inv_name: str,
    dom_records: list[dict],
    ext_groups: dict[str, list[dict]],
    has_meta: bool,
    concordance_fn,
    rng: np.random.Generator,
) -> dict:
    """Run Part 4B Top-5 terminals vs non-terminal controls + Gulf terminal replacements."""
    dom_l2 = [r for r in dom_records if len(r["seq"]) >= 2]
    n_dom_l2 = len(dom_l2)
    occ_by_sign, site_bg, art_bg = build_occurrence_index(dom_l2, has_meta)
    freq_map = {s: len(v) for s, v in occ_by_sign.items()}

    # Full L >= 1 domestic positional profile (initial%, medial%, final%, solo%) for replacement signs
    full_pos_l1: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for rec in dom_records:
        seq = rec["seq"]
        L = len(seq)
        if L == 1:
            full_pos_l1[seq[0]]["solo"] += 1
        else:
            for i, s in enumerate(seq):
                if i == 0:
                    full_pos_l1[s]["initial"] += 1
                elif i == L - 1:
                    full_pos_l1[s]["final"] += 1
                else:
                    full_pos_l1[s]["medial"] += 1

    # Identify top-5 domestic terminal signs in L >= 2
    fin_counter = collections.Counter(r["seq"][-1] for r in dom_l2)
    top5_list = [s for s, _ in fin_counter.most_common(5)]
    top5_set = set(top5_list)
    jar_sign = top5_list[0]

    # Non-terminal domestic control signs (final_share < 0.25, freq >= 50, not in top5)
    non_term_candidates = []
    for s, f in freq_map.items():
        if s in top5_set or f < 50:
            continue
        fin_sh = fin_counter[s] / f
        if fin_sh < 0.25:
            non_term_candidates.append(s)
    non_term_candidates.sort(key=lambda s: freq_map[s], reverse=True)

    metric_specs = [
        ("final_share", "greater"),
        ("H_pos_bits", "less"),
        ("H_left_bits", "greater"),
        ("unique_left_non_start", "greater"),
    ]
    if has_meta:
        metric_specs.extend([
            ("n_major_sites_ge1", "greater"),
            ("jsd_site_bits", "two-sided"),
        ])

    top5_results = []
    p_buckets: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    for idx, s in enumerate(top5_list):
        occs = occ_by_sign[s]
        full_m = compute_occ_metrics(occs, n_dom_l2, has_meta, site_bg, art_bg)
        pool = nearest_frequency_pool(freq_map[s], non_term_candidates, freq_map, K_MATCH_4B)
        perm_res = test_target_against_matched_controls(
            occs, full_m, pool, occ_by_sign, n_dom_l2,
            has_meta, site_bg, art_bg, metric_specs, rng, N_PERM,
        )
        for m, _ in metric_specs:
            p_buckets[m].append((idx, perm_res[m]["p_value"]))

        clean_m = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in full_m.items()}
        top5_results.append({
            "sign": s,
            "domestic_l2_freq": freq_map[s],
            "domestic_final_count": fin_counter[s],
            "domestic_final_corpus_share": round(fin_counter[s] / n_dom_l2, 4),
            "control_pool_size": len(pool),
            "control_pool_freq_range": [min(freq_map[c] for c in pool), max(freq_map[c] for c in pool)],
            "metrics": clean_m,
            "perm_vs_non_terminal_controls": perm_res,
        })

    for m, items in p_buckets.items():
        q_vals = benjamini_hochberg([p for _, p in items])
        for (idx, _), q in zip(items, q_vals):
            top5_results[idx]["perm_vs_non_terminal_controls"][m]["q_bh"] = round(q, 6)
            top5_results[idx]["perm_vs_non_terminal_controls"][m]["significant_q01"] = bool(q <= FDR_ALPHA)

    # Pooled Top-5 vs frequency-matched 5-tuples of non-terminal controls
    pooled_occs = [occ for s in top5_list for occ in occ_by_sign[s]]
    pooled_full_m = compute_occ_metrics(pooled_occs, n_dom_l2, has_meta, site_bg, art_bg)
    pooled_perm = test_pooled_group_against_matched_controls(
        top5_list, pooled_full_m, non_term_candidates, occ_by_sign, freq_map,
        n_dom_l2, has_meta, site_bg, art_bg, metric_specs, K_MATCH_4B, rng, N_PERM,
    )
    pooled_q_in = [pooled_perm[m]["pooled_p_value"] for m, _ in metric_specs]
    pooled_q_out = benjamini_hochberg(pooled_q_in)
    for (m, _), q in zip(metric_specs, pooled_q_out):
        pooled_perm[m]["pooled_q_bh"] = round(q, 6)
        pooled_perm[m]["significant_q01"] = bool(q <= FDR_ALPHA)

    # Domestic baseline final-position distribution by length for length-matched Gulf permutation
    dom_by_len: dict[int, list[str]] = collections.defaultdict(list)
    for r in dom_l2:
        dom_by_len[len(r["seq"])].append(r["seq"][-1])
    dom_all_finals = [r["seq"][-1] for r in dom_l2]
    dom_top5_ret = sum(1 for f in dom_all_finals if f in top5_set) / len(dom_all_finals)
    dom_jar_ret = sum(1 for f in dom_all_finals if f == jar_sign) / len(dom_all_finals)
    dom_h_final_full = shannon_entropy_bits(collections.Counter(dom_all_finals))

    # Evaluate every foreign group on terminal retention & final-position entropy
    gulf_terminal_tests = {}
    for g_key, g_recs in ext_groups.items():
        n_g = len(g_recs)
        if n_g == 0:
            continue
        g_finals = [r["seq"][-1] for r in g_recs]
        g_lens = collections.Counter(len(r["seq"]) for r in g_recs)
        obs_top5_ret = sum(1 for f in g_finals if f in top5_set) / n_g
        obs_jar_ret = sum(1 for f in g_finals if f == jar_sign) / n_g
        obs_h_fin = shannon_entropy_bits(collections.Counter(g_finals))

        # Length-matched domestic draws of exact sample size n_g (n = 2,000)
        # Note: if a foreign seal length is absent in domestic (unlikely for L=2..8), fall back to nearest length
        avail_lens = sorted(dom_by_len.keys())
        null_top5 = np.empty(N_PERM, dtype=float)
        null_jar = np.empty(N_PERM, dtype=float)
        null_hfin = np.empty(N_PERM, dtype=float)
        for b in range(N_PERM):
            sampled_finals = []
            for L_val, cnt in g_lens.items():
                pool_L = dom_by_len.get(L_val)
                if not pool_L:
                    nearest_L = min(avail_lens, key=lambda x: abs(x - L_val))
                    pool_L = dom_by_len[nearest_L]
                idx_draws = rng.integers(0, len(pool_L), size=cnt)
                sampled_finals.extend(pool_L[int(i)] for i in idx_draws)
            null_top5[b] = sum(1 for f in sampled_finals if f in top5_set) / n_g
            null_jar[b] = sum(1 for f in sampled_finals if f == jar_sign) / n_g
            null_hfin[b] = shannon_entropy_bits(collections.Counter(sampled_finals))

        p_top5_less = float((np.sum(null_top5 <= obs_top5_ret + 1e-12) + 1) / (N_PERM + 1))
        p_jar_less = float((np.sum(null_jar <= obs_jar_ret + 1e-12) + 1) / (N_PERM + 1))
        null_h_mean = float(np.mean(null_hfin))
        p_h_greater = float((np.sum(null_hfin >= obs_h_fin - 1e-12) + 1) / (N_PERM + 1))
        p_h_two = float((np.sum(np.abs(null_hfin - null_h_mean) >= abs(obs_h_fin - null_h_mean) - 1e-12) + 1) / (N_PERM + 1))

        # Exact terminal replacement table
        repl_rows = []
        for r in g_recs:
            term = r["seq"][-1]
            c_l1 = full_pos_l1.get(term, collections.Counter())
            tot_l1 = sum(c_l1.values())
            tot_l2 = freq_map.get(term, 0)
            repl_rows.append({
                "seal_id": r["id"],
                "dossier_ref": r.get("dossier_ref"),
                "site": r.get("site"),
                "tier": r.get("tier"),
                "length": len(r["seq"]),
                "sequence": r["seq"],
                "terminal_sign": term,
                "is_top5_domestic_terminal": term in top5_set,
                "is_jar_terminal": term == jar_sign,
                "concordance_ref": concordance_fn(term),
                "domestic_l1_freq": tot_l1,
                "domestic_l2_freq": tot_l2,
                "domestic_initial_pct": round(100.0 * c_l1["initial"] / tot_l1, 2) if tot_l1 else None,
                "domestic_medial_pct": round(100.0 * c_l1["medial"] / tot_l1, 2) if tot_l1 else None,
                "domestic_final_pct": round(100.0 * c_l1["final"] / tot_l1, 2) if tot_l1 else None,
                "domestic_solo_pct": round(100.0 * c_l1["solo"] / tot_l1, 2) if tot_l1 else None,
            })

        gulf_terminal_tests[g_key] = {
            "n_seals": n_g,
            "top5_terminal_retention": {
                "count": int(sum(1 for f in g_finals if f in top5_set)),
                "foreign_rate": round(obs_top5_ret, 4),
                "domestic_full_rate": round(dom_top5_ret, 4),
                "len_matched_null_mean": round(float(np.mean(null_top5)), 4),
                "p_perm_less": round(p_top5_less, 6),
            },
            "jar_terminal_retention": {
                "jar_sign": jar_sign,
                "count": int(sum(1 for f in g_finals if f == jar_sign)),
                "foreign_rate": round(obs_jar_ret, 4),
                "domestic_full_rate": round(dom_jar_ret, 4),
                "len_matched_null_mean": round(float(np.mean(null_jar)), 4),
                "p_perm_less": round(p_jar_less, 6),
            },
            "final_position_entropy_bits": {
                "foreign_H_final": round(obs_h_fin, 4),
                "domestic_full_H_final": round(dom_h_final_full, 4),
                "size_and_len_matched_null_mean": round(null_h_mean, 4),
                "size_and_len_matched_null_sd": round(float(np.std(null_hfin)), 4),
                "max_possible_log2_n": round(math.log2(n_g), 4) if n_g > 0 else 0.0,
                "p_perm_greater": round(p_h_greater, 6),
                "p_perm_two_sided": round(p_h_two, 6),
            },
            "terminal_replacements": repl_rows,
        }

    # BH-FDR across the Gulf retention tests (Primary & Sensitivity A/B)
    ret_keys = [k for k in gulf_terminal_tests if k != "exported_classic_square"]
    if ret_keys:
        q_top5 = benjamini_hochberg([gulf_terminal_tests[k]["top5_terminal_retention"]["p_perm_less"] for k in ret_keys])
        q_jar = benjamini_hochberg([gulf_terminal_tests[k]["jar_terminal_retention"]["p_perm_less"] for k in ret_keys])
        for k, qt, qj in zip(ret_keys, q_top5, q_jar):
            gulf_terminal_tests[k]["top5_terminal_retention"]["q_bh"] = round(qt, 6)
            gulf_terminal_tests[k]["jar_terminal_retention"]["q_bh"] = round(qj, 6)

    return {
        "inventory": inv_name,
        "top5_domestic_terminals": top5_list,
        "non_terminal_control_pool_count": len(non_term_candidates),
        "individual_top5_tests": top5_results,
        "pooled_top5_test": {
            "pooled_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pooled_full_m.items()},
            "perm_vs_non_terminal_controls": pooled_perm,
        },
        "gulf_terminal_retention_and_replacements": gulf_terminal_tests,
    }


def main() -> int:
    rng = np.random.default_rng(SEED)

    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)
    m77_df = pd.read_csv(RAW_M77, dtype=str).fillna("")
    hyb_data = json.loads(HYB_JSON.read_text(encoding="utf-8"))
    gulf_data = json.loads(GULF_JSON.read_text(encoding="utf-8"))

    icit_to_hyb: dict[str, str] = hyb_data["icit_to_hyb"]
    icit_to_m77_unamb: dict[str, str] = hyb_data["icit_to_m77_unambiguous"]
    icit_to_m77_cand: dict[str, list[str]] = hyb_data["icit_to_m77_candidates"]
    hyb_to_icit: dict[str, list[str]] = hyb_data["hyb_to_icit"]

    # Reverse M77 -> ICIT lookup from icit_to_m77_unambiguous
    m77_to_icit_cands: dict[str, list[str]] = collections.defaultdict(list)
    for ic, m_list in icit_to_m77_cand.items():
        for m in m_list:
            m77_to_icit_cands[m].append(ic)

    def icit_conc(sign: str) -> str:
        if sign in icit_to_m77_unamb:
            return icit_to_m77_unamb[sign]
        cands = icit_to_m77_cand.get(sign, [])
        return "/".join(cands) if cands else "None"

    def hyb_conc(sign: str) -> str:
        members = hyb_to_icit.get(sign, [])
        refs = sorted({icit_conc(m) for m in members if icit_conc(m) != "None"})
        return "; ".join(refs) if refs else "None"

    def m77_conc(sign: str) -> str:
        cands = sorted(m77_to_icit_cands.get(sign, []))
        return "/".join(cands) if cands else "None"

    # --- Build Domestic Corpora (L >= 1 stored; L >= 2 primary) ---
    icit_dom_recs = []
    for _, r in icit_df.iterrows():
        if (
            r["site"] in EXTERNAL_ICIT_SITES
            or r["site"] in ("Unknown", "Shortughai", "")
            or r["region"] == "Other"
        ):
            continue
        if r["complete"] == "Y" and not re.search(r"/|000|999|\[|\]", r["text"]):
            segs = parse_icit_reading_segments(r["text"])
            if len(segs) == 1 and segs[0]:
                icit_dom_recs.append({
                    "id": f"ICIT:{r['id']}",
                    "site_bucket": map_icit_site(r["site"]),
                    "artifact_bucket": map_icit_artifact(r["type"], r["material"]),
                    "seq": segs[0],
                })

    hyb_dom_recs = []
    for rec in icit_dom_recs:
        mapped = [icit_to_hyb[s] for s in rec["seq"]]
        hyb_dom_recs.append({**rec, "seq": mapped})

    is_ext_m77 = m77_df["inscription_id"].str.match(r"^(98|99)\d+")
    m77_dom_recs = []
    for _, r in m77_df[~is_ext_m77].iterrows():
        toks = parse_m77_tokens(r["sign_sequence"])
        if toks and "MSg0" not in toks and r["damaged"] != "True":
            m77_dom_recs.append({
                "id": f"M77:{r['inscription_id']}",
                "seq": toks,
            })

    # --- Build External / Gulf Seal Groups cross-linked to seals_gulf_expanded.json ---
    gulf_by_icit = {r["corpus_icit_id"]: r for r in gulf_data["records"] if r.get("corpus_icit_id")}
    gulf_by_m77 = {r["corpus_m77_id"]: r for r in gulf_data["records"] if r.get("corpus_m77_id")}

    # Scan ICIT external rows
    icit_ext_primary_gulf = []
    icit_ext_sens_a = []
    icit_ext_sens_b = []
    icit_ext_all_undam_l2 = []
    icit_ext_square = []

    for _, r in icit_df.iterrows():
        cid = f"ICIT:{r['id']}"
        is_ext_site = r["site"] in EXTERNAL_ICIT_SITES
        is_unk_circ = (r["id"] == "3889.1")
        if not (is_ext_site or is_unk_circ):
            continue

        undam = (r["complete"] == "Y") and (not re.search(r"/|000|999|\[|\]", r["text"]))
        segs = parse_icit_reading_segments(r["text"])
        dossier = gulf_by_icit.get(cid)

        if undam and len(segs) == 1 and len(segs[0]) >= 2 and is_ext_site:
            seq = segs[0]
            rec = {
                "id": cid,
                "site": r["site"],
                "type": r["type"],
                "dossier_ref": dossier["Catalog_Ref"] if dossier else None,
                "audit_status": dossier["audit_status"] if dossier else None,
                "corpus_sequence_verified": dossier["corpus_sequence_verified"] if dossier else False,
                "syntax_norm": dossier["syntax_norm"] if dossier else None,
                "morph": dossier["seal_morphology"] if dossier else r["type"],
                "seq": seq,
            }
            icit_ext_all_undam_l2.append(rec)

            if r["type"] == "SEAL:S":
                icit_ext_square.append({**rec, "tier": "exported_classic_square"})
            elif r["type"] in ("SEAL:C", "SEAL:CY"):
                # Check if linked in seals_gulf_expanded.json
                if dossier is not None:
                    is_primary = (
                        (dossier["audit_status"] == "verified" or dossier["corpus_sequence_verified"] is True)
                        and dossier["seal_morphology"] in ("round_gulf", "cylinder", "hybrid_round")
                        and dossier["syntax_norm"] in ("foreign", "hybrid_anomalous")
                        and dossier["Catalog_Ref"] != "Laursen No. 10"
                    )
                    if is_primary:
                        rec_p = {**rec, "tier": "primary_verified_or_corp_seq"}
                        icit_ext_primary_gulf.append(rec_p)
                        icit_ext_sens_a.append(rec_p)
                        icit_ext_sens_b.append(rec_p)
                    elif dossier["Catalog_Ref"] == "Laursen No. 10":
                        rec_s = {**rec, "tier": "sensitivity_laursen_10_tentative"}
                        icit_ext_sens_a.append(rec_s)
                        icit_ext_sens_b.append(rec_s)
                    elif dossier["syntax_norm"] == "pseudo_script":
                        icit_ext_sens_b.append({**rec, "tier": "sensitivity_b_pseudo_script"})
                else:
                    # Unlinked undamaged Gulf/Mesopotamian SEAL:C
                    rec_u = {**rec, "tier": "sensitivity_unlinked_ext_seal_c"}
                    icit_ext_sens_a.append(rec_u)
                    icit_ext_sens_b.append(rec_u)
        else:
            # Sensitivity B: partial damage-free L >= 2 stretches from Gulf/Susa/Unknown circular
            if is_unk_circ or r["type"] in ("SEAL:C", "SEAL:CY"):
                longest = max(segs, key=len) if segs else []
                if len(longest) >= 2:
                    icit_ext_sens_b.append({
                        "id": cid,
                        "site": r["site"],
                        "type": r["type"],
                        "dossier_ref": dossier["Catalog_Ref"] if dossier else None,
                        "audit_status": dossier["audit_status"] if dossier else None,
                        "syntax_norm": dossier["syntax_norm"] if dossier else None,
                        "tier": "sensitivity_b_damaged_or_unknown_circ",
                        "seq": longest,
                    })

    def to_hyb_recs(recs: list[dict]) -> list[dict]:
        return [{**r, "seq": [icit_to_hyb[s] for s in r["seq"]]} for r in recs]

    # Scan M77 98xx/99xx rows
    m77_ext_primary_gulf = []
    m77_ext_sens_a = []
    m77_ext_sens_b = []
    m77_ext_all_undam_l2 = []
    m77_ext_square = []

    for _, r in m77_df[is_ext_m77].iterrows():
        mid = f"M77:{r['inscription_id']}"
        toks = parse_m77_tokens(r["sign_sequence"])
        undam = (r["damaged"] != "True") and ("MSg0" not in toks)
        dossier = gulf_by_m77.get(mid)

        if undam and len(toks) >= 2:
            rec = {
                "id": mid,
                "site": dossier["Site"] if dossier else "External_M77",
                "dossier_ref": dossier["Catalog_Ref"] if dossier else None,
                "audit_status": dossier["audit_status"] if dossier else None,
                "corpus_sequence_verified": dossier["corpus_sequence_verified"] if dossier else False,
                "syntax_norm": dossier["syntax_norm"] if dossier else None,
                "morph": dossier["seal_morphology"] if dossier else "unlinked_external",
                "seq": toks,
            }
            m77_ext_all_undam_l2.append(rec)

            if dossier is not None:
                if dossier["seal_morphology"] == "classic_square":
                    m77_ext_square.append({**rec, "tier": "exported_classic_square"})
                elif dossier["seal_morphology"] in ("round_gulf", "cylinder", "hybrid_round"):
                    is_primary = (
                        (dossier["audit_status"] == "verified" or dossier["corpus_sequence_verified"] is True)
                        and dossier["syntax_norm"] in ("foreign", "hybrid_anomalous")
                    )
                    if is_primary:
                        rec_p = {**rec, "tier": "primary_verified_or_corp_seq"}
                        m77_ext_primary_gulf.append(rec_p)
                        m77_ext_sens_a.append(rec_p)
                        m77_ext_sens_b.append(rec_p)
            else:
                # Unlinked 98xx/99xx (e.g. 9842, 9903, 9904, 9905)
                rec_u = {**rec, "tier": "sensitivity_unlinked_m77_98_99"}
                m77_ext_sens_a.append(rec_u)
                m77_ext_sens_b.append(rec_u)
        else:
            # Partial damage-free stretches of L >= 2 (e.g. 9845.1)
            stretches, cur = [], []
            for t in toks:
                if t == "MSg0":
                    if cur:
                        stretches.append(cur)
                        cur = []
                else:
                    cur.append(t)
            if cur:
                stretches.append(cur)
            longest = max(stretches, key=len) if stretches else []
            if len(longest) >= 2 and dossier and dossier["seal_morphology"] in ("round_gulf", "cylinder", "hybrid_round"):
                m77_ext_sens_b.append({
                    "id": mid,
                    "site": dossier["Site"],
                    "dossier_ref": dossier["Catalog_Ref"],
                    "audit_status": dossier["audit_status"],
                    "syntax_norm": dossier["syntax_norm"],
                    "tier": "sensitivity_b_damaged_stretch",
                    "seq": longest,
                })

    # --- Define Part 4A Targets per inventory ---
    icit_targets_4a = [
        {"label": "ICIT:090", "tokens": ["ICIT:090"], "parpola_note": "Parpola:013 / M77:001"},
        {"label": "ICIT:091", "tokens": ["ICIT:091"], "parpola_note": "Parpola:016 / M77:002"},
        {"label": "ICIT:097", "tokens": ["ICIT:097"], "parpola_note": "Parpola:015 / M77:002"},
        {"label": "ICIT_Trio_{090,091,097}", "tokens": ["ICIT:090", "ICIT:091", "ICIT:097"], "parpola_note": "Parpola:{013,015,016} / M77:{001,002}"},
        {"label": "ICIT:142", "tokens": ["ICIT:142"], "parpola_note": "Parpola:031 / M77:025"},
        {"label": "ICIT:143", "tokens": ["ICIT:143"], "parpola_note": "Parpola:033"},
        {"label": "ICIT:113", "tokens": ["ICIT:113"], "parpola_note": "Parpola:042 / M77:035"},
        {"label": "ICIT:005", "tokens": ["ICIT:005"], "parpola_note": "Parpola:125 (stroke numeral; cf. P121-124 partial vs P144-150 full) / M77:106,107"},
        {"label": "ICIT:015", "tokens": ["ICIT:015"], "parpola_note": "Parpola:125 (stroke numeral; cf. P121-124 partial vs P144-150 full) / M77:106,107"},
        {"label": "ICIT_Pair_{005,015}", "tokens": ["ICIT:005", "ICIT:015"], "parpola_note": "Parpola:125 pooled / M77:{106,107}"},
    ]
    hyb_targets_4a = [
        {
            "label": t["label"].replace("ICIT", "HYB"),
            "tokens": [icit_to_hyb[tok] for tok in t["tokens"]],
            "parpola_note": t["parpola_note"],
        }
        for t in icit_targets_4a
    ]
    m77_targets_4a = [
        {"label": "M77:001", "tokens": ["M77:001"], "parpola_note": "Parpola:013 / ICIT:090"},
        {"label": "M77:002", "tokens": ["M77:002"], "parpola_note": "Parpola:{015,016} / ICIT:{091,097}"},
        {"label": "M77_Pair_{001,002}", "tokens": ["M77:001", "M77:002"], "parpola_note": "Parpola:{013,015,016}"},
        {"label": "M77:025", "tokens": ["M77:025"], "parpola_note": "Parpola:031 / ICIT:142"},
        {"label": "M77:035", "tokens": ["M77:035"], "parpola_note": "Parpola:042 / ICIT:113"},
        {"label": "M77:106", "tokens": ["M77:106"], "parpola_note": "Parpola:125 / ICIT:{005,015}"},
        {"label": "M77:107", "tokens": ["M77:107"], "parpola_note": "Parpola:125 / ICIT:{005,015}"},
        {"label": "M77_Pair_{106,107}", "tokens": ["M77:106", "M77:107"], "parpola_note": "Parpola:125 pooled"},
    ]

    icit_ext_groups_4a = {
        "primary_gulf_round_susa": icit_ext_primary_gulf,
        "sensitivity_a_incl_laursen10_unlinked": icit_ext_sens_a,
        "all_undamaged_l2_external": icit_ext_all_undam_l2,
    }
    hyb_ext_groups_4a = {k: to_hyb_recs(v) for k, v in icit_ext_groups_4a.items()}
    m77_ext_groups_4a = {
        "primary_gulf_round_susa": m77_ext_primary_gulf,
        "sensitivity_a_incl_unlinked_98_99": m77_ext_sens_a,
        "all_undamaged_l2_external": m77_ext_all_undam_l2,
    }

    icit_ext_groups_4b = {
        "primary_gulf_round_susa": icit_ext_primary_gulf,
        "sensitivity_a_incl_laursen10_unlinked": icit_ext_sens_a,
        "sensitivity_b_incl_pseudo_and_partial": icit_ext_sens_b,
        "exported_classic_square": icit_ext_square,
    }
    hyb_ext_groups_4b = {k: to_hyb_recs(v) for k, v in icit_ext_groups_4b.items()}
    m77_ext_groups_4b = {
        "primary_gulf_round_susa": m77_ext_primary_gulf,
        "sensitivity_a_incl_unlinked_98_99": m77_ext_sens_a,
        "sensitivity_b_incl_partial_stretches": m77_ext_sens_b,
        "exported_classic_square": m77_ext_square,
    }

    # --- Execute Part 4A & 4B across all 3 inventories ---
    part4a = {
        "raw_icit": analyze_inventory_4a("Raw ICIT", icit_dom_recs, icit_ext_groups_4a, icit_targets_4a, True, rng),
        "canonical_hyb": analyze_inventory_4a("Canonical Hybrid (HYB)", hyb_dom_recs, hyb_ext_groups_4a, hyb_targets_4a, True, rng),
        "raw_m77": analyze_inventory_4a("Raw M77", m77_dom_recs, m77_ext_groups_4a, m77_targets_4a, False, rng),
    }
    part4b = {
        "raw_icit": analyze_inventory_4b("Raw ICIT", icit_dom_recs, icit_ext_groups_4b, True, icit_conc, rng),
        "canonical_hyb": analyze_inventory_4b("Canonical Hybrid (HYB)", hyb_dom_recs, hyb_ext_groups_4b, True, hyb_conc, rng),
        "raw_m77": analyze_inventory_4b("Raw M77", m77_dom_recs, m77_ext_groups_4b, False, m77_conc, rng),
    }

    # Note strict audit_status == "verified" alone (Susa Cylinder Seal n=1)
    susa_icit = [r for r in icit_ext_primary_gulf if r["audit_status"] == "verified"]
    susa_m77 = [r for r in m77_ext_primary_gulf if r["audit_status"] == "verified"]

    report = {
        "experiment": "Experiment 4: Functional Anatomy of Openers & Dropped Finals in Gulf Seals",
        "parameters": {
            "seed": SEED,
            "n_permutations": N_PERM,
            "bh_fdr_alpha": FDR_ALPHA,
            "k_match_4a": K_MATCH_4A,
            "k_match_4b": K_MATCH_4B,
            "parpola_stroke_ambiguity_note": (
                "Parpola:121-124 (partial height) vs Parpola:144-150 (full height) kept isolated; "
                "Parpola:125 maps to ICIT:{005,015} / M77:{106,107} without cross-catalog integer merging."
            ),
        },
        "corpus_summary": {
            "icit_domestic_l_ge_1": len(icit_dom_recs),
            "icit_domestic_l_ge_2": sum(1 for r in icit_dom_recs if len(r["seq"]) >= 2),
            "hyb_domestic_l_ge_1": len(hyb_dom_recs),
            "hyb_domestic_l_ge_2": sum(1 for r in hyb_dom_recs if len(r["seq"]) >= 2),
            "m77_domestic_l_ge_1": len(m77_dom_recs),
            "m77_domestic_l_ge_2": sum(1 for r in m77_dom_recs if len(r["seq"]) >= 2),
            "strict_audit_verified_only_note": {
                "n": len(susa_icit),
                "icit_id": susa_icit[0]["id"] if susa_icit else None,
                "m77_id": susa_m77[0]["id"] if susa_m77 else None,
                "icit_terminal": susa_icit[0]["seq"][-1] if susa_icit else None,
                "m77_terminal": susa_m77[0]["seq"][-1] if susa_m77 else None,
                "note": "Only 1 undamaged L>=2 foreign-syntax seal has dossier audit_status=='verified' (Susa Cylinder Seal); primary Gulf tests use audit_status=='verified' OR corpus_sequence_verified==True excluding tentative Laursen No. 10 & pseudo-script.",
            },
            "external_group_counts": {
                "icit_hyb_primary_gulf": len(icit_ext_primary_gulf),
                "icit_hyb_sens_a_incl_laursen10_unlinked": len(icit_ext_sens_a),
                "icit_hyb_sens_b_incl_pseudo_partial": len(icit_ext_sens_b),
                "icit_hyb_all_undam_l2_ext": len(icit_ext_all_undam_l2),
                "m77_primary_gulf": len(m77_ext_primary_gulf),
                "m77_sens_a_incl_unlinked": len(m77_ext_sens_a),
                "m77_sens_b_incl_partial": len(m77_ext_sens_b),
                "m77_all_undam_l2_ext": len(m77_ext_all_undam_l2),
            },
        },
        "part_4a_openers": part4a,
        "part_4b_terminals_and_gulf_replacements": part4b,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # --- Build concise, strictly verified Markdown report ---
    md_lines = [
        "# Experiment 4: Functional Anatomy of Openers & Dropped Finals in Gulf Seals",
        "",
        f"**Parameters:** `seed = {SEED}`, `n_perm = {N_PERM}`, BH-FDR `q <= {FDR_ALPHA}`, frequency-matched control pools (`K_4A = {K_MATCH_4A}`, `K_4B = {K_MATCH_4B}`) with size-matched occurrence downsampling.",
        "",
        "## 1. Corpus & Provenance Summary",
        f"- **Domestic Undamaged Complete (`L >= 2` / `L >= 1`):** `Raw ICIT` = **{report['corpus_summary']['icit_domestic_l_ge_2']}** (`{report['corpus_summary']['icit_domestic_l_ge_1']}`), `Canonical HYB` = **{report['corpus_summary']['hyb_domestic_l_ge_2']}** (`{report['corpus_summary']['hyb_domestic_l_ge_1']}`), `Raw M77` = **{report['corpus_summary']['m77_domestic_l_ge_2']}** (`{report['corpus_summary']['m77_domestic_l_ge_1']}`).",
        f"- **Strict `audit_status == 'verified'` Only:** `n = {len(susa_icit)}` (`Susa Cylinder Seal`: `{susa_icit[0]['id']}` / `{susa_m77[0]['id']}`, terminals `{susa_icit[0]['seq'][-1]}` / `{susa_m77[0]['seq'][-1]}`).",
        f"- **Primary Gulf/Round/Susa (`audit_status == 'verified'` or `corpus_sequence_verified == True`, undamaged `L >= 2`, excl. tentative `Laursen No. 10` & `pseudo_script`):** `ICIT/HYB` `n = {len(icit_ext_primary_gulf)}`, `M77` `n = {len(m77_ext_primary_gulf)}`.",
        f"- **Sensitivity A (incl. `Laursen No. 10` + unlinked undamaged `SEAL:C`/`98xx-99xx`):** `ICIT/HYB` `n = {len(icit_ext_sens_a)}`, `M77` `n = {len(m77_ext_sens_a)}`.",
        f"- **Sensitivity B (also incl. `pseudo_script` & partial damaged stretches / `3889.1`):** `ICIT/HYB` `n = {len(icit_ext_sens_b)}`, `M77` `n = {len(m77_ext_sens_b)}`.",
        "",
        "## 2. Part 4A: Functional Anatomy of Openers",
    ]

    for inv_key in ("raw_icit", "canonical_hyb", "raw_m77"):
        inv = part4a[inv_key]
        has_meta = inv["has_site_and_artifact_metadata"]
        md_lines.append("")
        md_lines.append(f"### 2A. {inv['inventory']} (Domestic `L >= 2`: `n = {inv['domestic_l_ge_2_sequences']}`, `freq >= 5` signs = `{inv['domestic_signs_freq_ge_5']}`)")
        if has_meta:
            md_lines.append("| Target | `freq` | `init_sh` (`p`, `q`) | `init_rate` | `fin_sh` | `H_right` (`p`, `q`) [uniqR] | `H_left` (`p`, `q`) [uniqL] | `JSD_art` (`p`, `q`) | `JSD_site` (`p`, `q`) |")
            md_lines.append("| :--- | ---: | :--- | ---: | ---: | :--- | :--- | :--- | :--- |")
        else:
            md_lines.append("| Target | `freq` | `init_sh` (`p`, `q`) | `init_rate` | `fin_sh` | `H_right` (`p`, `q`) [uniqR] | `H_left` (`p`, `q`) [uniqL] |")
            md_lines.append("| :--- | ---: | :--- | ---: | ---: | :--- | :--- |")

        for t in inv["targets"]:
            if not t["tested"]:
                dm = t.get("domestic_metrics", {})
                f_str = str(t["domestic_l2_freq"])
                if has_meta:
                    md_lines.append(f"| `{t['target_id']}` | {f_str} | — (`freq < 5`) | {dm.get('initial_rate', 0):.4f} | {dm.get('final_share', 0):.3f} | — | — | — | — |")
                else:
                    md_lines.append(f"| `{t['target_id']}` | {f_str} | — (`freq < 5`) | {dm.get('initial_rate', 0):.4f} | {dm.get('final_share', 0):.3f} | — | — |")
                continue
            dm = t["domestic_metrics"]
            pr = t["perm_vs_freq_matched_controls"]
            is_pool = len(t["tokens"]) > 1

            def fmt_p(m_name: str) -> tuple[float, float]:
                d = pr[m_name]
                p = d["pooled_p_value"] if is_pool else d["p_value"]
                return p, d["q_bh"]

            pi, qi = fmt_p("initial_share")
            pr_v, qr_v = fmt_p("H_right_bits")
            pl, ql = fmt_p("H_left_bits")
            row = (
                f"| `{t['target_id']}` | {t['domestic_l2_freq']} | "
                f"{dm['initial_share']:.3f} (`{pi:.4f}`, `{qi:.4f}`) | {dm['initial_rate']:.4f} | {dm['final_share']:.3f} | "
                f"{dm['H_right_bits']:.3f} (`{pr_v:.4f}`, `{qr_v:.4f}`) [{dm['unique_right_neighbors']}] | "
                f"{dm['H_left_bits']:.3f} (`{pl:.4f}`, `{ql:.4f}`) [{dm['unique_left_neighbors']}] |"
            )
            if has_meta:
                pa, qa = fmt_p("jsd_artifact_bits")
                ps, qs = fmt_p("jsd_site_bits")
                row += f" {dm['jsd_artifact_bits']:.4f} (`{pa:.4f}`, `{qa:.4f}`) | {dm['jsd_site_bits']:.4f} (`{ps:.4f}`, `{qs:.4f}`) |"
            md_lines.append(row)

        # Domestic vs Gulf/Near East initial rate subtable (show targets with >0 external hits or key targets)
        md_lines.append("")
        md_lines.append(f"#### Domestic vs Gulf/Near East Initial Rate ({inv['inventory']})")
        md_lines.append("| Target | Dom Init (`n`) | Primary Gulf (`n`) | Fisher `p` (`q`) | Perm `p` (`q`) | Sens A Gulf (`n`) | Fisher `p` (`q`) | All Ext `L>=2` (`n`) | Fisher `p` (`q`) |")
        md_lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for t in inv["targets"]:
            if not t["tested"]:
                continue
            ec = t["domestic_vs_external_initial_rate"]
            g1_k = "primary_gulf_round_susa"
            g2_k = "sensitivity_a_incl_laursen10_unlinked" if inv_key != "raw_m77" else "sensitivity_a_incl_unlinked_98_99"
            g3_k = "all_undamaged_l2_external"
            g1, g2, g3 = ec[g1_k], ec[g2_k], ec[g3_k]
            md_lines.append(
                f"| `{t['target_id']}` | {g1['domestic_init_hits']}/{g1['domestic_n']} ({100*g1['domestic_init_rate']:.2f}%) | "
                f"{g1['foreign_init_hits']}/{g1['foreign_n']} ({100*g1['foreign_init_rate']:.1f}%) | "
                f"{g1['fisher_p_greater']:.4f} ({g1['q_bh_fisher']:.4f}) | {g1['perm_p_greater']:.4f} ({g1['q_bh_perm']:.4f}) | "
                f"{g2['foreign_init_hits']}/{g2['foreign_n']} ({100*g2['foreign_init_rate']:.1f}%) | "
                f"{g2['fisher_p_greater']:.4f} ({g2['q_bh_fisher']:.4f}) | "
                f"{g3['foreign_init_hits']}/{g3['foreign_n']} ({100*g3['foreign_init_rate']:.1f}%) | "
                f"{g3['fisher_p_greater']:.4f} ({g3['q_bh_fisher']:.4f}) |"
            )

    md_lines.append("")
    md_lines.append("## 3. Part 4B: Top-5 Domestic Terminal Signs & Gulf Terminal Replacements")

    for inv_key in ("raw_icit", "canonical_hyb", "raw_m77"):
        inv4b = part4b[inv_key]
        has_meta = inv_key != "raw_m77"
        md_lines.append("")
        md_lines.append(f"### 3A. Top-5 Domestic Terminals vs Non-Terminal Controls (`{inv4b['inventory']}`)")
        if has_meta:
            md_lines.append("| Sign | `freq` | `fin_sh` (`p`, `q`) | `H_pos` (`p`, `q`) | `H_left` (`p`, `q`) | `uniq_stems` (`p`, `q`) | `maj_sites` | `JSD_site` (`p`, `q`) |")
            md_lines.append("| :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |")
        else:
            md_lines.append("| Sign | `freq` | `fin_sh` (`p`, `q`) | `H_pos` (`p`, `q`) | `H_left` (`p`, `q`) | `uniq_stems` (`p`, `q`) |")
            md_lines.append("| :--- | ---: | :--- | :--- | :--- | :--- |")

        for row in inv4b["individual_top5_tests"]:
            m = row["metrics"]
            pr = row["perm_vs_non_terminal_controls"]
            line = (
                f"| `{row['sign']}` | {row['domestic_l2_freq']} | "
                f"{m['final_share']:.3f} (`{pr['final_share']['p_value']:.4f}`, `{pr['final_share']['q_bh']:.4f}`) | "
                f"{m['H_pos_bits']:.3f} (`{pr['H_pos_bits']['p_value']:.4f}`, `{pr['H_pos_bits']['q_bh']:.4f}`) | "
                f"{m['H_left_bits']:.3f} (`{pr['H_left_bits']['p_value']:.4f}`, `{pr['H_left_bits']['q_bh']:.4f}`) | "
                f"{m['unique_left_non_start']} (`{pr['unique_left_non_start']['p_value']:.4f}`, `{pr['unique_left_non_start']['q_bh']:.4f}`) |"
            )
            if has_meta:
                line += (
                    f" {m['n_major_sites_ge1']}/6 | "
                    f"{m['jsd_site_bits']:.4f} (`{pr['jsd_site_bits']['p_value']:.4f}`, `{pr['jsd_site_bits']['q_bh']:.4f}`) |"
                )
            md_lines.append(line)

        pt = inv4b["pooled_top5_test"]
        pm = pt["pooled_metrics"]
        pp = pt["perm_vs_non_terminal_controls"]
        pline = (
            f"| **Pooled Top-5** | {pm['freq']} | "
            f"{pm['final_share']:.3f} (`{pp['final_share']['pooled_p_value']:.4f}`, `{pp['final_share']['pooled_q_bh']:.4f}`) | "
            f"{pm['H_pos_bits']:.3f} (`{pp['H_pos_bits']['pooled_p_value']:.4f}`, `{pp['H_pos_bits']['pooled_q_bh']:.4f}`) | "
            f"{pm['H_left_bits']:.3f} (`{pp['H_left_bits']['pooled_p_value']:.4f}`, `{pp['H_left_bits']['pooled_q_bh']:.4f}`) | "
            f"{pm['unique_left_non_start']} (`{pp['unique_left_non_start']['pooled_p_value']:.4f}`, `{pp['unique_left_non_start']['pooled_q_bh']:.4f}`) |"
        )
        if has_meta:
            pline += (
                f" {pm['n_major_sites_ge1']}/6 | "
                f"{pm['jsd_site_bits']:.4f} (`{pp['jsd_site_bits']['pooled_p_value']:.4f}`, `{pp['jsd_site_bits']['pooled_q_bh']:.4f}`) |"
            )
        md_lines.append(pline)

        # Gulf terminal retention & H_final
        md_lines.append("")
        md_lines.append(f"#### Gulf Terminal Retention & Final-Position Entropy (`{inv4b['inventory']}`)")
        md_lines.append("| Seal Group (`n`) | Top-5 Ret (`obs` vs `null`) | `p_less` (`q_BH`) | Jar Ret (`obs` vs `null`) | `p_less` (`q_BH`) | `H_final` (`obs` vs `null`) | `p_two_sided` |")
        md_lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for g_key, g_res in inv4b["gulf_terminal_retention_and_replacements"].items():
            t5 = g_res["top5_terminal_retention"]
            jr = g_res["jar_terminal_retention"]
            hf = g_res["final_position_entropy_bits"]
            qt_s = f"`{t5['q_bh']:.4f}`" if "q_bh" in t5 else "—"
            qj_s = f"`{jr['q_bh']:.4f}`" if "q_bh" in jr else "—"
            md_lines.append(
                f"| `{g_key}` (`n={g_res['n_seals']}`) | "
                f"{t5['count']}/{g_res['n_seals']} ({t5['foreign_rate']:.3f} vs {t5['len_matched_null_mean']:.3f}) | `{t5['p_perm_less']:.4f}` ({qt_s}) | "
                f"{jr['count']}/{g_res['n_seals']} ({jr['foreign_rate']:.3f} vs {jr['len_matched_null_mean']:.3f}) | `{jr['p_perm_less']:.4f}` ({qj_s}) | "
                f"{hf['foreign_H_final']:.3f} vs {hf['size_and_len_matched_null_mean']:.3f} | `{hf['p_perm_two_sided']:.4f}` |"
            )

        # Exact terminal replacement signs (Sensitivity A contains Primary + Sens A seals tagged by tier)
        sens_a_key = "sensitivity_a_incl_laursen10_unlinked" if inv_key != "raw_m77" else "sensitivity_a_incl_unlinked_98_99"
        repl_list = inv4b["gulf_terminal_retention_and_replacements"][sens_a_key]["terminal_replacements"]
        md_lines.append("")
        md_lines.append(f"#### Exact Gulf Terminal Signs & Domestic Positional Profiles (`{inv4b['inventory']}`)")
        md_lines.append("| Seal ID | Dossier Ref | Tier | Terminal Sign | Concordance | Dom `L>=1` (`L>=2`) | `init%` | `med%` | `fin%` | `solo%` |")
        md_lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for rr in repl_list:
            dref = rr["dossier_ref"] or "Unlinked"
            tier_short = "Primary" if rr["tier"] == "primary_verified_or_corp_seq" else rr["tier"].replace("sensitivity_", "Sens:")
            i_s = f"{rr['domestic_initial_pct']:.1f}%" if rr["domestic_initial_pct"] is not None else "—"
            m_s = f"{rr['domestic_medial_pct']:.1f}%" if rr["domestic_medial_pct"] is not None else "—"
            f_s = f"{rr['domestic_final_pct']:.1f}%" if rr["domestic_final_pct"] is not None else "—"
            s_s = f"{rr['domestic_solo_pct']:.1f}%" if rr["domestic_solo_pct"] is not None else "—"
            top5_tag = " [TOP5]" if rr["is_top5_domestic_terminal"] else ""
            md_lines.append(
                f"| `{rr['seal_id']}` | {dref} | `{tier_short}` | `{rr['terminal_sign']}`{top5_tag} | `{rr['concordance_ref']}` | "
                f"{rr['domestic_l1_freq']} ({rr['domestic_l2_freq']}) | {i_s} | {m_s} | {f_s} | {s_s} |"
            )

    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
