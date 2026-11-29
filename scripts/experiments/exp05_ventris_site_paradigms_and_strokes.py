"""Experiment 5: Ventris Site-Paradigm Grid & Stroke-Height Function Dissection.

Mandatory Protocol (per GEMINI.md):
- Zero prose decipherment, zero phonetic readings, etymologies, or translations.
- Strict sign-system prefix isolation (ICIT:, HYB:, M77:, Parpola:).
- Dual-inventory execution on Raw ICIT and Canonical Hybrid (HYB) for Parts 5A & 5B,
  and triple-inventory execution (Raw ICIT, HYB, Raw M77) for Part 5C.
- Fixed seed = 20261130, n_perm = 2,000 Monte Carlo permutations, Benjamini-Hochberg FDR (q <= 0.01).
- Mandatory SEAL:S-only artifact-class confound control in Part 5A.
- Honest reporting of NULL / FALSIFIED outcomes whenever tests fail q <= 0.01.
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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
SIGNLIST_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
OUT_JSON = ROOT / "reports" / "exp05_ventris_site_paradigms_and_strokes.json"
OUT_MD = ROOT / "reports" / "exp05_ventris_site_paradigms_and_strokes.md"

SEED = 20261130
N_PERM = 2000
Q_FDR = 0.01
OR_THRESHOLD = 2.0
MIN_FREQ = 5

MAJOR_SITES = [
    "Mohenjo-daro",
    "Harappa",
    "Lothal",
    "Kalibangan",
    "Chanhu-daro",
    "Dholavira",
]

EXTERNAL_ICIT_SITES = {
    "Failaka", "Qala'at al-Bahrain", "Saar", "Karzakan", "Janabiyah",
    "Dilmun", "Hajar", "Ra's al-Junayz", "Salut", "Kalba",
    "Kish", "Nippur", "Tell Umma", "Tello", "Girsu", "Ur", "Susa",
    "Luristan", "Tepe Yahya", "Murda Sang",
    "Altyn Depe", "Gonur Depe", "Shortughai", "Unknown",
}

ARTIFACT_BUCKETS = [
    "SEAL:S",
    "TAB:I",
    "TAB:B",
    "TAB:C",
    "POT:T:g",
    "TAG*",
    "SEAL:R",
    "Other",
]

POSITION_SLOTS = ["solo", "initial", "medial", "final"]


def map_artifact_bucket(raw_type: str) -> str:
    """Map ICIT object type string to the 8 canonical artifact classes."""
    if raw_type in ("SEAL:S", "TAB:I", "TAB:B", "TAB:C", "POT:T:g", "SEAL:R"):
        return raw_type
    if raw_type.startswith("TAG"):
        return "TAG*"
    return "Other"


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


def shannon_entropy_bits(counts: list[int] | collections.Counter) -> float:
    """Compute Shannon entropy in bits from a vector or Counter of counts."""
    vals = list(counts.values()) if isinstance(counts, collections.Counter) else list(counts)
    total = sum(v for v in vals if v > 0)
    if total <= 0:
        return 0.0
    h = 0.0
    for v in vals:
        if v > 0:
            p = v / total
            h -= p * math.log2(p)
    return float(h)


def contingency_g_and_chi2(table: np.ndarray) -> tuple[float, float]:
    """Compute log-likelihood G-statistic and Pearson chi-square on a 2xK integer table."""
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    total = float(table.sum())
    if total <= 0:
        return 0.0, 0.0
    expected = (row_sums @ col_sums) / total
    mask = expected > 0
    obs_nz = table[mask]
    exp_nz = expected[mask]
    chi2 = float(np.sum(((obs_nz - exp_nz) ** 2) / exp_nz))
    pos = obs_nz > 0
    g_stat = float(2.0 * np.sum(obs_nz[pos] * np.log(obs_nz[pos] / exp_nz[pos])))
    return g_stat, chi2


def resolve_m77_concordance(
    sign_id: str,
    signlist: dict[str, Any],
) -> dict[str, Any]:
    """Resolve unambiguous and candidate M77 IDs for an ICIT or HYB sign."""
    icit_to_m77_unamb = signlist["icit_to_m77_unambiguous"]
    icit_to_m77_cands = signlist["icit_to_m77_candidates"]
    hyb_to_icit = signlist["hyb_to_icit"]
    icit_to_hyb = signlist["icit_to_hyb"]

    if sign_id.startswith("ICIT:"):
        icit_members = [sign_id]
        hyb_id = icit_to_hyb.get(sign_id, f"HYB:{sign_id.split(':')[1]}")
    elif sign_id.startswith("HYB:"):
        hyb_id = sign_id
        icit_members = sorted(hyb_to_icit.get(sign_id, [f"ICIT:{sign_id.split(':')[1]}"]))
    else:
        return {"icit_members": [], "hyb_id": None, "m77_unambiguous": None, "m77_candidates": [], "m77_display": None}

    cands = sorted({m for ic in icit_members for m in icit_to_m77_cands.get(ic, [])})
    unambs = sorted({icit_to_m77_unamb[ic] for ic in icit_members if ic in icit_to_m77_unamb})
    m77_unamb = unambs[0] if len(unambs) == 1 and len(cands) <= 1 else None
    if m77_unamb:
        display = m77_unamb
    elif cands:
        display = "/".join(cands[:3]) + ("..." if len(cands) > 3 else "")
    else:
        display = None
    return {
        "icit_members": icit_members,
        "hyb_id": hyb_id,
        "m77_unambiguous": m77_unamb,
        "m77_candidates": cands,
        "m77_display": display,
    }


def load_corpora(signlist: dict[str, Any]) -> dict[str, Any]:
    """Load undamaged domestic ICIT, HYB, and M77 datasets with full provenance counts."""
    icit_to_hyb: dict[str, str] = signlist["icit_to_hyb"]
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)

    icit_records: list[dict[str, Any]] = []
    hyb_records: list[dict[str, Any]] = []
    excluded_counts = collections.Counter()

    for _, row in icit_df.iterrows():
        site = row["site"]
        region = row["region"]
        if site in EXTERNAL_ICIT_SITES or region == "Other":
            excluded_counts["external_or_unknown_site"] += 1
            continue
        txt = row["text"]
        if row["complete"] != "Y":
            excluded_counts["incomplete_not_Y"] += 1
            continue
        if "/" in txt or re.search(r"000|999|\[|\]", txt):
            excluded_counts["damaged_or_multiline_markers"] += 1
            continue
        # Reverse visual L->R digits to reading order
        digits = list(reversed(re.findall(r"\d+", txt)))
        if not digits:
            excluded_counts["empty_text"] += 1
            continue
        icit_seq = [f"ICIT:{d.zfill(3)}" for d in digits]
        hyb_seq = [icit_to_hyb.get(tok, f"HYB:{tok.split(':')[1]}") for tok in icit_seq]
        rec_meta = {
            "id": row["id"],
            "site": site,
            "region": region,
            "type": row["type"],
            "bucket": map_artifact_bucket(row["type"]),
        }
        icit_records.append({**rec_meta, "seq": icit_seq})
        hyb_records.append({**rec_meta, "seq": hyb_seq})

    # M77 corpus: non-external (exclude 98xx/99xx), undamaged primary vs split-on-MSg0 sensitivity
    m77_df = pd.read_csv(RAW_M77, dtype=str, keep_default_na=False)
    m77_undam_seqs: list[list[str]] = []
    m77_split_seqs: list[list[str]] = []
    m77_excl = collections.Counter()

    for _, row in m77_df.iterrows():
        if re.match(r"^(98|99)\d+", row["inscription_id"]):
            m77_excl["external_98xx_99xx"] += 1
            continue
        if row["damaged"] == "True":
            m77_excl["damaged_flag"] += 1
            continue
        raw_toks = row["sign_sequence"].split()
        if not raw_toks:
            m77_excl["empty"] += 1
            continue
        if "MSg0" not in raw_toks:
            m77_undam_seqs.append([f"M77:{t[3:].zfill(3)}" for t in raw_toks])
        else:
            m77_excl["contains_MSg0"] += 1
        # Split on MSg0 sensitivity segments
        cur: list[str] = []
        for t in raw_toks:
            if t == "MSg0":
                if cur:
                    m77_split_seqs.append(cur)
                    cur = []
            else:
                cur.append(f"M77:{t[3:].zfill(3)}")
        if cur:
            m77_split_seqs.append(cur)

    return {
        "icit_records": icit_records,
        "hyb_records": hyb_records,
        "icit_excluded": dict(excluded_counts),
        "m77_undam_seqs": m77_undam_seqs,
        "m77_split_seqs": m77_split_seqs,
        "m77_excluded": dict(m77_excl),
    }


def get_top5_domestic_terminals(records: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Return the top-5 domestic terminal signs across all undamaged domestic segments."""
    term_counts = collections.Counter(r["seq"][-1] for r in records if r["seq"])
    return term_counts.most_common(5)


def run_site_enrichment_matrix(
    records_6sites: list[dict[str, Any]],
    candidate_items: list[str | tuple[str, str]],
    item_kind: str,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> list[dict[str, Any]]:
    """Run Fisher exact + 2,000 site-label permutations + BH-FDR across 6 major sites."""
    if not records_6sites or not candidate_items:
        return []

    n_texts = len(records_6sites)
    site_to_idx = {s: i for i, s in enumerate(MAJOR_SITES)}
    site_vec = np.array([site_to_idx[r["site"]] for r in records_6sites], dtype=np.int32)
    site_totals = np.bincount(site_vec, minlength=len(MAJOR_SITES))

    item_to_col = {item: j for j, item in enumerate(candidate_items)}
    n_items = len(candidate_items)
    doc_mat = np.zeros((n_texts, n_items), dtype=np.float32)
    token_freq = collections.Counter()

    for row_i, rec in enumerate(records_6sites):
        seq = rec["seq"]
        if item_kind == "stem":
            present = set()
            for tok in seq:
                if tok in item_to_col:
                    token_freq[tok] += 1
                    present.add(tok)
            for tok in present:
                doc_mat[row_i, item_to_col[tok]] = 1.0
        else:
            present = set()
            for a, b in zip(seq, seq[1:]):
                bg = (a, b)
                if bg in item_to_col:
                    token_freq[bg] += 1
                    present.add(bg)
            for bg in present:
                doc_mat[row_i, item_to_col[bg]] = 1.0

    # Observed counts matrix: shape (6, n_items)
    site_one_hot = np.zeros((n_texts, len(MAJOR_SITES)), dtype=np.float32)
    site_one_hot[np.arange(n_texts), site_vec] = 1.0
    obs_a = (site_one_hot.T @ doc_mat).astype(np.int32)  # (6, n_items)
    doc_totals = doc_mat.sum(axis=0).astype(np.int32)

    # Monte Carlo site-label permutations across texts at the 6 sites
    exceed_counts = np.zeros((len(MAJOR_SITES), n_items), dtype=np.int32)
    for _ in range(n_perm):
        perm_idx = rng.permutation(n_texts)
        perm_counts = (site_one_hot[perm_idx].T @ doc_mat).astype(np.int32)
        exceed_counts += (perm_counts >= obs_a)

    p_perm_mat = (1.0 + exceed_counts) / (n_perm + 1.0)

    rows: list[dict[str, Any]] = []
    for j, item in enumerate(candidate_items):
        df_item = int(doc_totals[j])
        if df_item == 0:
            continue
        tf_item = int(token_freq[item])
        for s_i, site_name in enumerate(MAJOR_SITES):
            a = int(obs_a[s_i, j])
            if a == 0:
                continue
            b = int(site_totals[s_i] - a)
            c = int(df_item - a)
            d = int((n_texts - site_totals[s_i]) - c)
            or_raw_val, p_fisher = fisher_exact([[a, b], [c, d]], alternative="greater")
            is_inf = math.isinf(or_raw_val)
            or_haldane = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
            p_perm = float(p_perm_mat[s_i, j])
            rows.append({
                "site": site_name,
                "item": item if item_kind == "stem" else f"{item[0]} -> {item[1]}",
                "item_key": item,
                "site_doc_count": a,
                "site_total_texts": int(site_totals[s_i]),
                "rest_doc_count": c,
                "rest_total_texts": int(n_texts - site_totals[s_i]),
                "token_freq_6sites": tf_item,
                "doc_freq_6sites": df_item,
                "odds_ratio_raw": None if is_inf else round(float(or_raw_val), 4),
                "is_site_exclusive": bool(is_inf),
                "odds_ratio_haldane": round(float(or_haldane), 4),
                "p_fisher": float(p_fisher),
                "p_perm": round(p_perm, 6),
            })

    if not rows:
        return []

    q_perm = benjamini_hochberg([r["p_perm"] for r in rows])
    q_fisher = benjamini_hochberg([r["p_fisher"] for r in rows])
    for i, r in enumerate(rows):
        r["q_bh_perm"] = round(q_perm[i], 6)
        r["q_bh_fisher"] = float(q_fisher[i])
        or_ok = r["is_site_exclusive"] or (r["odds_ratio_raw"] is not None and r["odds_ratio_raw"] >= OR_THRESHOLD)
        r["is_enriched"] = bool((q_perm[i] <= Q_FDR) and or_ok)
        r["is_enriched_fisher_q01"] = bool((q_fisher[i] <= Q_FDR) and or_ok)

    rows.sort(key=lambda r: (not r["is_enriched"], r["q_bh_perm"], r["p_fisher"], -r["odds_ratio_haldane"]))
    return rows


def run_part_5a(
    records: list[dict[str, Any]],
    inv_name: str,
    signlist: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Part 5A site enrichment (all undamaged vs SEAL:S-only control) for one inventory."""
    top5_list = get_top5_domestic_terminals(records)
    top5_set = {k for k, _ in top5_list}

    tok_freq_all = collections.Counter(tok for r in records for tok in r["seq"])
    bg_freq_all = collections.Counter(
        (a, b) for r in records for a, b in zip(r["seq"], r["seq"][1:])
    )

    cand_stems = sorted(k for k, v in tok_freq_all.items() if v >= MIN_FREQ and k not in top5_set)
    cand_bigrams = sorted(k for k, v in bg_freq_all.items() if v >= MIN_FREQ)

    records_6 = [r for r in records if r["site"] in MAJOR_SITES]
    records_6_seal = [r for r in records_6 if r["type"] == "SEAL:S"]

    # Primary: All undamaged domestic segments at the 6 major sites
    stem_rows_all = run_site_enrichment_matrix(records_6, cand_stems, "stem", rng)
    bg_rows_all = run_site_enrichment_matrix(records_6, cand_bigrams, "bigram", rng)

    # SEAL:S-only sensitivity check (candidates with freq >= 5 within SEAL:S at the 6 sites)
    seal_tok_freq = collections.Counter(tok for r in records_6_seal for tok in r["seq"])
    seal_bg_freq = collections.Counter(
        (a, b) for r in records_6_seal for a, b in zip(r["seq"], r["seq"][1:])
    )
    cand_stems_seal = sorted(k for k, v in seal_tok_freq.items() if v >= MIN_FREQ and k not in top5_set)
    cand_bigrams_seal = sorted(k for k, v in seal_bg_freq.items() if v >= MIN_FREQ)

    stem_rows_seal = run_site_enrichment_matrix(records_6_seal, cand_stems_seal, "stem", rng)
    bg_rows_seal = run_site_enrichment_matrix(records_6_seal, cand_bigrams_seal, "bigram", rng)

    seal_stem_lookup = {(r["site"], r["item"]): r for r in stem_rows_seal}
    seal_bg_lookup = {(r["site"], r["item"]): r for r in bg_rows_seal}

    # Artifact breakdown & SEAL:S survival tracking for every enriched stem in ALL
    enriched_stems_all = [r for r in stem_rows_all if r["is_enriched"]]
    for r in enriched_stems_all:
        stem = r["item"]
        r["domestic_total_freq"] = int(tok_freq_all[stem])
        r["concordance"] = resolve_m77_concordance(stem, signlist)
        # Artifact class distribution at enriched site vs rest of 6 sites
        art_at_site = collections.Counter()
        art_rest = collections.Counter()
        for rec in records_6:
            if stem in rec["seq"]:
                if rec["site"] == r["site"]:
                    art_at_site[rec["bucket"]] += 1
                else:
                    art_rest[rec["bucket"]] += 1
        r["artifact_buckets_at_enriched_site"] = {b: int(art_at_site[b]) for b in ARTIFACT_BUCKETS if art_at_site[b] > 0}
        r["artifact_buckets_rest_6sites"] = {b: int(art_rest[b]) for b in ARTIFACT_BUCKETS if art_rest[b] > 0}

        sr = seal_stem_lookup.get((r["site"], stem))
        if sr is not None:
            r["seal_s_check"] = {
                "tested_in_seal_s_ge5": True,
                "site_doc_count": sr["site_doc_count"],
                "rest_doc_count": sr["rest_doc_count"],
                "odds_ratio_raw": sr["odds_ratio_raw"],
                "odds_ratio_haldane": sr["odds_ratio_haldane"],
                "p_fisher": sr["p_fisher"],
                "p_perm": sr["p_perm"],
                "q_bh_perm": sr["q_bh_perm"],
                "survives_seal_s_only": sr["is_enriched"],
            }
        else:
            # Compute raw SEAL:S counts even when SEAL:S freq < 5
            a_s = sum(1 for rec in records_6_seal if rec["site"] == r["site"] and stem in rec["seq"])
            b_s = sum(1 for rec in records_6_seal if rec["site"] == r["site"] and stem not in rec["seq"])
            c_s = sum(1 for rec in records_6_seal if rec["site"] != r["site"] and stem in rec["seq"])
            d_s = sum(1 for rec in records_6_seal if rec["site"] != r["site"] and stem not in rec["seq"])
            or_s, p_s = fisher_exact([[a_s, b_s], [c_s, d_s]], alternative="greater")
            r["seal_s_check"] = {
                "tested_in_seal_s_ge5": False,
                "seal_s_token_freq": int(seal_tok_freq[stem]),
                "site_doc_count": int(a_s),
                "rest_doc_count": int(c_s),
                "odds_ratio_raw": None if (math.isinf(or_s) or math.isnan(or_s)) else round(float(or_s), 4),
                "p_fisher": float(p_s),
                "survives_seal_s_only": False,
            }

    enriched_bgs_all = [r for r in bg_rows_all if r["is_enriched"]]
    for r in enriched_bgs_all:
        sr = seal_bg_lookup.get((r["site"], r["item"]))
        r["survives_seal_s_only"] = bool(sr["is_enriched"]) if sr else False
        r["seal_s_q_bh_perm"] = sr["q_bh_perm"] if sr else None
        r["seal_s_site_doc_count"] = sr["site_doc_count"] if sr else 0
        r["seal_s_rest_doc_count"] = sr["rest_doc_count"] if sr else 0

    enriched_stems_seal = [r for r in stem_rows_seal if r["is_enriched"]]
    enriched_bgs_seal = [r for r in bg_rows_seal if r["is_enriched"]]

    # Clean up unserializable tuple keys before returning
    for lst in (stem_rows_all, bg_rows_all, stem_rows_seal, bg_rows_seal):
        for r in lst:
            r.pop("item_key", None)

    site_counts_all = {s: sum(1 for r in records_6 if r["site"] == s) for s in MAJOR_SITES}
    site_counts_seal = {s: sum(1 for r in records_6_seal if r["site"] == s) for s in MAJOR_SITES}

    by_site_summary = {}
    for s in MAJOR_SITES:
        st_s = [r for r in enriched_stems_all if r["site"] == s]
        bg_s = [r for r in enriched_bgs_all if r["site"] == s]
        by_site_summary[s] = {
            "n_texts_all": site_counts_all[s],
            "n_texts_seal_s": site_counts_seal[s],
            "n_enriched_stems_all": len(st_s),
            "n_enriched_stems_surviving_seal_s": sum(1 for r in st_s if r["seal_s_check"]["survives_seal_s_only"]),
            "n_enriched_bigrams_all": len(bg_s),
            "n_enriched_bigrams_surviving_seal_s": sum(1 for r in bg_s if r["survives_seal_s_only"]),
        }

    return {
        "inventory": inv_name,
        "top5_domestic_terminals": [{"sign": k, "terminal_count": int(v)} for k, v in top5_list],
        "n_domestic_all_undamaged": len(records),
        "n_6sites_all_undamaged": len(records_6),
        "n_6sites_seal_s_only": len(records_6_seal),
        "n_candidate_stems_all": len(cand_stems),
        "n_candidate_bigrams_all": len(cand_bigrams),
        "n_candidate_stems_seal_s": len(cand_stems_seal),
        "n_candidate_bigrams_seal_s": len(cand_bigrams_seal),
        "n_stem_tests_all": len(stem_rows_all),
        "n_bigram_tests_all": len(bg_rows_all),
        "n_stem_tests_seal_s": len(stem_rows_seal),
        "n_bigram_tests_seal_s": len(bg_rows_seal),
        "by_site_summary": by_site_summary,
        "enriched_stems_all": enriched_stems_all,
        "enriched_bigrams_all": enriched_bgs_all,
        "enriched_stems_seal_s_only": enriched_stems_seal,
        "enriched_bigrams_seal_s_only": enriched_bgs_seal,
        "top_non_significant_seal_s_stems": [r for r in stem_rows_seal if not r["is_enriched"]][:15],
    }


def compute_stem_paradigm_stats(
    stem: str,
    records: list[dict[str, Any]],
    top5_signs: list[str],
) -> dict[str, Any]:
    """Compute attachment matrix row, suffix rate, breadth, and entropies for a stem."""
    top5_set = set(top5_signs)
    right_counts = collections.Counter()
    total_occ = 0
    for rec in records:
        seq = rec["seq"]
        for i, tok in enumerate(seq):
            if tok == stem:
                total_occ += 1
                nxt = seq[i + 1] if i + 1 < len(seq) else "<END>"
                right_counts[nxt] += 1

    top5_counts = {suf: int(right_counts[suf]) for suf in top5_signs}
    end_count = int(right_counts["<END>"])
    top5_sum = sum(top5_counts.values())
    other_sign_count = total_occ - top5_sum - end_count

    suffix_attachment_rate = (top5_sum / total_occ) if total_occ > 0 else 0.0
    bare_end_rate = (end_count / total_occ) if total_occ > 0 else 0.0
    paradigm_breadth = sum(1 for suf in top5_signs if top5_counts[suf] > 0)

    top5_only_h = shannon_entropy_bits(list(top5_counts.values()))
    top5_plus_end_h = shannon_entropy_bits(list(top5_counts.values()) + [end_count])
    right_all_h = shannon_entropy_bits(right_counts)

    return {
        "stem": stem,
        "total_occurrences": int(total_occ),
        "top5_counts": top5_counts,
        "top5_total_attached": int(top5_sum),
        "end_count": int(end_count),
        "other_sign_count": int(other_sign_count),
        "suffix_attachment_rate": round(float(suffix_attachment_rate), 6),
        "bare_end_rate": round(float(bare_end_rate), 6),
        "paradigm_breadth": int(paradigm_breadth),
        "top5_suffix_entropy_bits": round(float(top5_only_h), 6),
        "top5_plus_end_entropy_bits": round(float(top5_plus_end_h), 6),
        "right_neighbor_entropy_all_bits": round(float(right_all_h), 6),
    }


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def assign_log2_freq_bin(freq: int) -> int:
    """Assign log2-frequency bin index for frequency-matched control stratification."""
    if freq < 10:
        return 0
    if freq < 20:
        return 1
    if freq < 40:
        return 2
    if freq < 80:
        return 3
    if freq < 160:
        return 4
    return 5


def run_part_5b(
    records: list[dict[str, Any]],
    part5a_res: dict[str, Any],
    inv_name: str,
    signlist: dict[str, Any],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run Part 5B Ventris site-paradigm grid test and sheet03 export."""
    top5_signs = [x["sign"] for x in part5a_res["top5_domestic_terminals"]]
    top5_set = set(top5_signs)

    tok_freq_all = collections.Counter(tok for r in records for tok in r["seq"])
    cand_stems = sorted(k for k, v in tok_freq_all.items() if v >= MIN_FREQ and k not in top5_set)

    enriched_rows = part5a_res["enriched_stems_all"]
    enriched_by_stem: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in enriched_rows:
        enriched_by_stem[r["item"]].append(r)

    enriched_stem_ids = sorted(enriched_by_stem.keys())
    enriched_set = set(enriched_stem_ids)
    control_stem_ids = [s for s in cand_stems if s not in enriched_set]

    # Precompute paradigm stats for all candidate stems
    stem_stats = {s: compute_stem_paradigm_stats(s, records, top5_signs) for s in cand_stems}

    # Build stratified bins on log2(total_occurrences), merging adjacent sparse bins if needed
    raw_bins_t: dict[int, list[str]] = collections.defaultdict(list)
    raw_bins_c: dict[int, list[str]] = collections.defaultdict(list)
    for s in enriched_stem_ids:
        raw_bins_t[assign_log2_freq_bin(stem_stats[s]["total_occurrences"])].append(s)
    for s in control_stem_ids:
        raw_bins_c[assign_log2_freq_bin(stem_stats[s]["total_occurrences"])].append(s)

    # Merge bins greedily if any target bin lacks controls
    active_strata: list[tuple[str, list[str], list[str]]] = []
    pending_t: list[str] = []
    pending_c: list[str] = []
    pending_labels: list[int] = []
    for b in range(6):
        pending_t.extend(raw_bins_t[b])
        pending_c.extend(raw_bins_c[b])
        pending_labels.append(b)
        if pending_t and pending_c:
            active_strata.append((f"bin_{pending_labels[0]}_{pending_labels[-1]}", list(pending_t), list(pending_c)))
            pending_t.clear()
            pending_c.clear()
            pending_labels.clear()
    if pending_t and active_strata:
        lbl, prev_t, prev_c = active_strata[-1]
        active_strata[-1] = (f"{lbl}_merged", prev_t + pending_t, prev_c + pending_c)

    # Stratified frequency-matched Monte Carlo permutation test across metrics
    metrics = [
        ("suffix_attachment_rate", "two-sided"),
        ("paradigm_breadth", "two-sided"),
        ("top5_suffix_entropy_bits", "two-sided"),
        ("top5_plus_end_entropy_bits", "two-sided"),
        ("right_neighbor_entropy_all_bits", "two-sided"),
        ("bare_end_rate", "two-sided"),
    ]

    strata_arrays: list[tuple[int, np.ndarray]] = []
    # Map metric -> list of (m_t, pooled_vals)
    target_all_ids = [s for _, t_ids, _ in active_strata for s in t_ids]
    ctrl_all_ids = [s for _, _, c_ids in active_strata for s in c_ids]
    n_target = len(target_all_ids)
    n_ctrl = len(ctrl_all_ids)

    metric_results: dict[str, dict[str, Any]] = {}
    p_vals_for_fdr: list[float] = []
    metric_keys_for_fdr: list[str] = []

    for metric_name, _alt in metrics:
        obs_t_vals = np.array([stem_stats[s][metric_name] for s in target_all_ids], dtype=float)
        obs_c_vals = np.array([stem_stats[s][metric_name] for s in ctrl_all_ids], dtype=float)
        obs_t_mean = float(obs_t_vals.mean())
        obs_c_mean = float(obs_c_vals.mean())
        obs_diff = obs_t_mean - obs_c_mean

        strata_metric = []
        total_sum = 0.0
        for _, t_ids, c_ids in active_strata:
            pooled = np.array([stem_stats[s][metric_name] for s in (t_ids + c_ids)], dtype=float)
            strata_metric.append((len(t_ids), pooled))
            total_sum += float(pooled.sum())

        perm_diffs = np.empty(n_perm, dtype=float)
        ext_two = 0
        ext_greater = 0
        ext_less = 0
        for p_i in range(n_perm):
            t_sum = 0.0
            for m_b, pooled in strata_metric:
                chosen = rng.choice(len(pooled), size=m_b, replace=False)
                t_sum += float(pooled[chosen].sum())
            c_sum = total_sum - t_sum
            diff = (t_sum / n_target) - (c_sum / n_ctrl)
            perm_diffs[p_i] = diff
            if abs(diff) >= abs(obs_diff) - 1e-12:
                ext_two += 1
            if diff >= obs_diff - 1e-12:
                ext_greater += 1
            if diff <= obs_diff + 1e-12:
                ext_less += 1

        p_two = float((1 + ext_two) / (n_perm + 1))
        p_greater = float((1 + ext_greater) / (n_perm + 1))
        p_less = float((1 + ext_less) / (n_perm + 1))
        metric_results[metric_name] = {
            "n_enriched_stems": n_target,
            "n_control_stems": n_ctrl,
            "enriched_mean": round(obs_t_mean, 4),
            "control_mean": round(obs_c_mean, 4),
            "diff_enriched_minus_control": round(obs_diff, 4),
            "perm_null_mean": round(float(perm_diffs.mean()), 4),
            "perm_null_sd": round(float(perm_diffs.std()), 4),
            "p_two_sided": round(p_two, 6),
            "p_greater": round(p_greater, 6),
            "p_less": round(p_less, 6),
        }
        p_vals_for_fdr.append(p_two)
        metric_keys_for_fdr.append(metric_name)

    q_fdr = benjamini_hochberg(p_vals_for_fdr)
    for idx, m_key in enumerate(metric_keys_for_fdr):
        metric_results[m_key]["q_bh"] = round(q_fdr[idx], 6)
        metric_results[m_key]["significant_q01"] = bool(q_fdr[idx] <= Q_FDR)

    # Cross-site suffix overlap across enriched sites
    site_stem_map: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in enriched_rows:
        site_stem_map[r["site"]].append(r)

    site_agg_vectors: dict[str, np.ndarray] = {}
    site_attested_sets: dict[str, set[str]] = {}
    for s in MAJOR_SITES:
        rows_s = site_stem_map.get(s, [])
        if not rows_s:
            continue
        vec = np.zeros(len(top5_signs), dtype=float)
        for r in rows_s:
            st = stem_stats[r["item"]]
            for j, suf in enumerate(top5_signs):
                vec[j] += st["top5_counts"][suf]
        site_agg_vectors[s] = vec
        site_attested_sets[s] = {suf for j, suf in enumerate(top5_signs) if vec[j] > 0}

    cross_site_pairs = []
    active_sites = list(site_agg_vectors.keys())
    for i in range(len(active_sites)):
        for j in range(i + 1, len(active_sites)):
            s1, s2 = active_sites[i], active_sites[j]
            u = site_attested_sets[s1] | site_attested_sets[s2]
            inter = site_attested_sets[s1] & site_attested_sets[s2]
            jacc = (len(inter) / len(u)) if u else 0.0
            cos = cosine_sim(site_agg_vectors[s1], site_agg_vectors[s2])
            cross_site_pairs.append({
                "site_a": s1,
                "site_b": s2,
                "jaccard_attested_top5": round(jacc, 4),
                "cosine_top5_profile": round(cos, 4),
                "shared_suffixes": sorted(inter),
            })

    # Stem-level cross-site vs within-site cosine similarity permutation test (vectorized)
    stem_site_pairs = [(r["item"], r["site"]) for r in enriched_rows]
    n_enr = len(stem_site_pairs)
    stem_vecs = np.array(
        [[stem_stats[st]["top5_counts"][suf] for suf in top5_signs] for st, _ in stem_site_pairs],
        dtype=float,
    )
    norms = np.linalg.norm(stem_vecs, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    norm_vecs = stem_vecs / norms
    cos_mat = norm_vecs @ norm_vecs.T

    st_names = np.array([sp[0] for sp in stem_site_pairs])
    site_names_arr = np.array([sp[1] for sp in stem_site_pairs])
    triu_mask = np.triu(np.ones((n_enr, n_enr), dtype=bool), k=1)
    diff_stem_mask = triu_mask & (st_names[:, None] != st_names[None, :])

    within_mask = diff_stem_mask & (site_names_arr[:, None] == site_names_arr[None, :])
    between_mask = diff_stem_mask & (site_names_arr[:, None] != site_names_arr[None, :])
    mean_within_cos = float(cos_mat[within_mask].mean()) if within_mask.any() else 0.0
    mean_between_cos = float(cos_mat[between_mask].mean()) if between_mask.any() else 0.0
    obs_cos_diff = mean_between_cos - mean_within_cos

    ext_cos = 0
    if diff_stem_mask.any():
        for _ in range(n_perm):
            perm_sites = rng.permutation(site_names_arr)
            same_s = perm_sites[:, None] == perm_sites[None, :]
            wm = diff_stem_mask & same_s
            bm = diff_stem_mask & (~same_s)
            d_perm = (float(cos_mat[bm].mean()) if bm.any() else 0.0) - (float(cos_mat[wm].mean()) if wm.any() else 0.0)
            if abs(d_perm) >= abs(obs_cos_diff) - 1e-12:
                ext_cos += 1
    p_cross_vs_within = float((1 + ext_cos) / (n_perm + 1))

    # Build enriched stem matrix rows and sheet03 export (top stems per major site)
    enriched_matrix_rows = []
    for r in enriched_rows:
        st = stem_stats[r["item"]]
        enriched_matrix_rows.append({
            "site": r["site"],
            "stem_id": r["item"],
            "concordance": r["concordance"],
            "site_doc_count": r["site_doc_count"],
            "rest_doc_count": r["rest_doc_count"],
            "odds_ratio_raw": r["odds_ratio_raw"],
            "odds_ratio_haldane": r["odds_ratio_haldane"],
            "q_bh_perm": r["q_bh_perm"],
            "survives_seal_s_only": r["seal_s_check"]["survives_seal_s_only"],
            **st,
        })

    sheet03_by_site = {}
    for s in MAJOR_SITES:
        s_rows = [row for row in enriched_matrix_rows if row["site"] == s]
        s_rows_sorted = sorted(s_rows, key=lambda x: (x["q_bh_perm"], -x["odds_ratio_haldane"]))
        sheet03_by_site[s] = s_rows_sorted[:10]

    return {
        "inventory": inv_name,
        "top5_suffix_signs": top5_signs,
        "top5_suffix_concordances": {suf: resolve_m77_concordance(suf, signlist) for suf in top5_signs},
        "frequency_matching_strata": [
            {"stratum": lbl, "n_enriched": len(t_ids), "n_controls": len(c_ids)}
            for lbl, t_ids, c_ids in active_strata
        ],
        "paradigm_vs_control_tests": metric_results,
        "cross_site_suffix_overlap": {
            "site_aggregated_top5_counts": {
                s: {suf: int(site_agg_vectors[s][j]) for j, suf in enumerate(top5_signs)}
                for s in active_sites
            },
            "pairwise_site_similarity": cross_site_pairs,
            "stem_level_mean_within_site_cosine": round(mean_within_cos, 4),
            "stem_level_mean_between_site_cosine": round(mean_between_cos, 4),
            "stem_level_between_minus_within_cosine": round(obs_cos_diff, 4),
            "p_perm_between_vs_within_two_sided": round(p_cross_vs_within, 6),
        },
        "enriched_stem_matrix": enriched_matrix_rows,
        "sheet03_top_site_paradigms": sheet03_by_site,
    }


def extract_stroke_tokens(
    seqs: list[list[str]],
    partial_set: set[str],
    full_set: set[str],
    meta_list: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract every stroke-numeral token occurrence with positional, neighbor, and co-occurrence attributes."""
    tokens: list[dict[str, Any]] = []
    for seg_idx, seq in enumerate(seqs):
        L = len(seq)
        # Precompute positions of stroke tokens in this segment
        stroke_pos = []
        for idx, tok in enumerate(seq):
            if tok in partial_set:
                stroke_pos.append((idx, "partial"))
            elif tok in full_set:
                stroke_pos.append((idx, "full"))
        if not stroke_pos:
            continue

        bucket = meta_list[seg_idx]["bucket"] if meta_list is not None else None
        for idx, grp in stroke_pos:
            tok = seq[idx]
            slot = "solo" if L == 1 else ("initial" if idx == 0 else ("final" if idx == L - 1 else "medial"))
            left_tok = seq[idx - 1] if idx > 0 else "<START>"
            right_tok = seq[idx + 1] if idx + 1 < L else "<END>"

            other_strokes = [(j, g) for j, g in stroke_pos if j != idx]
            within_any = len(other_strokes) > 0
            within_partial = any(g == "partial" for _, g in other_strokes)
            within_full = any(g == "full" for _, g in other_strokes)

            adj_left_grp = "partial" if left_tok in partial_set else ("full" if left_tok in full_set else None)
            adj_right_grp = "partial" if right_tok in partial_set else ("full" if right_tok in full_set else None)

            tokens.append({
                "seg_idx": seg_idx,
                "pos": idx,
                "sign": tok,
                "group": grp,
                "slot": slot,
                "left": left_tok,
                "right": right_tok,
                "bucket": bucket,
                "within_any": within_any,
                "within_partial": within_partial,
                "within_full": within_full,
                "adj_left_grp": adj_left_grp,
                "adj_right_grp": adj_right_grp,
            })
    return tokens


def run_part_5c_inventory(
    inv_name: str,
    seqs: list[list[str]],
    partial_signs: list[str],
    full_signs: list[str],
    rng: np.random.Generator,
    meta_list: list[dict[str, Any]] | None = None,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run Part 5C stroke-height dissection on one inventory (ICIT, HYB, or M77)."""
    partial_set = set(partial_signs)
    full_set = set(full_signs)
    tokens = extract_stroke_tokens(seqs, partial_set, full_set, meta_list)
    n_tok = len(tokens)
    obs_is_partial = np.array([t["group"] == "partial" for t in tokens], dtype=bool)
    n_part = int(obs_is_partial.sum())
    n_full = n_tok - n_part

    # 1. Artifact classes (when meta_list with ICIT object types is available)
    artifact_res = None
    if meta_list is not None:
        bucket_to_idx = {b: i for i, b in enumerate(ARTIFACT_BUCKETS)}
        tok_buckets = np.array([bucket_to_idx[t["bucket"]] for t in tokens], dtype=np.int32)
        obs_art_table = np.zeros((2, len(ARTIFACT_BUCKETS)), dtype=np.int64)
        for bi, is_p in zip(tok_buckets, obs_is_partial):
            obs_art_table[0 if is_p else 1, bi] += 1
        obs_g, obs_chi2 = contingency_g_and_chi2(obs_art_table)

        ext_g = 0
        ext_chi2 = 0
        for _ in range(n_perm):
            perm_p = rng.permutation(obs_is_partial)
            p_counts = np.bincount(tok_buckets[perm_p], minlength=len(ARTIFACT_BUCKETS))
            f_counts = np.bincount(tok_buckets[~perm_p], minlength=len(ARTIFACT_BUCKETS))
            ptab = np.vstack([p_counts, f_counts])
            g_p, c_p = contingency_g_and_chi2(ptab)
            if g_p >= obs_g - 1e-12:
                ext_g += 1
            if c_p >= obs_chi2 - 1e-12:
                ext_chi2 += 1

        per_bucket_rows = []
        p_b_list = []
        for bi, b_name in enumerate(ARTIFACT_BUCKETS):
            cp = int(obs_art_table[0, bi])
            cf = int(obs_art_table[1, bi])
            _, p_f = fisher_exact([[cp, n_part - cp], [cf, n_full - cf]], alternative="two-sided")
            p_b_list.append(float(p_f))
            per_bucket_rows.append({
                "artifact_class": b_name,
                "partial_count": cp,
                "partial_share": round(cp / n_part, 4) if n_part else 0.0,
                "full_count": cf,
                "full_share": round(cf / n_full, 4) if n_full else 0.0,
                "diff_partial_minus_full": round((cp / n_part) - (cf / n_full), 4),
                "p_fisher_two_sided": float(p_f),
            })
        q_b_list = benjamini_hochberg(p_b_list)
        for i, row in enumerate(per_bucket_rows):
            row["q_bh"] = round(q_b_list[i], 6)
            row["significant_q01"] = bool(q_b_list[i] <= Q_FDR)

        artifact_res = {
            "g_stat": round(obs_g, 4),
            "chi2_stat": round(obs_chi2, 4),
            "p_perm_g": round((1 + ext_g) / (n_perm + 1), 6),
            "p_perm_chi2": round((1 + ext_chi2) / (n_perm + 1), 6),
            "per_class": per_bucket_rows,
        }

    # 2. Stroke co-occurrence (within-segment and adjacent bigrams, same-height vs cross-height; vectorized)
    tok_seg_ids = np.array([t["seg_idx"] for t in tokens], dtype=np.int32)
    n_segs_total = int(tok_seg_ids.max()) + 1 if n_tok > 0 else 0

    pos_lookup = {(t["seg_idx"], t["pos"]): ti for ti, t in enumerate(tokens)}
    left_adj_arr = np.array([pos_lookup.get((t["seg_idx"], t["pos"] - 1), -1) for t in tokens], dtype=np.int32)
    right_adj_arr = np.array([pos_lookup.get((t["seg_idx"], t["pos"] + 1), -1) for t in tokens], dtype=np.int32)
    has_left = left_adj_arr >= 0
    has_right = right_adj_arr >= 0
    left_valid = left_adj_arr[has_left]
    right_valid = right_adj_arr[has_right]

    seg_to_tok_indices: dict[int, list[int]] = collections.defaultdict(list)
    for ti, t in enumerate(tokens):
        seg_to_tok_indices[t["seg_idx"]].append(ti)

    within_u_list: list[int] = []
    within_v_list: list[int] = []
    for idxs in seg_to_tok_indices.values():
        m_s = len(idxs)
        for a_i in range(m_s):
            for b_i in range(a_i + 1, m_s):
                within_u_list.append(idxs[a_i])
                within_v_list.append(idxs[b_i])
    within_u = np.array(within_u_list, dtype=np.int32)
    within_v = np.array(within_v_list, dtype=np.int32)

    adj_u = np.where(has_right)[0].astype(np.int32)
    adj_v = right_adj_arr[has_right]
    n_within_pairs = len(within_u)
    n_adj_pairs = len(adj_u)

    def compute_cooc_metrics(is_p: np.ndarray) -> dict[str, float]:
        is_f = ~is_p
        seg_p = np.bincount(tok_seg_ids, weights=is_p, minlength=n_segs_total).astype(np.int32)
        seg_f = np.bincount(tok_seg_ids, weights=is_f, minlength=n_segs_total).astype(np.int32)
        other_p = seg_p[tok_seg_ids] - is_p.astype(np.int32)
        other_f = seg_f[tok_seg_ids] - is_f.astype(np.int32)

        has_any = (other_p + other_f) > 0
        has_same = np.where(is_p, other_p > 0, other_f > 0)
        has_cross = np.where(is_p, other_f > 0, other_p > 0)

        left_is_p = np.zeros(n_tok, dtype=bool)
        left_is_p[has_left] = is_p[left_valid]
        right_is_p = np.zeros(n_tok, dtype=bool)
        right_is_p[has_right] = is_p[right_valid]

        adj_any = has_left | has_right
        adj_same = (has_left & (left_is_p == is_p)) | (has_right & (right_is_p == is_p))
        adj_cross = (has_left & (left_is_p != is_p)) | (has_right & (right_is_p != is_p))

        r_any = has_right
        r_same = has_right & (right_is_p == is_p)
        r_cross = has_right & (right_is_p != is_p)

        within_same_pair_frac = float(np.mean(is_p[within_u] == is_p[within_v])) if n_within_pairs > 0 else 0.0
        adj_same_pair_frac = float(np.mean(is_p[adj_u] == is_p[adj_v])) if n_adj_pairs > 0 else 0.0

        return {
            "within_seg_any_stroke_partial": float(np.sum(has_any & is_p)) / n_part,
            "within_seg_any_stroke_full": float(np.sum(has_any & is_f)) / n_full,
            "within_seg_same_height_partial": float(np.sum(has_same & is_p)) / n_part,
            "within_seg_same_height_full": float(np.sum(has_same & is_f)) / n_full,
            "within_seg_cross_height_partial": float(np.sum(has_cross & is_p)) / n_part,
            "within_seg_cross_height_full": float(np.sum(has_cross & is_f)) / n_full,
            "adj_either_any_stroke_partial": float(np.sum(adj_any & is_p)) / n_part,
            "adj_either_any_stroke_full": float(np.sum(adj_any & is_f)) / n_full,
            "adj_either_same_height_partial": float(np.sum(adj_same & is_p)) / n_part,
            "adj_either_same_height_full": float(np.sum(adj_same & is_f)) / n_full,
            "adj_either_cross_height_partial": float(np.sum(adj_cross & is_p)) / n_part,
            "adj_either_cross_height_full": float(np.sum(adj_cross & is_f)) / n_full,
            "adj_right_any_stroke_partial": float(np.sum(r_any & is_p)) / n_part,
            "adj_right_any_stroke_full": float(np.sum(r_any & is_f)) / n_full,
            "adj_right_same_height_partial": float(np.sum(r_same & is_p)) / n_part,
            "adj_right_same_height_full": float(np.sum(r_same & is_f)) / n_full,
            "adj_right_cross_height_partial": float(np.sum(r_cross & is_p)) / n_part,
            "adj_right_cross_height_full": float(np.sum(r_cross & is_f)) / n_full,
            "overall_within_pair_same_height_frac": within_same_pair_frac,
            "overall_adj_pair_same_height_frac": adj_same_pair_frac,
        }

    obs_cooc = compute_cooc_metrics(obs_is_partial)

    # 3. Positional shares & left/right neighbor entropy
    slot_to_idx = {s: i for i, s in enumerate(POSITION_SLOTS)}
    tok_slots = np.array([slot_to_idx[t["slot"]] for t in tokens], dtype=np.int32)
    obs_slot_table = np.zeros((2, len(POSITION_SLOTS)), dtype=np.int64)
    for si, is_p in zip(tok_slots, obs_is_partial):
        obs_slot_table[0 if is_p else 1, si] += 1
    obs_slot_g, obs_slot_chi2 = contingency_g_and_chi2(obs_slot_table)

    # Encode left & right neighbors as integer IDs for fast permutation entropy
    left_vocab = sorted({t["left"] for t in tokens})
    right_vocab = sorted({t["right"] for t in tokens})
    l_map = {w: i for i, w in enumerate(left_vocab)}
    r_map = {w: i for i, w in enumerate(right_vocab)}
    tok_left_ids = np.array([l_map[t["left"]] for t in tokens], dtype=np.int32)
    tok_right_ids = np.array([r_map[t["right"]] for t in tokens], dtype=np.int32)
    start_lid = l_map.get("<START>", -1)
    end_rid = r_map.get("<END>", -1)

    def entropy_from_ids(ids: np.ndarray, n_vocab: int, exclude_id: int = -1) -> float:
        if exclude_id >= 0:
            ids = ids[ids != exclude_id]
        if len(ids) == 0:
            return 0.0
        counts = np.bincount(ids, minlength=n_vocab)
        counts = counts[counts > 0]
        probs = counts / counts.sum()
        return float(-np.sum(probs * np.log2(probs)))

    obs_hl_all_p = entropy_from_ids(tok_left_ids[obs_is_partial], len(left_vocab))
    obs_hl_all_f = entropy_from_ids(tok_left_ids[~obs_is_partial], len(left_vocab))
    obs_hr_all_p = entropy_from_ids(tok_right_ids[obs_is_partial], len(right_vocab))
    obs_hr_all_f = entropy_from_ids(tok_right_ids[~obs_is_partial], len(right_vocab))

    obs_hl_sign_p = entropy_from_ids(tok_left_ids[obs_is_partial], len(left_vocab), start_lid)
    obs_hl_sign_f = entropy_from_ids(tok_left_ids[~obs_is_partial], len(left_vocab), start_lid)
    obs_hr_sign_p = entropy_from_ids(tok_right_ids[obs_is_partial], len(right_vocab), end_rid)
    obs_hr_sign_f = entropy_from_ids(tok_right_ids[~obs_is_partial], len(right_vocab), end_rid)

    # Combined n = 2,000 token-label permutations for co-occurrence, positional shares, and neighbor entropies
    cooc_diff_keys = [
        ("within_seg_any_stroke", "within_seg_any_stroke_partial", "within_seg_any_stroke_full"),
        ("within_seg_same_height", "within_seg_same_height_partial", "within_seg_same_height_full"),
        ("within_seg_cross_height", "within_seg_cross_height_partial", "within_seg_cross_height_full"),
        ("adj_either_any_stroke", "adj_either_any_stroke_partial", "adj_either_any_stroke_full"),
        ("adj_either_same_height", "adj_either_same_height_partial", "adj_either_same_height_full"),
        ("adj_either_cross_height", "adj_either_cross_height_partial", "adj_either_cross_height_full"),
        ("adj_right_any_stroke", "adj_right_any_stroke_partial", "adj_right_any_stroke_full"),
        ("adj_right_same_height", "adj_right_same_height_partial", "adj_right_same_height_full"),
        ("adj_right_cross_height", "adj_right_cross_height_partial", "adj_right_cross_height_full"),
    ]
    obs_cooc_diffs = {k: obs_cooc[kp] - obs_cooc[kf] for k, kp, kf in cooc_diff_keys}
    ext_cooc = collections.Counter()
    ext_assort_within = 0
    ext_assort_adj = 0
    perm_assort_within = np.empty(n_perm, dtype=float)
    perm_assort_adj = np.empty(n_perm, dtype=float)

    ext_slot_g = 0
    ext_slot_chi2 = 0
    obs_slot_diffs = np.array([(obs_slot_table[0, i] / n_part) - (obs_slot_table[1, i] / n_full) for i in range(4)])
    ext_slot_diffs = np.zeros(4, dtype=np.int32)

    obs_d_hl_all = obs_hl_all_p - obs_hl_all_f
    obs_d_hr_all = obs_hr_all_p - obs_hr_all_f
    obs_d_hl_sign = obs_hl_sign_p - obs_hl_sign_f
    obs_d_hr_sign = obs_hr_sign_p - obs_hr_sign_f
    ext_hl_all = ext_hr_all = ext_hl_sign = ext_hr_sign = 0

    for p_i in range(n_perm):
        perm_p = rng.permutation(obs_is_partial)

        # Co-occurrence
        pc = compute_cooc_metrics(perm_p)
        for k, kp, kf in cooc_diff_keys:
            d = pc[kp] - pc[kf]
            if abs(d) >= abs(obs_cooc_diffs[k]) - 1e-12:
                ext_cooc[k] += 1
        perm_assort_within[p_i] = pc["overall_within_pair_same_height_frac"]
        perm_assort_adj[p_i] = pc["overall_adj_pair_same_height_frac"]
        if pc["overall_within_pair_same_height_frac"] >= obs_cooc["overall_within_pair_same_height_frac"] - 1e-12:
            ext_assort_within += 1
        if pc["overall_adj_pair_same_height_frac"] >= obs_cooc["overall_adj_pair_same_height_frac"] - 1e-12:
            ext_assort_adj += 1

        # Positional shares
        p_slots = np.bincount(tok_slots[perm_p], minlength=4)
        f_slots = np.bincount(tok_slots[~perm_p], minlength=4)
        stab = np.vstack([p_slots, f_slots])
        gs, cs = contingency_g_and_chi2(stab)
        if gs >= obs_slot_g - 1e-12:
            ext_slot_g += 1
        if cs >= obs_slot_chi2 - 1e-12:
            ext_slot_chi2 += 1
        sd = (p_slots / n_part) - (f_slots / n_full)
        ext_slot_diffs += (np.abs(sd) >= np.abs(obs_slot_diffs) - 1e-12)

        # Neighbor entropies
        hl_p = entropy_from_ids(tok_left_ids[perm_p], len(left_vocab))
        hl_f = entropy_from_ids(tok_left_ids[~perm_p], len(left_vocab))
        hr_p = entropy_from_ids(tok_right_ids[perm_p], len(right_vocab))
        hr_f = entropy_from_ids(tok_right_ids[~perm_p], len(right_vocab))
        if abs((hl_p - hl_f)) >= abs(obs_d_hl_all) - 1e-12:
            ext_hl_all += 1
        if abs((hr_p - hr_f)) >= abs(obs_d_hr_all) - 1e-12:
            ext_hr_all += 1

        hls_p = entropy_from_ids(tok_left_ids[perm_p], len(left_vocab), start_lid)
        hls_f = entropy_from_ids(tok_left_ids[~perm_p], len(left_vocab), start_lid)
        hrs_p = entropy_from_ids(tok_right_ids[perm_p], len(right_vocab), end_rid)
        hrs_f = entropy_from_ids(tok_right_ids[~perm_p], len(right_vocab), end_rid)
        if abs((hls_p - hls_f)) >= abs(obs_d_hl_sign) - 1e-12:
            ext_hl_sign += 1
        if abs((hrs_p - hrs_f)) >= abs(obs_d_hr_sign) - 1e-12:
            ext_hr_sign += 1

    # Assemble co-occurrence table + BH-FDR
    cooc_rows = []
    cooc_pvals = []
    for k, kp, kf in cooc_diff_keys:
        p_val = (1 + ext_cooc[k]) / (n_perm + 1)
        cooc_pvals.append(p_val)
        cooc_rows.append({
            "metric": k,
            "partial_rate": round(obs_cooc[kp], 4),
            "full_rate": round(obs_cooc[kf], 4),
            "diff_partial_minus_full": round(obs_cooc_diffs[k], 4),
            "p_perm_two_sided": round(p_val, 6),
        })
    cooc_qvals = benjamini_hochberg(cooc_pvals)
    for i, r in enumerate(cooc_rows):
        r["q_bh"] = round(cooc_qvals[i], 6)
        r["significant_q01"] = bool(cooc_qvals[i] <= Q_FDR)

    # Positional slot rows + BH-FDR
    slot_rows = []
    slot_pvals = [(1 + int(ext_slot_diffs[i])) / (n_perm + 1) for i in range(4)]
    slot_qvals = benjamini_hochberg(slot_pvals)
    for i, s_name in enumerate(POSITION_SLOTS):
        cp = int(obs_slot_table[0, i])
        cf = int(obs_slot_table[1, i])
        slot_rows.append({
            "slot": s_name,
            "partial_count": cp,
            "partial_share": round(cp / n_part, 4),
            "full_count": cf,
            "full_share": round(cf / n_full, 4),
            "diff_partial_minus_full": round(float(obs_slot_diffs[i]), 4),
            "p_perm_two_sided": round(slot_pvals[i], 6),
            "q_bh": round(slot_qvals[i], 6),
            "significant_q01": bool(slot_qvals[i] <= Q_FDR),
        })

    # Entropy rows + BH-FDR across the 4 entropy tests
    ent_tests = [
        ("H(X_{t-1}|g)_incl_START", obs_hl_all_p, obs_hl_all_f, obs_d_hl_all, (1 + ext_hl_all) / (n_perm + 1)),
        ("H(X_{t+1}|g)_incl_END", obs_hr_all_p, obs_hr_all_f, obs_d_hr_all, (1 + ext_hr_all) / (n_perm + 1)),
        ("H(X_{t-1}|g)_signs_only", obs_hl_sign_p, obs_hl_sign_f, obs_d_hl_sign, (1 + ext_hl_sign) / (n_perm + 1)),
        ("H(X_{t+1}|g)_signs_only", obs_hr_sign_p, obs_hr_sign_f, obs_d_hr_sign, (1 + ext_hr_sign) / (n_perm + 1)),
    ]
    ent_qvals = benjamini_hochberg([x[4] for x in ent_tests])
    ent_rows = []
    for i, (name, vp, vf, diff, pval) in enumerate(ent_tests):
        ent_rows.append({
            "metric": name,
            "partial_bits": round(vp, 4),
            "full_bits": round(vf, 4),
            "diff_partial_minus_full_bits": round(diff, 4),
            "p_perm_two_sided": round(pval, 6),
            "q_bh": round(ent_qvals[i], 6),
            "significant_q01": bool(ent_qvals[i] <= Q_FDR),
        })

    # Per-sign neighbor export (for sheet_02_stroke_height_neighbors.png)
    per_sign_export = []
    all_target_signs = [(s, "partial") for s in partial_signs] + [(s, "full") for s in full_signs]
    for sign_id, grp in all_target_signs:
        s_toks = [t for t in tokens if t["sign"] == sign_id]
        left_all = collections.Counter(t["left"] for t in s_toks)
        right_all = collections.Counter(t["right"] for t in s_toks)
        left_signs = collections.Counter({k: v for k, v in left_all.items() if k != "<START>"})
        right_signs = collections.Counter({k: v for k, v in right_all.items() if k != "<END>"})
        slot_c = collections.Counter(t["slot"] for t in s_toks)
        per_sign_export.append({
            "sign_id": sign_id,
            "height_group": grp,
            "total_count": len(s_toks),
            "positional_counts": {sl: int(slot_c[sl]) for sl in POSITION_SLOTS},
            "start_left_count": int(left_all["<START>"]),
            "end_right_count": int(right_all["<END>"]),
            "h_left_incl_start_bits": round(shannon_entropy_bits(left_all), 4),
            "h_right_incl_end_bits": round(shannon_entropy_bits(right_all), 4),
            "top5_left_sign_neighbors": [{"sign": k, "count": int(v)} for k, v in left_signs.most_common(5)],
            "top5_right_sign_neighbors": [{"sign": k, "count": int(v)} for k, v in right_signs.most_common(5)],
            "top5_left_all_neighbors": [{"token": k, "count": int(v)} for k, v in left_all.most_common(5)],
            "top5_right_all_neighbors": [{"token": k, "count": int(v)} for k, v in right_all.most_common(5)],
        })

    return {
        "inventory": inv_name,
        "n_segments": len(seqs),
        "n_partial_tokens": n_part,
        "n_full_tokens": n_full,
        "partial_signs": partial_signs,
        "full_signs": full_signs,
        "artifact_class_test": artifact_res,
        "cooccurrence_test": {
            "n_within_stroke_pairs": n_within_pairs,
            "n_adjacent_stroke_pairs": n_adj_pairs,
            "group_rate_comparisons": cooc_rows,
            "height_assortativity": {
                "within_seg_same_height_pair_frac": round(obs_cooc["overall_within_pair_same_height_frac"], 4),
                "within_seg_perm_null_mean": round(float(perm_assort_within.mean()), 4),
                "p_perm_within_assortative_greater": round((1 + ext_assort_within) / (n_perm + 1), 6),
                "adj_same_height_pair_frac": round(obs_cooc["overall_adj_pair_same_height_frac"], 4),
                "adj_perm_null_mean": round(float(perm_assort_adj.mean()), 4),
                "p_perm_adj_assortative_greater": round((1 + ext_assort_adj) / (n_perm + 1), 6),
            },
        },
        "positional_and_entropy_test": {
            "positional_contingency_g": round(obs_slot_g, 4),
            "positional_contingency_chi2": round(obs_slot_chi2, 4),
            "p_perm_positional_g": round((1 + ext_slot_g) / (n_perm + 1), 6),
            "p_perm_positional_chi2": round((1 + ext_slot_chi2) / (n_perm + 1), 6),
            "positional_shares": slot_rows,
            "neighbor_branching_entropy": ent_rows,
        },
        "per_sign_neighbor_export": per_sign_export,
    }


def generate_markdown_report(res: dict[str, Any]) -> str:
    """Format strictly non-phonetic empirical findings into Markdown."""
    lines = [
        "# Experiment 5: Ventris Site-Paradigm Grid & Stroke-Height Function Dissection",
        "",
        f"- **Generated UTC:** `{res['metadata']['generated_utc']}`",
        f"- **Random Seed:** `{res['metadata']['seed']}` | **Permutations:** `n = {res['metadata']['n_perm']}` | **FDR Threshold:** `q_BH <= {res['metadata']['q_fdr']}` & `OR >= {res['metadata']['or_threshold']}`",
        f"- **Corpus Scope (Undamaged Domestic):** ICIT/HYB = `{res['metadata']['corpus_counts']['icit_undamaged_domestic']}` segments; M77 (undamaged, no `MSg0`) = `{res['metadata']['corpus_counts']['m77_undamaged_no_msg0']}` sequences (`split on MSg0` sensitivity = `{res['metadata']['corpus_counts']['m77_split_on_msg0']}` segments).",
        "",
        "---",
        "## Part 5A: Site-Enriched Stems & Bigrams (with `SEAL:S` Artifact-Class Control)",
        "",
    ]

    for inv_key, label in [("raw_icit", "Raw ICIT"), ("canonical_hybrid_hyb", "Canonical Hybrid (HYB)")]:
        p5a = res["part_5a"][inv_key]
        top5_str = ", ".join(f"`{x['sign']}` ({x['terminal_count']})" for x in p5a["top5_domestic_terminals"])
        n_surv_st = sum(1 for r in p5a["enriched_stems_all"] if r["seal_s_check"]["survives_seal_s_only"])
        n_surv_bg = sum(1 for r in p5a["enriched_bigrams_all"] if r["survives_seal_s_only"])
        lines.extend([
            f"### {label}",
            f"- **Top-5 Domestic Terminals (excluded from candidate stems):** {top5_str}",
            f"- **6 Major Sites Totals:** `{p5a['n_6sites_all_undamaged']}` undamaged segments (`SEAL:S`-only = `{p5a['n_6sites_seal_s_only']}`).",
            f"- **All-Artifacts Enriched (`q_BH <= 0.01`, `OR >= 2.0`):** `{len(p5a['enriched_stems_all'])}` stems (out of `{p5a['n_stem_tests_all']}` tests), `{len(p5a['enriched_bigrams_all'])}` bigrams (out of `{p5a['n_bigram_tests_all']}` tests).",
            f"- **`SEAL:S`-Only Artifact-Class Confound Control:** `{len(p5a['enriched_stems_seal_s_only'])}` stems and `{len(p5a['enriched_bigrams_seal_s_only'])}` bigrams enriched in `SEAL:S`-only (`{n_surv_st}`/`{len(p5a['enriched_stems_all'])}` all-artifact stems survive; `{n_surv_bg}`/`{len(p5a['enriched_bigrams_all'])}` bigrams survive).",
            "",
            "| Site | Texts (All) | Texts (`SEAL:S`) | Enriched Stems (All) | Survives `SEAL:S` | Enriched Bigrams (All) | Survives `SEAL:S` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for s in MAJOR_SITES:
            bs = p5a["by_site_summary"][s]
            lines.append(
                f"| {s} | {bs['n_texts_all']} | {bs['n_texts_seal_s']} | {bs['n_enriched_stems_all']} | {bs['n_enriched_stems_surviving_seal_s']} | {bs['n_enriched_bigrams_all']} | {bs['n_enriched_bigrams_surviving_seal_s']} |"
            )
        lines.append("")
        if p5a["enriched_stems_all"]:
            lines.extend([
                f"**Top Enriched Stems in {label} (All-Artifacts vs `SEAL:S`-Only Status):**",
                "",
                "| Site | Stem | M77 Conc. | Site/Rest (All) | OR (Haldane) | `q_BH` (All) | `SEAL:S` Site/Rest | `q_BH` (`SEAL:S`) | Survives `SEAL:S`? |",
                "|---|---|---|---:|---:|---:|---:|---:|---|",
            ])
            for r in p5a["enriched_stems_all"][:20]:
                sc = r["seal_s_check"]
                q_s = sc["q_bh_perm"] if sc.get("tested_in_seal_s_ge5") else f"n<5 ({sc.get('seal_s_token_freq', 0)})"
                m_disp = r["concordance"]["m77_display"] or "-"
                lines.append(
                    f"| {r['site']} | `{r['item']}` | `{m_disp}` | {r['site_doc_count']}/{r['rest_doc_count']} | {r['odds_ratio_haldane']} | {r['q_bh_perm']} | {sc['site_doc_count']}/{sc['rest_doc_count']} | {q_s} | {'YES' if sc['survives_seal_s_only'] else 'NO (confounded/NULL)'} |"
                )
            lines.append("")

    lines.extend([
        "---",
        "## Part 5B: Ventris Site-Paradigm Grid Test",
        "",
    ])
    for inv_key, label in [("raw_icit", "Raw ICIT"), ("canonical_hybrid_hyb", "Canonical Hybrid (HYB)")]:
        p5b = res["part_5b"][inv_key]
        lines.extend([
            f"### {label}",
            "| Metric | Enriched Mean | Freq-Matched Control Mean | Diff (Enr - Ctrl) | `p_perm` (2-sided) | `q_BH` | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for m_name, m_res in p5b["paradigm_vs_control_tests"].items():
            verdict = "SIGNIFICANT" if m_res["significant_q01"] else "NULL"
            lines.append(
                f"| `{m_name}` | {m_res['enriched_mean']} | {m_res['control_mean']} | {m_res['diff_enriched_minus_control']} | {m_res['p_perm'] if 'p_perm' in m_res else m_res['p_two_sided']} | {m_res['q_bh']} | {verdict} |"
            )
        cs = p5b["cross_site_suffix_overlap"]
        lines.extend([
            "",
            f"- **Cross-Site Suffix Overlap (Stem-level Cosine):** Within-site mean = `{cs['stem_level_mean_within_site_cosine']}`, Between-site mean = `{cs['stem_level_mean_between_site_cosine']}`, diff = `{cs['stem_level_between_minus_within_cosine']}`, `p_perm = {cs['p_perm_between_vs_within_two_sided']}`.",
            "",
        ])

    lines.extend([
        "---",
        "## Part 5C: Stroke-Height Function Dissection (`Parpola:121-124` Partial vs `Parpola:144-150` Full)",
        "",
    ])
    for inv_key, label in [
        ("raw_icit", "Raw ICIT"),
        ("canonical_hybrid_hyb", "Canonical Hybrid (HYB)"),
        ("raw_m77", "Raw M77 (Undamaged, no MSg0)"),
        ("raw_m77_split_msg0_sensitivity", "Raw M77 Sensitivity (Split on MSg0)"),
    ]:
        p5c = res["part_5c"][inv_key]
        lines.extend([
            f"### {label} (`n_partial={p5c['n_partial_tokens']}`, `n_full={p5c['n_full_tokens']}`)",
        ])
        if p5c["artifact_class_test"]:
            ac = p5c["artifact_class_test"]
            lines.append(
                f"- **Artifact Class Contingency (`2x8`):** `G = {ac['g_stat']}` (`p_perm = {ac['p_perm_g']}`), `chi2 = {ac['chi2_stat']}` (`p_perm = {ac['p_perm_chi2']}`)."
            )
            lines.append("")
            lines.append("| Artifact Class | Partial Share | Full Share | Diff | `q_BH` | Verdict |")
            lines.append("|---|---:|---:|---:|---:|---|")
            for row in ac["per_class"]:
                lines.append(
                    f"| `{row['artifact_class']}` | {row['partial_share']} ({row['partial_count']}) | {row['full_share']} ({row['full_count']}) | {row['diff_partial_minus_full']} | {row['q_bh']} | {'SIGNIFICANT' if row['significant_q01'] else 'NULL'} |"
                )
            lines.append("")

        co = p5c["cooccurrence_test"]
        ha = co["height_assortativity"]
        lines.extend([
            f"- **Height Assortativity:** Within-segment same-height pair fraction = `{ha['within_seg_same_height_pair_frac']}` (null `{ha['within_seg_perm_null_mean']}`, `p_perm = {ha['p_perm_within_assortative_greater']}`); Adjacent same-height pair fraction = `{ha['adj_same_height_pair_frac']}` (null `{ha['adj_perm_null_mean']}`, `p_perm = {ha['p_perm_adj_assortative_greater']}`).",
            "",
            "| Co-occurrence Metric | Partial Rate | Full Rate | Diff | `p_perm` | `q_BH` | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for row in co["group_rate_comparisons"]:
            lines.append(
                f"| `{row['metric']}` | {row['partial_rate']} | {row['full_rate']} | {row['diff_partial_minus_full']} | {row['p_perm_two_sided']} | {row['q_bh']} | {'SIGNIFICANT' if row['significant_q01'] else 'NULL'} |"
            )

        pe = p5c["positional_and_entropy_test"]
        lines.extend([
            "",
            f"- **Positional Distribution (`2x4`):** `G = {pe['positional_contingency_g']}` (`p_perm = {pe['p_perm_positional_g']}`), `chi2 = {pe['positional_contingency_chi2']}` (`p_perm = {pe['p_perm_positional_chi2']}`).",
            "",
            "| Slot / Entropy Metric | Partial | Full | Diff | `p_perm` | `q_BH` | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for row in pe["positional_shares"]:
            lines.append(
                f"| `slot:{row['slot']}` | {row['partial_share']} ({row['partial_count']}) | {row['full_share']} ({row['full_count']}) | {row['diff_partial_minus_full']} | {row['p_perm_two_sided']} | {row['q_bh']} | {'SIGNIFICANT' if row['significant_q01'] else 'NULL'} |"
            )
        for row in pe["neighbor_branching_entropy"]:
            lines.append(
                f"| `{row['metric']}` | {row['partial_bits']} bits | {row['full_bits']} bits | {row['diff_partial_minus_full_bits']} | {row['p_perm_two_sided']} | {row['q_bh']} | {'SIGNIFICANT' if row['significant_q01'] else 'NULL'} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    signlist = json.loads(SIGNLIST_PATH.read_text(encoding="utf-8"))
    corpora = load_corpora(signlist)
    rng = np.random.default_rng(SEED)

    # Part 5A (Raw ICIT & HYB)
    p5a_icit = run_part_5a(corpora["icit_records"], "Raw ICIT", signlist, rng)
    p5a_hyb = run_part_5a(corpora["hyb_records"], "Canonical Hybrid (HYB)", signlist, rng)

    # Part 5B (Raw ICIT & HYB)
    p5b_icit = run_part_5b(corpora["icit_records"], p5a_icit, "Raw ICIT", signlist, rng)
    p5b_hyb = run_part_5b(corpora["hyb_records"], p5a_hyb, "Canonical Hybrid (HYB)", signlist, rng)

    # Part 5C (Raw ICIT, HYB, Raw M77 undamaged + split-on-MSg0 sensitivity)
    ps = signlist["protected_splits"]
    p_icit = ps["stroke_numerals_partial"]["icit"]
    f_icit = ps["stroke_numerals_full"]["icit"]
    p_hyb = ps["stroke_numerals_partial"]["hyb"]
    f_hyb = ps["stroke_numerals_full"]["hyb"]
    p_m77 = ps["stroke_numerals_partial"]["m77"]
    f_m77 = ps["stroke_numerals_full"]["m77"]

    icit_seqs = [r["seq"] for r in corpora["icit_records"]]
    hyb_seqs = [r["seq"] for r in corpora["hyb_records"]]

    p5c_icit = run_part_5c_inventory("Raw ICIT", icit_seqs, p_icit, f_icit, rng, meta_list=corpora["icit_records"])
    p5c_hyb = run_part_5c_inventory("Canonical Hybrid (HYB)", hyb_seqs, p_hyb, f_hyb, rng, meta_list=corpora["hyb_records"])
    p5c_m77 = run_part_5c_inventory("Raw M77 (undamaged, no MSg0)", corpora["m77_undam_seqs"], p_m77, f_m77, rng)
    p5c_m77_split = run_part_5c_inventory("Raw M77 (split on MSg0 sensitivity)", corpora["m77_split_seqs"], p_m77, f_m77, rng)

    out = {
        "metadata": {
            "experiment": "exp05_ventris_site_paradigms_and_strokes",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "or_threshold": OR_THRESHOLD,
            "min_freq": MIN_FREQ,
            "major_sites": MAJOR_SITES,
            "corpus_counts": {
                "icit_undamaged_domestic": len(corpora["icit_records"]),
                "icit_excluded": corpora["icit_excluded"],
                "m77_undamaged_no_msg0": len(corpora["m77_undam_seqs"]),
                "m77_split_on_msg0": len(corpora["m77_split_seqs"]),
                "m77_excluded": corpora["m77_excluded"],
            },
        },
        "part_5a": {
            "raw_icit": p5a_icit,
            "canonical_hybrid_hyb": p5a_hyb,
        },
        "part_5b": {
            "raw_icit": p5b_icit,
            "canonical_hybrid_hyb": p5b_hyb,
        },
        "part_5c": {
            "raw_icit": p5c_icit,
            "canonical_hybrid_hyb": p5c_hyb,
            "raw_m77": p5c_m77,
            "raw_m77_split_msg0_sensitivity": p5c_m77_split,
        },
        "sheet03_export": {
            "description": "Top site-enriched stems per major site with M77 concordances and exact Top-5 domestic suffix attachment counts.",
            "raw_icit": {
                "top5_suffix_signs": p5b_icit["top5_suffix_signs"],
                "top5_suffix_concordances": p5b_icit["top5_suffix_concordances"],
                "by_site": p5b_icit["sheet03_top_site_paradigms"],
            },
            "canonical_hybrid_hyb": {
                "top5_suffix_signs": p5b_hyb["top5_suffix_signs"],
                "top5_suffix_concordances": p5b_hyb["top5_suffix_concordances"],
                "by_site": p5b_hyb["sheet03_top_site_paradigms"],
            },
        },
        "sheet02_export": {
            "description": "Exact top-5 left/right sign neighbors, boundary counts (<START>/<END>), positional counts, and entropies per individual stroke sign.",
            "raw_m77": p5c_m77["per_sign_neighbor_export"],
            "raw_m77_split_msg0_sensitivity": p5c_m77_split["per_sign_neighbor_export"],
            "raw_icit": p5c_icit["per_sign_neighbor_export"],
            "canonical_hybrid_hyb": p5c_hyb["per_sign_neighbor_export"],
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(generate_markdown_report(out), encoding="utf-8")

    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
