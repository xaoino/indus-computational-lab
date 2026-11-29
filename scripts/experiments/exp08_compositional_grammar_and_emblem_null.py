"""Experiment 8: Compositional Grammar & Emblem-Null Stress Tests on SEAL:S.

Mandatory Protocol (per GEMINI.md):
- Zero prose decipherment: zero phonetic readings, etymologies, or translations.
- Ignore `sanskrit` and `translation` columns in CSVs.
- Strict Sign-System Isolation: every sign token in code, JSON, and Markdown
  retains its explicit catalog prefix (`ICIT:`, `HYB:`, `M77:`, `Parpola:`).
- Fixed seed = 20261208, n_perm = 2000, Benjamini-Hochberg FDR (q_BH <= 0.01).
- Dual-Level Accounting: primary tests run on BOTH Full SEAL:S and Strict
  (type, site, seq) Deduplicated SEAL:S (with global seq dedup counts logged).
- Cross-Catalog M77:
  (a) M77_projected_SEAL_S: verified ICIT SEAL:S inscriptions where every sign
      maps via `icit_to_m77_unambiguous` to `M77:`.
  (b) M77_native_dedup_singleface_no328: native M77 corpus excluding
      `^(98|99)\\d+`, `damaged=="True"`, `MSg0`, multi-face IDs (not `.0`),
      and sequences containing `M77:328`, explicitly flagged as
      `object_type=unknown` sensitivity.
- Honest reporting of NULL / FALSIFIED or CONFOUNDED outcomes whenever a test
  fails `q_BH <= 0.01`.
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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import exp05_ventris_site_paradigms_and_strokes as exp05  # noqa: E402
import exp05c_dedup_audit as exp05c  # noqa: E402

SIGNLIST_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
OUT_JSON = ROOT / "reports" / "exp08_compositional_grammar_and_emblem_null.json"
OUT_MD = ROOT / "reports" / "exp08_compositional_grammar_and_emblem_null.md"

SEED = 20261208
N_PERM = 2000
Q_FDR = 0.01

FISH_ICIT_ALL = [
    f"ICIT:{x}" for x in [220, 222, 226, 231, 232, 233, 235, 236, 240, 241, 242, 940, 942, 943, 944]
]
FISH_M77_ALL = [f"M77:{x:03d}" for x in range(59, 73)]


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and verify no NaN/Inf values exist."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def z_score(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """Compute standardized effect size relative to null distribution."""
    arr = np.asarray(null_vals, dtype=np.float64)
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return 0.0
    return float((obs - float(np.mean(arr))) / sd)


def p_perm_ge(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """One-sided permutation p-value P(null >= obs) with +1 smoothing."""
    arr = np.asarray(null_vals, dtype=np.float64)
    exceed = int(np.sum(arr >= obs - 1e-12))
    return float((1 + exceed) / (len(arr) + 1))


def p_perm_le(obs: float, null_vals: np.ndarray | list[float]) -> float:
    """One-sided permutation p-value P(null <= obs) with +1 smoothing."""
    arr = np.asarray(null_vals, dtype=np.float64)
    exceed = int(np.sum(arr <= obs + 1e-12))
    return float((1 + exceed) / (len(arr) + 1))


def resolve_m77_conc_general(sign_id: str, signlist: dict[str, Any]) -> dict[str, Any]:
    """Resolve cross-catalog concordances for ICIT:, HYB:, or M77: sign tokens."""
    if sign_id.startswith("M77:"):
        icit_cands = sorted(
            ic for ic, cands in signlist["icit_to_m77_candidates"].items() if sign_id in cands
        )
        icit_unamb = sorted(
            ic for ic, u in signlist["icit_to_m77_unambiguous"].items() if u == sign_id
        )
        hyb_cands = sorted({signlist["icit_to_hyb"].get(ic, f"HYB:{ic.split(':')[1]}") for ic in icit_cands})
        return {
            "m77_id": sign_id,
            "icit_unambiguous_sources": icit_unamb,
            "icit_candidates": icit_cands,
            "hyb_candidates": hyb_cands,
        }
    return exp05.resolve_m77_concordance(sign_id, signlist)


def load_all_datasets(signlist: dict[str, Any]) -> dict[str, Any]:
    """Load ICIT, HYB, M77_projected_SEAL_S, and M77_native_singleface_no328 corpora."""
    corpora = exp05.load_corpora(signlist)
    icit_seal_full = [r for r in corpora["icit_records"] if r["type"] == "SEAL:S"]
    hyb_seal_full = [r for r in corpora["hyb_records"] if r["type"] == "SEAL:S"]

    icit_seal_ts = exp05c.deduplicate_icit_records(icit_seal_full, "type_site_seq")
    hyb_seal_ts = exp05c.deduplicate_icit_records(hyb_seal_full, "type_site_seq")
    icit_seal_glob = exp05c.deduplicate_icit_records(icit_seal_full, "type_seq")
    hyb_seal_glob = exp05c.deduplicate_icit_records(hyb_seal_full, "type_seq")

    u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
    m77_proj_full = [
        {**r, "seq": [u_map[t] for t in r["seq"]]}
        for r in icit_seal_full
        if all(t in u_map for t in r["seq"])
    ]
    m77_proj_ts_from_icit = [
        {**r, "seq": [u_map[t] for t in r["seq"]]}
        for r in icit_seal_ts
        if all(t in u_map for t in r["seq"])
    ]
    m77_proj_ts = exp05c.deduplicate_icit_records(m77_proj_ts_from_icit, "type_site_seq")
    m77_proj_glob = exp05c.deduplicate_icit_records(m77_proj_full, "type_seq")

    # Native M77 single-face (.0), domestic, undamaged, no MSg0, no M77:328
    m77_df = pd.read_csv(RAW_M77, dtype=str, keep_default_na=False)
    m77_excl = collections.Counter()
    m77_native_full_recs: list[dict[str, Any]] = []
    for _, row in m77_df.iterrows():
        ins_id = row["inscription_id"]
        if re.match(r"^(98|99)\d+", ins_id):
            m77_excl["external_98xx_99xx"] += 1
            continue
        if row["damaged"] == "True":
            m77_excl["damaged_true"] += 1
            continue
        if not ins_id.endswith(".0"):
            m77_excl["multi_face_or_multiline_id"] += 1
            continue
        raw_toks = row["sign_sequence"].split()
        if not raw_toks:
            m77_excl["empty"] += 1
            continue
        if "MSg0" in raw_toks:
            m77_excl["contains_MSg0"] += 1
            continue
        seq = [f"M77:{t[3:].zfill(3)}" for t in raw_toks]
        if "M77:328" in seq:
            m77_excl["contains_M77_328"] += 1
            continue
        m77_native_full_recs.append({
            "id": ins_id,
            "site": row["site"],
            "object_type": row["object_type"],
            "seq": seq,
        })
    m77_native_dedup_seqs = exp05c.deduplicate_seqs([r["seq"] for r in m77_native_full_recs])

    return {
        "counts_summary": {
            "icit_seal_s_full": len(icit_seal_full),
            "icit_seal_s_dedup_type_site_seq": len(icit_seal_ts),
            "icit_seal_s_dedup_global_seq": len(icit_seal_glob),
            "hyb_seal_s_full": len(hyb_seal_full),
            "hyb_seal_s_dedup_type_site_seq": len(hyb_seal_ts),
            "hyb_seal_s_dedup_global_seq": len(hyb_seal_glob),
            "m77_projected_seal_s_full": len(m77_proj_full),
            "m77_projected_seal_s_from_icit_ts_dedup": len(m77_proj_ts_from_icit),
            "m77_projected_seal_s_dedup_type_site_seq": len(m77_proj_ts),
            "m77_projected_seal_s_dedup_global_seq": len(m77_proj_glob),
            "m77_native_singleface_no328_full": len(m77_native_full_recs),
            "m77_native_singleface_no328_dedup": len(m77_native_dedup_seqs),
            "m77_native_excluded_counts": dict(m77_excl),
        },
        "icit_full": icit_seal_full,
        "icit_ts": icit_seal_ts,
        "hyb_full": hyb_seal_full,
        "hyb_ts": hyb_seal_ts,
        "m77_proj_full": m77_proj_full,
        "m77_proj_ts": m77_proj_ts,
        "m77_native_full_recs": m77_native_full_recs,
        "m77_native_dedup_seqs": m77_native_dedup_seqs,
    }


# ---------------------------------------------------------------------------
# Test 8A: Harris Successor/Predecessor Variety + PMI Block Segmentation
# ---------------------------------------------------------------------------

def _fit_boundary_model_int(seqs_int: list[list[int]]) -> dict[str, Any]:
    """Compute integer-encoded SV, PV, conditional entropies, and bigram PMI."""
    right_c: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    left_c: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    bg_c: collections.Counter = collections.Counter()
    l_marg: collections.Counter = collections.Counter()
    r_marg: collections.Counter = collections.Counter()

    for s in seqs_int:
        for i in range(len(s) - 1):
            a = s[i]
            b = s[i + 1]
            bg_c[(a, b)] += 1
            l_marg[a] += 1
            r_marg[b] += 1
            right_c[a][b] += 1
            left_c[b][a] += 1

    tot_bg = sum(bg_c.values())
    sv = {a: len(c) for a, c in right_c.items()}
    pv = {b: len(c) for b, c in left_c.items()}

    def _entropy(cnts: collections.Counter) -> float:
        tot = sum(cnts.values())
        if tot <= 0:
            return 0.0
        return -sum((v / tot) * math.log2(v / tot) for v in cnts.values() if v > 0)

    hr = {a: _entropy(c) for a, c in right_c.items()}
    hl = {b: _entropy(c) for b, c in left_c.items()}

    pmi_map: dict[tuple[int, int], float] = {}
    if tot_bg > 0:
        for (a, b), cnt in bg_c.items():
            pmi_map[(a, b)] = math.log2((cnt * tot_bg) / (l_marg[a] * r_marg[b]))

    vals_sv = [sv[s[i]] for s in seqs_int for i in range(len(s) - 1)]
    vals_pv = [pv[s[i + 1]] for s in seqs_int for i in range(len(s) - 1)]
    vals_pmi = [pmi_map[(s[i], s[i + 1])] for s in seqs_int for i in range(len(s) - 1)]

    return {
        "sv": sv,
        "pv": pv,
        "hr": hr,
        "hl": hl,
        "pmi": pmi_map,
        "med_sv": float(np.median(vals_sv)) if vals_sv else 0.0,
        "med_pv": float(np.median(vals_pv)) if vals_pv else 0.0,
        "med_pmi": float(np.median(vals_pmi)) if vals_pmi else 0.0,
    }


def _is_cut_boundary(
    j: int,
    L: int,
    s_sv: list[float],
    s_pv: list[float],
    s_pmi: list[float],
    med_sv: float,
    med_pv: float,
    med_pmi: float,
) -> bool:
    """Determine if internal boundary j (between j and j+1) is a Harris SV/PV peak or low-PMI trough."""
    sv_peak = (j == 0 or s_sv[j] >= s_sv[j - 1]) and (j == L - 2 or s_sv[j] >= s_sv[j + 1]) and (s_sv[j] > med_sv)
    pv_peak = (j == 0 or s_pv[j] >= s_pv[j - 1]) and (j == L - 2 or s_pv[j] >= s_pv[j + 1]) and (s_pv[j] > med_pv)
    pmi_trough = (j == 0 or s_pmi[j] <= s_pmi[j - 1]) and (j == L - 2 or s_pmi[j] <= s_pmi[j + 1]) and (s_pmi[j] < med_pmi)
    return bool(pmi_trough or ((sv_peak or pv_peak) and s_pmi[j] <= med_pmi))


def _eval_8a_metrics_int(seqs_int: list[list[int]], cv_perm_idx: np.ndarray) -> dict[str, Any]:
    """Compute in-sample segmentation metrics and 2-fold out-of-sample CV boundary sharpness."""
    # In-sample segmentation
    m_full = _fit_boundary_model_int(seqs_int)
    sv, pv, hr, hl, pmi = m_full["sv"], m_full["pv"], m_full["hr"], m_full["hl"], m_full["pmi"]
    med_sv, med_pv, med_pmi = m_full["med_sv"], m_full["med_pv"], m_full["med_pmi"]

    in_bnd_sv, in_int_sv = [], []
    in_bnd_hr, in_int_hr = [], []
    in_bnd_pv, in_int_pv = [], []
    in_bnd_hl, in_int_hl = [], []
    in_bnd_pmi, in_int_pmi = [], []
    blocks: collections.Counter = collections.Counter()

    for s in seqs_int:
        L = len(s)
        if L < 2:
            continue
        s_sv = [sv[s[i]] for i in range(L - 1)]
        s_pv = [pv[s[i + 1]] for i in range(L - 1)]
        s_pmi = [pmi[(s[i], s[i + 1])] for i in range(L - 1)]
        cuts = []
        for j in range(L - 1):
            cut = _is_cut_boundary(j, L, s_sv, s_pv, s_pmi, med_sv, med_pv, med_pmi)
            if cut:
                cuts.append(j)
                in_bnd_sv.append(s_sv[j])
                in_bnd_hr.append(hr[s[j]])
                in_bnd_pv.append(s_pv[j])
                in_bnd_hl.append(hl[s[j + 1]])
                in_bnd_pmi.append(s_pmi[j])
            else:
                in_int_sv.append(s_sv[j])
                in_int_hr.append(hr[s[j]])
                in_int_pv.append(s_pv[j])
                in_int_hl.append(hl[s[j + 1]])
                in_int_pmi.append(s_pmi[j])
        start = 0
        for c in cuts:
            if 2 <= (c + 1 - start) <= 4:
                blocks[tuple(s[start : c + 1])] += 1
            start = c + 1
        if 2 <= (L - start) <= 4:
            blocks[tuple(s[start:])] += 1

    # 2-fold out-of-sample CV boundary sharpness (zero peeking/singleton inflation)
    half = len(seqs_int) // 2
    sA = [seqs_int[int(i)] for i in cv_perm_idx[:half]]
    sB = [seqs_int[int(i)] for i in cv_perm_idx[half:]]
    mA = _fit_boundary_model_int(sA)
    mB = _fit_boundary_model_int(sB)

    cv_bnd_sv, cv_int_sv = [], []
    cv_bnd_hr, cv_int_hr = [], []
    cv_bnd_pv, cv_int_pv = [], []
    cv_bnd_hl, cv_int_hl = [], []
    cv_bnd_pmi, cv_int_pmi = [], []

    for m_tr, test_seqs, m_ev in [(mA, sB, mB), (mB, sA, mA)]:
        sv_tr, pv_tr, pmi_tr = m_tr["sv"], m_tr["pv"], m_tr["pmi"]
        msv, mpv, mpmi = m_tr["med_sv"], m_tr["med_pv"], m_tr["med_pmi"]
        sv_ev, pv_ev, hr_ev, hl_ev, pmi_ev = m_ev["sv"], m_ev["pv"], m_ev["hr"], m_ev["hl"], m_ev["pmi"]

        for s in test_seqs:
            L = len(s)
            if L < 2:
                continue
            t_sv = [sv_tr.get(s[i], 0) for i in range(L - 1)]
            t_pv = [pv_tr.get(s[i + 1], 0) for i in range(L - 1)]
            t_pmi = [pmi_tr.get((s[i], s[i + 1]), 0.0) for i in range(L - 1)]
            for j in range(L - 1):
                cut = _is_cut_boundary(j, L, t_sv, t_pv, t_pmi, msv, mpv, mpmi)
                e_sv = sv_ev[s[j]]
                e_hr = hr_ev[s[j]]
                e_pv = pv_ev[s[j + 1]]
                e_hl = hl_ev[s[j + 1]]
                e_pmi = pmi_ev[(s[j], s[j + 1])]
                if cut:
                    cv_bnd_sv.append(e_sv)
                    cv_bnd_hr.append(e_hr)
                    cv_bnd_pv.append(e_pv)
                    cv_bnd_hl.append(e_hl)
                    cv_bnd_pmi.append(e_pmi)
                else:
                    cv_int_sv.append(e_sv)
                    cv_int_hr.append(e_hr)
                    cv_int_pv.append(e_pv)
                    cv_int_hl.append(e_hl)
                    cv_int_pmi.append(e_pmi)

    def _diff(a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        return float(np.mean(a) - np.mean(b))

    n_rec_blocks = sum(1 for v in blocks.values() if v >= 3)
    tot_rec_block_tokens = sum(v for v in blocks.values() if v >= 3)

    return {
        "insample": {
            "n_boundaries": len(in_bnd_pmi),
            "n_internals": len(in_int_pmi),
            "delta_sv": _diff(in_bnd_sv, in_int_sv),
            "delta_h_right": _diff(in_bnd_hr, in_int_hr),
            "delta_pv": _diff(in_bnd_pv, in_int_pv),
            "delta_h_left": _diff(in_bnd_hl, in_int_hl),
            "delta_pmi": _diff(in_int_pmi, in_bnd_pmi),
            "mean_bnd_sv": float(np.mean(in_bnd_sv)) if in_bnd_sv else 0.0,
            "mean_int_sv": float(np.mean(in_int_sv)) if in_int_sv else 0.0,
            "mean_bnd_hr": float(np.mean(in_bnd_hr)) if in_bnd_hr else 0.0,
            "mean_int_hr": float(np.mean(in_int_hr)) if in_int_hr else 0.0,
            "mean_bnd_pv": float(np.mean(in_bnd_pv)) if in_bnd_pv else 0.0,
            "mean_int_pv": float(np.mean(in_int_pv)) if in_int_pv else 0.0,
            "mean_bnd_hl": float(np.mean(in_bnd_hl)) if in_bnd_hl else 0.0,
            "mean_int_hl": float(np.mean(in_int_hl)) if in_int_hl else 0.0,
            "mean_bnd_pmi": float(np.mean(in_bnd_pmi)) if in_bnd_pmi else 0.0,
            "mean_int_pmi": float(np.mean(in_int_pmi)) if in_int_pmi else 0.0,
            "n_recurring_blocks_L2_4_ge3": n_rec_blocks,
            "total_recurring_block_tokens": tot_rec_block_tokens,
        },
        "cv_2fold": {
            "n_boundaries": len(cv_bnd_pmi),
            "n_internals": len(cv_int_pmi),
            "delta_sv": _diff(cv_bnd_sv, cv_int_sv),
            "delta_h_right": _diff(cv_bnd_hr, cv_int_hr),
            "delta_pv": _diff(cv_bnd_pv, cv_int_pv),
            "delta_h_left": _diff(cv_bnd_hl, cv_int_hl),
            "delta_pmi": _diff(cv_int_pmi, cv_bnd_pmi),
            "mean_bnd_sv": float(np.mean(cv_bnd_sv)) if cv_bnd_sv else 0.0,
            "mean_int_sv": float(np.mean(cv_int_sv)) if cv_int_sv else 0.0,
            "mean_bnd_hr": float(np.mean(cv_bnd_hr)) if cv_bnd_hr else 0.0,
            "mean_int_hr": float(np.mean(cv_int_hr)) if cv_int_hr else 0.0,
            "mean_bnd_pv": float(np.mean(cv_bnd_pv)) if cv_bnd_pv else 0.0,
            "mean_int_pv": float(np.mean(cv_int_pv)) if cv_int_pv else 0.0,
            "mean_bnd_hl": float(np.mean(cv_bnd_hl)) if cv_bnd_hl else 0.0,
            "mean_int_hl": float(np.mean(cv_int_hl)) if cv_int_hl else 0.0,
            "mean_bnd_pmi": float(np.mean(cv_bnd_pmi)) if cv_bnd_pmi else 0.0,
            "mean_int_pmi": float(np.mean(cv_int_pmi)) if cv_int_pmi else 0.0,
        },
        "blocks_counter": blocks,
    }


def run_test_8a_corpus(
    name: str,
    seqs: list[list[str]],
    signlist: dict[str, Any],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run Test 8A (Harris SV/PV + PMI segmentation & within-text shuffle null)."""
    vocab = sorted({t for s in seqs for t in s})
    t2i = {t: i for i, t in enumerate(vocab)}
    seqs_int = [[t2i[t] for t in s] for s in seqs]
    cv_perm_idx = rng.permutation(len(seqs_int))

    obs_res = _eval_8a_metrics_int(seqs_int, cv_perm_idx)
    obs_blocks_int: collections.Counter = obs_res.pop("blocks_counter")

    # Collect substring counts and neighbor counts for recurring segmented stems
    sub_counts: collections.Counter = collections.Counter()
    left_nbs: dict[tuple[str, ...], collections.Counter] = collections.defaultdict(collections.Counter)
    right_nbs: dict[tuple[str, ...], collections.Counter] = collections.defaultdict(collections.Counter)
    for s in seqs:
        L = len(s)
        for k in range(2, 5):
            for i in range(L - k + 1):
                blk = tuple(s[i : i + k])
                sub_counts[blk] += 1
                left_nbs[blk][s[i - 1] if i > 0 else "<START>"] += 1
                right_nbs[blk][s[i + k] if i + k < L else "<END>"] += 1

    stem_inventory = []
    for blk_int, seg_cnt in obs_blocks_int.most_common():
        if seg_cnt < 3:
            break
        blk = tuple(vocab[i] for i in blk_int)
        stem_inventory.append({
            "stem": list(blk),
            "length": len(blk),
            "segmented_freq": int(seg_cnt),
            "corpus_substring_freq": int(sub_counts[blk]),
            "concordances": [resolve_m77_conc_general(t, signlist) for t in blk],
            "top5_left_neighbors": [
                {"token": k, "count": int(v)} for k, v in left_nbs[blk].most_common(5)
            ],
            "top5_right_neighbors": [
                {"token": k, "count": int(v)} for k, v in right_nbs[blk].most_common(5)
            ],
        })

    # Top bigrams by PMI (count >= 5) and lowest PMI (count >= 5)
    m_full = _fit_boundary_model_int(seqs_int)
    bg_obs = collections.Counter((s[i], s[i + 1]) for s in seqs_int for i in range(len(s) - 1))
    bg_rows = []
    for (ai, bi), cnt in bg_obs.items():
        if cnt >= 5:
            bg_rows.append({
                "left": vocab[ai],
                "right": vocab[bi],
                "count": int(cnt),
                "pmi_bits": round(float(m_full["pmi"][(ai, bi)]), 4),
                "sv_left": int(m_full["sv"][ai]),
                "hr_left_bits": round(float(m_full["hr"][ai]), 4),
                "pv_right": int(m_full["pv"][bi]),
                "hl_right_bits": round(float(m_full["hl"][bi]), 4),
            })
    top_pmi_bigrams = sorted(bg_rows, key=lambda x: (-x["pmi_bits"], -x["count"]))[:20]
    bottom_pmi_bigrams = sorted(bg_rows, key=lambda x: (x["pmi_bits"], -x["count"]))[:20]

    # Monte Carlo within-text shuffles (n_perm = 2000)
    metric_keys_in = ["delta_sv", "delta_h_right", "delta_pv", "delta_h_left", "delta_pmi", "n_recurring_blocks_L2_4_ge3"]
    metric_keys_cv = ["delta_sv", "delta_h_right", "delta_pv", "delta_h_left", "delta_pmi"]
    null_in: dict[str, list[float]] = {k: [] for k in metric_keys_in}
    null_cv: dict[str, list[float]] = {k: [] for k in metric_keys_cv}

    for _ in range(n_perm):
        shuf_seqs = []
        for s in seqs_int:
            if len(s) > 1:
                arr = list(s)
                rng.shuffle(arr)
                shuf_seqs.append(arr)
            else:
                shuf_seqs.append(s)
        r = _eval_8a_metrics_int(shuf_seqs, cv_perm_idx)
        for k in metric_keys_in:
            null_in[k].append(float(r["insample"][k]))
        for k in metric_keys_cv:
            null_cv[k].append(float(r["cv_2fold"][k]))

    # Compute p-values and BH-FDR across the 6 in-sample + 5 CV = 11 tests
    all_tests: list[tuple[str, str, float, list[float]]] = []
    for k in metric_keys_in:
        all_tests.append(("insample", k, float(obs_res["insample"][k]), null_in[k]))
    for k in metric_keys_cv:
        all_tests.append(("cv_2fold", k, float(obs_res["cv_2fold"][k]), null_cv[k]))

    raw_ps = [p_perm_ge(obs_v, nv) for _, _, obs_v, nv in all_tests]
    q_bhs = exp05.benjamini_hochberg(raw_ps)

    hypothesis_tests: dict[str, dict[str, Any]] = {"insample": {}, "cv_2fold": {}}
    for (scope, k, obs_v, nv), pv, qv in zip(all_tests, raw_ps, q_bhs):
        arr = np.asarray(nv, dtype=np.float64)
        sig = bool(qv <= Q_FDR)
        hypothesis_tests[scope][k] = {
            "observed": round(obs_v, 4),
            "null_mean": round(float(np.mean(arr)), 4),
            "null_sd": round(float(np.std(arr)), 4),
            "z_score": round(z_score(obs_v, arr), 3),
            "p_perm_greater": round(pv, 6),
            "q_bh": round(qv, 6),
            "significant_q01": sig,
            "verdict": "PASS" if sig else "FALSIFIED / NULL",
        }

    return {
        "corpus_name": name,
        "n_texts": len(seqs),
        "n_tokens": sum(len(s) for s in seqs),
        "n_unique_signs": len(vocab),
        "observed_summary": obs_res,
        "hypothesis_tests": hypothesis_tests,
        "n_recurring_stems_L2_4_ge3": len(stem_inventory),
        "stem_inventory": stem_inventory,
        "top20_pmi_bigrams_ge5": top_pmi_bigrams,
        "bottom20_pmi_bigrams_ge5": bottom_pmi_bigrams,
    }


# ---------------------------------------------------------------------------
# Test 8B: Syntactic Dissection of Pivot (M77:099 / ICIT:002 / HYB:002)
# ---------------------------------------------------------------------------

def _shannon_h_counter(cnts: collections.Counter) -> float:
    tot = sum(cnts.values())
    if tot <= 0:
        return 0.0
    return -sum((v / tot) * math.log2(v / tot) for v in cnts.values() if v > 0)


def _compute_excess_mi_nmi(
    chosen_pairs: list[tuple[int, int]],
    seqs: list[list[str]],
    mi_obs: float,
    hl1: float,
    hr1: float,
    rng: np.random.Generator,
    n_shuf: int = 40,
) -> tuple[float, float, float]:
    """Estimate finite-sample independence baseline MI via n_shuf shuffles and return (base_mi, excess_mi, excess_nmi)."""
    if not chosen_pairs or hl1 <= 0.0 or hr1 <= 0.0:
        return 0.0, 0.0, 0.0
    l1_raw = [seqs[tid][pos - 1] for tid, pos in chosen_pairs]
    r1_raw = [seqs[tid][pos + 1] for tid, pos in chosen_pairs]
    _, l_ids = np.unique(l1_raw, return_inverse=True)
    _, r_ids = np.unique(r1_raw, return_inverse=True)
    n = float(len(l_ids))
    k_r = int(r_ids.max()) + 1
    l_scaled = l_ids.astype(np.int32) * k_r
    r_work = r_ids.astype(np.int32).copy()

    sh_mis = np.empty(n_shuf, dtype=np.float64)
    for si in range(n_shuf):
        rng.shuffle(r_work)
        cnts = np.bincount(l_scaled + r_work)
        nz = cnts[cnts > 0]
        probs = nz / n
        hlr_s = float(-np.sum(probs * np.log2(probs)))
        sh_mis[si] = max(0.0, hl1 + hr1 - hlr_s)

    base_mi = float(np.mean(sh_mis))
    excess_mi = mi_obs - base_mi
    denom = math.sqrt(hl1 * hr1)
    excess_nmi = (excess_mi / denom) if denom > 0.0 else 0.0
    return base_mi, excess_mi, excess_nmi


def _eval_pivot_indices_fast(
    chosen_pairs: list[tuple[int, int]],
    holdout_extra_tids: list[int],
    seqs: list[list[str]],
    subseq_to_tids: dict[tuple[str, ...], set[int]],
) -> dict[str, Any]:
    """Evaluate Test 8B independent attestation and conditional MI using pre-indexed subseq_to_tids."""
    chosen_tids = {tid for tid, _ in chosen_pairs} | set(holdout_extra_tids)

    def _is_attested_outside(block: tuple[str, ...]) -> bool:
        tids = subseq_to_tids.get(block)
        if not tids:
            return False
        # Fast check: is there any tid in tids not in chosen_tids?
        for t in tids:
            if t not in chosen_tids:
                return True
        return False

    n = len(chosen_pairs)
    l_blk = r_blk = j_blk = 0
    l1_att = r1_att = j1_att = 0
    l2_att = l2_tot = 0
    r2_att = r2_tot = 0
    l1_c: collections.Counter = collections.Counter()
    r1_c: collections.Counter = collections.Counter()
    lr_c: collections.Counter = collections.Counter()

    for tid, pos in chosen_pairs:
        s = seqs[tid]
        lb = tuple(s[:pos])
        rb = tuple(s[pos + 1 :])
        lb_ok = _is_attested_outside(lb)
        rb_ok = _is_attested_outside(rb)
        l1_ok = _is_attested_outside((s[pos - 1],))
        r1_ok = _is_attested_outside((s[pos + 1],))
        l_blk += int(lb_ok)
        r_blk += int(rb_ok)
        j_blk += int(lb_ok and rb_ok)
        l1_att += int(l1_ok)
        r1_att += int(r1_ok)
        j1_att += int(l1_ok and r1_ok)
        if len(lb) >= 2:
            l2_tot += 1
            l2_att += int(_is_attested_outside(tuple(s[pos - 2 : pos])))
        if len(rb) >= 2:
            r2_tot += 1
            r2_att += int(_is_attested_outside(tuple(s[pos + 1 : pos + 3])))
        l1_c[s[pos - 1]] += 1
        r1_c[s[pos + 1]] += 1
        lr_c[(s[pos - 1], s[pos + 1])] += 1

    hl1 = _shannon_h_counter(l1_c)
    hr1 = _shannon_h_counter(r1_c)
    hlr = _shannon_h_counter(lr_c)
    mi = max(0.0, hl1 + hr1 - hlr)
    denom = math.sqrt(hl1 * hr1) if (hl1 > 0 and hr1 > 0) else 0.0
    nmi = (mi / denom) if denom > 0 else 0.0

    return {
        "n_medial_cases": n,
        "n_no_pivot_texts": len(seqs) - len(chosen_tids),
        "left_block_attest_rate": l_blk / n if n else 0.0,
        "left_1sign_attest_rate": l1_att / n if n else 0.0,
        "left_2sign_attest_rate": (l2_att / l2_tot) if l2_tot else 0.0,
        "left_2sign_denom": l2_tot,
        "right_block_attest_rate": r_blk / n if n else 0.0,
        "right_1sign_attest_rate": r1_att / n if n else 0.0,
        "right_2sign_attest_rate": (r2_att / r2_tot) if r2_tot else 0.0,
        "right_2sign_denom": r2_tot,
        "joint_full_block_attest_rate": j_blk / n if n else 0.0,
        "joint_1sign_attest_rate": j1_att / n if n else 0.0,
        "h_left1_bits": hl1,
        "h_right1_bits": hr1,
        "mi_left1_right1_given_pivot": mi,
        "nmi_left1_right1_given_pivot": nmi,
    }


def run_test_8b_corpus(
    name: str,
    seqs: list[list[str]],
    pivot_sign: str,
    signlist: dict[str, Any],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    records_meta: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Test 8B syntactic dissection of PIVOT vs matched medial controls."""
    subseq_to_tids: dict[tuple[str, ...], set[int]] = collections.defaultdict(set)
    by_len_tids: dict[int, list[int]] = collections.defaultdict(list)
    for tid, s in enumerate(seqs):
        L = len(s)
        by_len_tids[L].append(tid)
        for a in range(L):
            for b in range(a + 1, L + 1):
                subseq_to_tids[tuple(s[a:b])].add(tid)

    obs_pairs: list[tuple[int, int]] = []
    obs_extra_tids: list[int] = []
    # For texts with >1 pivot (rare in native M77), take first medial occurrence for matched tid sampling,
    # and also record all medial occurrences separately.
    all_pivot_medial_occurrences: list[tuple[int, int]] = []
    for tid, s in enumerate(seqs):
        piv_indices = [i for i, t in enumerate(s) if t == pivot_sign]
        if not piv_indices:
            continue
        med_indices = [i for i in piv_indices if 0 < i < len(s) - 1]
        for mi_idx in med_indices:
            all_pivot_medial_occurrences.append((tid, mi_idx))
        if med_indices:
            obs_pairs.append((tid, med_indices[0]))
        else:
            obs_extra_tids.append(tid)

    obs_stats = _eval_pivot_indices_fast(obs_pairs, obs_extra_tids, seqs, subseq_to_tids)
    obs_base_mi, obs_ex_mi, obs_ex_nmi = _compute_excess_mi_nmi(
        obs_pairs,
        seqs,
        obs_stats["mi_left1_right1_given_pivot"],
        obs_stats["h_left1_bits"],
        obs_stats["h_right1_bits"],
        rng,
        n_shuf=200,
    )
    obs_stats["baseline_shuffled_mi_bits"] = obs_base_mi
    obs_stats["excess_mi_left1_right1_given_pivot"] = obs_ex_mi
    obs_stats["excess_nmi_left1_right1_given_pivot"] = obs_ex_nmi
    # Also compute exact stats across all medial occurrences if multi-pivot texts exist
    if len(all_pivot_medial_occurrences) != len(obs_pairs):
        all_occ_stats = _eval_pivot_indices_fast(all_pivot_medial_occurrences, obs_extra_tids, seqs, subseq_to_tids)
    else:
        all_occ_stats = obs_stats

    # Within-pivot conditional independence test: H0: Left_1 _|_ Right_1 | PIVOT
    l1_list = [seqs[tid][pos - 1] for tid, pos in all_pivot_medial_occurrences]
    r1_list = [seqs[tid][pos + 1] for tid, pos in all_pivot_medial_occurrences]
    hl1_obs = _shannon_h_counter(collections.Counter(l1_list))
    hr1_obs = _shannon_h_counter(collections.Counter(r1_list))
    mi_obs_all = all_occ_stats["mi_left1_right1_given_pivot"]

    r1_shuf = list(r1_list)
    null_cond_mi: list[float] = []
    for _ in range(n_perm):
        rng.shuffle(r1_shuf)
        hlr_s = _shannon_h_counter(collections.Counter(zip(l1_list, r1_shuf)))
        null_cond_mi.append(max(0.0, hl1_obs + hr1_obs - hlr_s))

    excess_mi_obs = mi_obs_all - float(np.mean(null_cond_mi))
    p_cond_dep = p_perm_ge(mi_obs_all, null_cond_mi)

    # (L, pos)-matched medial control permutation (n_perm = 2000)
    by_len_pos: dict[int, list[int]] = collections.defaultdict(list)
    for tid, pos in obs_pairs:
        by_len_pos[len(seqs[tid])].append(pos)
    extra_by_len = collections.Counter(len(seqs[tid]) for tid in obs_extra_tids)

    null_metrics = [
        "left_block_attest_rate",
        "left_1sign_attest_rate",
        "left_2sign_attest_rate",
        "right_block_attest_rate",
        "right_1sign_attest_rate",
        "right_2sign_attest_rate",
        "joint_full_block_attest_rate",
        "joint_1sign_attest_rate",
        "h_left1_bits",
        "h_right1_bits",
        "excess_mi_left1_right1_given_pivot",
        "excess_nmi_left1_right1_given_pivot",
    ]
    null_draws: dict[str, list[float]] = {k: [] for k in null_metrics}

    for _ in range(n_perm):
        chosen_p: list[tuple[int, int]] = []
        extra_t: list[int] = []
        for L in sorted(set(by_len_pos.keys()) | set(extra_by_len.keys())):
            pos_list = by_len_pos.get(L, [])
            ex_cnt = extra_by_len.get(L, 0)
            pool = by_len_tids[L]
            pick = rng.choice(pool, size=len(pos_list) + ex_cnt, replace=False)
            for tid, pos in zip(pick[: len(pos_list)], pos_list):
                chosen_p.append((int(tid), pos))
            for tid in pick[len(pos_list) :]:
                extra_t.append(int(tid))
        res_p = _eval_pivot_indices_fast(chosen_p, extra_t, seqs, subseq_to_tids)
        _, ex_mi_p, ex_nmi_p = _compute_excess_mi_nmi(
            chosen_p,
            seqs,
            res_p["mi_left1_right1_given_pivot"],
            res_p["h_left1_bits"],
            res_p["h_right1_bits"],
            rng,
            n_shuf=40,
        )
        res_p["excess_mi_left1_right1_given_pivot"] = ex_mi_p
        res_p["excess_nmi_left1_right1_given_pivot"] = ex_nmi_p
        for k in null_metrics:
            null_draws[k].append(float(res_p[k]))

    # For bias-corrected excess MI / excess NMI, test LOWER than matched medial control;
    # for attestation rates & entropies, test GREATER than matched medial control.
    lower_is_linguistic = {"excess_mi_left1_right1_given_pivot", "excess_nmi_left1_right1_given_pivot"}
    raw_ps = []
    for k in null_metrics:
        if k in lower_is_linguistic:
            raw_ps.append(p_perm_le(float(obs_stats[k]), null_draws[k]))
        else:
            raw_ps.append(p_perm_ge(float(obs_stats[k]), null_draws[k]))
    q_bhs = exp05.benjamini_hochberg(raw_ps)

    matched_medial_tests: dict[str, Any] = {}
    for k, pv, qv in zip(null_metrics, raw_ps, q_bhs):
        arr = np.asarray(null_draws[k], dtype=np.float64)
        obs_v = float(obs_stats[k])
        sig = bool(qv <= Q_FDR)
        direction = "less" if k in lower_is_linguistic else "greater"
        matched_medial_tests[k] = {
            "direction": direction,
            "observed": round(obs_v, 4),
            "null_mean": round(float(np.mean(arr)), 4),
            "null_sd": round(float(np.std(arr)), 4),
            "z_score": round(z_score(obs_v, arr), 3),
            "p_perm": round(pv, 6),
            "q_bh": round(qv, 6),
            "significant_q01": sig,
            "verdict": "PASS" if sig else "FALSIFIED / NULL",
        }

    # Top-15 empirical medial control signs comparison (including excess_MI via 200-iter shuffle baseline)
    med_counts = collections.Counter(t for s in seqs for i, t in enumerate(s) if 0 < i < len(s) - 1)
    top_medial_signs = [t for t, _ in med_counts.most_common(16) if t != pivot_sign][:15]
    control_sign_table = []
    for ctrl in [pivot_sign] + top_medial_signs:
        c_pairs = []
        c_extra = []
        for tid, s in enumerate(seqs):
            idxs = [i for i, t in enumerate(s) if t == ctrl]
            if not idxs:
                continue
            meds = [i for i in idxs if 0 < i < len(s) - 1]
            if meds:
                c_pairs.append((tid, meds[0]))
            else:
                c_extra.append(tid)
        st = _eval_pivot_indices_fast(c_pairs, c_extra, seqs, subseq_to_tids)
        # Finite-sample baseline MI (200 shuffles)
        cl1 = [seqs[tid][pos - 1] for tid, pos in c_pairs]
        cr1 = [seqs[tid][pos + 1] for tid, pos in c_pairs]
        chl = _shannon_h_counter(collections.Counter(cl1))
        chr_ = _shannon_h_counter(collections.Counter(cr1))
        cr1_s = list(cr1)
        sh_mis = []
        for _ in range(200):
            rng.shuffle(cr1_s)
            sh_mis.append(max(0.0, chl + chr_ - _shannon_h_counter(collections.Counter(zip(cl1, cr1_s)))))
        base_mi = float(np.mean(sh_mis))
        control_sign_table.append({
            "sign_id": ctrl,
            "is_target_pivot": ctrl == pivot_sign,
            "n_medial_texts": st["n_medial_cases"],
            "n_no_sign_texts": st["n_no_pivot_texts"],
            "left_block_attest_rate": round(st["left_block_attest_rate"], 4),
            "right_block_attest_rate": round(st["right_block_attest_rate"], 4),
            "joint_full_block_attest_rate": round(st["joint_full_block_attest_rate"], 4),
            "left_2sign_attest_rate": round(st["left_2sign_attest_rate"], 4),
            "right_2sign_attest_rate": round(st["right_2sign_attest_rate"], 4),
            "h_left1_bits": round(st["h_left1_bits"], 3),
            "h_right1_bits": round(st["h_right1_bits"], 3),
            "mi_bits": round(st["mi_left1_right1_given_pivot"], 3),
            "baseline_shuffled_mi_bits": round(base_mi, 3),
            "excess_mi_bits": round(st["mi_left1_right1_given_pivot"] - base_mi, 3),
            "nmi": round(st["nmi_left1_right1_given_pivot"], 3),
        })

    # Top Left_1, Right_1, Left_Block, Right_Block around pivot
    l1_top = collections.Counter(s[p - 1] for tid, p in all_pivot_medial_occurrences for s in [seqs[tid]])
    r1_top = collections.Counter(s[p + 1] for tid, p in all_pivot_medial_occurrences for s in [seqs[tid]])
    lb_top = collections.Counter(tuple(seqs[tid][:p]) for tid, p in all_pivot_medial_occurrences)
    rb_top = collections.Counter(tuple(seqs[tid][p + 1 :]) for tid, p in all_pivot_medial_occurrences)

    # Export [817/861/267] -> PIVOT -> [Right] sequences
    if pivot_sign.startswith("M77:"):
        target_lefts = {"M77:267"}
    elif pivot_sign.startswith("HYB:"):
        target_lefts = {"HYB:817", "HYB:861"}
    else:
        target_lefts = {"ICIT:817", "ICIT:861"}

    left_to_pivot_right = []
    for tid, p in all_pivot_medial_occurrences:
        s = seqs[tid]
        if s[p - 1] in target_lefts:
            meta = records_meta[tid] if records_meta else {}
            left_to_pivot_right.append({
                "seq": s,
                "pivot_index": p,
                "left_sign": s[p - 1],
                "left_block": s[:p],
                "right_block": s[p + 1 :],
                "id": meta.get("id", f"seq_{tid}"),
                "site": meta.get("site", "unknown"),
            })

    pattern_groups: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for item in left_to_pivot_right:
        pattern_groups[tuple(item["seq"])].append(item)

    top_pivot_patterns = []
    u_map = signlist["icit_to_m77_unambiguous"]
    c_map = signlist["icit_to_m77_candidates"]
    for seq_t, items in sorted(pattern_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:30]:
        m77_disp_seq = []
        for tok in seq_t:
            if tok.startswith("M77:"):
                m77_disp_seq.append(tok)
            elif tok in u_map:
                m77_disp_seq.append(u_map[tok])
            else:
                cands = c_map.get(tok, [])
                m77_disp_seq.append("/".join(cands) if cands else tok)
        top_pivot_patterns.append({
            "seq": list(seq_t),
            "m77_concordance_seq": m77_disp_seq,
            "count": len(items),
            "left_sign": items[0]["left_sign"],
            "right_block": items[0]["right_block"],
            "sites": dict(collections.Counter(it["site"] for it in items)),
            "sample_ids": [it["id"] for it in items[:5]],
        })

    return {
        "corpus_name": name,
        "pivot_sign": pivot_sign,
        "n_texts": len(seqs),
        "n_medial_texts": obs_stats["n_medial_cases"],
        "n_all_medial_occurrences": len(all_pivot_medial_occurrences),
        "n_non_medial_texts_with_pivot": len(obs_extra_tids),
        "observed_stats": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in obs_stats.items()},
        "within_pivot_conditional_independence_test": {
            "mi_observed_bits": round(mi_obs_all, 4),
            "shuffled_right1_null_mean_bits": round(float(np.mean(null_cond_mi)), 4),
            "shuffled_right1_null_sd_bits": round(float(np.std(null_cond_mi)), 4),
            "excess_mi_bits": round(excess_mi_obs, 4),
            "p_perm_dependent": round(p_cond_dep, 6),
            "conditionally_independent_at_01": bool(p_cond_dep > Q_FDR),
        },
        "matched_medial_control_tests": matched_medial_tests,
        "top15_empirical_medial_control_comparison": control_sign_table,
        "top15_left1_neighbors": [{"sign": k, "count": int(v)} for k, v in l1_top.most_common(15)],
        "top15_right1_neighbors": [{"sign": k, "count": int(v)} for k, v in r1_top.most_common(15)],
        "top15_left_blocks": [{"block": list(k), "count": int(v)} for k, v in lb_top.most_common(15)],
        "top15_right_blocks": [{"block": list(k), "count": int(v)} for k, v in rb_top.most_common(15)],
        "target_left_to_pivot_right_count": len(left_to_pivot_right),
        "top30_target_left_to_pivot_right_sequences": top_pivot_patterns,
    }


# ---------------------------------------------------------------------------
# Test 8C: Distributional Substitutability ("Reverse Ventris" Fish Audit)
# ---------------------------------------------------------------------------

def _build_ppmi_matrix(
    vocab: list[str],
    tok_map: dict[str, collections.Counter],
    feat_counts: collections.Counter,
) -> np.ndarray:
    """Build L2-normalized PPMI matrix (vocab x features)."""
    v_idx = {t: i for i, t in enumerate(vocab)}
    feats = sorted(feat_counts.keys())
    f_idx = {f: i for i, f in enumerate(feats)}
    M = np.zeros((len(vocab), len(feats)), dtype=np.float64)
    for t, c in tok_map.items():
        r = v_idx[t]
        for f, cnt in c.items():
            M[r, f_idx[f]] = cnt
    tot = M.sum()
    if tot <= 0:
        return M
    row_s = M.sum(axis=1, keepdims=True)
    col_s = M.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((M * tot) / (row_s @ col_s))
    pmi = np.where((M > 0) & (pmi > 0), pmi, 0.0)
    norms = np.linalg.norm(pmi, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return pmi / norms


def run_test_8c_corpus(
    name: str,
    seqs: list[list[str]],
    fish_candidates: list[str],
    signlist: dict[str, Any],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run Test 8C distributional substitutability & Top-15 non-fish audit."""
    freq = collections.Counter(t for s in seqs for t in s)
    vocab = sorted(t for t, c in freq.items() if c >= 10)
    v_idx = {t: i for i, t in enumerate(vocab)}

    lr_feats: collections.Counter = collections.Counter()
    joint_feats: collections.Counter = collections.Counter()
    tok_lr: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    tok_joint: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for s in seqs:
        L = len(s)
        for i, t in enumerate(s):
            if t not in v_idx:
                continue
            left = s[i - 1] if i > 0 else "<START>"
            right = s[i + 1] if i + 1 < L else "<END>"
            fl = ("L", left)
            fr = ("R", right)
            fj = (left, right)
            tok_lr[t][fl] += 1
            tok_lr[t][fr] += 1
            lr_feats[fl] += 1
            lr_feats[fr] += 1
            tok_joint[t][fj] += 1
            joint_feats[fj] += 1

    X_lr = _build_ppmi_matrix(vocab, tok_lr, lr_feats)
    X_j = _build_ppmi_matrix(vocab, tok_joint, joint_feats)
    sim_lr = X_lr @ X_lr.T
    sim_j = X_j @ X_j.T

    fish_v = [t for t in fish_candidates if t in v_idx]
    fish_i = [v_idx[t] for t in fish_v]
    k = len(fish_i)

    def _mean_pair_cos(S: np.ndarray, idxs: list[int] | np.ndarray) -> float:
        if len(idxs) < 2:
            return 0.0
        sub = S[np.ix_(idxs, idxs)]
        return float((sub.sum() - np.trace(sub)) / (len(idxs) * (len(idxs) - 1)))

    obs_lr = _mean_pair_cos(sim_lr, fish_i)
    obs_j = _mean_pair_cos(sim_j, fish_i)

    all_i = list(range(len(vocab)))
    null_u_lr: list[float] = []
    null_u_j: list[float] = []
    for _ in range(n_perm):
        pick = rng.choice(all_i, size=k, replace=False)
        null_u_lr.append(_mean_pair_cos(sim_lr, pick))
        null_u_j.append(_mean_pair_cos(sim_j, pick))

    # Frequency-matched random sets (within +-6 frequency rank window, distinct signs)
    sorted_by_freq = sorted(all_i, key=lambda idx: (freq[vocab[idx]], vocab[idx]))
    rank_of = {idx: r for r, idx in enumerate(sorted_by_freq)}
    null_fm_lr: list[float] = []
    null_fm_j: list[float] = []
    for _ in range(n_perm):
        used: set[int] = set()
        pick_fm: list[int] = []
        for fi in fish_i:
            r0 = rank_of[fi]
            cands = [
                sorted_by_freq[r]
                for r in range(max(0, r0 - 6), min(len(vocab), r0 + 7))
                if sorted_by_freq[r] not in used
            ]
            if not cands:
                cands = [x for x in all_i if x not in used]
            ch = int(rng.choice(cands))
            used.add(ch)
            pick_fm.append(ch)
        null_fm_lr.append(_mean_pair_cos(sim_lr, pick_fm))
        null_fm_j.append(_mean_pair_cos(sim_j, pick_fm))

    tests_raw = [
        ("uniform_LR_PPMI", obs_lr, null_u_lr),
        ("uniform_joint_LR_PPMI", obs_j, null_u_j),
        ("freq_matched_LR_PPMI", obs_lr, null_fm_lr),
        ("freq_matched_joint_LR_PPMI", obs_j, null_fm_j),
    ]
    raw_ps = [p_perm_ge(o, nv) for _, o, nv in tests_raw]
    q_bhs = exp05.benjamini_hochberg(raw_ps)
    cohesion_tests: dict[str, Any] = {}
    for (label, o, nv), pv, qv in zip(tests_raw, raw_ps, q_bhs):
        arr = np.asarray(nv, dtype=np.float64)
        sig = bool(qv <= Q_FDR)
        cohesion_tests[label] = {
            "observed_mean_cosine": round(o, 4),
            "null_mean": round(float(np.mean(arr)), 4),
            "null_sd": round(float(np.std(arr)), 4),
            "z_score": round(z_score(o, arr), 3),
            "p_perm": round(pv, 6),
            "q_bh": round(qv, 6),
            "significant_q01": sig,
            "verdict": "PASS" if sig else "FALSIFIED / NULL",
        }

    # Fish centroid & Top 15 non-fish signs
    cent_lr = X_lr[fish_i].mean(axis=0)
    cent_lr /= max(1e-12, float(np.linalg.norm(cent_lr)))
    cent_j = X_j[fish_i].mean(axis=0)
    cent_j /= max(1e-12, float(np.linalg.norm(cent_j)))

    # Map every joint frame (L, R) -> fish counts per fish sign
    frame_fish: dict[tuple[str, str], dict[str, int]] = collections.defaultdict(dict)
    for ft in fish_v:
        for fj, cnt in tok_joint[ft].items():
            frame_fish[fj][ft] = int(cnt)

    fish_set = set(fish_candidates)
    non_fish_rows = []
    for i, t in enumerate(vocab):
        if t in fish_set:
            continue
        cos_lr = float(X_lr[i] @ cent_lr)
        cos_j = float(X_j[i] @ cent_j)
        # Shared [L _ R] frames with at least one fish sign
        shared = []
        for fj, cnt in tok_joint[t].items():
            if fj in frame_fish:
                f_dict = frame_fish[fj]
                f_tot = sum(f_dict.values())
                shared.append({
                    "left": fj[0],
                    "right": fj[1],
                    "sign_frame_count": int(cnt),
                    "fish_frame_count": int(f_tot),
                    "fish_signs": [
                        {"sign": fs, "count": fc}
                        for fs, fc in sorted(f_dict.items(), key=lambda kv: (-kv[1], kv[0]))
                    ],
                    "_score": int(cnt) * int(f_tot),
                })
        shared.sort(key=lambda x: (-x["_score"], -x["sign_frame_count"], x["left"], x["right"]))
        for sh in shared:
            sh.pop("_score", None)
        non_fish_rows.append({
            "sign_id": t,
            "freq": int(freq[t]),
            "cos_LR_ppmi": round(cos_lr, 4),
            "cos_joint_ppmi": round(cos_j, 4),
            "n_shared_joint_frames": len(shared),
            "concordance": resolve_m77_conc_general(t, signlist),
            "top_shared_frames": shared[:8],
        })

    non_fish_rows.sort(key=lambda x: (-x["cos_LR_ppmi"], -x["cos_joint_ppmi"], x["sign_id"]))

    fish_cluster_info = [
        {
            "sign_id": ft,
            "freq": int(freq[ft]),
            "concordance": resolve_m77_conc_general(ft, signlist),
        }
        for ft in fish_v
    ]

    return {
        "corpus_name": name,
        "n_texts": len(seqs),
        "vocab_size_freq_ge10": len(vocab),
        "n_fish_signs_freq_ge10": len(fish_v),
        "fish_cluster": fish_cluster_info,
        "cohesion_tests": cohesion_tests,
        "top15_non_fish_substitutes": non_fish_rows[:15],
        "top15_by_joint_frame_cosine": sorted(
            non_fish_rows, key=lambda x: (-x["cos_joint_ppmi"], -x["cos_LR_ppmi"], x["sign_id"])
        )[:15],
    }


# ---------------------------------------------------------------------------
# Test 8D: Raghavendra 2026 Synthetic Emblem-Null Stress Test
# ---------------------------------------------------------------------------

def _mi_int_pairs(a_list: list[int], b_list: list[int]) -> float:
    """Fast mutual information in bits on integer pair lists."""
    n = len(a_list)
    if n == 0:
        return 0.0
    ca = collections.Counter(a_list)
    cb = collections.Counter(b_list)
    cab = collections.Counter(zip(a_list, b_list))
    inv_n = 1.0 / n
    ha = -sum((v * inv_n) * math.log2(v * inv_n) for v in ca.values())
    hb = -sum((v * inv_n) * math.log2(v * inv_n) for v in cb.values())
    hab = -sum((v * inv_n) * math.log2(v * inv_n) for v in cab.values())
    return max(0.0, ha + hb - hab)


def _eval_8d_metrics_int(
    seqs_int: list[list[int]],
    top5_terms_int: set[int],
) -> dict[str, float]:
    """Compute the 4 Test 8D structural metrics on integer-encoded sequences."""
    pref_freq: collections.Counter = collections.Counter()
    pref_terms: dict[tuple[int, ...], set[int]] = collections.defaultdict(set)

    ng_freq: collections.Counter = collections.Counter()
    ng_offsets: dict[tuple[int, ...], set[int]] = collections.defaultdict(set)
    preterm_ng_terms: dict[tuple[int, ...], set[int]] = collections.defaultdict(set)

    p1_a: list[int] = []
    p1_b: list[int] = []
    p2_a: list[int] = []
    p2_b: list[int] = []
    by_li_1: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
    by_li_2: dict[tuple[int, int], tuple[list[int], list[int]]] = {}

    for s in seqs_int:
        L = len(s)
        if L >= 3:
            st = tuple(s[:-1])
            pref_freq[st] += 1
            if s[-1] in top5_terms_int:
                pref_terms[st].add(s[-1])

        if L >= 2:
            for i in range(L - 1):
                ng2 = (s[i], s[i + 1])
                ng_freq[ng2] += 1
                ng_offsets[ng2].add(i)
                a, b = s[i], s[i + 1]
                p1_a.append(a)
                p1_b.append(b)
                key1 = (L, i)
                bucket1 = by_li_1.get(key1)
                if bucket1 is None:
                    by_li_1[key1] = ([a], [b])
                else:
                    bucket1[0].append(a)
                    bucket1[1].append(b)
            if L >= 3 and s[-1] in top5_terms_int:
                preterm_ng_terms[(s[L - 3], s[L - 2])].add(s[-1])

        if L >= 3:
            for i in range(L - 2):
                ng3 = (s[i], s[i + 1], s[i + 2])
                ng_freq[ng3] += 1
                ng_offsets[ng3].add(i)
                a, b = s[i], s[i + 2]
                p2_a.append(a)
                p2_b.append(b)
                key2 = (L, i)
                bucket2 = by_li_2.get(key2)
                if bucket2 is None:
                    by_li_2[key2] = ([a], [b])
                else:
                    bucket2[0].append(a)
                    bucket2[1].append(b)
            if L >= 4 and s[-1] in top5_terms_int:
                preterm_ng_terms[(s[L - 4], s[L - 3], s[L - 2])].add(s[-1])

    # Metric 1A: Exact full prefix stems L >= 2 (freq >= 3)
    rec_prefs = [st for st, f in pref_freq.items() if f >= 3]
    cnt_pref_ge2 = sum(1 for st in rec_prefs if len(pref_terms[st]) >= 2)
    frac_pref_ge2 = (cnt_pref_ge2 / len(rec_prefs)) if rec_prefs else 0.0
    mean_terms_pref = float(np.mean([len(pref_terms[st]) for st in rec_prefs])) if rec_prefs else 0.0

    # Metric 1B: Recurring L = 2..3 stems (freq >= 3) immediately before terminal
    rec_ngs = [ng for ng, f in ng_freq.items() if f >= 3]
    cnt_preterm_ge2 = sum(1 for ng in rec_ngs if len(preterm_ng_terms[ng]) >= 2)
    frac_preterm_ge2 = (cnt_preterm_ge2 / len(rec_ngs)) if rec_ngs else 0.0
    mean_terms_preterm = float(np.mean([len(preterm_ng_terms[ng]) for ng in rec_ngs])) if rec_ngs else 0.0

    # Metric 2: Cross-slot stem productivity (L = 2..3, freq >= 3, >= 2 positional offsets)
    cnt_cross_slot = sum(1 for ng in rec_ngs if len(ng_offsets[ng]) >= 2)
    frac_cross_slot = (cnt_cross_slot / len(rec_ngs)) if rec_ngs else 0.0

    # Metric 3 & 4: Pooled and (L, i)-stratified MI(pos_i; pos_{i+2}) and MI(pos_i; pos_{i+1})
    mi1_pooled = _mi_int_pairs(p1_a, p1_b)
    mi2_pooled = _mi_int_pairs(p2_a, p2_b)

    mi1_strat = (
        sum(len(al) * _mi_int_pairs(al, bl) for al, bl in by_li_1.values()) / max(1, len(p1_a))
    )
    mi2_strat = (
        sum(len(al) * _mi_int_pairs(al, bl) for al, bl in by_li_2.values()) / max(1, len(p2_a))
    )

    return {
        "n_rec_prefix_stems": float(len(rec_prefs)),
        "prefix_multi_suffix_count": float(cnt_pref_ge2),
        "prefix_multi_suffix_frac": float(frac_pref_ge2),
        "prefix_mean_top5_terminals": float(mean_terms_pref),
        "preterm_multi_suffix_count": float(cnt_preterm_ge2),
        "preterm_multi_suffix_frac": float(frac_preterm_ge2),
        "preterm_mean_top5_terminals": float(mean_terms_preterm),
        "n_rec_L2_3_stems": float(len(rec_ngs)),
        "cross_slot_stem_count": float(cnt_cross_slot),
        "cross_slot_stem_frac": float(frac_cross_slot),
        "mi_pos_i_i2_pooled": float(mi2_pooled),
        "mi_pos_i_i2_stratified": float(mi2_strat),
        "mi_pos_i_i1_pooled": float(mi1_pooled),
        "mi_pos_i_i1_stratified": float(mi1_strat),
        "unique_text_count": float(len({tuple(s) for s in seqs_int})),
    }


def run_test_8d_corpus(
    name: str,
    seqs: list[list[str]],
    rng: np.random.Generator,
    n_emblem: int = N_PERM,
) -> dict[str, Any]:
    """Run Test 8D Raghavendra 2026 Synthetic Emblem-Null Stress Test."""
    vocab = sorted({t for s in seqs for t in s})
    t2i = {t: i for i, t in enumerate(vocab)}
    seqs_int = [[t2i[t] for t in s] for s in seqs]

    term_counts = collections.Counter(s[-1] for s in seqs if s)
    top5_terminals = [t for t, _ in term_counts.most_common(5)]
    top5_int = {t2i[t] for t in top5_terminals}

    obs = _eval_8d_metrics_int(seqs_int, top5_int)

    # Exact empirical P(L) and exact multiset P(sign | L, pos) via without-replacement column permutation
    len_counts = collections.Counter(len(s) for s in seqs_int)
    slot_cols: dict[int, list[np.ndarray]] = {}
    for L in sorted(len_counts.keys()):
        sub = [s for s in seqs_int if len(s) == L]
        slot_cols[L] = [np.array([s[p] for s in sub], dtype=np.int32) for p in range(L)]

    metric_keys = list(obs.keys())
    synth_vals: dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_emblem):
        syn: list[list[int]] = []
        for L, cnt in len_counts.items():
            # Exact column permutation without replacement preserves exact empirical multiset per (L, pos)
            cols = [rng.permutation(col).tolist() for col in slot_cols[L]]
            for r in range(cnt):
                syn.append([cols[p][r] for p in range(L)])
        res_s = _eval_8d_metrics_int(syn, top5_int)
        for k in metric_keys:
            synth_vals[k].append(res_s[k])

    # Primary 4-metric family for BH-FDR (one primary statistic per metric, plus all auxiliary metrics)
    primary_metrics = [
        "prefix_multi_suffix_frac",
        "cross_slot_stem_frac",
        "mi_pos_i_i2_stratified",
        "mi_pos_i_i1_stratified",
    ]
    all_tested_metrics = [
        "prefix_multi_suffix_frac",
        "prefix_multi_suffix_count",
        "prefix_mean_top5_terminals",
        "preterm_multi_suffix_frac",
        "preterm_mean_top5_terminals",
        "cross_slot_stem_frac",
        "cross_slot_stem_count",
        "mi_pos_i_i2_pooled",
        "mi_pos_i_i2_stratified",
        "mi_pos_i_i1_pooled",
        "mi_pos_i_i1_stratified",
    ]

    prim_ps = [p_perm_ge(obs[k], synth_vals[k]) for k in primary_metrics]
    prim_qs = exp05.benjamini_hochberg(prim_ps)

    all_ps = [p_perm_ge(obs[k], synth_vals[k]) for k in all_tested_metrics]
    all_qs = exp05.benjamini_hochberg(all_ps)

    def _summarize(keys: list[str], ps: list[float], qs: list[float]) -> dict[str, Any]:
        out = {}
        for k, pv, qv in zip(keys, ps, qs):
            arr = np.asarray(synth_vals[k], dtype=np.float64)
            arr_100 = arr[:100]
            sig = bool(qv <= Q_FDR)
            out[k] = {
                "observed": round(obs[k], 4),
                "synth_2000_mean": round(float(np.mean(arr)), 4),
                "synth_2000_sd": round(float(np.std(arr)), 4),
                "synth_first100_mean": round(float(np.mean(arr_100)), 4),
                "synth_first100_sd": round(float(np.std(arr_100)), 4),
                "z_score": round(z_score(obs[k], arr), 3),
                "p_perm_greater": round(pv, 6),
                "q_bh": round(qv, 6),
                "significant_q01": sig,
                "verdict": "PASS" if sig else "FALSIFIED / NULL",
            }
        return out

    return {
        "corpus_name": name,
        "n_texts": len(seqs),
        "n_emblem_corpora": n_emblem,
        "top5_terminals": [{"sign": t, "count": int(c)} for t, c in term_counts.most_common(5)],
        "length_distribution": {str(L): int(c) for L, c in sorted(len_counts.items())},
        "observed_all": {k: round(v, 4) for k, v in obs.items()},
        "synth_unique_text_count_2000_mean": round(float(np.mean(synth_vals["unique_text_count"])), 2),
        "primary_4metric_fdr": _summarize(primary_metrics, prim_ps, prim_qs),
        "extended_metrics_fdr": _summarize(all_tested_metrics, all_ps, all_qs),
    }


# ---------------------------------------------------------------------------
# Markdown Report Generation
# ---------------------------------------------------------------------------

def generate_markdown(res: dict[str, Any]) -> str:
    """Build clean Markdown report with strict sign-system prefixes and zero prose decipherment."""
    meta = res["metadata"]
    cnts = res["corpora_counts"]
    lines = [
        "# Experiment 8: Compositional Grammar & Emblem-Null Stress Tests (`SEAL:S`)",
        "",
        f"- **Generated UTC:** `{meta['generated_utc']}`",
        f"- **Seed:** `{meta['seed']}` | **Permutations / Synthetic Corpora:** `n = {meta['n_perm']}` | **BH-FDR Threshold:** `q_BH <= {meta['q_fdr']}`",
        "- **Protocol:** Strict `SEAL:S` artifact isolation (zero tablet contamination), dual-level accounting (Full vs. Strict `(type, site, seq)` Dedup), strict catalog prefixes (`ICIT:`, `HYB:`, `M77:`), zero phonetic/translation claims.",
        "",
        "## 0. Verified Corpus Counts",
        "",
        "| Corpus Tier | Full Count | Strict `(type, site, seq)` Dedup | Global `seq` Dedup | Notes |",
        "|---|---:|---:|---:|---|",
        f"| `Raw ICIT SEAL:S` | {cnts['icit_seal_s_full']} | {cnts['icit_seal_s_dedup_type_site_seq']} | {cnts['icit_seal_s_dedup_global_seq']} | Primary domestic intact `SEAL:S` |",
        f"| `HYB SEAL:S` | {cnts['hyb_seal_s_full']} | {cnts['hyb_seal_s_dedup_type_site_seq']} | {cnts['hyb_seal_s_dedup_global_seq']} | Canonical hybrid signlist `SEAL:S` |",
        f"| `M77_projected_SEAL_S` | {cnts['m77_projected_seal_s_full']} | {cnts['m77_projected_seal_s_dedup_type_site_seq']} | {cnts['m77_projected_seal_s_dedup_global_seq']} | Unambiguous `icit_to_m77_unambiguous` projection |",
        f"| `M77_native_singleface_no328` | {cnts['m77_native_singleface_no328_full']} | — | {cnts['m77_native_singleface_no328_dedup']} | Sensitivity (`object_type=unknown`, `.0` IDs, no `M77:328`/`MSg0`) |",
        "",
        "---",
        "## 1. Test 8A: Harris Successor/Predecessor Variety + PMI Block Segmentation",
        "",
        "Boundary sharpness is evaluated both **in-sample** (noting finite-sample singleton PMI inflation and terminal-unfreezing in shuffles) and via **2-fold out-of-sample cross-validation** (`train` learns SV/PV/PMI boundaries, `held-out` measures `SV`, `H_right`, `PV`, `H_left`, and `PMI`) against `n = 2,000` within-text shuffles.",
        "",
        "| Corpus | `n_texts` | `n_stems` (`L=2..4, freq>=3`) | Null `n_stems` (`p`) | CV `ΔPMI` (`q_BH`) | CV `ΔH_right` (`q_BH`) | CV `ΔH_left` (`q_BH`) | CV `ΔPV` (`q_BH`) | CV `ΔSV` (`q_BH`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key, r8a in res["test_8a"].items():
        ht_in = r8a["hypothesis_tests"]["insample"]
        ht_cv = r8a["hypothesis_tests"]["cv_2fold"]
        st_t = ht_in["n_recurring_blocks_L2_4_ge3"]
        lines.append(
            f"| `{key}` | {r8a['n_texts']} | {int(st_t['observed'])} | {st_t['null_mean']:.1f} (`q={st_t['q_bh']:.4f}`) | "
            f"{ht_cv['delta_pmi']['observed']:+.3f} vs {ht_cv['delta_pmi']['null_mean']:+.3f} (`{ht_cv['delta_pmi']['q_bh']:.4f}`) | "
            f"{ht_cv['delta_h_right']['observed']:+.3f} vs {ht_cv['delta_h_right']['null_mean']:+.3f} (`{ht_cv['delta_h_right']['q_bh']:.4f}`) | "
            f"{ht_cv['delta_h_left']['observed']:+.3f} vs {ht_cv['delta_h_left']['null_mean']:+.3f} (`{ht_cv['delta_h_left']['q_bh']:.4f}`) | "
            f"{ht_cv['delta_pv']['observed']:+.2f} vs {ht_cv['delta_pv']['null_mean']:+.2f} (`{ht_cv['delta_pv']['q_bh']:.4f}`) | "
            f"{ht_cv['delta_sv']['observed']:+.2f} vs {ht_cv['delta_sv']['null_mean']:+.2f} (`{ht_cv['delta_sv']['q_bh']:.4f}`) |"
        )

    lines.extend([
        "",
        "### Top 15 Segmented Recurring Stems (`Raw ICIT` Dedup `SEAL:S`, `L = 2..4`, `freq >= 3`)",
        "",
        "| Rank | Stem Sequence | Segmented Freq | Corpus Substring Freq | `M77:` Concordances | Top Right Neighbors |",
        "|---:|---|---:|---:|---|---|",
    ])
    for idx, st in enumerate(res["test_8a"]["icit_seal_s_dedup"]["stem_inventory"][:15], start=1):
        m77_str = " ".join(c.get("m77_display") or "n/a" for c in st["concordances"])
        rn_str = ", ".join(f"`{x['token']}`({x['count']})" for x in st["top5_right_neighbors"][:3])
        lines.append(
            f"| {idx} | `{' '.join(st['stem'])}` | {st['segmented_freq']} | {st['corpus_substring_freq']} | `{m77_str}` | {rn_str} |"
        )

    lines.extend([
        "",
        "---",
        "## 2. Test 8B: Syntactic Dissection of `M77:099` / `ICIT:002` / `HYB:002`",
        "",
        "- Note: `M77_projected_SEAL_S` contains `0` occurrences of `M77:099` because `ICIT:002` maps ambiguously to `M77:099` / `M77:100`.",
        "",
        "| Corpus & Pivot | `n_med` | `Left_Block` Attest (`q_BH`) | `Right_Block` Attest (`q_BH`) | `Joint_Block` Attest (`q_BH`) | `Left_2` Attest (`q_BH`) | `H(R1)` (`q_BH`) | `excess_MI` vs Med Ctrl (`q_BH`) | `excess_NMI` vs Med Ctrl (`q_BH`) | Within-Pivot `excess_MI` (`p_dep`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, r8b in res["test_8b"].items():
        mt = r8b["matched_medial_control_tests"]
        wi = r8b["within_pivot_conditional_independence_test"]
        lines.append(
            f"| `{key}` (`{r8b['pivot_sign']}`) | {r8b['n_medial_texts']} | "
            f"{mt['left_block_attest_rate']['observed']:.3f} vs {mt['left_block_attest_rate']['null_mean']:.3f} (`{mt['left_block_attest_rate']['q_bh']:.4f}`) | "
            f"{mt['right_block_attest_rate']['observed']:.3f} vs {mt['right_block_attest_rate']['null_mean']:.3f} (`{mt['right_block_attest_rate']['q_bh']:.4f}`) | "
            f"{mt['joint_full_block_attest_rate']['observed']:.3f} vs {mt['joint_full_block_attest_rate']['null_mean']:.3f} (`{mt['joint_full_block_attest_rate']['q_bh']:.4f}`) | "
            f"{mt['left_2sign_attest_rate']['observed']:.3f} vs {mt['left_2sign_attest_rate']['null_mean']:.3f} (`{mt['left_2sign_attest_rate']['q_bh']:.4f}`) | "
            f"{mt['h_right1_bits']['observed']:.2f} vs {mt['h_right1_bits']['null_mean']:.2f} (`{mt['h_right1_bits']['q_bh']:.4f}`) | "
            f"{mt['excess_mi_left1_right1_given_pivot']['observed']:+.3f} vs {mt['excess_mi_left1_right1_given_pivot']['null_mean']:+.3f} (`{mt['excess_mi_left1_right1_given_pivot']['q_bh']:.4f}`) | "
            f"{mt['excess_nmi_left1_right1_given_pivot']['observed']:+.3f} vs {mt['excess_nmi_left1_right1_given_pivot']['null_mean']:+.3f} (`{mt['excess_nmi_left1_right1_given_pivot']['q_bh']:.4f}`) | "
            f"{wi['excess_mi_bits']:+.3f} (`p={wi['p_perm_dependent']:.4f}`) |"
        )

    lines.extend([
        "",
        "### Top `ICIT:817/861 -> ICIT:002 -> [Right]` (`M77:267 -> M77:099 -> [Right]`) Sequences (`Raw ICIT` Dedup `SEAL:S`)",
        "",
        "| Count | `ICIT:` Sequence (R->L) | `M77:` Concordance Mapping | Sites |",
        "|---:|---|---|---|",
    ])
    for pat in res["test_8b"]["icit_seal_s_dedup"]["top30_target_left_to_pivot_right_sequences"][:12]:
        lines.append(
            f"| {pat['count']} | `{' '.join(pat['seq'])}` | `{' '.join(pat['m77_concordance_seq'])}` | `{pat['sites']}` |"
        )

    lines.extend([
        "",
        "---",
        "## 3. Test 8C: Distributional Substitutability (Fish & Non-Fish Slot Audit)",
        "",
        "| Corpus | `n_fish (>=10)` | `[L;R]` PPMI Cosine vs Uniform (`q_BH`) | `[L;R]` PPMI Cosine vs Freq-Matched (`q_BH`) | `(L,R)` Joint PPMI vs Uniform (`q_BH`) | `(L,R)` Joint PPMI vs Freq-Matched (`q_BH`) |",
        "|---|---:|---|---|---|---|",
    ])
    for key, r8c in res["test_8c"].items():
        ct = r8c["cohesion_tests"]
        lines.append(
            f"| `{key}` | {r8c['n_fish_signs_freq_ge10']} | "
            f"{ct['uniform_LR_PPMI']['observed_mean_cosine']:.4f} vs {ct['uniform_LR_PPMI']['null_mean']:.4f} (`{ct['uniform_LR_PPMI']['q_bh']:.4f}`) | "
            f"{ct['freq_matched_LR_PPMI']['observed_mean_cosine']:.4f} vs {ct['freq_matched_LR_PPMI']['null_mean']:.4f} (`{ct['freq_matched_LR_PPMI']['q_bh']:.4f}`) | "
            f"{ct['uniform_joint_LR_PPMI']['observed_mean_cosine']:.4f} vs {ct['uniform_joint_LR_PPMI']['null_mean']:.4f} (`{ct['uniform_joint_LR_PPMI']['q_bh']:.4f}`) | "
            f"{ct['freq_matched_joint_LR_PPMI']['observed_mean_cosine']:.4f} vs {ct['freq_matched_joint_LR_PPMI']['null_mean']:.4f} (`{ct['freq_matched_joint_LR_PPMI']['q_bh']:.4f}`) |"
        )

    lines.extend([
        "",
        "### Top 15 Non-Fish Substitutes in Fish `[L _ R]` Contexts (`Raw ICIT` Dedup `SEAL:S`)",
        "",
        "| Rank | `ICIT:` Sign | `HYB:` | `M77:` Conc. | Freq | `cos([L;R])` | `cos(L,R)` | Top Shared `[L _ R]` Frames |",
        "|---:|---|---|---|---:|---:|---:|---|",
    ])
    for idx, nf in enumerate(res["test_8c"]["icit_seal_s_dedup"]["top15_non_fish_substitutes"], start=1):
        conc = nf["concordance"]
        frames_str = "; ".join(
            f"`[{sh['left']} _ {sh['right']}]`({sh['sign_frame_count']}/{sh['fish_frame_count']})"
            for sh in nf["top_shared_frames"][:3]
        )
        lines.append(
            f"| {idx} | `{nf['sign_id']}` | `{conc['hyb_id']}` | `{conc.get('m77_display')}` | {nf['freq']} | "
            f"{nf['cos_LR_ppmi']:.4f} | {nf['cos_joint_ppmi']:.4f} | {frames_str} |"
        )

    lines.extend([
        "",
        "---",
        "## 4. Test 8D: Raghavendra 2026 Synthetic Emblem-Null Stress Test (`n_emblem = 2,000`)",
        "",
        "| Corpus | Metric | Observed | Synth `2,000` Mean ± SD | Synth First `100` Mean ± SD | `z` | `p_perm` | `q_BH` | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for key, r8d in res["test_8d"].items():
        for mk, mv in r8d["primary_4metric_fdr"].items():
            lines.append(
                f"| `{key}` | `{mk}` | {mv['observed']:.4f} | {mv['synth_2000_mean']:.4f} ± {mv['synth_2000_sd']:.4f} | "
                f"{mv['synth_first100_mean']:.4f} ± {mv['synth_first100_sd']:.4f} | {mv['z_score']:+.2f} | "
                f"{mv['p_perm_greater']:.5f} | {mv['q_bh']:.5f} | **`{mv['verdict']}`** |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    signlist = json.loads(SIGNLIST_PATH.read_text(encoding="utf-8"))
    data = load_all_datasets(signlist)
    rng = np.random.default_rng(SEED)

    icit_ts_seqs = [r["seq"] for r in data["icit_ts"]]
    icit_full_seqs = [r["seq"] for r in data["icit_full"]]
    hyb_ts_seqs = [r["seq"] for r in data["hyb_ts"]]
    hyb_full_seqs = [r["seq"] for r in data["hyb_full"]]
    m77_proj_ts_seqs = [r["seq"] for r in data["m77_proj_ts"]]
    m77_proj_full_seqs = [r["seq"] for r in data["m77_proj_full"]]
    m77_nat_dedup_seqs = data["m77_native_dedup_seqs"]
    m77_nat_full_seqs = [r["seq"] for r in data["m77_native_full_recs"]]

    # Test 8A
    print("Running Test 8A...")
    res_8a = {
        "icit_seal_s_dedup": run_test_8a_corpus("icit_seal_s_dedup", icit_ts_seqs, signlist, rng, N_PERM),
        "icit_seal_s_full": run_test_8a_corpus("icit_seal_s_full", icit_full_seqs, signlist, rng, N_PERM),
        "hyb_seal_s_dedup": run_test_8a_corpus("hyb_seal_s_dedup", hyb_ts_seqs, signlist, rng, N_PERM),
        "hyb_seal_s_full": run_test_8a_corpus("hyb_seal_s_full", hyb_full_seqs, signlist, rng, N_PERM),
        "m77_projected_seal_s_dedup": run_test_8a_corpus("m77_projected_seal_s_dedup", m77_proj_ts_seqs, signlist, rng, N_PERM),
        "m77_projected_seal_s_full": run_test_8a_corpus("m77_projected_seal_s_full", m77_proj_full_seqs, signlist, rng, N_PERM),
        "m77_native_dedup_singleface_no328": run_test_8a_corpus("m77_native_dedup_singleface_no328", m77_nat_dedup_seqs, signlist, rng, N_PERM),
    }

    # Test 8B
    print("Running Test 8B...")
    res_8b = {
        "icit_seal_s_dedup": run_test_8b_corpus(
            "icit_seal_s_dedup", icit_ts_seqs, "ICIT:002", signlist, rng, N_PERM, data["icit_ts"]
        ),
        "icit_seal_s_full": run_test_8b_corpus(
            "icit_seal_s_full", icit_full_seqs, "ICIT:002", signlist, rng, N_PERM, data["icit_full"]
        ),
        "hyb_seal_s_dedup": run_test_8b_corpus(
            "hyb_seal_s_dedup", hyb_ts_seqs, "HYB:002", signlist, rng, N_PERM, data["hyb_ts"]
        ),
        "hyb_seal_s_full": run_test_8b_corpus(
            "hyb_seal_s_full", hyb_full_seqs, "HYB:002", signlist, rng, N_PERM, data["hyb_full"]
        ),
        "m77_native_dedup_singleface_no328": run_test_8b_corpus(
            "m77_native_dedup_singleface_no328", m77_nat_dedup_seqs, "M77:099", signlist, rng, N_PERM, None
        ),
        "m77_native_full_singleface_no328": run_test_8b_corpus(
            "m77_native_full_singleface_no328", m77_nat_full_seqs, "M77:099", signlist, rng, N_PERM, data["m77_native_full_recs"]
        ),
    }

    # Test 8C
    print("Running Test 8C...")
    icit_to_hyb = signlist["icit_to_hyb"]
    fish_hyb_all = sorted({icit_to_hyb.get(t, f"HYB:{t.split(':')[1]}") for t in FISH_ICIT_ALL})
    res_8c = {
        "icit_seal_s_dedup": run_test_8c_corpus("icit_seal_s_dedup", icit_ts_seqs, FISH_ICIT_ALL, signlist, rng, N_PERM),
        "icit_seal_s_full": run_test_8c_corpus("icit_seal_s_full", icit_full_seqs, FISH_ICIT_ALL, signlist, rng, N_PERM),
        "hyb_seal_s_dedup": run_test_8c_corpus("hyb_seal_s_dedup", hyb_ts_seqs, fish_hyb_all, signlist, rng, N_PERM),
        "hyb_seal_s_full": run_test_8c_corpus("hyb_seal_s_full", hyb_full_seqs, fish_hyb_all, signlist, rng, N_PERM),
        "m77_projected_seal_s_dedup": run_test_8c_corpus("m77_projected_seal_s_dedup", m77_proj_ts_seqs, FISH_M77_ALL, signlist, rng, N_PERM),
        "m77_projected_seal_s_full": run_test_8c_corpus("m77_projected_seal_s_full", m77_proj_full_seqs, FISH_M77_ALL, signlist, rng, N_PERM),
        "m77_native_dedup_singleface_no328": run_test_8c_corpus("m77_native_dedup_singleface_no328", m77_nat_dedup_seqs, FISH_M77_ALL, signlist, rng, N_PERM),
    }

    # Test 8D
    print("Running Test 8D...")
    res_8d = {
        "icit_seal_s_dedup": run_test_8d_corpus("icit_seal_s_dedup", icit_ts_seqs, rng, N_PERM),
        "icit_seal_s_full": run_test_8d_corpus("icit_seal_s_full", icit_full_seqs, rng, N_PERM),
        "hyb_seal_s_dedup": run_test_8d_corpus("hyb_seal_s_dedup", hyb_ts_seqs, rng, N_PERM),
        "hyb_seal_s_full": run_test_8d_corpus("hyb_seal_s_full", hyb_full_seqs, rng, N_PERM),
        "m77_native_dedup_singleface_no328": run_test_8d_corpus("m77_native_dedup_singleface_no328", m77_nat_dedup_seqs, rng, N_PERM),
    }

    out_payload = {
        "metadata": {
            "experiment": "Exp 8: Compositional Grammar & Emblem-Null Stress Tests",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "m77_native_sensitivity_note": (
                "m77_native_dedup_singleface_no328 uses single-face (.0) undamaged non-external "
                "M77 texts without MSg0 or M77:328; object_type is 'unknown' in the M77 CSV."
            ),
            "m77_projected_099_note": (
                "M77_projected_SEAL_S contains 0 occurrences of M77:099 because ICIT:002 maps "
                "ambiguously to ['M77:099', 'M77:100'] in canonical_hybrid_signlist.json."
            ),
        },
        "corpora_counts": data["counts_summary"],
        "test_8a": res_8a,
        "test_8b": res_8b,
        "test_8c": res_8c,
        "test_8d": res_8d,
        "stem_inventory_dedup_seal_s": {
            "raw_icit": res_8a["icit_seal_s_dedup"]["stem_inventory"],
            "hyb": res_8a["hyb_seal_s_dedup"]["stem_inventory"],
            "m77_projected_seal_s": res_8a["m77_projected_seal_s_dedup"]["stem_inventory"],
            "m77_native_dedup_singleface_no328": res_8a["m77_native_dedup_singleface_no328"]["stem_inventory"],
        },
        "sheet05_export": {
            "fish_cluster": {
                "raw_icit": res_8c["icit_seal_s_dedup"]["fish_cluster"],
                "hyb": res_8c["hyb_seal_s_dedup"]["fish_cluster"],
                "m77_projected_seal_s": res_8c["m77_projected_seal_s_dedup"]["fish_cluster"],
                "m77_native_dedup_singleface_no328": res_8c["m77_native_dedup_singleface_no328"]["fish_cluster"],
            },
            "top15_non_fish_substitutes": {
                "raw_icit": res_8c["icit_seal_s_dedup"]["top15_non_fish_substitutes"],
                "hyb": res_8c["hyb_seal_s_dedup"]["top15_non_fish_substitutes"],
                "m77_projected_seal_s": res_8c["m77_projected_seal_s_dedup"]["top15_non_fish_substitutes"],
                "m77_native_dedup_singleface_no328": res_8c["m77_native_dedup_singleface_no328"]["top15_non_fish_substitutes"],
            },
            "top_267_099_right_sequences": {
                "raw_icit_817_861_to_002_right_dedup": res_8b["icit_seal_s_dedup"]["top30_target_left_to_pivot_right_sequences"],
                "raw_icit_817_861_to_002_right_full": res_8b["icit_seal_s_full"]["top30_target_left_to_pivot_right_sequences"],
                "m77_native_267_to_099_right_dedup": res_8b["m77_native_dedup_singleface_no328"]["top30_target_left_to_pivot_right_sequences"],
            },
        },
    }

    clean_payload = sanitize_json(out_payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(clean_payload, indent=2, allow_nan=False), encoding="utf-8")
    OUT_MD.write_text(generate_markdown(clean_payload), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
