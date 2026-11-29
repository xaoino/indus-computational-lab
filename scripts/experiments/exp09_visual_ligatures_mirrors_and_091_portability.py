"""Experiment 9: Visual Ligatures/Modifiers, Mirrored Asymmetric Signs, and ICIT:091 Portability.

Mandatory Protocol (per GEMINI.md & Phase 5):
- Zero prose decipherment, zero phonetic readings, etymologies, or translations.
- Ignore `sanskrit` and `translation` columns in ICIT CSV.
- Strict sign-system prefix isolation (`ICIT:`, `HYB:`, `M77:`, `Parpola:`).
  Never emit unprefixed raw integer sign IDs in code, JSON, or Markdown.
- Fixed seed = 20261209, n_perm = 2,000 Monte Carlo permutations, Benjamini-Hochberg FDR (q <= 0.01).
- Dual-Level Accounting: Full Token Corpus AND Strict Exact-Text Deduplicated Corpus
  (`(type, site, seq)` in ICIT/HYB; `seq` in M77) for every distributional/portability test.
- Honest reporting of NULL / FALSIFIED outcomes whenever tests fail q_BH <= 0.01.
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

import cv2
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import exp05_ventris_site_paradigms_and_strokes as exp05  # noqa: E402
import exp05c_dedup_audit as exp05c  # noqa: E402

PNG_DIR = ROOT / "external_corpora" / "m77_pngs"
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
SIGNLIST_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"

OUT_JSON = ROOT / "reports" / "exp09_visual_ligatures_mirrors_and_091_portability.json"
OUT_MD = ROOT / "reports" / "exp09_visual_ligatures_mirrors_and_091_portability.md"

SEED = 20261209
N_PERM = 2000
Q_FDR = 0.01
MIN_FREQ = 5
LM_ALPHA = 0.1

POSITION_SLOTS = ["solo", "initial", "medial", "final"]

MODIFIER_FAMILIES_M77: dict[str, dict[str, Any]] = {
    "Fish": {
        "base": "M77:059",
        "modifiers": [f"M77:{i:03d}" for i in range(60, 73)],
    },
    "Jar": {
        "base": "M77:342",
        "modifiers": [f"M77:{i:03d}" for i in range(343, 348)],
    },
    "Person_Man": {
        "base": "M77:001",
        "modifiers": [f"M77:{i:03d}" for i in range(2, 49)],
    },
}


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    return exp05.benjamini_hochberg(p_values)


def load_mask64(sign_num: int) -> np.ndarray:
    """Load an M77 PNG, crop foreground (>127), aspect-preserving resize to max=64, center-pad to 64x64."""
    fp = PNG_DIR / f"{sign_num}.png"
    arr = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(f"Missing M77 PNG: {fp}")
    fg = arr > 127
    ys, xs = np.where(fg)
    if len(ys) == 0:
        raise ValueError(f"Empty foreground in {fp}")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = (fg[y0:y1, x0:x1].astype(np.uint8)) * 255
    h, w = crop.shape
    scale = 64.0 / max(h, w)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA) >= 128
    if not resized.any():
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST) >= 128
    canvas = np.zeros((64, 64), dtype=bool)
    top = (64 - nh) // 2
    left = (64 - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def compute_log_hu_vector(mask: np.ndarray) -> np.ndarray:
    """Compute L2-normalized log-transformed 7 Hu moments for a 64x64 binary mask."""
    moments = cv2.moments(mask.astype(np.float64))
    hu = cv2.HuMoments(moments).flatten()
    log_hu = np.zeros(7, dtype=np.float64)
    for k, val in enumerate(hu):
        if val != 0.0:
            log_hu[k] = -math.copysign(1.0, val) * math.log10(max(abs(val), 1e-30))
    norm = float(np.linalg.norm(log_hu))
    if norm > 0.0:
        log_hu /= norm
    return log_hu


def shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift a 64x64 boolean mask by (dx, dy) without wraparound."""
    out = np.zeros_like(mask)
    x0_src = max(0, -dx)
    x1_src = min(64, 64 - dx)
    x0_dst = max(0, dx)
    x1_dst = min(64, 64 + dx)
    y0_src = max(0, -dy)
    y1_src = min(64, 64 - dy)
    y0_dst = max(0, dy)
    y1_dst = min(64, 64 + dy)
    if x1_src > x0_src and y1_src > y0_src:
        out[y0_dst:y1_dst, x0_dst:x1_dst] = mask[y0_src:y1_src, x0_src:x1_src]
    return out


def build_reverse_concordance(signlist: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic M77 -> ICIT / HYB mappings from canonical_hybrid_signlist.json."""
    m77_to_icit_unamb: dict[str, list[str]] = collections.defaultdict(list)
    for ic, m77 in signlist["icit_to_m77_unambiguous"].items():
        m77_to_icit_unamb[m77].append(ic)
    m77_to_icit_cand: dict[str, list[str]] = collections.defaultdict(list)
    for ic, ms in signlist["icit_to_m77_candidates"].items():
        for m77 in ms:
            m77_to_icit_cand[m77].append(ic)
    return {
        "m77_to_icit_unamb": {k: sorted(v) for k, v in m77_to_icit_unamb.items()},
        "m77_to_icit_cand": {k: sorted(v) for k, v in m77_to_icit_cand.items()},
        "icit_to_hyb": signlist["icit_to_hyb"],
        "icit_to_m77_unamb": signlist["icit_to_m77_unambiguous"],
        "icit_to_m77_cand": signlist["icit_to_m77_candidates"],
    }


def resolve_m77_label_for_icit(
    icit_tok: str,
    conc: dict[str, Any],
) -> str:
    """Resolve an ICIT sign to its unambiguous M77 token or explicit candidate/unmapped label."""
    u = conc["icit_to_m77_unamb"].get(icit_tok)
    if u:
        return u
    cands = conc["icit_to_m77_cand"].get(icit_tok, [])
    if cands:
        return "/".join(cands[:3]) + ("..." if len(cands) > 3 else "")
    return f"NO_M77({icit_tok})"


def load_all_corpora_with_dir(signlist: dict[str, Any]) -> dict[str, Any]:
    """Load domestic intact ICIT/HYB (with dir.), full ICIT rows, and M77 corpus."""
    base = exp05.load_corpora(signlist)
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)
    icit_to_hyb = signlist["icit_to_hyb"]

    # Enrich domestic intact records with normalized dir.
    dom_dir_by_id: dict[str, str] = {}
    all_icit_parsed: list[dict[str, Any]] = []
    for _, row in icit_df.iterrows():
        raw_dir = row["dir."].strip()
        norm_dir = "R/L" if raw_dir.upper() == "R/L" else raw_dir
        dom_dir_by_id[row["id"]] = norm_dir
        txt = row["text"]
        digits = re.findall(r"\d+", txt)
        rev_seq = [f"ICIT:{d.zfill(3)}" for d in reversed(digits)]
        all_icit_parsed.append({
            "id": row["id"],
            "site": row["site"],
            "region": row["region"],
            "type": row["type"],
            "bucket": exp05.map_artifact_bucket(row["type"]),
            "complete": row["complete"],
            "dir": norm_dir,
            "raw_text": txt,
            "seq_reversed_all_digits": rev_seq,
        })

    for rec in base["icit_records"]:
        rec["dir"] = dom_dir_by_id.get(rec["id"], "-")
    for rec in base["hyb_records"]:
        rec["dir"] = dom_dir_by_id.get(rec["id"], "-")

    # M77 metadata records (for co-occurrence and provenance)
    m77_df = pd.read_csv(RAW_M77, dtype=str, keep_default_na=False)
    m77_records: list[dict[str, Any]] = []
    for _, row in m77_df.iterrows():
        if re.match(r"^(98|99)\d+", row["inscription_id"]):
            continue
        if row["damaged"] == "True":
            continue
        raw_toks = row["sign_sequence"].split()
        if not raw_toks or "MSg0" in raw_toks:
            continue
        seq = [f"M77:{t[3:].zfill(3)}" for t in raw_toks]
        m77_records.append({
            "id": row["inscription_id"],
            "site": row.get("site", ""),
            "type": row.get("object_type", ""),
            "seq": seq,
        })

    return {
        **base,
        "all_icit_parsed": all_icit_parsed,
        "m77_records": m77_records,
        "icit_to_hyb": icit_to_hyb,
    }


# ---------------------------------------------------------------------------
# Distributional Feature Matrices (Test 9A)
# ---------------------------------------------------------------------------

def build_distributional_model(seqs: list[list[str]], min_freq: int = MIN_FREQ) -> dict[str, Any]:
    """Compute 4-slot positional distributions and [Left ; Right] PPMI vectors for signs with freq >= min_freq."""
    freq = collections.Counter()
    pos_counts: dict[str, np.ndarray] = {}
    ctx_counts: dict[tuple[str, str], int] = collections.Counter()
    sign_ctx_totals: collections.Counter[str] = collections.Counter()
    ctx_totals: collections.Counter[str] = collections.Counter()
    total_ctx_events = 0

    for seq in seqs:
        L = len(seq)
        for idx, tok in enumerate(seq):
            freq[tok] += 1
            if tok not in pos_counts:
                pos_counts[tok] = np.zeros(4, dtype=np.float64)
            if L == 1:
                slot = 0
            elif idx == 0:
                slot = 1
            elif idx == L - 1:
                slot = 3
            else:
                slot = 2
            pos_counts[tok][slot] += 1.0

            l_ctx = f"L:{seq[idx - 1]}" if idx > 0 else "L:<START>"
            r_ctx = f"R:{seq[idx + 1]}" if idx + 1 < L else "R:<END>"
            for c in (l_ctx, r_ctx):
                ctx_counts[(tok, c)] += 1
                sign_ctx_totals[tok] += 1
                ctx_totals[c] += 1
                total_ctx_events += 1

    vocab = sorted([s for s, c in freq.items() if c >= min_freq])
    s2i = {s: i for i, s in enumerate(vocab)}
    n_v = len(vocab)

    # 4-slot probability matrix (n_v x 4)
    pos_probs = np.zeros((n_v, 4), dtype=np.float64)
    for i, s in enumerate(vocab):
        vec = pos_counts[s]
        pos_probs[i] = vec / vec.sum()

    # Positional cosine matrix
    pos_norms = np.linalg.norm(pos_probs, axis=1, keepdims=True)
    pos_norms = np.where(pos_norms > 0, pos_norms, 1.0)
    pos_unit = pos_probs / pos_norms
    pos_cos_mat = np.clip(pos_unit @ pos_unit.T, 0.0, 1.0)

    # Positional JSD matrix (base-2, in [0, 1])
    pos_jsd_mat = np.zeros((n_v, n_v), dtype=np.float64)
    eps = 1e-15
    for i in range(n_v):
        pi = pos_probs[i]
        for j in range(i + 1, n_v):
            pj = pos_probs[j]
            m = 0.5 * (pi + pj)
            kl_i = float(np.sum(np.where(pi > 0, pi * np.log2(np.maximum(pi, eps) / np.maximum(m, eps)), 0.0)))
            kl_j = float(np.sum(np.where(pj > 0, pj * np.log2(np.maximum(pj, eps) / np.maximum(m, eps)), 0.0)))
            jsd = max(0.0, min(1.0, 0.5 * (kl_i + kl_j)))
            pos_jsd_mat[i, j] = jsd
            pos_jsd_mat[j, i] = jsd

    # PPMI matrix over all observed contexts
    all_ctxs = sorted(ctx_totals.keys())
    c2j = {c: j for j, c in enumerate(all_ctxs)}
    ppmi_mat = np.zeros((n_v, len(all_ctxs)), dtype=np.float64)
    if total_ctx_events > 0:
        for (s, c), cnt in ctx_counts.items():
            if s not in s2i:
                continue
            i = s2i[s]
            j = c2j[c]
            p_sc = cnt / total_ctx_events
            p_s = sign_ctx_totals[s] / total_ctx_events
            p_c = ctx_totals[c] / total_ctx_events
            val = math.log2(p_sc / (p_s * p_c))
            if val > 0.0:
                ppmi_mat[i, j] = val

    ppmi_norms = np.linalg.norm(ppmi_mat, axis=1, keepdims=True)
    ppmi_norms = np.where(ppmi_norms > 0, ppmi_norms, 1.0)
    ppmi_unit = ppmi_mat / ppmi_norms
    ppmi_cos_mat = np.clip(ppmi_unit @ ppmi_unit.T, 0.0, 1.0)

    # Frequency quantile bins (5 strata)
    freqs_arr = np.array([freq[s] for s in vocab], dtype=np.float64)
    if n_v >= 5:
        ranks = np.argsort(np.argsort(freqs_arr))
        bins = (ranks * 5) // n_v
    else:
        bins = np.zeros(n_v, dtype=int)

    return {
        "vocab": vocab,
        "s2i": s2i,
        "freq": {s: int(freq[s]) for s in vocab},
        "bins": bins,
        "pos_probs": pos_probs,
        "pos_cos_mat": pos_cos_mat,
        "pos_jsd_mat": pos_jsd_mat,
        "ppmi_cos_mat": ppmi_cos_mat,
    }


# ---------------------------------------------------------------------------
# Test 9A: Visual Modification vs. Distributional Conservation
# ---------------------------------------------------------------------------

def run_test_9a(
    corpora: dict[str, Any],
    conc: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Execute Test 9A across all 417 M77 PNGs and dual-level M77/ICIT/HYB corpora."""
    # 1. Preprocess all 417 PNGs
    masks: dict[str, np.ndarray] = {}
    hu_vecs: dict[str, np.ndarray] = {}
    fg_counts: dict[str, int] = {}
    for idx in range(1, 418):
        tok = f"M77:{idx:03d}"
        m = load_mask64(idx)
        masks[tok] = m
        hu_vecs[tok] = compute_log_hu_vector(m)
        fg_counts[tok] = int(m.sum())

    def visual_pair_metrics(a: str, b: str) -> dict[str, float]:
        ma = masks[a]
        mb = masks[b]
        inter = int((ma & mb).sum())
        sa = fg_counts[a]
        sb = fg_counts[b]
        union = sa + sb - inter
        iou = (inter / union) if union > 0 else 0.0
        cont = (inter / min(sa, sb)) if min(sa, sb) > 0 else 0.0
        hu_cos = float(np.dot(hu_vecs[a], hu_vecs[b]))
        return {
            "iou": round(iou, 4),
            "containment": round(cont, 4),
            "hu_cosine": round(hu_cos, 4),
        }

    # 2. Automated pairwise visual-similarity extraction across freq >= 5 signs in Raw_M77_Full
    m77_full_seqs = corpora["m77_undam_seqs"]
    m77_full_freq = collections.Counter(tok for s in m77_full_seqs for tok in s)
    freq5_m77 = sorted([f"M77:{i:03d}" for i in range(1, 418) if m77_full_freq[f"M77:{i:03d}"] >= MIN_FREQ])

    all_auto_flagged_m77: list[dict[str, Any]] = []
    auto_pair_set_m77: set[tuple[str, str]] = set()
    for ia in range(len(freq5_m77)):
        a = freq5_m77[ia]
        ma = masks[a]
        sa = fg_counts[a]
        ha = hu_vecs[a]
        for ib in range(ia + 1, len(freq5_m77)):
            b = freq5_m77[ib]
            mb = masks[b]
            inter = int((ma & mb).sum())
            if inter == 0:
                continue
            sb = fg_counts[b]
            iou = inter / (sa + sb - inter)
            cont = inter / min(sa, sb)
            if iou >= 0.50 or (cont >= 0.80 and iou >= 0.35):
                hu_cos = float(np.dot(ha, hu_vecs[b]))
                pair_key = tuple(sorted((a, b)))
                auto_pair_set_m77.add(pair_key)  # type: ignore[arg-type]
                all_auto_flagged_m77.append({
                    "sign_a": a,
                    "sign_b": b,
                    "freq_a_m77_full": int(m77_full_freq[a]),
                    "freq_b_m77_full": int(m77_full_freq[b]),
                    "iou": round(iou, 4),
                    "containment": round(cont, 4),
                    "hu_cosine": round(hu_cos, 4),
                    "trigger": "IoU>=0.50" if iou >= 0.50 else "Containment>=0.80_and_IoU>=0.35",
                })
    all_auto_flagged_m77.sort(key=lambda x: (-x["iou"], -x["containment"]))

    # Family pair sets in M77
    m77_family_pair_set: set[tuple[str, str]] = set()
    for fam in MODIFIER_FAMILIES_M77.values():
        b = fam["base"]
        for m in fam["modifiers"]:
            m77_family_pair_set.add(tuple(sorted((b, m))))  # type: ignore[arg-type]

    # Map M77 families and automated pairs to ICIT and HYB
    def map_m77_pair_to_system(m_a: str, m_b: str, system: str) -> list[tuple[str, str]]:
        ics_a = conc["m77_to_icit_unamb"].get(m_a, [])
        ics_b = conc["m77_to_icit_unamb"].get(m_b, [])
        if system == "ICIT":
            toks_a = ics_a
            toks_b = ics_b
        else:
            toks_a = sorted({conc["icit_to_hyb"].get(x, f"HYB:{x.split(':')[1]}") for x in ics_a})
            toks_b = sorted({conc["icit_to_hyb"].get(x, f"HYB:{x.split(':')[1]}") for x in ics_b})
        pairs = []
        for ta in toks_a:
            for tb in toks_b:
                if ta != tb:
                    pairs.append((ta, tb))
        return pairs

    # Build corpus views (Full and Strict Dedup)
    icit_full_recs = corpora["icit_records"]
    icit_dedup_recs = exp05c.deduplicate_icit_records(icit_full_recs, key_mode="type_site_seq")
    hyb_full_recs = corpora["hyb_records"]
    hyb_dedup_recs = exp05c.deduplicate_icit_records(hyb_full_recs, key_mode="type_site_seq")

    corpus_views: list[tuple[str, str, list[list[str]]]] = [
        ("Raw_M77_Full", "M77", m77_full_seqs),
        ("Raw_M77_Dedup", "M77", exp05c.deduplicate_seqs(m77_full_seqs)),
        ("Raw_ICIT_AllDomestic_Full", "ICIT", [r["seq"] for r in icit_full_recs]),
        ("Raw_ICIT_AllDomestic_Dedup", "ICIT", [r["seq"] for r in icit_dedup_recs]),
        ("Raw_ICIT_SEAL_S_Full", "ICIT", [r["seq"] for r in icit_full_recs if r["type"] == "SEAL:S"]),
        ("Raw_ICIT_SEAL_S_Dedup", "ICIT", [r["seq"] for r in icit_dedup_recs if r["type"] == "SEAL:S"]),
        ("HYB_AllDomestic_Full", "HYB", [r["seq"] for r in hyb_full_recs]),
        ("HYB_AllDomestic_Dedup", "HYB", [r["seq"] for r in hyb_dedup_recs]),
        ("HYB_SEAL_S_Full", "HYB", [r["seq"] for r in hyb_full_recs if r["type"] == "SEAL:S"]),
        ("HYB_SEAL_S_Dedup", "HYB", [r["seq"] for r in hyb_dedup_recs if r["type"] == "SEAL:S"]),
    ]

    # Collect raw test rows across all corpus views before BH-FDR
    eval_entries: list[dict[str, Any]] = []
    p_ppmi_list: list[float] = []
    p_pos_cos_list: list[float] = []
    p_pos_jsd_list: list[float] = []

    for view_name, sys_name, seqs in corpus_views:
        model = build_distributional_model(seqs, min_freq=MIN_FREQ)
        s2i = model["s2i"]
        vocab = model["vocab"]
        bins = model["bins"]
        n_v = len(vocab)

        # Build excluded pairs set in this sign system
        excluded_idx_pairs: set[tuple[int, int]] = set()
        for ma, mb in (m77_family_pair_set | auto_pair_set_m77):
            if sys_name == "M77":
                mapped = [(ma, mb)]
            else:
                mapped = map_m77_pair_to_system(ma, mb, sys_name)
            for ta, tb in mapped:
                if ta in s2i and tb in s2i:
                    ia, ib = s2i[ta], s2i[tb]
                    excluded_idx_pairs.add((min(ia, ib), max(ia, ib)))

        # Precompute eligible non-family partner pools per (bin_a, bin_b)
        bin_indices = {b: [i for i in range(n_v) if bins[i] == b] for b in range(5)}
        eligible_by_binpair: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for ba in range(5):
            for bb in range(5):
                pool = []
                for ia in bin_indices[ba]:
                    for ib in bin_indices[bb]:
                        if ia == ib:
                            continue
                        key = (min(ia, ib), max(ia, ib))
                        if key not in excluded_idx_pairs:
                            pool.append((ia, ib))
                if not pool:
                    # Fallback across all non-excluded pairs
                    pool = [
                        (ia, ib)
                        for ia in range(n_v)
                        for ib in range(n_v)
                        if ia != ib and (min(ia, ib), max(ia, ib)) not in excluded_idx_pairs
                    ]
                eligible_by_binpair[(ba, bb)] = pool

        # Build target groups for this system
        group_defs: list[tuple[str, list[dict[str, Any]]]] = []
        for fam_name, fam_spec in MODIFIER_FAMILIES_M77.items():
            base_m77 = fam_spec["base"]
            pairs_info: list[dict[str, Any]] = []
            seen_sys_pairs: set[tuple[str, str]] = set()
            for mod_m77 in fam_spec["modifiers"]:
                vis = visual_pair_metrics(base_m77, mod_m77)
                if sys_name == "M77":
                    mapped = [(base_m77, mod_m77)]
                else:
                    mapped = map_m77_pair_to_system(base_m77, mod_m77, sys_name)
                for ta, tb in mapped:
                    if ta in s2i and tb in s2i and (ta, tb) not in seen_sys_pairs:
                        seen_sys_pairs.add((ta, tb))
                        pairs_info.append({
                            "sign_a": ta,
                            "sign_b": tb,
                            "m77_source_pair": f"{base_m77} vs {mod_m77}",
                            **vis,
                        })
            group_defs.append((fam_name, pairs_info))

        # Automated pairs group
        auto_pairs_info: list[dict[str, Any]] = []
        seen_auto_sys: set[tuple[str, str]] = set()
        for row in all_auto_flagged_m77:
            ma, mb = row["sign_a"], row["sign_b"]
            if sys_name == "M77":
                mapped = [(ma, mb)]
            else:
                mapped = map_m77_pair_to_system(ma, mb, sys_name)
            for ta, tb in mapped:
                key = tuple(sorted((ta, tb)))
                if ta in s2i and tb in s2i and key not in seen_auto_sys:
                    seen_auto_sys.add(key)  # type: ignore[arg-type]
                    auto_pairs_info.append({
                        "sign_a": ta,
                        "sign_b": tb,
                        "m77_source_pair": f"{ma} vs {mb}",
                        "iou": row["iou"],
                        "containment": row["containment"],
                        "hu_cosine": row["hu_cosine"],
                    })
        group_defs.append(("Automated_HighSim", auto_pairs_info))

        for grp_name, pairs_info in group_defs:
            if not pairs_info:
                eval_entries.append({
                    "corpus_view": view_name,
                    "sign_system": sys_name,
                    "group": grp_name,
                    "n_corpus_seqs": len(seqs),
                    "n_pairs": 0,
                    "status": "NO_ELIGIBLE_PAIRS_FREQ_GE_5",
                    "pairs": [],
                })
                continue

            pair_details = []
            idx_pairs = []
            for pinfo in pairs_info:
                ia, ib = s2i[pinfo["sign_a"]], s2i[pinfo["sign_b"]]
                idx_pairs.append((ia, ib))
                pair_details.append({
                    **pinfo,
                    "freq_a": model["freq"][pinfo["sign_a"]],
                    "freq_b": model["freq"][pinfo["sign_b"]],
                    "ppmi_cos": round(float(model["ppmi_cos_mat"][ia, ib]), 4),
                    "pos_cos": round(float(model["pos_cos_mat"][ia, ib]), 4),
                    "pos_jsd": round(float(model["pos_jsd_mat"][ia, ib]), 4),
                })

            obs_ppmi = float(np.mean([d["ppmi_cos"] for d in pair_details]))
            obs_pos_cos = float(np.mean([d["pos_cos"] for d in pair_details]))
            obs_pos_jsd = float(np.mean([d["pos_jsd"] for d in pair_details]))

            # Exact unweighted raw means (recompute from matrices without rounding)
            obs_ppmi = float(np.mean([model["ppmi_cos_mat"][ia, ib] for ia, ib in idx_pairs]))
            obs_pos_cos = float(np.mean([model["pos_cos_mat"][ia, ib] for ia, ib in idx_pairs]))
            obs_pos_jsd = float(np.mean([model["pos_jsd_mat"][ia, ib] for ia, ib in idx_pairs]))

            # Frequency-matched Monte Carlo permutation (N_PERM)
            null_ppmi = np.zeros(N_PERM, dtype=np.float64)
            null_pos_cos = np.zeros(N_PERM, dtype=np.float64)
            null_pos_jsd = np.zeros(N_PERM, dtype=np.float64)

            for ia, ib in idx_pairs:
                pool = eligible_by_binpair[(int(bins[ia]), int(bins[ib]))]
                pool_len = len(pool)
                picks = rng.integers(0, pool_len, size=N_PERM)
                pa = np.array([pool[k][0] for k in picks], dtype=np.int64)
                pb = np.array([pool[k][1] for k in picks], dtype=np.int64)
                null_ppmi += model["ppmi_cos_mat"][pa, pb]
                null_pos_cos += model["pos_cos_mat"][pa, pb]
                null_pos_jsd += model["pos_jsd_mat"][pa, pb]

            n_p = len(idx_pairs)
            null_ppmi /= n_p
            null_pos_cos /= n_p
            null_pos_jsd /= n_p

            def two_sided_p(obs_v: float, null_arr: np.ndarray) -> tuple[float, float, float]:
                mu = float(np.mean(null_arr))
                sd = float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else 0.0
                p = (1 + int(np.sum(np.abs(null_arr - mu) >= abs(obs_v - mu)))) / (N_PERM + 1)
                return p, mu, sd

            p_ppmi, mu_ppmi, sd_ppmi = two_sided_p(obs_ppmi, null_ppmi)
            p_pcos, mu_pcos, sd_pcos = two_sided_p(obs_pos_cos, null_pos_cos)
            p_pjsd, mu_pjsd, sd_pjsd = two_sided_p(obs_pos_jsd, null_pos_jsd)

            entry_idx = len(eval_entries)
            p_ppmi_list.append(p_ppmi)
            p_pos_cos_list.append(p_pcos)
            p_pos_jsd_list.append(p_pjsd)

            eval_entries.append({
                "entry_test_idx": len(p_ppmi_list) - 1,
                "corpus_view": view_name,
                "sign_system": sys_name,
                "group": grp_name,
                "n_corpus_seqs": len(seqs),
                "n_vocab_freq5": n_v,
                "n_pairs": n_p,
                "obs_ppmi_cos": round(obs_ppmi, 4),
                "null_mean_ppmi_cos": round(mu_ppmi, 4),
                "null_sd_ppmi_cos": round(sd_ppmi, 4),
                "p_perm_ppmi_cos": round(p_ppmi, 6),
                "obs_pos_cos": round(obs_pos_cos, 4),
                "null_mean_pos_cos": round(mu_pcos, 4),
                "null_sd_pos_cos": round(sd_pcos, 4),
                "p_perm_pos_cos": round(p_pcos, 6),
                "obs_pos_jsd": round(obs_pos_jsd, 4),
                "null_mean_pos_jsd": round(mu_pjsd, 4),
                "null_sd_pos_jsd": round(sd_pjsd, 4),
                "p_perm_pos_jsd": round(p_pjsd, 6),
                "pairs": sorted(pair_details, key=lambda d: -d["ppmi_cos"]),
            })

    # Apply BH-FDR across all evaluated (corpus_view, group) tests
    q_ppmi = benjamini_hochberg(p_ppmi_list)
    q_pcos = benjamini_hochberg(p_pos_cos_list)
    q_pjsd = benjamini_hochberg(p_pos_jsd_list)

    for entry in eval_entries:
        if entry.get("n_pairs", 0) == 0:
            continue
        t_idx = entry.pop("entry_test_idx")
        qp = q_ppmi[t_idx]
        qc = q_pcos[t_idx]
        qj = q_pjsd[t_idx]
        entry["q_bh_ppmi_cos"] = round(qp, 6)
        entry["q_bh_pos_cos"] = round(qc, 6)
        entry["q_bh_pos_jsd"] = round(qj, 6)

        sig_ppmi_hi = qp <= Q_FDR and entry["obs_ppmi_cos"] > entry["null_mean_ppmi_cos"]
        sig_ppmi_lo = qp <= Q_FDR and entry["obs_ppmi_cos"] < entry["null_mean_ppmi_cos"]
        sig_pos_hi = (qc <= Q_FDR and entry["obs_pos_cos"] > entry["null_mean_pos_cos"]) or (
            qj <= Q_FDR and entry["obs_pos_jsd"] < entry["null_mean_pos_jsd"]
        )
        sig_pos_lo = (qc <= Q_FDR and entry["obs_pos_cos"] < entry["null_mean_pos_cos"]) or (
            qj <= Q_FDR and entry["obs_pos_jsd"] > entry["null_mean_pos_jsd"]
        )

        if sig_ppmi_hi and not sig_pos_lo:
            verdict = "CONSERVED (Diacritic/Inflectional)"
        elif sig_ppmi_lo or sig_pos_lo:
            verdict = "DIVERGENT (Compound/Rebus)"
        elif sig_pos_hi and not sig_ppmi_hi:
            # Positional conservation only, contextual PPMI fails q<=0.01
            verdict = "CONSERVED_POSITIONAL_ONLY (Ctx_NULL)"
        else:
            verdict = "NULL"
        entry["classification"] = verdict

    return {
        "n_pngs_processed": len(masks),
        "n_m77_signs_freq_ge_5": len(freq5_m77),
        "n_automated_high_sim_pairs_m77": len(all_auto_flagged_m77),
        "automated_high_sim_pairs_m77": all_auto_flagged_m77,
        "summary_table": [
            {k: v for k, v in e.items() if k != "pairs"}
            for e in eval_entries
        ],
        "detailed_evaluations": eval_entries,
    }


# ---------------------------------------------------------------------------
# Test 9B: Mirrored Asymmetric Sign Audit
# ---------------------------------------------------------------------------

def run_test_9b(
    corpora: dict[str, Any],
    conc: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Audit horizontally mirrored asymmetric signs across all 417 M77 PNGs & ICIT dir./site/co-occurrence."""
    masks_list: list[np.ndarray] = [load_mask64(idx) for idx in range(1, 418)]
    signs_list = [f"M77:{idx:03d}" for idx in range(1, 418)]
    n_signs = len(masks_list)

    # Precompute shifted flattened float32 matrices for fast exact shift-IoU over dx, dy in [-3, 3]
    base_flat = np.stack([m.astype(np.float32).ravel() for m in masks_list], axis=0)  # (417, 4096)
    areas = base_flat.sum(axis=1)  # (417,)

    shifts = [(dx, dy) for dy in range(-3, 4) for dx in range(-3, 4)]
    shifted_b_mats = []
    shifted_flip_mats = []
    for dx, dy in shifts:
        b_sh = np.stack([shift_mask(m, dx, dy).astype(np.float32).ravel() for m in masks_list], axis=0)
        f_sh = np.stack([shift_mask(np.fliplr(m), dx, dy).astype(np.float32).ravel() for m in masks_list], axis=0)
        shifted_b_mats.append(b_sh)
        shifted_flip_mats.append(f_sh)

    # Self hflip IoU across shifts
    self_hflip_iou = np.zeros(n_signs, dtype=np.float64)
    for f_sh in shifted_flip_mats:
        inter = np.sum(base_flat * f_sh, axis=1)
        union = (2.0 * areas) - inter
        iou = np.where(union > 0, inter / union, 0.0)
        self_hflip_iou = np.maximum(self_hflip_iou, iou)

    asym_indices = [i for i in range(n_signs) if self_hflip_iou[i] < 0.75]
    asym_base = base_flat[asym_indices]  # (n_asym, 4096)
    asym_areas = areas[asym_indices]
    n_asym = len(asym_indices)
    area_sum_mat = asym_areas[:, None] + asym_areas[None, :]

    max_direct = np.zeros((n_asym, n_asym), dtype=np.float64)
    max_hflip = np.zeros((n_asym, n_asym), dtype=np.float64)

    for b_sh, f_sh in zip(shifted_b_mats, shifted_flip_mats):
        b_asym = b_sh[asym_indices]
        f_asym = f_sh[asym_indices]
        inter_d = asym_base @ b_asym.T
        union_d = area_sum_mat - inter_d
        iou_d = np.where(union_d > 0, inter_d / union_d, 0.0)
        max_direct = np.maximum(max_direct, iou_d)

        inter_f = asym_base @ f_asym.T
        union_f = area_sum_mat - inter_f
        iou_f = np.where(union_f > 0, inter_f / union_f, 0.0)
        max_hflip = np.maximum(max_hflip, iou_f)

    diff_mat = max_hflip - max_direct
    all_pairs: list[dict[str, Any]] = []
    for ia in range(n_asym):
        gi = asym_indices[ia]
        for ib in range(ia + 1, n_asym):
            gj = asym_indices[ib]
            hf = float(max_hflip[ia, ib])
            dr = float(max_direct[ia, ib])
            df = float(diff_mat[ia, ib])
            all_pairs.append({
                "sign_a": signs_list[gi],
                "sign_b": signs_list[gj],
                "self_hflip_a": round(float(self_hflip_iou[gi]), 4),
                "self_hflip_b": round(float(self_hflip_iou[gj]), 4),
                "hflip_iou": round(hf, 4),
                "direct_iou": round(dr, 4),
                "hflip_minus_direct": round(df, 4),
            })

    flagged_pairs = [p for p in all_pairs if p["hflip_iou"] >= 0.60 and p["hflip_minus_direct"] >= 0.15]
    flagged_pairs.sort(key=lambda x: (-x["hflip_iou"], -x["hflip_minus_direct"]))
    top25_by_diff = sorted(all_pairs, key=lambda x: (-x["hflip_minus_direct"], -x["hflip_iou"]))[:25]

    # Build ICIT occurrences (All ICIT incl. external/incomplete for full direction audit + Domestic Intact)
    all_icit_rows = corpora["all_icit_parsed"]
    dom_icit_recs = corpora["icit_records"]
    m77_recs = corpora["m77_records"]

    def audit_pair_in_corpora(pair: dict[str, Any]) -> dict[str, Any]:
        ma, mb = pair["sign_a"], pair["sign_b"]
        ics_a_u = conc["m77_to_icit_unamb"].get(ma, [])
        ics_b_u = conc["m77_to_icit_unamb"].get(mb, [])
        ics_a_c = conc["m77_to_icit_cand"].get(ma, [])
        ics_b_c = conc["m77_to_icit_cand"].get(mb, [])

        res: dict[str, Any] = {
            **pair,
            "icit_a_unamb": ics_a_u,
            "icit_b_unamb": ics_b_u,
            "icit_a_cand": ics_a_c,
            "icit_b_cand": ics_b_c,
        }

        # Check M77 domestic co-occurrence
        m77_in_a = [i for i, r in enumerate(m77_recs) if ma in r["seq"]]
        m77_in_b = [i for i, r in enumerate(m77_recs) if mb in r["seq"]]
        m77_both = len(set(m77_in_a) & set(m77_in_b))
        res["m77_freq_a"] = sum(r["seq"].count(ma) for r in m77_recs)
        res["m77_freq_b"] = sum(r["seq"].count(mb) for r in m77_recs)
        res["m77_inscriptions_a"] = len(m77_in_a)
        res["m77_inscriptions_b"] = len(m77_in_b)
        res["m77_within_inscription_coocc"] = m77_both

        # Check ICIT if distinct unambiguous ICIT signs exist
        if len(ics_a_u) == 1 and len(ics_b_u) == 1 and ics_a_u[0] != ics_b_u[0]:
            ica, icb = ics_a_u[0], ics_b_u[0]
            res["icit_pair"] = [ica, icb]

            # All ICIT rows (to capture all R/L vs L/R vs BUS vs NR inscriptions)
            dir_a: collections.Counter[str] = collections.Counter()
            dir_b: collections.Counter[str] = collections.Counter()
            site_a: collections.Counter[str] = collections.Counter()
            site_b: collections.Counter[str] = collections.Counter()
            occ_a_all: list[tuple[str, str]] = []  # (dir, site)
            occ_b_all: list[tuple[str, str]] = []
            inscr_a_all: set[str] = set()
            inscr_b_all: set[str] = set()

            for r in all_icit_rows:
                seq = r["seq_reversed_all_digits"]
                ca = seq.count(ica)
                cb = seq.count(icb)
                if ca > 0:
                    inscr_a_all.add(r["id"])
                    for _ in range(ca):
                        dir_a[r["dir"]] += 1
                        site_a[r["site"]] += 1
                        occ_a_all.append((r["dir"], r["site"]))
                if cb > 0:
                    inscr_b_all.add(r["id"])
                    for _ in range(cb):
                        dir_b[r["dir"]] += 1
                        site_b[r["site"]] += 1
                        occ_b_all.append((r["dir"], r["site"]))

            coocc_all = len(inscr_a_all & inscr_b_all)

            # Domestic intact counts
            inscr_a_dom = {r["id"] for r in dom_icit_recs if ica in r["seq"]}
            inscr_b_dom = {r["id"] for r in dom_icit_recs if icb in r["seq"]}
            coocc_dom = len(inscr_a_dom & inscr_b_dom)
            dir_a_dom = collections.Counter(r["dir"] for r in dom_icit_recs for t in r["seq"] if t == ica)
            dir_b_dom = collections.Counter(r["dir"] for r in dom_icit_recs for t in r["seq"] if t == icb)

            # Fisher exact test on R/L vs L/R (and R/L vs non-R/L) across all ICIT occurrences
            rl_a, lr_a = dir_a.get("R/L", 0), dir_a.get("L/R", 0)
            rl_b, lr_b = dir_b.get("R/L", 0), dir_b.get("L/R", 0)
            if (rl_a + lr_a) > 0 and (rl_b + lr_b) > 0 and (lr_a + lr_b) > 0:
                _, p_fisher_rl_lr = fisher_exact([[rl_a, lr_a], [rl_b, lr_b]], alternative="two-sided")
            else:
                p_fisher_rl_lr = 1.0

            # Permutation tests (N_PERM = 2000) on direction, site, and co-occurrence
            na, nb = len(occ_a_all), len(occ_b_all)
            if na > 0 and nb > 0:
                all_dirs = [d for d, _ in occ_a_all] + [d for d, _ in occ_b_all]
                all_sites = [s for _, s in occ_a_all] + [s for _, s in occ_b_all]
                dir_cats = sorted(set(all_dirs))
                site_cats = sorted(set(all_sites))
                d_idx = np.array([dir_cats.index(d) for d in all_dirs], dtype=np.int64)
                s_idx = np.array([site_cats.index(s) for s in all_sites], dtype=np.int64)

                def g_from_indices(cats_arr: np.ndarray, n_cats: int, mask_a: np.ndarray) -> float:
                    tab = np.zeros((2, n_cats), dtype=np.int64)
                    np.add.at(tab[0], cats_arr[mask_a], 1)
                    np.add.at(tab[1], cats_arr[~mask_a], 1)
                    g, _ = exp05.contingency_g_and_chi2(tab)
                    return g

                mask_obs = np.zeros(na + nb, dtype=bool)
                mask_obs[:na] = True
                obs_dir_g = g_from_indices(d_idx, len(dir_cats), mask_obs)
                obs_site_g = g_from_indices(s_idx, len(site_cats), mask_obs)

                ge_dir = 0
                ge_site = 0
                for _ in range(N_PERM):
                    perm = rng.permutation(na + nb)
                    m_perm = np.zeros(na + nb, dtype=bool)
                    m_perm[perm[:na]] = True
                    if g_from_indices(d_idx, len(dir_cats), m_perm) >= obs_dir_g - 1e-12:
                        ge_dir += 1
                    if g_from_indices(s_idx, len(site_cats), m_perm) >= obs_site_g - 1e-12:
                        ge_site += 1
                p_perm_dir_g = (1 + ge_dir) / (N_PERM + 1)
                p_perm_site_g = (1 + ge_site) / (N_PERM + 1)
            else:
                obs_dir_g = 0.0
                obs_site_g = 0.0
                p_perm_dir_g = 1.0
                p_perm_site_g = 1.0

            # Co-occurrence permutation test across all ICIT inscriptions (preserving n_inscr_a, n_inscr_b)
            n_tot_inscr = len(all_icit_rows)
            na_i, nb_i = len(inscr_a_all), len(inscr_b_all)
            if na_i > 0 and nb_i > 0:
                le_coocc = 0
                ge_coocc = 0
                null_cooccs = np.zeros(N_PERM, dtype=np.int64)
                for k in range(N_PERM):
                    # Draw na_i and nb_i inscriptions independently without replacement
                    pick_a = rng.choice(n_tot_inscr, size=na_i, replace=False)
                    pick_b = rng.choice(n_tot_inscr, size=nb_i, replace=False)
                    ov = len(set(pick_a.tolist()) & set(pick_b.tolist()))
                    null_cooccs[k] = ov
                    if ov <= coocc_all:
                        le_coocc += 1
                    if ov >= coocc_all:
                        ge_coocc += 1
                exp_coocc = float(np.mean(null_cooccs))
                p_coocc_two = (1 + int(np.sum(np.abs(null_cooccs - exp_coocc) >= abs(coocc_all - exp_coocc)))) / (N_PERM + 1)
                p_coocc_less = (1 + le_coocc) / (N_PERM + 1)
            else:
                exp_coocc = 0.0
                p_coocc_two = 1.0
                p_coocc_less = 1.0

            # Same-direction co-occurrence check
            same_dir_rl = (rl_a > 0) and (rl_b > 0)
            both_present_dom = (len(inscr_a_dom) > 0) and (len(inscr_b_dom) > 0)

            res.update({
                "icit_mapping_status": "UNAMBIGUOUS_1_TO_1",
                "all_icit_occurrences_a": na,
                "all_icit_occurrences_b": nb,
                "all_icit_dir_a": dict(dir_a),
                "all_icit_dir_b": dict(dir_b),
                "dom_intact_dir_a": dict(dir_a_dom),
                "dom_intact_dir_b": dict(dir_b_dom),
                "all_icit_top_sites_a": dict(site_a.most_common(5)),
                "all_icit_top_sites_b": dict(site_b.most_common(5)),
                "dom_intact_inscriptions_a": len(inscr_a_dom),
                "dom_intact_inscriptions_b": len(inscr_b_dom),
                "dom_intact_cooccurrence": coocc_dom,
                "all_icit_inscriptions_a": na_i,
                "all_icit_inscriptions_b": nb_i,
                "all_icit_cooccurrence": coocc_all,
                "expected_cooccurrence_null": round(exp_coocc, 3),
                "same_direction_RL_coexist": same_dir_rl,
                "both_present_in_dom_intact": both_present_dom,
                "fisher_p_rl_vs_lr": round(float(p_fisher_rl_lr), 6),
                "dir_g_stat": round(obs_dir_g, 4),
                "p_perm_dir_g": round(p_perm_dir_g, 6),
                "site_g_stat": round(obs_site_g, 4),
                "p_perm_site_g": round(p_perm_site_g, 6),
                "p_perm_coocc_two_sided": round(p_coocc_two, 6),
                "p_perm_coocc_less": round(p_coocc_less, 6),
            })
        else:
            # Check M77 co-occurrence permutation test as well
            na_m, nb_m = len(m77_in_a), len(m77_in_b)
            n_tot_m = len(m77_recs)
            if na_m > 0 and nb_m > 0:
                null_m = np.zeros(N_PERM, dtype=np.int64)
                for k in range(N_PERM):
                    pa = rng.choice(n_tot_m, size=na_m, replace=False)
                    pb = rng.choice(n_tot_m, size=nb_m, replace=False)
                    null_m[k] = len(set(pa.tolist()) & set(pb.tolist()))
                exp_m = float(np.mean(null_m))
                p_m_two = (1 + int(np.sum(np.abs(null_m - exp_m) >= abs(m77_both - exp_m)))) / (N_PERM + 1)
            else:
                exp_m = 0.0
                p_m_two = 1.0
            res.update({
                "icit_mapping_status": "COLLAPSED_OR_AMBIGUOUS_IN_ICIT",
                "m77_expected_cooccurrence_null": round(exp_m, 3),
                "m77_p_perm_coocc_two_sided": round(p_m_two, 6),
            })
        return res

    audited_flagged = [audit_pair_in_corpora(p) for p in flagged_pairs]
    audited_top25 = [audit_pair_in_corpora(p) for p in top25_by_diff]

    # Apply BH-FDR across flagged pairs that have unambiguous 1:1 ICIT pairs
    icit_mapped_flagged = [p for p in audited_flagged if p.get("icit_mapping_status") == "UNAMBIGUOUS_1_TO_1"]
    if icit_mapped_flagged:
        q_dir = benjamini_hochberg([p["p_perm_dir_g"] for p in icit_mapped_flagged])
        q_site = benjamini_hochberg([p["p_perm_site_g"] for p in icit_mapped_flagged])
        q_fish = benjamini_hochberg([p["fisher_p_rl_vs_lr"] for p in icit_mapped_flagged])
        q_cooc = benjamini_hochberg([p["p_perm_coocc_two_sided"] for p in icit_mapped_flagged])
        for idx, p in enumerate(icit_mapped_flagged):
            p["q_bh_dir_g"] = round(q_dir[idx], 6)
            p["q_bh_site_g"] = round(q_site[idx], 6)
            p["q_bh_fisher_rl_lr"] = round(q_fish[idx], 6)
            p["q_bh_coocc"] = round(q_cooc[idx], 6)
            if p["q_bh_dir_g"] <= Q_FDR and not p["same_direction_RL_coexist"]:
                p["mirror_verdict"] = "ALLOGRAPHIC_DIRECTION_EXCLUSIVE"
            elif p["same_direction_RL_coexist"]:
                if p["q_bh_dir_g"] <= Q_FDR or p["q_bh_site_g"] <= Q_FDR:
                    p["mirror_verdict"] = "DISTINCT_SIGNS_WITH_DIR_OR_SITE_SKEW"
                else:
                    p["mirror_verdict"] = "DISTINCT_SIGNS_SAME_DIRECTION"
            else:
                p["mirror_verdict"] = "NULL_OR_INSUFFICIENT_DATA"

    for p in audited_flagged:
        if p.get("icit_mapping_status") != "UNAMBIGUOUS_1_TO_1":
            p["mirror_verdict"] = "ALREADY_UNIFIED_AS_ICIT_ALLOGRAPH_CANDIDATE"

    return {
        "n_signs_total": n_signs,
        "n_asymmetric_self_hflip_lt_075": n_asym,
        "n_pairs_tested": len(all_pairs),
        "n_flagged_mirrored_pairs": len(flagged_pairs),
        "flagged_mirrored_pairs": audited_flagged,
        "top25_by_hflip_minus_direct": audited_top25,
    }


# ---------------------------------------------------------------------------
# Test 9C: Complete Forensic & Portability Audit of ICIT:091 "Twins"
# ---------------------------------------------------------------------------

def build_bigram_lm(seqs: list[list[str]], alpha: float = LM_ALPHA) -> dict[str, Any]:
    """Build deterministic add-alpha smoothed bigram LM with <START>, <END>, <UNK>."""
    bg: collections.Counter[tuple[str, str]] = collections.Counter()
    bg_ctx: collections.Counter[str] = collections.Counter()
    vocab: set[str] = {"<END>", "<UNK>"}
    for seq in seqs:
        for tok in seq:
            vocab.add(tok)
        b_seq = ["<START>"] + seq + ["<END>"]
        for a, b in zip(b_seq, b_seq[1:]):
            bg[(a, b)] += 1
            bg_ctx[a] += 1
    return {
        "bg": bg,
        "bg_ctx": bg_ctx,
        "vocab": vocab,
        "vocab_size": len(vocab),
        "alpha": alpha,
    }


def score_tail_bigram_lm(
    tail: list[str],
    lm: dict[str, Any],
    loo_full_seq: list[str] | None = None,
) -> dict[str, Any]:
    """Score a tail sequence on boundary and internal bigram surprisal (bits).

    If `loo_full_seq` is provided (when the control inscription itself came from the LM corpus),
    subtract `loo_full_seq`'s bigram counts from the LM before scoring to ensure strict LOO.
    """
    bg = lm["bg"]
    bg_ctx = lm["bg_ctx"]
    v_size = lm["vocab_size"]
    alpha = lm["alpha"]

    if loo_full_seq is not None:
        s_bg = collections.Counter(zip(["<START>"] + loo_full_seq, loo_full_seq + ["<END>"]))
        s_ctx = collections.Counter(["<START>"] + loo_full_seq)
    else:
        s_bg = {}
        s_ctx = {}

    def p2(b: str, a: str) -> float:
        num = bg.get((a, b), 0) - s_bg.get((a, b), 0) + alpha
        den = bg_ctx.get(a, 0) - s_ctx.get(a, 0) + alpha * v_size
        return num / den

    bnd_seq = ["<START>"] + tail + ["<END>"]
    bnd_surps = [-math.log2(p2(b, a)) for a, b in zip(bnd_seq, bnd_seq[1:])]
    unseen_bnd = sum(1 for a, b in zip(bnd_seq, bnd_seq[1:]) if (bg.get((a, b), 0) - s_bg.get((a, b), 0)) == 0)

    if len(tail) >= 2:
        int_surps = [-math.log2(p2(b, a)) for a, b in zip(tail, tail[1:])]
        unseen_int = sum(1 for a, b in zip(tail, tail[1:]) if (bg.get((a, b), 0) - s_bg.get((a, b), 0)) == 0)
        int_mean = float(sum(int_surps) / len(int_surps))
        int_unseen_rate = float(unseen_int / len(int_surps))
    else:
        int_mean = None
        int_unseen_rate = None

    return {
        "boundary_bigram_surprisal_bits": round(float(sum(bnd_surps) / len(bnd_surps)), 4),
        "unseen_boundary_bigram_rate": round(float(unseen_bnd / len(bnd_surps)), 4),
        "internal_bigram_surprisal_bits": round(int_mean, 4) if int_mean is not None else None,
        "unseen_internal_bigram_rate": round(int_unseen_rate, 4) if int_unseen_rate is not None else None,
    }


def extract_seal_s_stems(seqs: list[list[str]]) -> dict[str, dict[tuple[str, ...], int]]:
    """Extract L=2..4 contiguous stem counts from deduplicated SEAL:S (excluding 091)."""
    all_l2_4: collections.Counter[tuple[str, ...]] = collections.Counter()
    for seq in seqs:
        for L in (2, 3, 4):
            for i in range(len(seq) - L + 1):
                all_l2_4[tuple(seq[i : i + L])] += 1
    recurring = {k: v for k, v in all_l2_4.items() if v >= 3}
    return {
        "all_l2_4": dict(all_l2_4),
        "recurring_freq3": recurring,
    }


def score_tail_full(
    tail: list[str],
    lm: dict[str, Any],
    stems: dict[str, dict[tuple[str, ...], int]],
    dedup_seal_s_set: set[tuple[str, ...]],
    dedup_dom_set: set[tuple[str, ...]],
    loo_full_seq: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact-tail match, >=2-sign stem matches, and bigram surprisal for a tail."""
    t_tup = tuple(tail)
    exact_seal_s = t_tup in dedup_seal_s_set
    exact_dom = t_tup in dedup_dom_set

    # If LOO, subtract the source sequence's own stems when checking stem match
    loo_sub_stems: collections.Counter[tuple[str, ...]] = collections.Counter()
    if loo_full_seq is not None:
        for L in (2, 3, 4):
            for i in range(len(loo_full_seq) - L + 1):
                loo_sub_stems[tuple(loo_full_seq[i : i + L])] += 1

    matched_rec_stems = []
    matched_any_stems = []
    seen_rec = set()
    seen_any = set()
    for L in (2, 3, 4):
        for i in range(len(tail) - L + 1):
            sub = tuple(tail[i : i + L])
            c_total = stems["all_l2_4"].get(sub, 0) - loo_sub_stems.get(sub, 0)
            if c_total >= 3 and sub not in seen_rec:
                seen_rec.add(sub)
                matched_rec_stems.append({"stem": list(sub), "seal_s_dedup_freq": c_total})
            if c_total >= 1 and sub not in seen_any:
                seen_any.add(sub)
                matched_any_stems.append({"stem": list(sub), "seal_s_dedup_freq": c_total})

    # Also check exact match excluding self if LOO
    if loo_full_seq is not None and tuple(loo_full_seq) == t_tup:
        pass  # tail is strictly shorter than loo_full_seq, so self != tail

    lm_scores = score_tail_bigram_lm(tail, lm, loo_full_seq=loo_full_seq)
    return {
        "tail_len": len(tail),
        "exact_full_tail_match_seal_s": exact_seal_s,
        "exact_full_tail_match_domestic": exact_dom,
        "has_recurring_stem_freq3_seal_s": len(matched_rec_stems) > 0,
        "matched_recurring_stems_freq3": matched_rec_stems,
        "has_any_l2_4_stem_seal_s": len(matched_any_stems) > 0,
        "matched_any_l2_4_stems": matched_any_stems,
        **lm_scores,
    }


def run_test_9c(
    corpora: dict[str, Any],
    conc: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Complete Forensic & Portability Audit of ICIT:091."""
    icit_to_hyb = corpora["icit_to_hyb"]
    all_icit_raw = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)

    # 1. Partition ALL 28 ICIT:091 rows cleanly
    dom_intact_single_091: list[dict[str, Any]] = []
    dom_multiline_091: list[dict[str, Any]] = []
    damaged_or_unknown_091: list[dict[str, Any]] = []
    ext_initial_091: list[dict[str, Any]] = []
    ext_non_initial_091: list[dict[str, Any]] = []

    for _, row in all_icit_raw.iterrows():
        txt = row["text"]
        digits = re.findall(r"\d+", txt)
        if "091" not in digits:
            continue
        raw_dir = row["dir."].strip()
        norm_dir = "R/L" if raw_dir.upper() == "R/L" else raw_dir
        is_ext = (row["site"] in exp05.EXTERNAL_ICIT_SITES) or (row["region"] == "Other")
        is_unknown = (row["site"] == "Unknown") or (row["region"] == "Other")
        has_damage_marker = bool(re.search(r"000|999|\[|\]", txt))
        has_slash = "/" in txt

        # Parse reading order segments (per exp06 parse_icit_reading_segments)
        rev_all = [f"ICIT:{d.zfill(3)}" for d in reversed(digits)]
        hyb_all = [icit_to_hyb.get(t, f"HYB:{t.split(':')[1]}") for t in rev_all]
        m77_all = [resolve_m77_label_for_icit(t, conc) for t in rev_all]

        base_rec = {
            "id": row["id"],
            "cisi": row["cisi"],
            "site": row["site"],
            "region": row["region"],
            "type": row["type"],
            "complete": row["complete"],
            "dir": norm_dir,
            "seq_icit": rev_all,
            "seq_hyb": hyb_all,
            "seq_m77_concordance": m77_all,
        }

        if not is_ext and row["complete"] == "Y" and not has_damage_marker and not has_slash:
            dom_intact_single_091.append(base_rec)
        elif not is_ext and row["complete"] == "Y" and not has_damage_marker and has_slash:
            # Multiline intact domestic (1264.1)
            segs = []
            for part in txt.split("/"):
                toks = [f"ICIT:{d.zfill(3)}" for d in reversed(re.findall(r"\d+", part))]
                segs.append(toks)
            base_rec["line_segments_reading_order"] = segs[::-1]
            dom_multiline_091.append(base_rec)
        elif is_ext and not is_unknown and row["complete"] == "Y" and not has_damage_marker and not has_slash:
            if rev_all and rev_all[0] == "ICIT:091" and len(rev_all) >= 2:
                ext_initial_091.append(base_rec)
            else:
                ext_non_initial_091.append(base_rec)
        else:
            base_rec["exclusion_reason"] = (
                "unknown_site" if is_unknown else ("incomplete_or_damaged" if (row["complete"] != "Y" or has_damage_marker) else "other")
            )
            damaged_or_unknown_091.append(base_rec)

    # Deduplicate domestic intact single-line 091 by (type, site, seq_icit)
    seen_dom_091 = set()
    dom_intact_dedup_091: list[dict[str, Any]] = []
    for rec in dom_intact_single_091:
        k = (rec["type"], rec["site"], tuple(rec["seq_icit"]))
        if k not in seen_dom_091:
            seen_dom_091.add(k)
            dom_intact_dedup_091.append(rec)

    # 2. Build out-of-sample domestic baselines (EXCLUDING any ICIT:091 rows!)
    dom_icit_no_091 = [r for r in corpora["icit_records"] if "ICIT:091" not in r["seq"]]
    dom_hyb_no_091 = [r for r in corpora["hyb_records"] if "HYB:091" not in r["seq"]]

    dom_icit_dedup_no_091 = exp05c.deduplicate_icit_records(dom_icit_no_091, key_mode="type_site_seq")
    dom_hyb_dedup_no_091 = exp05c.deduplicate_icit_records(dom_hyb_no_091, key_mode="type_site_seq")

    seal_s_icit_dedup_no_091 = [r["seq"] for r in dom_icit_dedup_no_091 if r["type"] == "SEAL:S"]
    seal_s_hyb_dedup_no_091 = [r["seq"] for r in dom_hyb_dedup_no_091 if r["type"] == "SEAL:S"]

    all_dom_icit_dedup_seqs_no_091 = [r["seq"] for r in dom_icit_dedup_no_091]
    all_dom_hyb_dedup_seqs_no_091 = [r["seq"] for r in dom_hyb_dedup_no_091]

    models = {
        "Raw_ICIT": {
            "lm": build_bigram_lm(seal_s_icit_dedup_no_091, alpha=LM_ALPHA),
            "stems": extract_seal_s_stems(seal_s_icit_dedup_no_091),
            "seal_s_seqs": seal_s_icit_dedup_no_091,
            "seal_s_set": {tuple(s) for s in seal_s_icit_dedup_no_091},
            "all_dom_seqs": all_dom_icit_dedup_seqs_no_091,
            "all_dom_set": {tuple(s) for s in all_dom_icit_dedup_seqs_no_091},
            "all_dom_recs": dom_icit_dedup_no_091,
        },
        "HYB": {
            "lm": build_bigram_lm(seal_s_hyb_dedup_no_091, alpha=LM_ALPHA),
            "stems": extract_seal_s_stems(seal_s_hyb_dedup_no_091),
            "seal_s_seqs": seal_s_hyb_dedup_no_091,
            "seal_s_set": {tuple(s) for s in seal_s_hyb_dedup_no_091},
            "all_dom_seqs": all_dom_hyb_dedup_seqs_no_091,
            "all_dom_set": {tuple(s) for s in all_dom_hyb_dedup_seqs_no_091},
            "all_dom_recs": dom_hyb_dedup_no_091,
        },
    }

    # 3. Score all 13 domestic + 5 external intact 091 records
    def enrich_091_record(rec: dict[str, Any], role: str) -> dict[str, Any]:
        out = {**rec, "cohort_role": role}
        if role in ("domestic_intact_single", "external_initial"):
            tail_icit = rec["seq_icit"][1:]
            tail_hyb = rec["seq_hyb"][1:]
            out["tail_icit"] = tail_icit
            out["tail_hyb"] = tail_hyb
            out["tail_m77_concordance"] = rec["seq_m77_concordance"][1:]
            out["Raw_ICIT_scores"] = score_tail_full(
                tail_icit,
                models["Raw_ICIT"]["lm"],
                models["Raw_ICIT"]["stems"],
                models["Raw_ICIT"]["seal_s_set"],
                models["Raw_ICIT"]["all_dom_set"],
            )
            out["HYB_scores"] = score_tail_full(
                tail_hyb,
                models["HYB"]["lm"],
                models["HYB"]["stems"],
                models["HYB"]["seal_s_set"],
                models["HYB"]["all_dom_set"],
            )
        else:
            out["tail_icit"] = None
            out["tail_hyb"] = None
            out["tail_m77_concordance"] = None
            out["Raw_ICIT_scores"] = None
            out["HYB_scores"] = None
        return out

    scored_dom_full = [enrich_091_record(r, "domestic_intact_single") for r in dom_intact_single_091]
    scored_dom_dedup_ids = {r["id"] for r in dom_intact_dedup_091}
    scored_dom_dedup = [r for r in scored_dom_full if r["id"] in scored_dom_dedup_ids]
    scored_ext_initial = [enrich_091_record(r, "external_initial") for r in ext_initial_091]
    scored_ext_non_init = [enrich_091_record(r, "external_non_initial") for r in ext_non_initial_091]

    # 4. Hypothesis tests across Raw_ICIT and HYB (Domestic Full n=13 & Dedup n=5)
    test_results: list[dict[str, Any]] = []
    p_vals_for_fdr: list[float] = []

    for inv_name in ("Raw_ICIT", "HYB"):
        m = models[inv_name]
        score_key = f"{inv_name}_scores"

        # Pre-score LOO controls by tail length
        # Control A: dedup SEAL:S (excl 091) initial-stripped tails (len(seq) >= 2)
        ctrl_seal_s_by_len: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for s in m["seal_s_seqs"]:
            if len(s) >= 2:
                tl = len(s) - 1
                ctrl_seal_s_by_len[tl].append(
                    score_tail_full(s[1:], m["lm"], m["stems"], m["seal_s_set"], m["all_dom_set"], loo_full_seq=s)
                )

        # Control B: dedup all domestic (excl 091) initial-stripped tails (LOO if SEAL:S)
        ctrl_dom_by_len: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in m["all_dom_recs"]:
            s = r["seq"]
            if len(s) >= 2:
                tl = len(s) - 1
                loo = s if r["type"] == "SEAL:S" else None
                ctrl_dom_by_len[tl].append(
                    score_tail_full(s[1:], m["lm"], m["stems"], m["seal_s_set"], m["all_dom_set"], loo_full_seq=loo)
                )

        for level_name, dom_list in [("Full_n13", scored_dom_full), ("Dedup_n5", scored_dom_dedup)]:
            dom_scores = [r[score_key] for r in dom_list]
            ext_scores = [r[score_key] for r in scored_ext_initial]

            obs_dom_surp = float(np.mean([d["boundary_bigram_surprisal_bits"] for d in dom_scores]))
            obs_dom_stem = float(np.mean([1.0 if d["has_recurring_stem_freq3_seal_s"] else 0.0 for d in dom_scores]))
            obs_dom_exact_ss = float(np.mean([1.0 if d["exact_full_tail_match_seal_s"] else 0.0 for d in dom_scores]))
            obs_dom_exact_dom = float(np.mean([1.0 if d["exact_full_tail_match_domestic"] else 0.0 for d in dom_scores]))

            obs_ext_surp = float(np.mean([d["boundary_bigram_surprisal_bits"] for d in ext_scores]))
            obs_ext_stem = float(np.mean([1.0 if d["has_recurring_stem_freq3_seal_s"] else 0.0 for d in ext_scores]))

            # Compare vs Control A (SEAL:S initial-stripped) & Control B (Domestic non-091 initial-stripped)
            for ctrl_name, ctrl_by_len in [("SEAL_S_InitialStripped", ctrl_seal_s_by_len), ("Domestic_Non091_InitialStripped", ctrl_dom_by_len)]:
                # Pre-extract arrays per tail_len
                len_pools_surp: dict[int, np.ndarray] = {}
                len_pools_stem: dict[int, np.ndarray] = {}
                for tl, items in ctrl_by_len.items():
                    len_pools_surp[tl] = np.array([it["boundary_bigram_surprisal_bits"] for it in items], dtype=np.float64)
                    len_pools_stem[tl] = np.array([1.0 if it["has_recurring_stem_freq3_seal_s"] else 0.0 for it in items], dtype=np.float64)

                # Fallback pool if an exact tail length is absent
                all_ctrl_items = [it for items in ctrl_by_len.values() for it in items]
                fallback_surp = np.array([it["boundary_bigram_surprisal_bits"] for it in all_ctrl_items], dtype=np.float64)
                fallback_stem = np.array([1.0 if it["has_recurring_stem_freq3_seal_s"] else 0.0 for it in all_ctrl_items], dtype=np.float64)

                null_surp = np.zeros(N_PERM, dtype=np.float64)
                null_stem = np.zeros(N_PERM, dtype=np.float64)
                for d in dom_scores:
                    tl = d["tail_len"]
                    ps = len_pools_surp.get(tl, fallback_surp)
                    pt = len_pools_stem.get(tl, fallback_stem)
                    picks = rng.integers(0, len(ps), size=N_PERM)
                    null_surp += ps[picks]
                    null_stem += pt[picks]
                null_surp /= len(dom_scores)
                null_stem /= len(dom_scores)

                mu_s = float(np.mean(null_surp))
                mu_t = float(np.mean(null_stem))
                p_surp = (1 + int(np.sum(np.abs(null_surp - mu_s) >= abs(obs_dom_surp - mu_s)))) / (N_PERM + 1)
                p_stem = (1 + int(np.sum(np.abs(null_stem - mu_t) >= abs(obs_dom_stem - mu_t)))) / (N_PERM + 1)

                p_vals_for_fdr.extend([p_surp, p_stem])
                test_results.append({
                    "inventory": inv_name,
                    "corpus_level": level_name,
                    "comparison": f"Domestic_091_vs_{ctrl_name}",
                    "n_target": len(dom_scores),
                    "obs_surprisal_bits": round(obs_dom_surp, 4),
                    "ctrl_mean_surprisal_bits": round(mu_s, 4),
                    "p_perm_surprisal_two_sided": round(p_surp, 6),
                    "obs_stem_match_rate": round(obs_dom_stem, 4),
                    "ctrl_mean_stem_match_rate": round(mu_t, 4),
                    "p_perm_stem_two_sided": round(p_stem, 6),
                    "obs_exact_seal_s_rate": round(obs_dom_exact_ss, 4),
                    "obs_exact_domestic_rate": round(obs_dom_exact_dom, 4),
                })

            # Domestic vs External 091 label-shuffle permutation test (note small sample n_ext=3)
            comb_surp = np.array(
                [d["boundary_bigram_surprisal_bits"] for d in dom_scores]
                + [d["boundary_bigram_surprisal_bits"] for d in ext_scores],
                dtype=np.float64,
            )
            comb_stem = np.array(
                [1.0 if d["has_recurring_stem_freq3_seal_s"] else 0.0 for d in dom_scores]
                + [1.0 if d["has_recurring_stem_freq3_seal_s"] else 0.0 for d in ext_scores],
                dtype=np.float64,
            )
            n_d = len(dom_scores)
            n_tot = len(comb_surp)
            obs_diff_surp = obs_ext_surp - obs_dom_surp
            obs_diff_stem = obs_ext_stem - obs_dom_stem

            ge_s = 0
            ge_t = 0
            for _ in range(N_PERM):
                perm = rng.permutation(n_tot)
                d_idx = perm[:n_d]
                e_idx = perm[n_d:]
                ds = float(np.mean(comb_surp[e_idx]) - np.mean(comb_surp[d_idx]))
                dt = float(np.mean(comb_stem[e_idx]) - np.mean(comb_stem[d_idx]))
                if abs(ds) >= abs(obs_diff_surp) - 1e-12:
                    ge_s += 1
                if abs(dt) >= abs(obs_diff_stem) - 1e-12:
                    ge_t += 1
            p_ext_surp = (1 + ge_s) / (N_PERM + 1)
            p_ext_stem = (1 + ge_t) / (N_PERM + 1)

            p_vals_for_fdr.extend([p_ext_surp, p_ext_stem])
            test_results.append({
                "inventory": inv_name,
                "corpus_level": level_name,
                "comparison": "Domestic_091_vs_External_091",
                "n_domestic": n_d,
                "n_external": len(ext_scores),
                "dom_surprisal_bits": round(obs_dom_surp, 4),
                "ext_surprisal_bits": round(obs_ext_surp, 4),
                "diff_ext_minus_dom_bits": round(obs_diff_surp, 4),
                "p_perm_surprisal_two_sided": round(p_ext_surp, 6),
                "dom_stem_match_rate": round(obs_dom_stem, 4),
                "ext_stem_match_rate": round(obs_ext_stem, 4),
                "p_perm_stem_two_sided": round(p_ext_stem, 6),
                "small_sample_power_note": (
                    f"Exact label combinations C({n_tot},{len(ext_scores)})="
                    f"{math.comb(n_tot, len(ext_scores))}; min achievable exact p={1/math.comb(n_tot, len(ext_scores)):.4f}"
                ),
            })

    q_vals = benjamini_hochberg(p_vals_for_fdr)
    for i, tr in enumerate(test_results):
        qs = q_vals[2 * i]
        qt = q_vals[2 * i + 1]
        tr["q_bh_surprisal"] = round(qs, 6)
        tr["q_bh_stem_match"] = round(qt, 6)
        sig_s = qs <= Q_FDR
        sig_t = qt <= Q_FDR
        if sig_s or sig_t:
            tr["verdict"] = "SIGNIFICANT_DIFFERENCE_q01"
        else:
            tr["verdict"] = "NULL (INDISTINGUISHABLE_AT_q01)"

    return {
        "lm_baseline_counts": {
            "Raw_ICIT_dedup_seal_s_no_091": len(seal_s_icit_dedup_no_091),
            "Raw_ICIT_recurring_l2_4_stems_freq3": len(models["Raw_ICIT"]["stems"]["recurring_freq3"]),
            "HYB_dedup_seal_s_no_091": len(seal_s_hyb_dedup_no_091),
            "HYB_recurring_l2_4_stems_freq3": len(models["HYB"]["stems"]["recurring_freq3"]),
        },
        "counts": {
            "domestic_intact_single_line_full": len(scored_dom_full),
            "domestic_intact_single_line_dedup": len(scored_dom_dedup),
            "domestic_intact_multiline_appendix": len(dom_multiline_091),
            "damaged_or_unknown_appendix": len(damaged_or_unknown_091),
            "external_initial_intact": len(scored_ext_initial),
            "external_non_initial_intact": len(scored_ext_non_init),
        },
        "hypothesis_tests": test_results,
        "domestic_intact_single_line_records": scored_dom_full,
        "domestic_intact_dedup_ids": [r["id"] for r in dom_intact_dedup_091],
        "external_initial_records": scored_ext_initial,
        "external_non_initial_records": scored_ext_non_init,
        "appendix_multiline_domestic": dom_multiline_091,
        "appendix_damaged_or_unknown": damaged_or_unknown_091,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def render_markdown(report: dict[str, Any]) -> str:
    """Render deterministic Markdown summary with strict sign-prefix isolation."""
    lines: list[str] = []
    meta = report["metadata"]
    t9a = report["test_9a_visual_conservation"]
    t9b = report["test_9b_mirrored_signs"]
    t9c = report["test_9c_icit_091_portability"]

    lines.append("# Experiment 9: Visual Modifiers, Mirrored Asymmetric Signs, and ICIT:091 Portability")
    lines.append("")
    lines.append(f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`")
    lines.append(f"- **Seed**: `{meta['seed']}` | **Monte Carlo Permutations**: `{meta['n_perm']}` | **BH-FDR Threshold**: `q_BH <= {meta['q_fdr']}`")
    lines.append("- **Protocol**: Strict `GEMINI.md` compliance — zero phonetic readings/translations; explicit `M77:`, `ICIT:`, `HYB:` prefixes throughout; Dual-Level Full + Strict Exact-Text Deduplicated accounting.")
    lines.append("")

    # Section 9A
    lines.append("## Test 9A: Visual Modification vs. Distributional Conservation (`1.png`–`417.png`)")
    lines.append("")
    lines.append(
        f"Processed `{t9a['n_pngs_processed']}` tight-cropped centered `64x64` binary glyph masks. "
        f"Across `{t9a['n_m77_signs_freq_ge_5']}` `M77` signs (`freq >= 5`), automated geometric screening flagged "
        f"`{t9a['n_automated_high_sim_pairs_m77']}` high-similarity pairs (`IoU >= 0.50` or `containment >= 0.80 & IoU >= 0.35`)."
    )
    lines.append("")
    lines.append("| Corpus View | Group | Pairs | PPMI Cos (Obs vs Null) | `q_BH` PPMI | Pos Cos (Obs vs Null) | `q_BH` Pos | Pos JSD (Obs vs Null) | `q_BH` JSD | Verdict |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for r in t9a["summary_table"]:
        if r.get("n_pairs", 0) == 0:
            lines.append(f"| {r['corpus_view']} | {r['group']} | 0 | — | — | — | — | — | — | {r['status']} |")
            continue
        lines.append(
            f"| {r['corpus_view']} | {r['group']} | {r['n_pairs']} | "
            f"{r['obs_ppmi_cos']:.3f} vs {r['null_mean_ppmi_cos']:.3f} | {r['q_bh_ppmi_cos']:.4f} | "
            f"{r['obs_pos_cos']:.3f} vs {r['null_mean_pos_cos']:.3f} | {r['q_bh_pos_cos']:.4f} | "
            f"{r['obs_pos_jsd']:.3f} vs {r['null_mean_pos_jsd']:.3f} | {r['q_bh_pos_jsd']:.4f} | "
            f"`{r['classification']}` |"
        )
    lines.append("")

    lines.append("### Top 15 Automated Visual-Similarity Pairs (`Raw_M77_Full` vs `Raw_M77_Dedup`)")
    lines.append("")
    m77_full_auto = {
        (p["sign_a"], p["sign_b"]): p
        for e in t9a["detailed_evaluations"]
        if e["corpus_view"] == "Raw_M77_Full" and e["group"] == "Automated_HighSim"
        for p in e["pairs"]
    }
    m77_dedup_auto = {
        (p["sign_a"], p["sign_b"]): p
        for e in t9a["detailed_evaluations"]
        if e["corpus_view"] == "Raw_M77_Dedup" and e["group"] == "Automated_HighSim"
        for p in e["pairs"]
    }
    lines.append("| Pair | IoU | Containment | Hu Cos | PPMI Cos (Full / Dedup) | Pos Cos (Full / Dedup) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for p in t9a["automated_high_sim_pairs_m77"][:15]:
        k = (p["sign_a"], p["sign_b"])
        pf = m77_full_auto.get(k, {})
        pd_ = m77_dedup_auto.get(k, {})
        ppmi_str = f"{pf.get('ppmi_cos', 0):.3f} / {pd_.get('ppmi_cos', 0):.3f}" if pd_ else f"{pf.get('ppmi_cos', 0):.3f} / —"
        pos_str = f"{pf.get('pos_cos', 0):.3f} / {pd_.get('pos_cos', 0):.3f}" if pd_ else f"{pf.get('pos_cos', 0):.3f} / —"
        lines.append(f"| `{p['sign_a']}` vs `{p['sign_b']}` | {p['iou']:.3f} | {p['containment']:.3f} | {p['hu_cosine']:.3f} | {ppmi_str} | {pos_str} |")
    lines.append("")

    # Section 9B
    lines.append("## Test 9B: Mirrored Asymmetric Sign Audit")
    lines.append("")
    lines.append(
        f"Filtered to `{t9b['n_asymmetric_self_hflip_lt_075']}` asymmetric signs (`self_hflip_IoU < 0.75`). "
        f"Flagged `{t9b['n_flagged_mirrored_pairs']}` pairs with `hflip_IoU >= 0.60` and `hflip_IoU - direct_IoU >= 0.15`."
    )
    lines.append("")
    lines.append("| M77 Pair | hflip IoU | direct IoU | Diff | ICIT Mapping | Dir A vs Dir B | `q_BH` Dir | `q_BH` Site | Co-occ (All / Dom) | Verdict |")
    lines.append("| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | :--- |")
    for p in t9b["flagged_mirrored_pairs"]:
        if p.get("icit_mapping_status") == "UNAMBIGUOUS_1_TO_1":
            ic_str = f"`{p['icit_pair'][0]}` / `{p['icit_pair'][1]}`"
            dir_str = f"{p['all_icit_dir_a']} vs {p['all_icit_dir_b']}"
            qd = f"{p['q_bh_dir_g']:.4f}"
            qs = f"{p['q_bh_site_g']:.4f}"
            co_str = f"{p['all_icit_cooccurrence']} / {p['dom_intact_cooccurrence']}"
        else:
            ic_str = f"cand: {p['icit_a_cand']} / {p['icit_b_cand']}"
            dir_str = "M77-only (unified in ICIT)"
            qd = "—"
            qs = "—"
            co_str = f"M77: {p['m77_within_inscription_coocc']}"
        lines.append(
            f"| `{p['sign_a']}` <-> `{p['sign_b']}` | {p['hflip_iou']:.3f} | {p['direct_iou']:.3f} | {p['hflip_minus_direct']:.3f} | "
            f"{ic_str} | {dir_str} | {qd} | {qs} | {co_str} | `{p['mirror_verdict']}` |"
        )
    lines.append("")
    lines.append("### Top 15 Asymmetric Pairs by `hflip_IoU - direct_IoU` (Transparency Audit)")
    lines.append("")
    lines.append("| Rank | M77 Pair | hflip IoU | direct IoU | Diff | ICIT Unambiguous |")
    lines.append("| ---: | :--- | ---: | ---: | ---: | :--- |")
    for r_idx, p in enumerate(t9b["top25_by_hflip_minus_direct"][:15], start=1):
        ic_str = f"`{p['icit_pair'][0]}` <-> `{p['icit_pair'][1]}`" if p.get("icit_pair") else f"cand: {p['icit_a_cand']} / {p['icit_b_cand']}"
        lines.append(f"| {r_idx} | `{p['sign_a']}` <-> `{p['sign_b']}` | {p['hflip_iou']:.3f} | {p['direct_iou']:.3f} | {p['hflip_minus_direct']:.3f} | {ic_str} |")
    lines.append("")

    # Section 9C
    lines.append("## Test 9C: Forensic & Portability Audit of `ICIT:091`")
    lines.append("")
    c9 = t9c["counts"]
    lmc = t9c["lm_baseline_counts"]
    lines.append(
        f"- **Domestic Intact Single-Line `ICIT:091`**: `Full n={c9['domestic_intact_single_line_full']}`, "
        f"`Strict (type, site, seq) Dedup n={c9['domestic_intact_single_line_dedup']}` "
        f"(collapsing 8 Kalibangan `TAG` duplicates and 2 Harappa `TAB:B` duplicates)."
    )
    lines.append(
        f"- **Appendix Rows**: `{c9['domestic_intact_multiline_appendix']}` multiline domestic (`ICIT` id `1264.1`), "
        f"`{c9['damaged_or_unknown_appendix']}` damaged/incomplete/`Unknown` rows."
    )
    lines.append(
        f"- **External Intact `ICIT:091`**: `{c9['external_initial_intact']}` initial-slot external (`2153.1`, `5227.1`, `5228.1`), "
        f"`{c9['external_non_initial_intact']}` non-initial intact Gulf (`5229.1` Saar, `5551.1` Kalba)."
    )
    lines.append(
        f"- **Out-of-Sample `SEAL:S` LM (excl. `ICIT:091`)**: `Raw_ICIT` = `{lmc['Raw_ICIT_dedup_seal_s_no_091']}` dedup seals (`{lmc['Raw_ICIT_recurring_l2_4_stems_freq3']}` recurring `L=2..4` stems); "
        f"`HYB` = `{lmc['HYB_dedup_seal_s_no_091']}` dedup seals (`{lmc['HYB_recurring_l2_4_stems_freq3']}` recurring stems)."
    )
    lines.append("")
    lines.append("### Hypothesis Tests (`n = 2,000`, BH-FDR `q_BH <= 0.01`)")
    lines.append("")
    lines.append("| Inventory | Level | Comparison | Surprisal (Obs vs Ctrl/Ext, bits) | `q_BH` Surp | Stem Match Rate (Obs vs Ctrl/Ext) | `q_BH` Stem | Verdict |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    for tr in t9c["hypothesis_tests"]:
        if "ctrl_mean_surprisal_bits" in tr:
            s_str = f"{tr['obs_surprisal_bits']:.3f} vs {tr['ctrl_mean_surprisal_bits']:.3f}"
            t_str = f"{tr['obs_stem_match_rate']:.3f} vs {tr['ctrl_mean_stem_match_rate']:.3f}"
        else:
            s_str = f"{tr['dom_surprisal_bits']:.3f} vs {tr['ext_surprisal_bits']:.3f}"
            t_str = f"{tr['dom_stem_match_rate']:.3f} vs {tr['ext_stem_match_rate']:.3f}"
        lines.append(
            f"| {tr['inventory']} | {tr['corpus_level']} | {tr['comparison']} | {s_str} | {tr['q_bh_surprisal']:.4f} | {t_str} | {tr['q_bh_stem_match']:.4f} | `{tr['verdict']}` |"
        )
    lines.append("")
    lines.append("### Scored `ICIT:091` Domestic (Dedup `n=5`) & External (`n=3` Initial + `2` Non-Initial) Records")
    lines.append("")
    lines.append("| Cohort | ID | Site | Type | Dir | Tail (`ICIT`) | Exact Match (SS / Dom) | `SEAL:S` Stem (`freq>=3`) | `Raw_ICIT` BG Surp (bits) | `HYB` BG Surp (bits) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | ---: | ---: |")
    dedup_set = set(t9c["domestic_intact_dedup_ids"])
    for r in [x for x in t9c["domestic_intact_single_line_records"] if x["id"] in dedup_set] + t9c["external_initial_records"] + t9c["external_non_initial_records"]:
        if r["Raw_ICIT_scores"] is not None:
            sc_i = r["Raw_ICIT_scores"]
            sc_h = r["HYB_scores"]
            tail_str = " ".join(r["tail_icit"])
            ex_str = f"{sc_i['exact_full_tail_match_seal_s']} / {sc_i['exact_full_tail_match_domestic']}"
            stems_str = ", ".join(" ".join(s["stem"]) + f"({s['seal_s_dedup_freq']})" for s in sc_i["matched_recurring_stems_freq3"]) or "None"
            bg_i = f"{sc_i['boundary_bigram_surprisal_bits']:.3f}"
            bg_h = f"{sc_h['boundary_bigram_surprisal_bits']:.3f}"
        else:
            tail_str = "(non-initial / solo: " + " ".join(r["seq_icit"]) + ")"
            ex_str = "—"
            stems_str = "—"
            bg_i = "—"
            bg_h = "—"
        lines.append(f"| {r['cohort_role']} | `{r['id']}` | {r['site']} | {r['type']} | {r['dir']} | `{tail_str}` | {ex_str} | {stems_str} | {bg_i} | {bg_h} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    signlist = json.loads(SIGNLIST_PATH.read_text(encoding="utf-8"))
    conc = build_reverse_concordance(signlist)
    corpora = load_all_corpora_with_dir(signlist)

    rng = np.random.default_rng(SEED)

    res_9a = run_test_9a(corpora, conc, rng)
    res_9b = run_test_9b(corpora, conc, rng)
    res_9c = run_test_9c(corpora, conc, rng)

    # Build Sheet 05 & Sheet 06 exports
    sheet05_visual_conservation = {
        "description": "Visual modification vs distributional conservation summary for Sheet 05 rendering",
        "modifier_families_m77": MODIFIER_FAMILIES_M77,
        "summary_table": res_9a["summary_table"],
        "top_automated_high_sim_pairs_m77": res_9a["automated_high_sim_pairs_m77"][:25],
        "flagged_mirrored_pairs_9b": res_9b["flagged_mirrored_pairs"],
    }

    sheet06_export = {
        "description": "Complete 13 domestic intact single-line + 5 external intact ICIT:091 records with M77 concordances, stem flags, and surprisal scores",
        "domestic_intact_single_line_n13": res_9c["domestic_intact_single_line_records"],
        "domestic_intact_dedup_ids_n5": res_9c["domestic_intact_dedup_ids"],
        "external_initial_n3": res_9c["external_initial_records"],
        "external_non_initial_n2": res_9c["external_non_initial_records"],
    }

    report = {
        "metadata": {
            "experiment": "exp09_visual_ligatures_mirrors_and_091_portability",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "min_freq": MIN_FREQ,
            "lm_alpha": LM_ALPHA,
            "icit_provenance_counts": {
                "domestic_intact_segments": len(corpora["icit_records"]),
                "excluded": corpora["icit_excluded"],
            },
            "m77_provenance_counts": {
                "domestic_undamaged_segments": len(corpora["m77_undam_seqs"]),
                "excluded": corpora["m77_excluded"],
            },
        },
        "test_9a_visual_conservation": res_9a,
        "test_9b_mirrored_signs": res_9b,
        "test_9c_icit_091_portability": res_9c,
        "sheet05_visual_conservation": sheet05_visual_conservation,
        "sheet06_export": sheet06_export,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    OUT_MD.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
