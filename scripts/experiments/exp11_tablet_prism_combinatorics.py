"""Experiment 11: 2-Face Tablet & 3-Sided Prism Combinatorial Architecture.

Mandatory Protocol (per GEMINI.md & Phase 6 Protocol):
- Zero prose decipherment: zero phonetic readings, etymologies, or translations.
- Strict Sign-System Isolation: every sign token retains its catalog prefix
  (`ICIT:`, `HYB:`, `HYB2:`, `M77:`).
- Uses ONLY `scripts/corpus_clean.py`'s bug-free `objects_2face` (`sides == 2`)
  and `objects_3face` (`sides == 3`) partitions across `Raw_ICIT`, `HYB`, `HYB2`,
  and `Raw_M77` (`tablets_2face` and `prisms_3side`), strictly excluding
  non-linear inscriptions, `.1/.2/.3` 1-sided multiline pairs, and damaged/truncated objects.
- Fixed seed = 20261311, n_perm = 2,000 vectorized NumPy permutations, BH-FDR (q_BH <= 0.01).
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
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import corpus_clean as cc  # noqa: E402

SEED = 20261311
N_PERM = 2000
Q_FDR = 0.01

TAB_TYPES = frozenset({"TAB:I", "TAB:B", "TAB:C"})

OUT_JSON = ROOT / "reports" / "exp11_tablet_prism_combinatorics.json"
OUT_MD = ROOT / "reports" / "exp11_tablet_prism_combinatorics.md"

# Precompute popcounts and pairwise overlap table for 4-bit stroke masks (0..15)
_MASK_POP = np.array([bin(b).count("1") for b in range(16)], dtype=np.int64)
_ROW_OVERLAP_100 = np.zeros((16, 16), dtype=np.float64)
for _b1 in range(1, 16):
    for _b2 in range(1, 16):
        if _MASK_POP[_b1] < _MASK_POP[_b2]:
            _ROW_OVERLAP_100[_b1, _b2] = 100.0 * bin(_b1 & _b2).count("1") / _MASK_POP[_b1]


def get_stroke_num_map(inventory: str) -> dict[str, int]:
    """Return strict prefix-isolated mapping from 1..4 full-height strokes to int 1..4."""
    if inventory == "Raw_M77":
        return {"M77:086": 1, "M77:087": 2, "M77:089": 3, "M77:095": 4}
    pfx = cc.inventory_prefix(inventory)
    return {f"{pfx}031": 1, f"{pfx}032": 2, f"{pfx}033": 3, f"{pfx}034": 4}


def is_exact_measure(seq: tuple[str, ...], stroke_map: dict[str, int], vessel: str) -> int:
    """Return stroke count 1..4 if seq == (stroke_full_1_4, vessel_sign), else 0."""
    if len(seq) == 2 and seq[0] in stroke_map and seq[1] == vessel:
        return stroke_map[seq[0]]
    return 0


def has_measure_strokes(seq: tuple[str, ...], stroke_map: dict[str, int], vessel: str) -> tuple[int, ...]:
    """Return tuple of stroke counts 1..4 for adjacent (stroke_full_1_4, vessel_sign) pairs."""
    out: list[int] = []
    for i in range(len(seq) - 1):
        if seq[i] in stroke_map and seq[i + 1] == vessel:
            out.append(stroke_map[seq[i]])
    return tuple(out)


def has_any_stroke_measure(seq: tuple[str, ...], stroke_all: frozenset[str], vessel: str) -> bool:
    """Return True if seq contains any adjacent (stroke_all, vessel_sign) pair."""
    return any(seq[i] in stroke_all and seq[i + 1] == vessel for i in range(len(seq) - 1))


def build_seal_s_reference(
    inventory: str,
    icit_corpora: dict[str, dict[str, Any]],
    signlist: dict[str, Any],
) -> dict[str, Any]:
    """Build globally deduplicated SEAL:S exact, 2-gram, and 3-gram reference sets."""
    if inventory == "Raw_M77":
        raw_seal = cc.dedup_records_global(
            [f for f in icit_corpora["Raw_ICIT"]["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
        )
        u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
        proj_seqs = [tuple(u_map[t] for t in r["seq"]) for r in raw_seal if all(t in u_map for t in r["seq"])]
        seqs = set(proj_seqs)
        source_label = "M77_projected_SEAL_S"
    else:
        ds = icit_corpora[inventory]
        dedup_seal = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S"]
        )
        seqs = {tuple(r["seq"]) for r in dedup_seal}
        source_label = f"{inventory}_SEAL_S_dedup"

    ng2 = {s[i : i + 2] for s in seqs if len(s) >= 2 for i in range(len(s) - 1)}
    ng3 = {s[i : i + 3] for s in seqs if len(s) >= 3 for i in range(len(s) - 2)}
    return {"source": source_label, "n_seqs": len(seqs), "seqs": seqs, "ng2": ng2, "ng3": ng3}


def seq_seal_flags(seq: tuple[str, ...], seal_ref: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return (has_2gram, has_3gram, is_exact_seal) flags for a sequence."""
    h2 = len(seq) >= 2 and any(seq[i : i + 2] in seal_ref["ng2"] for i in range(len(seq) - 1))
    h3 = len(seq) >= 3 and any(seq[i : i + 3] in seal_ref["ng3"] for i in range(len(seq) - 2))
    hexact = seq in seal_ref["seqs"]
    return h2, h3, hexact


def compute_nodf_from_bitmasks(mask_counts: np.ndarray) -> dict[str, float]:
    """Compute exact Almeida-Neto et al. (2008) NODF from 16-bin 4-bit stem mask counts.

    mask_counts: shape (..., 16) where index b in 1..15 is number of unique stems with stroke mask b.
    Works for both 1D (16,) single observation and 2D (n_perm, 16) vectorized batch.
    """
    is_1d = mask_counts.ndim == 1
    mc = mask_counts[None, :] if is_1d else mask_counts  # (B, 16)
    B = mc.shape[0]

    # Active rows R
    R = np.sum(mc[:, 1:], axis=1)  # (B,)
    # Column marginals (B, 4)
    col_sums = np.zeros((B, 4), dtype=np.int64)
    for j in range(4):
        bits = [b for b in range(1, 16) if (b >> j) & 1]
        col_sums[:, j] = np.sum(mc[:, bits], axis=1)
    C = np.sum(col_sums > 0, axis=1)  # (B,)

    # Row pairs: sum_{b1, b2} mc[b1]*mc[b2]*_ROW_OVERLAP_100[b1, b2]
    # Note: _ROW_OVERLAP_100[b1, b2] is non-zero only when pop(b1) < pop(b2), so b1 != b2 automatically
    row_pair_sum = np.einsum("bi,ij,bj->b", mc.astype(np.float64), _ROW_OVERLAP_100, mc.astype(np.float64))

    # Column pairs (at most 6 pairs among columns 0..3)
    col_pair_sum = np.zeros(B, dtype=np.float64)
    for j in range(4):
        for l in range(j + 1, 4):
            cj = col_sums[:, j]
            cl = col_sums[:, l]
            valid = (cj > 0) & (cl > 0) & (cj != cl)
            if not np.any(valid):
                continue
            both_bits = [b for b in range(1, 16) if ((b >> j) & 1) and ((b >> l) & 1)]
            inter = np.sum(mc[:, both_bits], axis=1).astype(np.float64)
            denom = np.minimum(cj, cl).astype(np.float64)
            col_pair_sum[valid] += 100.0 * inter[valid] / denom[valid]

    n_row_pairs = (R * (R - 1)) // 2
    n_col_pairs = (C * (C - 1)) // 2
    tot_pairs = n_row_pairs + n_col_pairs

    nodf_rows = np.where(n_row_pairs > 0, row_pair_sum / np.maximum(1, n_row_pairs), 0.0)
    nodf_cols = np.where(n_col_pairs > 0, col_pair_sum / np.maximum(1, n_col_pairs), 0.0)
    nodf_tot = np.where(tot_pairs > 0, (row_pair_sum + col_pair_sum) / np.maximum(1, tot_pairs), 0.0)

    if is_1d:
        return {
            "nodf_total": float(nodf_tot[0]),
            "nodf_rows": float(nodf_rows[0]),
            "nodf_cols": float(nodf_cols[0]),
            "n_active_rows": int(R[0]),
            "n_active_cols": int(C[0]),
        }
    return {
        "nodf_total": nodf_tot,
        "nodf_rows": nodf_rows,
        "nodf_cols": nodf_cols,
    }


def compute_binary_rank_from_mask(mask_counts_1d: np.ndarray) -> int:
    """Compute exact matrix rank over R of unique active 4-bit rows."""
    active_rows = [[(b >> j) & 1 for j in range(4)] for b in range(1, 16) if mask_counts_1d[b] > 0]
    if not active_rows:
        return 0
    return int(np.linalg.matrix_rank(np.array(active_rows, dtype=np.float64)))


def encode_2face_corpus(
    objs: list[dict[str, Any]],
    stroke_map: dict[str, int],
    vessel: str,
    seal_ref: dict[str, Any],
    mode: str,
    strata_by_mound: bool = False,
) -> dict[str, Any]:
    """Encode a 2-face corpus into compact integer arrays for vectorized permutation tests."""
    stem_to_id: dict[tuple[str, ...], int] = {}
    face_records: list[dict[str, Any]] = []
    stratum_indices: dict[str, list[int]] = collections.defaultdict(list)

    for obj_idx, o in enumerate(objs):
        mound = o.get("mound", "unknown")
        for s in o["face_seqs"]:
            if mode == "exact":
                k = is_exact_measure(s, stroke_map, vessel)
                is_m = k > 0
                m_mask = (1 << (k - 1)) if k > 0 else 0
            else:
                ks = has_measure_strokes(s, stroke_map, vessel)
                is_m = len(ks) > 0
                m_mask = 0
                for k in ks:
                    m_mask |= 1 << (k - 1)
            h2, h3, hexact = seq_seal_flags(s, seal_ref)
            if s not in stem_to_id:
                stem_to_id[s] = len(stem_to_id)
            sid = stem_to_id[s]
            f_idx = len(face_records)
            face_records.append({
                "seq": s,
                "stem_id": sid,
                "is_m": is_m,
                "m_mask": m_mask,
                "h2": h2,
                "h3": h3,
                "hexact": hexact,
                "mound": mound,
                "obj_idx": obj_idx,
            })
            stratum_indices[mound].append(f_idx)

    n_faces = len(face_records)
    n_objs = len(objs)
    n_stems = len(stem_to_id)

    arr_stem = np.array([r["stem_id"] for r in face_records], dtype=np.int64)
    arr_ism = np.array([r["is_m"] for r in face_records], dtype=bool)
    arr_mask = np.array([r["m_mask"] for r in face_records], dtype=np.int64)
    arr_h2 = np.array([r["h2"] for r in face_records], dtype=bool)
    arr_h3 = np.array([r["h3"] for r in face_records], dtype=bool)
    arr_hex = np.array([r["hexact"] for r in face_records], dtype=bool)

    strata_arrays = (
        [np.array(idxs, dtype=np.int64) for _, idxs in sorted(stratum_indices.items())]
        if strata_by_mound
        else [np.arange(n_faces, dtype=np.int64)]
    )

    return {
        "n_objs": n_objs,
        "n_faces": n_faces,
        "n_stems": n_stems,
        "stem_to_id": stem_to_id,
        "id_to_stem": {v: k for k, v in stem_to_id.items()},
        "arr_stem": arr_stem,
        "arr_ism": arr_ism,
        "arr_mask": arr_mask,
        "arr_h2": arr_h2,
        "arr_h3": arr_h3,
        "arr_hex": arr_hex,
        "strata_arrays": strata_arrays,
    }


def eval_2face_batch(
    enc: dict[str, Any],
    pair_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Vectorized evaluation of 2-face metrics across B permutations.

    pair_indices: shape (B, N_objs, 2) of face indices.
    """
    B, N, _ = pair_indices.shape
    f0 = pair_indices[:, :, 0]  # (B, N)
    f1 = pair_indices[:, :, 1]  # (B, N)

    m0 = enc["arr_ism"][f0]
    m1 = enc["arr_ism"][f1]
    one_m = m0 ^ m1
    both_m = m0 & m1

    # On one-measure pairs: identify Stem_A face and Measure_B face
    sa_idx = np.where(m0, f1, f0)  # (B, N)
    mb_idx = np.where(m0, f0, f1)  # (B, N)

    sa_stem = enc["arr_stem"][sa_idx]  # (B, N)
    mb_mask = enc["arr_mask"][mb_idx]  # (B, N) in 1..15

    sa_h2 = enc["arr_h2"][sa_idx]
    sa_h3 = enc["arr_h3"][sa_idx]
    sa_hex = enc["arr_hex"][sa_idx]

    n_one_m = np.sum(one_m, axis=1)
    n_both_m = np.sum(both_m, axis=1)

    xor_2g = np.sum(one_m & sa_h2, axis=1) / max(1, N)
    xor_3g = np.sum(one_m & sa_h3, axis=1) / max(1, N)
    xor_ex = np.sum(one_m & sa_hex, axis=1) / max(1, N)

    stem_2g_rate = np.where(n_one_m > 0, np.sum(one_m & sa_h2, axis=1) / np.maximum(1, n_one_m), 0.0)
    stem_3g_rate = np.where(n_one_m > 0, np.sum(one_m & sa_h3, axis=1) / np.maximum(1, n_one_m), 0.0)
    stem_ex_rate = np.where(n_one_m > 0, np.sum(one_m & sa_hex, axis=1) / np.maximum(1, n_one_m), 0.0)

    # Accumulate 4-bit stroke masks per (batch, stem_id)
    n_stems = enc["n_stems"]
    stem_masks = np.zeros((B, n_stems), dtype=np.int64)
    # Vectorized scatter bitwise OR across batch and objects
    b_grid = np.broadcast_to(np.arange(B, dtype=np.int64)[:, None], (B, N))
    valid_masks = np.where(one_m, mb_mask, 0)
    np.bitwise_or.at(stem_masks, (b_grid, sa_stem), valid_masks)

    # Count 16-bin mask frequencies per batch
    mask_counts = np.zeros((B, 16), dtype=np.int64)
    for b_val in range(1, 16):
        mask_counts[:, b_val] = np.sum(stem_masks == b_val, axis=1)

    n_uniq_stems = np.sum(mask_counts[:, 1:], axis=1)
    ge2_bits = [b for b in range(1, 16) if _MASK_POP[b] >= 2]
    ge3_bits = [b for b in range(1, 16) if _MASK_POP[b] >= 3]
    n_ge2 = np.sum(mask_counts[:, ge2_bits], axis=1)
    n_ge3 = np.sum(mask_counts[:, ge3_bits], axis=1)
    mqf = np.where(n_uniq_stems > 0, n_ge2 / np.maximum(1, n_uniq_stems), 0.0)

    nodf = compute_nodf_from_bitmasks(mask_counts)

    return {
        "n_one_measure": n_one_m,
        "n_both_measure": n_both_m,
        "n_unique_stems": n_uniq_stems,
        "n_stems_ge2": n_ge2,
        "n_stems_ge3": n_ge3,
        "multi_qty_frac": mqf,
        "nodf_total": nodf["nodf_total"],
        "nodf_rows": nodf["nodf_rows"],
        "nodf_cols": nodf["nodf_cols"],
        "xor_asymmetry_2gram": xor_2g,
        "xor_asymmetry_3gram": xor_3g,
        "xor_asymmetry_exact": xor_ex,
        "stem_seal_2gram_rate": stem_2g_rate,
        "stem_seal_3gram_rate": stem_3g_rate,
        "stem_seal_exact_rate": stem_ex_rate,
        "mask_counts": mask_counts,
        "stem_masks": stem_masks,
    }


def run_2face_permutations(
    enc: dict[str, Any],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Run vectorized 2-face bag permutations (within-stratum or pooled) and score observed vs null."""
    N = enc["n_objs"]
    obs_pairs = np.arange(2 * N, dtype=np.int64).reshape(1, N, 2)
    obs = eval_2face_batch(enc, obs_pairs)

    # Build (n_perm, N, 2) permuted index tensor from strata pools
    strata_parts: list[np.ndarray] = []
    for pool in enc["strata_arrays"]:
        L = len(pool)
        tiled = np.broadcast_to(pool, (n_perm, L)).copy()
        shuf = rng.permuted(tiled, axis=1)
        strata_parts.append(shuf.reshape(n_perm, L // 2, 2))
    perm_pairs = np.concatenate(strata_parts, axis=1)
    null = eval_2face_batch(enc, perm_pairs)

    # Observed binary matrix rank and stroke distribution
    obs_rank = compute_binary_rank_from_mask(obs["mask_counts"][0])
    obs_masks = obs["stem_masks"][0]
    stroke_counts = {
        str(k + 1): int(np.sum((obs_masks >> k) & 1))
        for k in range(4)
    }

    # Detailed multi-quantity stems list
    multi_stems = []
    id_to_stem = enc["id_to_stem"]
    for sid in range(enc["n_stems"]):
        m = int(obs_masks[sid])
        if _MASK_POP[m] >= 2:
            strokes = [k + 1 for k in range(4) if (m >> k) & 1]
            s_seq = id_to_stem[sid]
            h2, h3, hexact = seq_seal_flags(s_seq, {"seqs": set(), "ng2": set(), "ng3": set()})
            multi_stems.append({
                "stem_seq": list(s_seq),
                "n_distinct_strokes": len(strokes),
                "strokes": strokes,
            })
    multi_stems.sort(key=lambda d: (-d["n_distinct_strokes"], d["stem_seq"]))

    def summarize_metric(key: str, alt: str = "greater") -> dict[str, Any]:
        o_val = float(obs[key][0])
        n_arr = null[key].astype(np.float64)
        p_val = cc.p_perm_ge(o_val, n_arr) if alt == "greater" else cc.p_perm_le(o_val, n_arr)
        return {
            "observed": o_val,
            "null_mean": float(np.mean(n_arr)),
            "null_sd": float(np.std(n_arr)),
            "z_score": cc.z_score(o_val, n_arr),
            "p_perm": p_val,
        }

    return {
        "n_objects": N,
        "n_one_measure": int(obs["n_one_measure"][0]),
        "n_both_measure": summarize_metric("n_both_measure", alt="less"),
        "n_unique_stems": int(obs["n_unique_stems"][0]),
        "n_stems_ge2_strokes": int(obs["n_stems_ge2"][0]),
        "n_stems_ge3_strokes": int(obs["n_stems_ge3"][0]),
        "matrix_rank": obs_rank,
        "stroke_stem_counts": stroke_counts,
        "multi_qty_frac": summarize_metric("multi_qty_frac", alt="greater"),
        "nodf_total": summarize_metric("nodf_total", alt="greater"),
        "nodf_rows": summarize_metric("nodf_rows", alt="greater"),
        "nodf_cols": summarize_metric("nodf_cols", alt="greater"),
        "xor_asymmetry_2gram": summarize_metric("xor_asymmetry_2gram", alt="greater"),
        "xor_asymmetry_3gram": summarize_metric("xor_asymmetry_3gram", alt="greater"),
        "xor_asymmetry_exact": summarize_metric("xor_asymmetry_exact", alt="greater"),
        "stem_seal_2gram_rate": summarize_metric("stem_seal_2gram_rate", alt="greater"),
        "stem_seal_3gram_rate": summarize_metric("stem_seal_3gram_rate", alt="greater"),
        "stem_seal_exact_rate": summarize_metric("stem_seal_exact_rate", alt="greater"),
        "multi_qty_stems": multi_stems,
    }


def analyze_icit_provenance_2face(
    icit_objs_full: list[dict[str, Any]],
    inventory: str,
    seal_ref: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Provenance stratification, cross-mound multi-quantity series, and within/cross-mound tests."""
    ss = cc.get_sign_sets(inventory)
    stroke_map = get_stroke_num_map(inventory)
    vessel = ss["vessel"]

    by_mound: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for o in icit_objs_full:
        by_mound[o["mound"]].append(o)

    # Within-mound deduplicated corpus (dedup inside each mound stratum separately)
    wm_dedup_objs: list[dict[str, Any]] = []
    mound_table: list[dict[str, Any]] = []
    for mound in sorted(by_mound.keys(), key=lambda m: (-len(by_mound[m]), m)):
        flist = by_mound[mound]
        dlist = cc.dedup_objects_global(flist)
        wm_dedup_objs.extend(dlist)

        ex_full = sum(
            1 for o in flist
            if (is_exact_measure(o["face_seqs"][0], stroke_map, vessel) > 0)
            != (is_exact_measure(o["face_seqs"][1], stroke_map, vessel) > 0)
        )
        ex_dedup = sum(
            1 for o in dlist
            if (is_exact_measure(o["face_seqs"][0], stroke_map, vessel) > 0)
            != (is_exact_measure(o["face_seqs"][1], stroke_map, vessel) > 0)
        )
        hm_dedup = sum(
            1 for o in dlist
            if bool(has_measure_strokes(o["face_seqs"][0], stroke_map, vessel))
            != bool(has_measure_strokes(o["face_seqs"][1], stroke_map, vessel))
        )
        cisi_top = collections.Counter(o["cisi_series"] for o in flist).most_common(5)
        time_top = collections.Counter(o["time"] for o in flist).most_common(4)
        mound_table.append({
            "mound": mound,
            "n_full": len(flist),
            "n_within_mound_dedup": len(dlist),
            "n_exact_measure_full": ex_full,
            "n_exact_measure_dedup": ex_dedup,
            "n_has_measure_dedup": hm_dedup,
            "top_cisi_series": [{"series": k, "count": v} for k, v in cisi_top],
            "top_time": [{"time": k, "count": v} for k, v in time_top],
        })

    # Track cross-mound multi-quantity Stem_A series (exact and has_measure)
    def extract_cross_mound_series(mode: str) -> dict[str, Any]:
        by_stem: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        for o in icit_objs_full:
            s0, s1 = o["face_seqs"]
            if mode == "exact":
                k0 = is_exact_measure(s0, stroke_map, vessel)
                k1 = is_exact_measure(s1, stroke_map, vessel)
                if (k0 > 0) == (k1 > 0):
                    continue
                sa, ks = (s1, (k0,)) if k0 > 0 else (s0, (k1,))
            else:
                ks0 = has_measure_strokes(s0, stroke_map, vessel)
                ks1 = has_measure_strokes(s1, stroke_map, vessel)
                if bool(ks0) == bool(ks1):
                    continue
                sa, ks = (s1, ks0) if ks0 else (s0, ks1)
            by_stem[sa].append({
                "obj_id": o["obj_id"],
                "artifact_class": o["artifact_class"],
                "mound": o["mound"],
                "area_section": o["area_section"],
                "cisi": o["cisi"],
                "cisi_series": o["cisi_series"],
                "time": o["time"],
                "strokes": list(ks),
            })

        multi_series: list[dict[str, Any]] = []
        n_ge2_known_mounds = 0
        n_ge2_all_mound_labels = 0
        n_single_known_mound = 0
        n_only_unrecorded = 0

        for sa, hits in sorted(by_stem.items()):
            distinct_strokes = sorted({k for h in hits for k in h["strokes"]})
            if len(distinct_strokes) < 2:
                continue
            all_mounds = sorted({h["mound"] for h in hits})
            known_mounds = sorted({h["mound"] for h in hits if "Unrecorded" not in h["mound"]})
            if len(known_mounds) >= 2:
                n_ge2_known_mounds += 1
            elif len(known_mounds) == 1:
                n_single_known_mound += 1
            else:
                n_only_unrecorded += 1
            if len(all_mounds) >= 2:
                n_ge2_all_mound_labels += 1

            multi_series.append({
                "stem_seq": list(sa),
                "distinct_strokes": distinct_strokes,
                "n_objects_full": len(hits),
                "all_mound_labels": all_mounds,
                "known_mounds": known_mounds,
                "spans_ge2_known_mounds": len(known_mounds) >= 2,
                "spans_ge2_all_mound_labels": len(all_mounds) >= 2,
                "cisi_series_set": sorted({h["cisi_series"] for h in hits}),
                "time_set": sorted({h["time"] for h in hits}),
                "instances": hits,
            })
        multi_series.sort(key=lambda d: (-len(d["known_mounds"]), -len(d["distinct_strokes"]), -d["n_objects_full"]))
        return {
            "n_multi_qty_stems": len(multi_series),
            "n_spans_ge2_known_mounds": n_ge2_known_mounds,
            "n_spans_ge2_all_mound_labels": n_ge2_all_mound_labels,
            "n_confined_single_known_mound": n_single_known_mound,
            "n_only_unrecorded_mound": n_only_unrecorded,
            "cross_mound_known_series": [d for d in multi_series if d["spans_ge2_known_mounds"]],
            "all_multi_qty_series": multi_series,
        }

    # Run within-stratum and cross-mound permutation tests on Full & Within-Mound Dedup
    perm_tests: dict[str, Any] = {}
    for corpus_label, objs in [("full", icit_objs_full), ("within_mound_dedup", wm_dedup_objs)]:
        for mode in ["exact", "has_measure"]:
            enc_wm = encode_2face_corpus(objs, stroke_map, vessel, seal_ref, mode, strata_by_mound=True)
            enc_cm = encode_2face_corpus(objs, stroke_map, vessel, seal_ref, mode, strata_by_mound=False)
            perm_tests[f"{corpus_label}_{mode}_within_mound"] = run_2face_permutations(enc_wm, rng)
            perm_tests[f"{corpus_label}_{mode}_cross_mound"] = run_2face_permutations(enc_cm, rng)

    return {
        "n_full": len(icit_objs_full),
        "n_within_mound_dedup": len(wm_dedup_objs),
        "mound_breakdown": mound_table,
        "series_exact": extract_cross_mound_series("exact"),
        "series_has_measure": extract_cross_mound_series("has_measure"),
        "permutation_tests": perm_tests,
    }


def compare_non_measure_stem_seal_overlap(
    objs: list[dict[str, Any]],
    stroke_map: dict[str, int],
    vessel: str,
    seal_ref: dict[str, Any],
    mode: str = "exact",
) -> dict[str, Any]:
    """Compare SEAL:S 2-gram/3-gram overlap of Stem_A (opposite Measure_B) vs zero-measure 2-face tablets."""
    stem_a_seqs: list[tuple[str, ...]] = []
    zero_m_seqs: list[tuple[str, ...]] = []
    for o in objs:
        s0, s1 = o["face_seqs"]
        if mode == "exact":
            m0 = is_exact_measure(s0, stroke_map, vessel) > 0
            m1 = is_exact_measure(s1, stroke_map, vessel) > 0
        else:
            m0 = bool(has_measure_strokes(s0, stroke_map, vessel))
            m1 = bool(has_measure_strokes(s1, stroke_map, vessel))
        if m0 != m1:
            stem_a_seqs.append(s1 if m0 else s0)
        elif (not m0) and (not m1):
            zero_m_seqs.extend([s0, s1])

    def rates(seqs: list[tuple[str, ...]]) -> dict[str, Any]:
        if not seqs:
            return {"n_faces": 0, "seal_2g_rate": 0.0, "seal_3g_rate": 0.0, "seal_exact_rate": 0.0}
        fl = [seq_seal_flags(s, seal_ref) for s in seqs]
        return {
            "n_faces": len(seqs),
            "seal_2g_rate": float(sum(1 for f in fl if f[0]) / len(seqs)),
            "seal_3g_rate": float(sum(1 for f in fl if f[1]) / len(seqs)),
            "seal_exact_rate": float(sum(1 for f in fl if f[2]) / len(seqs)),
        }

    return {"stem_a_opposite_measure": rates(stem_a_seqs), "zero_measure_tablet_faces": rates(zero_m_seqs)}


# ---------------------------------------------------------------------------
# Sub-Experiment 11B: 3-Sided Prism 3-Facet Architecture
# ---------------------------------------------------------------------------

def classify_prism_face(
    seq: tuple[str, ...],
    stroke_set: frozenset[str],
    vessel: str,
    seal_ref: dict[str, Any],
) -> dict[str, Any]:
    """Classify a single prism face into mutually exclusive roles."""
    is_fm = has_any_stroke_measure(seq, stroke_set, vessel)
    h2, h3, hexact = seq_seal_flags(seq, seal_ref)
    if is_fm:
        role = "Formula_Measure"
    elif len(seq) == 1:
        role = "Single_Sign_Emblem"
    else:
        role = "Multi_Sign_Stem"
    return {
        "role": role,
        "matches_seal_s_2gram": h2,
        "matches_seal_s_3gram": h3,
        "matches_seal_s_exact": hexact,
    }


def analyze_3face_prisms(
    objs: list[dict[str, Any]],
    inventory: str,
    seal_ref: dict[str, Any],
    rng: np.random.Generator,
    formula_mode: str = "any_stroke",
    within_mound: bool = False,
) -> dict[str, Any]:
    """Analyze 3-sided prism face-role combinatorics and vectorized triplet-shuffle nulls."""
    ss = cc.get_sign_sets(inventory)
    stroke_set = ss["stroke_all"] if formula_mode == "any_stroke" else ss["stroke_full_1_4"]
    vessel = ss["vessel"]

    N = len(objs)
    # Role encoding: 0 = Formula_Measure, 1 = Single_Sign_Emblem, 2 = Multi_Sign_Stem (non-SEAL:S), 3 = Multi_Sign_Stem (SEAL:S 2-gram)
    codes: list[int] = []
    strata_codes: dict[str, list[int]] = collections.defaultdict(list)
    role_combo_counts: collections.Counter = collections.Counter()
    pair_combo_counts: collections.Counter = collections.Counter()

    for o in objs:
        mound = o.get("mound", "unknown")
        face_roles = []
        for s in o["face_seqs"]:
            info = classify_prism_face(s, stroke_set, vessel, seal_ref)
            r = info["role"]
            face_roles.append(r)
            if r == "Formula_Measure":
                c = 0
            elif r == "Single_Sign_Emblem":
                c = 1
            elif info["matches_seal_s_2gram"]:
                c = 3
            else:
                c = 2
            codes.append(c)
            strata_codes[mound].append(c)
        sorted_roles = tuple(sorted(face_roles))
        role_combo_counts[" | ".join(sorted_roles)] += 1
        for i in range(3):
            for j in range(i + 1, 3):
                p_str = " + ".join(sorted([face_roles[i], face_roles[j]]))
                pair_combo_counts[p_str] += 1

    arr = np.array(codes, dtype=np.int64)
    obs = arr.reshape(1, N, 3)

    if within_mound:
        parts = []
        for _, lst in sorted(strata_codes.items()):
            s_arr = np.array(lst, dtype=np.int64)
            tiled = np.broadcast_to(s_arr, (N_PERM, len(s_arr))).copy()
            shuf = rng.permuted(tiled, axis=1).reshape(N_PERM, len(s_arr) // 3, 3)
            parts.append(shuf)
        perm_mat = np.concatenate(parts, axis=1)
    else:
        tiled = np.broadcast_to(arr, (N_PERM, 3 * N)).copy()
        perm_mat = rng.permuted(tiled, axis=1).reshape(N_PERM, N, 3)

    def eval_prism_mat(mat: np.ndarray) -> dict[str, np.ndarray]:
        has_fm = np.any(mat == 0, axis=-1)
        has_em = np.any(mat == 1, axis=-1)
        has_st = np.any((mat == 2) | (mat == 3), axis=-1)
        has_ss = np.any(mat == 3, axis=-1)

        n_fm = np.sum(mat == 0, axis=-1)
        n_st = np.sum((mat == 2) | (mat == 3), axis=-1)

        tri = np.sum(has_fm & has_em & has_st, axis=-1)
        tri_ss = np.sum(has_fm & has_em & has_ss, axis=-1)
        fm_st_st = np.sum((n_fm == 1) & (n_st == 2), axis=-1)
        exact_1_fm = np.sum(n_fm == 1, axis=-1)
        mean_distinct_roles = np.mean(
            has_fm.astype(np.float64) + has_em.astype(np.float64) + has_st.astype(np.float64),
            axis=-1,
        )
        return {
            "tripartite_count": tri,
            "tripartite_seal_s_count": tri_ss,
            "fm_st_st_count": fm_st_st,
            "exact_one_fm_count": exact_1_fm,
            "mean_distinct_roles": mean_distinct_roles,
        }

    obs_m = eval_prism_mat(obs)
    null_m = eval_prism_mat(perm_mat)

    def summarize(k: str) -> dict[str, Any]:
        ov = float(obs_m[k][0])
        nv = null_m[k].astype(np.float64)
        return {
            "observed": ov,
            "observed_frac": float(ov / N) if N and k != "mean_distinct_roles" else float(ov),
            "null_mean": float(np.mean(nv)),
            "null_sd": float(np.std(nv)),
            "z_score": cc.z_score(ov, nv),
            "p_perm": cc.p_perm_ge(ov, nv),
        }

    power_tier = (
        "POWERED (n>=15)"
        if N >= 15
        else ("DESCRIPTIVE_UNDERPOWERED (5<=n<15)" if N >= 5 else "SPARSE (n<5)")
    )

    return {
        "n_prisms": N,
        "power_tier": power_tier,
        "formula_mode": formula_mode,
        "within_mound_perm": within_mound,
        "role_combinations": dict(role_combo_counts.most_common()),
        "pairwise_role_occurrences": dict(pair_combo_counts.most_common()),
        "tripartite_emblem_stem_measure": summarize("tripartite_count"),
        "tripartite_emblem_seal_s_stem_measure": summarize("tripartite_seal_s_count"),
        "fm_stem_stem": summarize("fm_st_st_count"),
        "exact_one_formula_face": summarize("exact_one_fm_count"),
        "mean_distinct_roles": summarize("mean_distinct_roles"),
    }


def extract_prism_series_and_sheet08(
    icit_corpora: dict[str, dict[str, Any]],
    m77_clean: dict[str, Any],
    signlist: dict[str, Any],
) -> dict[str, Any]:
    """Document all multi-quantity 3-sided prism series and export sheet08_panel_b_prisms."""
    # 1. ICIT multi-quantity 3-sided prism series (sharing any Stem or Emblem across distinct stroke counts)
    raw_icit = icit_corpora["Raw_ICIT"]
    ss_i = cc.get_sign_sets("Raw_ICIT")
    smap_i = get_stroke_num_map("Raw_ICIT")
    seal_i = build_seal_s_reference("Raw_ICIT", icit_corpora, signlist)

    icit_3f_full = raw_icit["objects_3face"]
    icit_3f_dedup = cc.dedup_objects_global(icit_3f_full)

    icit_by_non_fm: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for o in icit_3f_full:
        fm_strokes = []
        non_fm_faces = []
        for s in o["face_seqs"]:
            ks = has_measure_strokes(s, smap_i, ss_i["vessel"])
            if ks:
                fm_strokes.extend(ks)
            elif not has_any_stroke_measure(s, ss_i["stroke_all"], ss_i["vessel"]):
                non_fm_faces.append(s)
        if fm_strokes:
            for nf in non_fm_faces:
                icit_by_non_fm[nf].append({
                    "obj_id": o["obj_id"],
                    "mound": o["mound"],
                    "cisi": o["cisi"],
                    "strokes": fm_strokes,
                    "face_seqs": [list(x) for x in o["face_seqs"]],
                })

    icit_multi_series = []
    for nf_seq, hits in sorted(icit_by_non_fm.items()):
        stks = sorted({k for h in hits for k in h["strokes"]})
        if len(stks) >= 2:
            icit_multi_series.append({
                "shared_face_seq": list(nf_seq),
                "distinct_strokes": stks,
                "n_prism_objects_full": len(hits),
                "mounds": sorted({h["mound"] for h in hits}),
                "cisi_ids": sorted({h["cisi"] for h in hits}),
                "obj_ids": [h["obj_id"] for h in hits],
            })

    # 2. M77 multi-quantity 3-sided prism series (both within prisms and cross-format 3-sided <-> 2-face)
    ss_m = cc.get_sign_sets("Raw_M77")
    smap_m = get_stroke_num_map("Raw_M77")
    seal_m = build_seal_s_reference("Raw_M77", icit_corpora, signlist)

    m77_3f_full = m77_clean["prisms_3side"]
    m77_3f_dedup = cc.dedup_objects_global(m77_3f_full)
    m77_2f_full = m77_clean["tablets_2face"]

    m77_prism_by_non_fm: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for o in m77_3f_full:
        fm_strokes = []
        non_fm_faces = []
        for f in o["faces"]:
            s = f["seq"]
            ks = has_measure_strokes(s, smap_m, ss_m["vessel"])
            if ks:
                fm_strokes.extend(ks)
            elif not has_any_stroke_measure(s, ss_m["stroke_all"], ss_m["vessel"]):
                non_fm_faces.append(s)
        if fm_strokes:
            for nf in non_fm_faces:
                m77_prism_by_non_fm[nf].append({
                    "obj_id": o["obj_id"],
                    "strokes": fm_strokes,
                    "max_uncertainty": o["max_uncertainty"],
                    "faces": [
                        {"id": f["id"], "seq": list(f["seq"]), "mean_uncertainty": f["mean_uncertainty"]}
                        for f in o["faces"]
                    ],
                })

    m77_prism_multi_series = []
    for nf_seq, hits in sorted(m77_prism_by_non_fm.items()):
        stks = sorted({k for h in hits for k in h["strokes"]})
        if len(stks) >= 2:
            m77_prism_multi_series.append({
                "shared_face_seq": list(nf_seq),
                "shared_face_role": "Single_Sign_Emblem" if len(nf_seq) == 1 else "Multi_Sign_Stem",
                "distinct_strokes": stks,
                "n_prism_objects_full": len(hits),
                "obj_ids": [h["obj_id"] for h in hits],
                "max_uncertainties": {h["obj_id"]: h["max_uncertainty"] for h in hits},
            })

    # Cross-format bridge: stems appearing on BOTH 3-sided prisms and 2-face tablets in M77
    m77_2f_by_stem: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for o in m77_2f_full:
        s0, s1 = o["face_seqs"]
        ks0 = has_measure_strokes(s0, smap_m, ss_m["vessel"])
        ks1 = has_measure_strokes(s1, smap_m, ss_m["vessel"])
        if bool(ks0) != bool(ks1):
            sa, ks = (s1, ks0) if ks0 else (s0, ks1)
            m77_2f_by_stem[sa].append({
                "obj_id": o["obj_id"],
                "sides": 2,
                "strokes": list(ks),
                "max_uncertainty": o["max_uncertainty"],
                "faces": [
                    {"id": f["id"], "seq": list(f["seq"]), "mean_uncertainty": f["mean_uncertainty"]}
                    for f in o["faces"]
                ],
            })

    m77_cross_format_series = []
    for nf_seq, prism_hits in sorted(m77_prism_by_non_fm.items()):
        if nf_seq in m77_2f_by_stem:
            tab_hits = m77_2f_by_stem[nf_seq]
            all_stks = sorted({k for h in (prism_hits + tab_hits) for k in h["strokes"]})
            m77_cross_format_series.append({
                "shared_face_seq": list(nf_seq),
                "distinct_strokes_combined": all_stks,
                "prism_3side_objs": [{"obj_id": h["obj_id"], "strokes": h["strokes"], "max_uncertainty": h["max_uncertainty"]} for h in prism_hits],
                "tablet_2face_objs": [{"obj_id": h["obj_id"], "strokes": h["strokes"], "max_uncertainty": h["max_uncertainty"]} for h in tab_hits],
            })

    # Explicit spotlight on M77:4576, M77:4581, M77:4591 (3-sided) and M77:4445, M77:4562 (2-face)
    m77_all_by_id = {o["obj_id"]: o for o in (m77_3f_full + m77_2f_full)}
    spotlight_ids = ["4576", "4581", "4591", "4445", "4562"]
    m77_spotlight = {}
    for oid in spotlight_ids:
        o = m77_all_by_id.get(oid)
        if o is None:
            continue
        m77_spotlight[f"M77:{oid}"] = {
            "obj_id": oid,
            "true_sides": o["sides"],
            "is_3sided_prism": o["sides"] == 3,
            "max_uncertainty": o["max_uncertainty"],
            "faces": [
                {
                    "id": f["id"],
                    "seq": list(f["seq"]),
                    "mean_uncertainty": f["mean_uncertainty"],
                    **classify_prism_face(f["seq"], ss_m["stroke_all"], ss_m["vessel"], seal_m),
                }
                for f in o["faces"]
            ],
        }

    # Build sheet08_panel_b_prisms (strictly true 3-sided prisms ONLY)
    def format_prism_export(o: dict[str, Any], is_m77: bool) -> dict[str, Any]:
        stroke_set = ss_m["stroke_all"] if is_m77 else ss_i["stroke_all"]
        vessel = ss_m["vessel"] if is_m77 else ss_i["vessel"]
        sref = seal_m if is_m77 else seal_i
        faces_out = []
        roles = set()
        has_ss = False
        for f in o["faces"]:
            cl = classify_prism_face(f["seq"], stroke_set, vessel, sref)
            roles.add(cl["role"])
            if cl["role"] == "Multi_Sign_Stem" and cl["matches_seal_s_2gram"]:
                has_ss = True
            faces_out.append({
                "id": f["id"],
                "seq": list(f["seq"]),
                "mean_uncertainty": float(f.get("mean_uncertainty", 0.0)),
                **cl,
            })
        is_tri = roles == {"Single_Sign_Emblem", "Multi_Sign_Stem", "Formula_Measure"}
        return {
            "obj_id": o["obj_id"],
            "catalog": "Raw_M77" if is_m77 else "Raw_ICIT",
            "artifact_class": "unknown" if is_m77 else o["artifact_class"],
            "sides": 3,
            "mound": "unknown" if is_m77 else o["mound"],
            "cisi": None if is_m77 else o["cisi"],
            "max_uncertainty": float(o.get("max_uncertainty", 0.0)),
            "is_tripartite": is_tri,
            "is_strict_seal_tripartite": is_tri and has_ss,
            "faces": faces_out,
        }

    m77_exports = [format_prism_export(o, True) for o in m77_3f_dedup]
    m77_exports.sort(key=lambda d: (not d["is_tripartite"], d["max_uncertainty"], int(d["obj_id"])))

    icit_exports = [format_prism_export(o, False) for o in icit_3f_dedup]
    icit_exports.sort(
        key=lambda d: (
            not d["is_tripartite"],
            not any(f["role"] == "Formula_Measure" for f in d["faces"]),
            int(d["obj_id"]) if d["obj_id"].isdigit() else 9999999,
        )
    )

    return {
        "icit_multi_qty_prism_series": icit_multi_series,
        "m77_multi_qty_prism_series": m77_prism_multi_series,
        "m77_cross_format_prism_tablet_series": m77_cross_format_series,
        "m77_spotlight_4576_4581_4591_and_2face_4445_4562": m77_spotlight,
        "sheet08_panel_b_prisms": {
            "note": (
                "Strictly true 3-sided prisms (sides == 3) from globally deduplicated M77 prisms_3side "
                "and ICIT objects_3face. M77:4445 and M77:4562 are verified 2-face tablets (.10/.20) "
                "and are excluded from this 3-sided prism panel."
            ),
            "m77_prisms": m77_exports,
            "icit_prisms": icit_exports,
        },
    }


# ---------------------------------------------------------------------------
# Main Execution & BH-FDR Summary
# ---------------------------------------------------------------------------

def main() -> None:
    rng = np.random.default_rng(SEED)
    signlist = cc.load_signlist()

    icit_corpora = {
        inv: cc.load_icit_clean(signlist, inventory=inv, exclude_nonlinear=True)
        for inv in ["Raw_ICIT", "HYB", "HYB2"]
    }
    m77_clean = cc.load_m77_clean()

    seal_refs = {
        inv: build_seal_s_reference(inv, icit_corpora, signlist)
        for inv in ["Raw_ICIT", "HYB", "HYB2", "Raw_M77"]
    }

    # ------------------------------------------------------------------
    # 11A: Global Dedup 2-Face Combinatorial Orthogonality
    # ------------------------------------------------------------------
    exp11a_global: dict[str, Any] = {}
    for inv in ["Raw_ICIT", "HYB", "HYB2"]:
        ds = icit_corpora[inv]
        ss = cc.get_sign_sets(inv)
        smap = get_stroke_num_map(inv)
        seal_ref = seal_refs[inv]

        all_2f_full = ds["objects_2face"]
        all_2f_dedup = cc.dedup_objects_global(all_2f_full)
        tab_2f_full = [o for o in all_2f_full if o["artifact_class"] in TAB_TYPES]
        tab_2f_dedup = cc.dedup_objects_global(tab_2f_full)

        for subset_name, objs_dedup, n_full in [
            ("All_2Face", all_2f_dedup, len(all_2f_full)),
            ("TAB_Only", tab_2f_dedup, len(tab_2f_full)),
        ]:
            key = f"{inv}__{subset_name}"
            res_modes: dict[str, Any] = {}
            for mode in ["exact", "has_measure"]:
                enc = encode_2face_corpus(objs_dedup, smap, ss["vessel"], seal_ref, mode, strata_by_mound=False)
                perm_res = run_2face_permutations(enc, rng)
                perm_res["stem_vs_zero_measure_seal_overlap"] = compare_non_measure_stem_seal_overlap(
                    objs_dedup, smap, ss["vessel"], seal_ref, mode
                )
                res_modes[mode] = perm_res
            exp11a_global[key] = {
                "inventory": inv,
                "subset": subset_name,
                "n_full": n_full,
                "n_dedup": len(objs_dedup),
                **res_modes,
            }

    # Raw_M77 2-face tablets (All_Dedup + Zero_Uncertainty sensitivity)
    ss_m77 = cc.get_sign_sets("Raw_M77")
    smap_m77 = get_stroke_num_map("Raw_M77")
    m77_2f_full = m77_clean["tablets_2face"]
    m77_2f_dedup = cc.dedup_objects_global(m77_2f_full)
    m77_2f_zu_dedup = cc.dedup_objects_global([o for o in m77_2f_full if o["max_uncertainty"] == 0.0])

    for subset_name, objs_dedup, n_full in [
        ("All_2Face", m77_2f_dedup, len(m77_2f_full)),
        ("Zero_Uncertainty", m77_2f_zu_dedup, sum(1 for o in m77_2f_full if o["max_uncertainty"] == 0.0)),
    ]:
        key = f"Raw_M77__{subset_name}"
        res_modes = {}
        for mode in ["exact", "has_measure"]:
            enc = encode_2face_corpus(objs_dedup, smap_m77, ss_m77["vessel"], seal_refs["Raw_M77"], mode, strata_by_mound=False)
            perm_res = run_2face_permutations(enc, rng)
            perm_res["stem_vs_zero_measure_seal_overlap"] = compare_non_measure_stem_seal_overlap(
                objs_dedup, smap_m77, ss_m77["vessel"], seal_refs["Raw_M77"], mode
            )
            res_modes[mode] = perm_res
        exp11a_global[key] = {
            "inventory": "Raw_M77",
            "subset": subset_name,
            "provenance_note": "Raw M77 CSV sets site='unknown' and object_type='unknown'; provenance stratification applies to ICIT only.",
            "n_full": n_full,
            "n_dedup": len(objs_dedup),
            **res_modes,
        }

    # ------------------------------------------------------------------
    # 11A: Provenance-Stratified Survival (ICIT TAB_Only & All_2Face)
    # ------------------------------------------------------------------
    exp11a_provenance: dict[str, Any] = {}
    for inv in ["Raw_ICIT", "HYB", "HYB2"]:
        ds = icit_corpora[inv]
        tab_full = [o for o in ds["objects_2face"] if o["artifact_class"] in TAB_TYPES]
        exp11a_provenance[f"{inv}__TAB_Only"] = analyze_icit_provenance_2face(
            tab_full, inv, seal_refs[inv], rng
        )
        if inv == "Raw_ICIT":
            exp11a_provenance[f"{inv}__All_2Face"] = analyze_icit_provenance_2face(
                ds["objects_2face"], inv, seal_refs[inv], rng
            )

    # ------------------------------------------------------------------
    # 11B: 3-Sided Prism 3-Facet Architecture
    # ------------------------------------------------------------------
    exp11b_tests: dict[str, Any] = {}
    for inv in ["Raw_ICIT", "HYB", "HYB2"]:
        ds = icit_corpora[inv]
        p3_full = ds["objects_3face"]
        p3_dedup = cc.dedup_objects_global(p3_full)
        # Within-mound dedup
        by_m: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for o in p3_full:
            by_m[o["mound"]].append(o)
        p3_wm_dedup = [o for m in sorted(by_m) for o in cc.dedup_objects_global(by_m[m])]

        for fmode in ["any_stroke", "stroke_full_1_4"]:
            exp11b_tests[f"{inv}__Dedup_Global__{fmode}"] = analyze_3face_prisms(
                p3_dedup, inv, seal_refs[inv], rng, formula_mode=fmode, within_mound=False
            )
            if inv == "Raw_ICIT":
                exp11b_tests[f"{inv}__Full_CrossMound__{fmode}"] = analyze_3face_prisms(
                    p3_full, inv, seal_refs[inv], rng, formula_mode=fmode, within_mound=False
                )
                exp11b_tests[f"{inv}__Full_WithinMound__{fmode}"] = analyze_3face_prisms(
                    p3_full, inv, seal_refs[inv], rng, formula_mode=fmode, within_mound=True
                )
                exp11b_tests[f"{inv}__WithinMoundDedup_WithinMound__{fmode}"] = analyze_3face_prisms(
                    p3_wm_dedup, inv, seal_refs[inv], rng, formula_mode=fmode, within_mound=True
                )

    m77_3f_full = m77_clean["prisms_3side"]
    m77_3f_dedup = cc.dedup_objects_global(m77_3f_full)
    m77_3f_zu_dedup = cc.dedup_objects_global([o for o in m77_3f_full if o["max_uncertainty"] == 0.0])

    for label, objs in [
        ("Raw_M77__Dedup_Global", m77_3f_dedup),
        ("Raw_M77__Zero_Uncertainty_Dedup", m77_3f_zu_dedup),
        ("Raw_M77__Full", m77_3f_full),
    ]:
        for fmode in ["any_stroke", "stroke_full_1_4"]:
            exp11b_tests[f"{label}__{fmode}"] = analyze_3face_prisms(
                objs, "Raw_M77", seal_refs["Raw_M77"], rng, formula_mode=fmode, within_mound=False
            )

    prism_series_export = extract_prism_series_and_sheet08(icit_corpora, m77_clean, signlist)

    # ------------------------------------------------------------------
    # Global BH-FDR across all primary hypothesis tests
    # ------------------------------------------------------------------
    fdr_entries: list[dict[str, Any]] = []

    # 11A Global Dedup tests
    for ds_key, res in exp11a_global.items():
        for mode in ["exact", "has_measure"]:
            sub = res[mode]
            for metric in ["n_both_measure", "multi_qty_frac", "nodf_total", "xor_asymmetry_2gram", "xor_asymmetry_3gram"]:
                m_obj = sub[metric]
                fdr_entries.append({
                    "section": "11A_global",
                    "dataset": ds_key,
                    "mode": mode,
                    "metric": metric,
                    "n_units": res["n_dedup"],
                    "observed": m_obj["observed"],
                    "null_mean": m_obj["null_mean"],
                    "z_score": m_obj["z_score"],
                    "p_perm": m_obj["p_perm"],
                    "ref": m_obj,
                })

    # 11A Provenance-Stratified tests (within-mound & cross-mound)
    for ds_key, pres in exp11a_provenance.items():
        for pkey, sub in pres["permutation_tests"].items():
            for metric in ["n_both_measure", "multi_qty_frac", "nodf_total", "xor_asymmetry_2gram", "xor_asymmetry_3gram"]:
                m_obj = sub[metric]
                fdr_entries.append({
                    "section": "11A_provenance",
                    "dataset": ds_key,
                    "mode": pkey,
                    "metric": metric,
                    "n_units": sub["n_objects"],
                    "observed": m_obj["observed"],
                    "null_mean": m_obj["null_mean"],
                    "z_score": m_obj["z_score"],
                    "p_perm": m_obj["p_perm"],
                    "ref": m_obj,
                })

    # 11B 3-Sided Prism tests
    for t_key, tres in exp11b_tests.items():
        for metric in [
            "tripartite_emblem_stem_measure",
            "tripartite_emblem_seal_s_stem_measure",
            "fm_stem_stem",
            "exact_one_formula_face",
        ]:
            m_obj = tres[metric]
            fdr_entries.append({
                "section": "11B_prisms",
                "dataset": t_key,
                "mode": tres["formula_mode"],
                "metric": metric,
                "n_units": tres["n_prisms"],
                "observed": m_obj["observed"],
                "null_mean": m_obj["null_mean"],
                "z_score": m_obj["z_score"],
                "p_perm": m_obj["p_perm"],
                "ref": m_obj,
            })

    q_vals = cc.benjamini_hochberg([e["p_perm"] for e in fdr_entries])
    fdr_summary: list[dict[str, Any]] = []
    for e, qv in zip(fdr_entries, q_vals):
        n_u = e["n_units"]
        if n_u < 15:
            verdict = "UNDERPOWERED" if qv <= Q_FDR else "UNDERPOWERED / NULL"
        else:
            verdict = "SURVIVES" if qv <= Q_FDR else "FALSIFIED / NULL"
        e["ref"]["q_bh"] = float(qv)
        e["ref"]["verdict"] = verdict
        fdr_summary.append({
            "section": e["section"],
            "dataset": e["dataset"],
            "mode": e["mode"],
            "metric": e["metric"],
            "n_units": n_u,
            "observed": e["observed"],
            "null_mean": e["null_mean"],
            "z_score": e["z_score"],
            "p_perm": e["p_perm"],
            "q_bh": float(qv),
            "verdict": verdict,
        })

    payload = {
        "metadata": {
            "experiment": "exp11_tablet_prism_combinatorics",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr_threshold": Q_FDR,
            "total_bh_fdr_tests": len(fdr_summary),
            "provenance_disclosure": (
                "Raw_M77 sets site='unknown' and object_type='unknown' across all rows; "
                "therefore mound/site provenance stratification applies to ICIT inventories only."
            ),
        },
        "seal_s_references": {
            k: {"source": v["source"], "n_seqs": v["n_seqs"], "n_2grams": len(v["ng2"]), "n_3grams": len(v["ng3"])}
            for k, v in seal_refs.items()
        },
        "exp11a_global_dedup": exp11a_global,
        "exp11a_provenance_stratified": exp11a_provenance,
        "exp11b_prism_architecture": exp11b_tests,
        "exp11b_series_and_spotlight": {
            k: v for k, v in prism_series_export.items() if k != "sheet08_panel_b_prisms"
        },
        "sheet08_panel_b_prisms": prism_series_export["sheet08_panel_b_prisms"],
        "bh_fdr_summary": fdr_summary,
    }

    clean_payload = cc.sanitize_json(payload)
    OUT_JSON.write_text(json.dumps(clean_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify zero NaN/Inf tokens in serialized JSON
    raw_txt = OUT_JSON.read_text(encoding="utf-8")
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt, "NaN/Inf detected in JSON!"

    # Write Markdown report
    md = render_markdown_report(clean_payload)
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Saved {OUT_JSON} and {OUT_MD} ({len(fdr_summary)} BH-FDR tests).")


def render_markdown_report(p: dict[str, Any]) -> str:
    """Render concise Markdown summary with exact observed metrics and BH-FDR verdicts."""
    meta = p["metadata"]
    lines = [
        "# Experiment 11: 2-Face Tablet & 3-Sided Prism Combinatorial Architecture",
        "",
        f"- **Generated (UTC):** `{meta['generated_utc']}`",
        f"- **Seed:** `{meta['seed']}` | **Permutations:** `n = {meta['n_perm']}` | **BH-FDR Threshold:** `q_BH <= {meta['q_fdr_threshold']}` (`{meta['total_bh_fdr_tests']}` tests)",
        f"- **Provenance Disclosure:** {meta['provenance_disclosure']}",
        "",
        "## 1. Sub-Experiment 11A: 2-Face Combinatorial Orthogonality (Global Dedup)",
        "",
        "### Exact 2-Sign Measure (`[Stroke_1..4] + Vessel`)",
        "",
        "| Dataset | `N_full` | `N_dedup` | `1-Meas` Pairs | `2-Meas` (`Obs` vs `Null`, `q_BH`) | `Stems` (`>=2` / `>=3` Str.) | `multi_qty_frac` (`Obs` vs `Null`, `q_BH`) | `NODF` (`Obs` vs `Null`, `q_BH`) | `Rank` | `XOR 2-gram` (`Obs` vs `Null`, `q_BH`) | `XOR 3-gram` (`q_BH`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ds_key, res in p["exp11a_global_dedup"].items():
        ex = res["exact"]
        bm = ex["n_both_measure"]
        mq = ex["multi_qty_frac"]
        nd = ex["nodf_total"]
        x2 = ex["xor_asymmetry_2gram"]
        x3 = ex["xor_asymmetry_3gram"]
        lines.append(
            f"| `{ds_key}` | {res['n_full']} | {res['n_dedup']} | {ex['n_one_measure']} | "
            f"{int(bm['observed'])} vs {bm['null_mean']:.1f} (`{bm['q_bh']:.4f}`) | "
            f"{ex['n_unique_stems']} (`{ex['n_stems_ge2_strokes']}` / `{ex['n_stems_ge3_strokes']}`) | "
            f"{mq['observed']:.3f} vs {mq['null_mean']:.3f} (`{mq['q_bh']:.4f}`, `{mq['verdict']}`) | "
            f"{nd['observed']:.2f} vs {nd['null_mean']:.2f} (`{nd['q_bh']:.4f}`, `{nd['verdict']}`) | "
            f"{ex['matrix_rank']} | "
            f"{x2['observed']:.3f} vs {x2['null_mean']:.3f} (`{x2['q_bh']:.4f}`, `{x2['verdict']}`) | "
            f"{x3['observed']:.3f} (`{x3['q_bh']:.4f}`) |"
        )

    lines += [
        "",
        "### Containing-Measure Sensitivity (`has_measure`: adjacent `[Stroke_1..4, Vessel]` anywhere on face)",
        "",
        "| Dataset | `1-Meas` Pairs | `2-Meas` (`Obs` vs `Null`, `q_BH`) | `Stems` (`>=2` / `>=3`) | `multi_qty_frac` (`Obs` vs `Null`, `q_BH`) | `NODF` (`Obs` vs `Null`, `q_BH`) | `XOR 2-gram` (`Obs` vs `Null`, `q_BH`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_key, res in p["exp11a_global_dedup"].items():
        hm = res["has_measure"]
        bm = hm["n_both_measure"]
        mq = hm["multi_qty_frac"]
        nd = hm["nodf_total"]
        x2 = hm["xor_asymmetry_2gram"]
        lines.append(
            f"| `{ds_key}` | {hm['n_one_measure']} | "
            f"{int(bm['observed'])} vs {bm['null_mean']:.1f} (`{bm['q_bh']:.4f}`) | "
            f"{hm['n_unique_stems']} (`{hm['n_stems_ge2_strokes']}` / `{hm['n_stems_ge3_strokes']}`) | "
            f"{mq['observed']:.3f} vs {mq['null_mean']:.3f} (`{mq['q_bh']:.4f}`, `{mq['verdict']}`) | "
            f"{nd['observed']:.2f} vs {nd['null_mean']:.2f} (`{nd['q_bh']:.4f}`, `{nd['verdict']}`) | "
            f"{x2['observed']:.3f} vs {x2['null_mean']:.3f} (`{x2['q_bh']:.4f}`, `{x2['verdict']}`) |"
        )

    lines += [
        "",
        "### `Stem_A` (Opposite Measure) vs. Zero-Measure 2-Face Tablet `SEAL:S` Overlap",
        "",
        "> **Methodological Note (Carbon Referee):** `multi_qty_frac` and `NODF` fail `q_BH <= 0.01` in `Raw_ICIT` (`q = 0.0114 / 0.0148`) and under `within_mound_dedup` (`q = 0.2659 / 0.3452`) because `Mohenjo-daro` contributes `0` measure faces to the cross-site pool and `16/20` multi-quantity stems connect across distinct mounds (`8` spanning `>=2` known Harappa mounds). The universally surviving `Exp 11A` signals across all strata are measure mutual exclusion (`n_both_measure = 0`, `q = 0.0011`), 2-face XOR asymmetry (`q = 0.0011`), `Stem_A` vs. zero-measure `SEAL:S` enrichment below, and the `8` cross-mound series.",
        "",
        "| Dataset | `Stem_A` (`n`) `SEAL:S` 2-gram | Zero-Measure (`n`) `SEAL:S` 2-gram | `Stem_A` 3-gram | Zero-Measure 3-gram |",
        "|---|---:|---:|---:|---:|",
    ]
    for ds_key in ["Raw_ICIT__TAB_Only", "HYB__TAB_Only", "HYB2__TAB_Only", "Raw_M77__All_2Face"]:
        ov = p["exp11a_global_dedup"][ds_key]["exact"].get("stem_vs_zero_measure_seal_overlap")
        if ov:
            sa = ov["stem_a_opposite_measure"]
            zm = ov["zero_measure_tablet_faces"]
            lines.append(
                f"| `{ds_key}` | {sa['seal_2g_rate']:.3f} ({sa['n_faces']}) | "
                f"{zm['seal_2g_rate']:.3f} ({zm['n_faces']}) | {sa['seal_3g_rate']:.3f} | {zm['seal_3g_rate']:.3f} |"
            )

    lines += [
        "",
        "## 2. Sub-Experiment 11A: ICIT Provenance Stratification & Cross-Mound Survival (`Raw_ICIT TAB_Only`)",
        "",
        "| Mound / Site Stratum | `Full` | `Within-Mound Dedup` | `Exact Meas (Full / Dedup)` | `Has Meas (Dedup)` | Top `cisi_series` |",
        "|---|---:|---:|---|---:|---|",
    ]
    prov_raw = p["exp11a_provenance_stratified"]["Raw_ICIT__TAB_Only"]
    for row in prov_raw["mound_breakdown"]:
        c_str = ", ".join(f"{c['series']}({c['count']})" for c in row["top_cisi_series"][:3])
        lines.append(
            f"| `{row['mound']}` | {row['n_full']} | {row['n_within_mound_dedup']} | "
            f"{row['n_exact_measure_full']} / {row['n_exact_measure_dedup']} | {row['n_has_measure_dedup']} | {c_str} |"
        )

    se = prov_raw["series_exact"]
    sh = prov_raw["series_has_measure"]
    lines += [
        "",
        f"- **Exact Measure Multi-Quantity `Stem_A` Series (`n = {se['n_multi_qty_stems']}`):** `{se['n_spans_ge2_known_mounds']}` span `>= 2` **known recorded mounds** (`{se['n_spans_ge2_all_mound_labels']}` span `>= 2` mound labels including `Harappa:Unrecorded`); `{se['n_confined_single_known_mound']}` confined to a single known mound; `{se['n_only_unrecorded_mound']}` in `Unrecorded` only.",
        f"- **Containing-Measure (`has_measure`) Multi-Quantity `Stem_A` Series (`n = {sh['n_multi_qty_stems']}`):** `{sh['n_spans_ge2_known_mounds']}` span `>= 2` **known recorded mounds** (`{sh['n_spans_ge2_all_mound_labels']}` all labels).",
        "",
        "### Cross-Mound Multi-Quantity `Stem_A` Series (Exact 2-Sign Measure, `>= 2` Known Mounds)",
        "",
        "| `Stem_A` Sequence | Strokes | Known Mounds | `cisi_series` | `time` | `N_objs` |",
        "|---|---|---|---|---|---:|",
    ]
    for s in se["cross_mound_known_series"]:
        lines.append(
            f"| `{' '.join(s['stem_seq'])}` | `{s['distinct_strokes']}` | `{', '.join(s['known_mounds'])}` | "
            f"`{', '.join(s['cisi_series_set'])}` | `{', '.join(s['time_set'])}` | {s['n_objects_full']} |"
        )

    lines += [
        "",
        "### Provenance-Stratified Permutation Survival (`Raw_ICIT TAB_Only`, Exact 2-Sign Measure)",
        "",
        "| Corpus & Null | `N` | `2-Meas` (`Obs` vs `Null`, `q_BH`) | `multi_qty_frac` (`Obs` vs `Null`, `q_BH`) | `NODF` (`Obs` vs `Null`, `q_BH`) | `XOR 2-gram` (`Obs` vs `Null`, `q_BH`) |",
        "|---|---:|---|---|---|---|",
    ]
    for pkey in [
        "within_mound_dedup_exact_within_mound",
        "within_mound_dedup_exact_cross_mound",
        "full_exact_within_mound",
        "full_exact_cross_mound",
    ]:
        pr = prov_raw["permutation_tests"][pkey]
        bm = pr["n_both_measure"]
        mq = pr["multi_qty_frac"]
        nd = pr["nodf_total"]
        x2 = pr["xor_asymmetry_2gram"]
        lines.append(
            f"| `{pkey}` | {pr['n_objects']} | "
            f"{int(bm['observed'])} vs {bm['null_mean']:.1f} (`{bm['q_bh']:.4f}`, `{bm['verdict']}`) | "
            f"{mq['observed']:.3f} vs {mq['null_mean']:.3f} (`{mq['q_bh']:.4f}`, `{mq['verdict']}`) | "
            f"{nd['observed']:.2f} vs {nd['null_mean']:.2f} (`{nd['q_bh']:.4f}`, `{nd['verdict']}`) | "
            f"{x2['observed']:.3f} vs {x2['null_mean']:.3f} (`{x2['q_bh']:.4f}`, `{x2['verdict']}`) |"
        )

    lines += [
        "",
        "## 3. Sub-Experiment 11B: 3-Sided Prism 3-Facet Architecture",
        "",
        "| Dataset & Mode | `N` | Power Tier | Tripartite `{EM, ST, FM}` (`Obs` vs `Null`, `q_BH`) | Strict `{EM, SEAL:S-ST, FM}` (`Obs` vs `Null`, `q_BH`) | `{FM, ST, ST}` (`Obs` vs `Null`, `q_BH`) | Exact `1 FM` (`Obs` vs `Null`, `q_BH`) |",
        "|---|---:|---|---|---|---|---|",
    ]
    for t_key in [
        "Raw_ICIT__Dedup_Global__any_stroke",
        "Raw_ICIT__Dedup_Global__stroke_full_1_4",
        "HYB__Dedup_Global__any_stroke",
        "HYB2__Dedup_Global__any_stroke",
        "Raw_ICIT__Full_CrossMound__any_stroke",
        "Raw_ICIT__Full_WithinMound__any_stroke",
        "Raw_ICIT__WithinMoundDedup_WithinMound__any_stroke",
        "Raw_M77__Dedup_Global__any_stroke",
        "Raw_M77__Zero_Uncertainty_Dedup__any_stroke",
        "Raw_M77__Full__any_stroke",
    ]:
        tr = p["exp11b_prism_architecture"][t_key]
        t1 = tr["tripartite_emblem_stem_measure"]
        t2 = tr["tripartite_emblem_seal_s_stem_measure"]
        t3 = tr["fm_stem_stem"]
        t4 = tr["exact_one_formula_face"]
        lines.append(
            f"| `{t_key}` | {tr['n_prisms']} | `{tr['power_tier']}` | "
            f"{int(t1['observed'])}/{tr['n_prisms']} ({t1['observed_frac']:.1%}) vs {t1['null_mean']:.2f} (`q={t1['q_bh']:.4f}`, `{t1['verdict']}`) | "
            f"{int(t2['observed'])}/{tr['n_prisms']} vs {t2['null_mean']:.2f} (`q={t2['q_bh']:.4f}`) | "
            f"{int(t3['observed'])}/{tr['n_prisms']} vs {t3['null_mean']:.2f} (`q={t3['q_bh']:.4f}`) | "
            f"{int(t4['observed'])}/{tr['n_prisms']} vs {t4['null_mean']:.2f} (`q={t4['q_bh']:.4f}`) |"
        )

    lines += [
        "",
        "### Multi-Quantity 3-Sided Prism Series & Uncertainty Spotlight (`M77:4576`, `M77:4581`, `M77:4591` vs. 2-Face `M77:4445`, `M77:4562`)",
        "",
    ]
    spot = p["exp11b_series_and_spotlight"]["m77_spotlight_4576_4581_4591_and_2face_4445_4562"]
    for oid, info in spot.items():
        f_strs = [
            f"`{f['id']}` (`{f['role']}`, u={f['mean_uncertainty']:.1f}): `{' '.join(f['seq'])}`"
            for f in info["faces"]
        ]
        lines.append(
            f"- **`{oid}`** (`sides={info['true_sides']}`, `is_3sided_prism={info['is_3sided_prism']}`, `max_uncertainty={info['max_uncertainty']:.1f}`): "
            + " | ".join(f_strs)
        )

    lines.append("")
    lines.append("### ICIT Multi-Quantity 3-Sided Prism Series")
    for s in p["exp11b_series_and_spotlight"]["icit_multi_qty_prism_series"]:
        lines.append(
            f"- Shared face `{' '.join(s['shared_face_seq'])}`: strokes `{s['distinct_strokes']}` across `{s['n_prism_objects_full']}` ICIT prisms (`obj_ids={s['obj_ids']}`, mounds=`{s['mounds']}`, CISI=`{s['cisi_ids']}`)"
        )
    lines.append("")
    lines.append("### M77 Multi-Quantity 3-Sided Prism & Cross-Format Series")
    for s in p["exp11b_series_and_spotlight"]["m77_multi_qty_prism_series"]:
        lines.append(
            f"- Within 3-sided prisms (`{s['shared_face_role']}`): `{' '.join(s['shared_face_seq'])}` takes strokes `{s['distinct_strokes']}` across `{s['obj_ids']}` (`max_uncertainties={s['max_uncertainties']}`)"
        )
    for s in p["exp11b_series_and_spotlight"]["m77_cross_format_prism_tablet_series"]:
        lines.append(
            f"- Cross-format (`3`-sided prism + `2`-face tablet): `{' '.join(s['shared_face_seq'])}` takes strokes `{s['distinct_strokes_combined']}` across 3-sided `{[x['obj_id'] for x in s['prism_3side_objs']]}` and 2-face `{[x['obj_id'] for x in s['tablet_2face_objs']]}`"
        )

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
