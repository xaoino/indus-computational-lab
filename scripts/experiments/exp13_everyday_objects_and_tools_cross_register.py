"""Phase 6 Experiment 13: Everyday Objects & Tools Cross-Register Analysis.

Tests whether everyday domestic classes (POT, POT:T:g, BNGL, ROD, MISC, plus
descriptive/underpowered IMPL) encode:
- 13A: Personal ownership vs. bureaucratic SEAL:S / SEAL:R code (L >= 2)
- 13B: Foundry / capacity numeral tallies & [Stroke]+700 formulas vs. SEAL:S and TAB:I/B (L >= 2 & L >= 1)
- 13C: Cross-medium survival of Exp 8C Fish+13 slot (L >= 2) & L = 1 solo-mark JSD
- 13D: TAG positive control validation against length-matched POT and SEAL:S (L >= 2)

Protocol:
- Strictly globally deduplicated linear intact domestic corpora across Raw_ICIT, HYB,
  HYB2, and M77_projected (unambiguous ICIT -> M77 projection; Raw_M77 lacks native
  object_type metadata and is explicitly disclosed as non-stratifiable).
- Fixed seed = 20261313, n_perm = 2,000, BH-FDR q_BH <= 0.01 over powered tests (n >= 15).
- Strict power floor: IMPL (n = 7 linear; plus 5 excluded T/B vertical-engraved records)
  is strictly descriptive / underpowered and excluded from the confirmatory BH-FDR family.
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
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import corpus_clean as cc  # noqa: E402

SEED = 20261313
N_PERM = 2000
Q_FDR = 0.01

OUT_JSON = ROOT / "reports" / "exp13_everyday_objects_and_tools_cross_register.json"
OUT_MD = ROOT / "reports" / "exp13_everyday_objects_and_tools_cross_register.md"

REGISTER_ORDER = [
    "SEAL:S",
    "SEAL:R",
    "TAB:I/B",
    "TAB:C",
    "TAG",
    "POT",
    "POT:T:g",
    "BNGL",
    "ROD",
    "MISC",
    "IMPL",
]

EVERYDAY_POWERED = ["POT", "POT:T:g", "BNGL", "ROD", "MISC"]
EVERYDAY_ALL = EVERYDAY_POWERED + ["IMPL"]


def get_register_predicates() -> dict[str, Any]:
    """Return clean class membership predicates over domestic intact linear faces."""
    return {
        "SEAL:S": lambda f: f["artifact_class"] == "SEAL:S",
        "SEAL:R": lambda f: f["artifact_class"] == "SEAL:R",
        "TAB:I/B": lambda f: f["artifact_class"] in {"TAB:I", "TAB:B"},
        "TAB:C": lambda f: f["artifact_class"] == "TAB:C",
        "TAG": lambda f: f["artifact_class"] == "TAG",
        "POT": lambda f: f["artifact_class"] == "POT",
        "POT:T:g": lambda f: f["raw_type"] in {"POT:T:g", "POsT:T:g"},
        "BNGL": lambda f: f["artifact_class"] == "BNGL",
        "ROD": lambda f: f["artifact_class"] == "ROD",
        "MISC": lambda f: f["artifact_class"] == "MISC",
        "IMPL": lambda f: f["artifact_class"] == "IMPL",
    }


def get_inventory_sign_sets(inventory: str, signlist: dict[str, Any]) -> dict[str, Any]:
    """Return inventory-matched special sign sets including M77_projected nonfish13."""
    if inventory == "M77_projected":
        sets = cc.get_sign_sets("Raw_M77")
        u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
        nf_m77 = frozenset(u_map[ic] for ic in cc.NONFISH_15_ICIT if ic in u_map)
        sets["nonfish13"] = nf_m77
        return sets
    return cc.get_sign_sets(inventory)


def build_inventory_corpora(signlist: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load and globally deduplicate all 11 registers across Raw_ICIT, HYB, HYB2, and M77_projected."""
    preds = get_register_predicates()
    u_map: dict[str, str] = signlist["icit_to_m77_unambiguous"]
    out: dict[str, dict[str, Any]] = {}

    raw_ds = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=True)
    for inv in ["Raw_ICIT", "HYB", "HYB2"]:
        ds = raw_ds if inv == "Raw_ICIT" else cc.load_icit_clean(signlist, inventory=inv, exclude_nonlinear=True)
        faces = ds["faces_domestic_linear"]
        regs: dict[str, list[dict[str, Any]]] = {}
        full_regs: dict[str, list[dict[str, Any]]] = {}
        for rname, pred in preds.items():
            matched = [f for f in faces if pred(f)]
            full_regs[rname] = matched
            regs[rname] = cc.dedup_records_global(matched)
        out[inv] = {
            "registers": regs,
            "full_registers": full_regs,
            "sign_sets": get_inventory_sign_sets(inv, signlist),
            "excluded_nonlinear_domestic_intact": ds["excluded_nonlinear_domestic_intact"],
        }

    # M77_projected: filter Raw_ICIT domestic intact linear faces where ALL tokens map unambiguously
    raw_faces = raw_ds["faces_domestic_linear"]
    proj_regs: dict[str, list[dict[str, Any]]] = {}
    proj_full_regs: dict[str, list[dict[str, Any]]] = {}
    for rname, pred in preds.items():
        mapped_recs = []
        for f in raw_faces:
            if not pred(f):
                continue
            if all(t in u_map for t in f["seq"]):
                f_copy = dict(f)
                f_copy["seq"] = tuple(u_map[t] for t in f["seq"])
                mapped_recs.append(f_copy)
        proj_full_regs[rname] = mapped_recs
        proj_regs[rname] = cc.dedup_records_global(mapped_recs)

    out["M77_projected"] = {
        "registers": proj_regs,
        "full_registers": proj_full_regs,
        "sign_sets": get_inventory_sign_sets("M77_projected", signlist),
        "excluded_nonlinear_domestic_intact": raw_ds["excluded_nonlinear_domestic_intact"],
    }
    return out


def group_by_length(records: list[dict[str, Any]], values: list[float]) -> dict[int, list[float]]:
    """Group scalar per-record values by sequence length."""
    by_len: dict[int, list[float]] = collections.defaultdict(list)
    for rec, val in zip(records, values):
        by_len[len(rec["seq"])].append(float(val))
    return dict(by_len)


def compute_13a_record_metrics(
    recs_l2p: list[dict[str, Any]],
    is_seal_s: bool,
    seal_s_lm: dict[str, Any],
    seal_s_bg_counts: collections.Counter,
    jar_tok: str,
) -> dict[str, list[float]]:
    """Compute per-record L >= 2 metrics for Battery 13A and 13D."""
    bg_int: list[float] = []
    bg_bnd: list[float] = []
    stem_ov: list[float] = []
    jar_fin: list[float] = []

    for r in recs_l2p:
        seq = r["seq"]
        sc = cc.score_sequence(seq, seal_s_lm, is_loo=is_seal_s, alpha=0.1)
        bg_int.append(sc["bigram_surprisal_internal_bits"])
        bg_bnd.append(sc["bigram_surprisal_boundary_bits"])

        bgs = list(zip(seq, seq[1:]))
        if is_seal_s:
            seq_bg = collections.Counter(bgs)
            matched = any((seal_s_bg_counts.get(bg, 0) - seq_bg[bg]) >= 1 for bg in bgs)
        else:
            matched = any(seal_s_bg_counts.get(bg, 0) >= 1 for bg in bgs)
        stem_ov.append(1.0 if matched else 0.0)
        jar_fin.append(1.0 if seq[-1] == jar_tok else 0.0)

    return {
        "bg_internal_surprisal": bg_int,
        "bg_boundary_surprisal": bg_bnd,
        "stem_2gram_overlap": stem_ov,
        "jar_740_final_rate": jar_fin,
    }


def compute_13b_record_metrics(
    recs: list[dict[str, Any]],
    sign_sets: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-record stroke densities, text prevalences, and [Stroke]+700 formula flags."""
    sp = sign_sets["stroke_partial_all"]
    sf = sign_sets["stroke_full_all"]
    sh = sign_sets["stroke_higher"]
    sa = sign_sets["stroke_all"]
    vessel = sign_sets["vessel"]

    dens: dict[str, list[float]] = {k: [] for k in ["stroke_partial_all", "stroke_full_all", "stroke_higher", "stroke_all"]}
    prev: dict[str, list[float]] = {k: [] for k in ["stroke_partial_all", "stroke_full_all", "stroke_higher", "stroke_all"]}
    s_plus_700: list[float] = []
    has_700: list[float] = []

    tot_tok = 0
    tot_counts = collections.Counter()

    for r in recs:
        seq = r["seq"]
        L = len(seq)
        tot_tok += L
        for name, sset in [
            ("stroke_partial_all", sp),
            ("stroke_full_all", sf),
            ("stroke_higher", sh),
            ("stroke_all", sa),
        ]:
            c = sum(1 for t in seq if t in sset)
            tot_counts[name] += c
            dens[name].append(c / L)
            prev[name].append(1.0 if c > 0 else 0.0)

        has_sf = any(a in sa and b == vessel for a, b in zip(seq, seq[1:]))
        s_plus_700.append(1.0 if has_sf else 0.0)
        has_700.append(1.0 if vessel in seq else 0.0)

    pooled_token_shares = {
        name: (tot_counts[name] / tot_tok if tot_tok > 0 else 0.0)
        for name in ["stroke_partial_all", "stroke_full_all", "stroke_higher", "stroke_all"]
    }
    return {
        "densities": dens,
        "prevalences": prev,
        "stroke_plus_700": s_plus_700,
        "has_700": has_700,
        "total_tokens": tot_tok,
        "pooled_token_shares": pooled_token_shares,
    }


def compute_13c_l2_metrics(
    recs_l2p: list[dict[str, Any]],
    sign_sets: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-record Fish, NonFish-13, and combined Fish+13 token shares & prevalences."""
    fish = sign_sets["fish"]
    nf13 = sign_sets["nonfish13"]
    comb = fish | nf13

    shares: dict[str, list[float]] = {"fish_share": [], "nonfish13_share": [], "fish13_share": []}
    prevs: dict[str, list[float]] = {"fish_prev": [], "nonfish13_prev": [], "fish13_prev": []}
    tot_tok = 0
    tot_c = collections.Counter()

    for r in recs_l2p:
        seq = r["seq"]
        L = len(seq)
        tot_tok += L
        cf = sum(1 for t in seq if t in fish)
        cn = sum(1 for t in seq if t in nf13)
        cc_cnt = sum(1 for t in seq if t in comb)
        tot_c["fish"] += cf
        tot_c["nonfish13"] += cn
        tot_c["fish13"] += cc_cnt

        shares["fish_share"].append(cf / L)
        shares["nonfish13_share"].append(cn / L)
        shares["fish13_share"].append(cc_cnt / L)
        prevs["fish_prev"].append(1.0 if cf > 0 else 0.0)
        prevs["nonfish13_prev"].append(1.0 if cn > 0 else 0.0)
        prevs["fish13_prev"].append(1.0 if cc_cnt > 0 else 0.0)

    return {
        "shares": shares,
        "prevalences": prevs,
        "total_tokens": tot_tok,
        "pooled_token_shares": {
            "fish": tot_c["fish"] / tot_tok if tot_tok else 0.0,
            "nonfish13": tot_c["nonfish13"] / tot_tok if tot_tok else 0.0,
            "fish13": tot_c["fish13"] / tot_tok if tot_tok else 0.0,
        },
    }


def jsd_bits_batch(p_mat: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """Vectorized Jensen-Shannon Divergence in bits (base 2) between rows of p_mat and q_mat."""
    m = 0.5 * (p_mat + q_mat)
    with np.errstate(divide="ignore", invalid="ignore"):
        term_p = np.where(p_mat > 0.0, p_mat * np.log2(p_mat / np.where(m > 0.0, m, 1.0)), 0.0)
        term_q = np.where(q_mat > 0.0, q_mat * np.log2(q_mat / np.where(m > 0.0, m, 1.0)), 0.0)
    return 0.5 * (np.sum(term_p, axis=1) + np.sum(term_q, axis=1))


def run_l1_jsd_tests(
    recs_l1: list[dict[str, Any]],
    full_recs_l1: list[dict[str, Any]],
    seal_s_all: list[dict[str, Any]],
    seal_s_l1: list[dict[str, Any]],
    full_seal_s_l1: list[dict[str, Any]],
    rng: np.random.Generator,
    n_perm: int,
) -> dict[str, Any]:
    """Compute JSD of dedup L = 1 vs SEAL:S unigrams (multinomial) and SEAL:S L = 1 (permutation).

    Also lists top solo marks sorted by full-corpus physical occurrence frequency and runs
    a secondary sensitivity JSD on full (pre-dedup) L = 1 distributions.
    """
    n_t = len(recs_l1)
    if n_t == 0:
        return {"n_l1": 0, "n_l1_full": 0, "top_solo_marks": []}

    t_toks = [r["seq"][0] for r in recs_l1]
    t_counts = collections.Counter(t_toks)
    full_toks = [r["seq"][0] for r in full_recs_l1]
    full_counts = collections.Counter(full_toks)
    n_full = len(full_toks)

    top_marks = [
        {
            "sign": k,
            "dedup_count": int(t_counts[k]),
            "full_count": int(v),
            "full_share": round(v / n_full, 4) if n_full else 0.0,
        }
        for k, v in sorted(full_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
    ]

    # (a) dedup L = 1 vs SEAL:S unigram distribution
    ss_uni_counts = collections.Counter(tok for r in seal_s_all for tok in r["seq"])
    vocab_a = sorted(set(t_counts.keys()) | set(ss_uni_counts.keys()))
    idx_a = {tok: i for i, tok in enumerate(vocab_a)}
    p_obs_a = np.zeros((1, len(vocab_a)), dtype=np.float64)
    for k, v in t_counts.items():
        p_obs_a[0, idx_a[k]] = v / n_t
    q_uni = np.zeros(len(vocab_a), dtype=np.float64)
    ss_tot = sum(ss_uni_counts.values())
    for k, v in ss_uni_counts.items():
        q_uni[idx_a[k]] = v / ss_tot
    q_uni_mat = np.broadcast_to(q_uni[None, :], (n_perm, len(vocab_a)))
    obs_jsd_uni = float(jsd_bits_batch(p_obs_a, q_uni[None, :])[0])

    draws = rng.multinomial(n_t, q_uni, size=n_perm)
    p_null_a = draws.astype(np.float64) / n_t
    null_jsd_uni = jsd_bits_batch(p_null_a, q_uni_mat)
    p_uni = cc.p_perm_ge(obs_jsd_uni, null_jsd_uni)

    # (b) dedup L = 1 vs SEAL:S L = 1 solo distribution (exact pooled permutation)
    ss_l1_toks = [r["seq"][0] for r in seal_s_l1]
    n_c = len(ss_l1_toks)
    ss_l1_counts = collections.Counter(ss_l1_toks)
    vocab_b = sorted(set(t_counts.keys()) | set(ss_l1_counts.keys()))
    idx_b = {tok: i for i, tok in enumerate(vocab_b)}

    p_obs_b = np.zeros((1, len(vocab_b)), dtype=np.float64)
    q_obs_b = np.zeros((1, len(vocab_b)), dtype=np.float64)
    for k, v in t_counts.items():
        p_obs_b[0, idx_b[k]] = v / n_t
    for k, v in ss_l1_counts.items():
        q_obs_b[0, idx_b[k]] = v / n_c
    obs_jsd_solo = float(jsd_bits_batch(p_obs_b, q_obs_b)[0])

    pooled_toks = t_toks + ss_l1_toks
    n_pool = len(pooled_toks)
    one_hot = np.zeros((n_pool, len(vocab_b)), dtype=np.float64)
    for row_i, tok in enumerate(pooled_toks):
        one_hot[row_i, idx_b[tok]] = 1.0
    total_vec = np.sum(one_hot, axis=0, keepdims=True)

    rand_keys = rng.random((n_perm, n_pool))
    pick_idx = np.argpartition(rand_keys, n_t - 1, axis=1)[:, :n_t]
    t_sum_mat = np.sum(one_hot[pick_idx], axis=1)
    c_sum_mat = total_vec - t_sum_mat
    null_jsd_solo = jsd_bits_batch(t_sum_mat / n_t, c_sum_mat / n_c)
    p_solo = cc.p_perm_ge(obs_jsd_solo, null_jsd_solo)

    # Secondary sensitivity on full (pre-dedup) L = 1 token counts
    p_full_a = np.zeros((1, len(vocab_a)), dtype=np.float64)
    for k, v in full_counts.items():
        p_full_a[0, idx_a[k]] = v / n_full
    obs_full_uni = float(jsd_bits_batch(p_full_a, q_uni[None, :])[0])
    full_draws = rng.multinomial(n_full, q_uni, size=n_perm).astype(np.float64) / n_full
    null_full_uni = jsd_bits_batch(full_draws, q_uni_mat)
    p_full_uni = cc.p_perm_ge(obs_full_uni, null_full_uni)

    full_ss_l1_toks = [r["seq"][0] for r in full_seal_s_l1]
    full_ss_l1_counts = collections.Counter(full_ss_l1_toks)
    n_fc = len(full_ss_l1_toks)
    vocab_fb = sorted(set(full_counts.keys()) | set(full_ss_l1_counts.keys()))
    idx_fb = {tok: i for i, tok in enumerate(vocab_fb)}
    p_fb = np.zeros((1, len(vocab_fb)), dtype=np.float64)
    q_fb = np.zeros((1, len(vocab_fb)), dtype=np.float64)
    for k, v in full_counts.items():
        p_fb[0, idx_fb[k]] = v / n_full
    for k, v in full_ss_l1_counts.items():
        q_fb[0, idx_fb[k]] = v / n_fc
    obs_full_solo = float(jsd_bits_batch(p_fb, q_fb)[0])
    pooled_ftoks = full_toks + full_ss_l1_toks
    one_hot_f = np.zeros((len(pooled_ftoks), len(vocab_fb)), dtype=np.float64)
    for row_i, tok in enumerate(pooled_ftoks):
        one_hot_f[row_i, idx_fb[tok]] = 1.0
    tot_f = np.sum(one_hot_f, axis=0, keepdims=True)
    rk_f = rng.random((n_perm, len(pooled_ftoks)))
    pk_f = np.argpartition(rk_f, n_full - 1, axis=1)[:, :n_full]
    tf_mat = np.sum(one_hot_f[pk_f], axis=1)
    null_full_solo = jsd_bits_batch(tf_mat / n_full, (tot_f - tf_mat) / n_fc)
    p_full_solo = cc.p_perm_ge(obs_full_solo, null_full_solo)

    return {
        "n_l1": n_t,
        "n_l1_full": n_full,
        "n_unique_signs": len(t_counts),
        "top_solo_marks": top_marks,
        "vs_seal_s_unigram": {
            "obs_jsd_bits": round(obs_jsd_uni, 6),
            "null_mean_jsd_bits": round(float(np.mean(null_jsd_uni)), 6),
            "null_sd_jsd_bits": round(float(np.std(null_jsd_uni)), 6),
            "z_score": round(cc.z_score(obs_jsd_uni, null_jsd_uni), 4),
            "p_perm": round(p_uni, 6),
        },
        "vs_seal_s_l1_solo": {
            "n_seal_s_l1": n_c,
            "obs_jsd_bits": round(obs_jsd_solo, 6),
            "null_mean_jsd_bits": round(float(np.mean(null_jsd_solo)), 6),
            "null_sd_jsd_bits": round(float(np.std(null_jsd_solo)), 6),
            "z_score": round(cc.z_score(obs_jsd_solo, null_jsd_solo), 4),
            "p_perm": round(p_solo, 6),
        },
        "full_l1_sensitivity": {
            "vs_seal_s_unigram_full": {
                "obs_jsd_bits": round(obs_full_uni, 6),
                "null_mean_jsd_bits": round(float(np.mean(null_full_uni)), 6),
                "p_perm": round(p_full_uni, 6),
            },
            "vs_seal_s_l1_solo_full": {
                "n_seal_s_l1_full": n_fc,
                "obs_jsd_bits": round(obs_full_solo, 6),
                "null_mean_jsd_bits": round(float(np.mean(null_full_solo)), 6),
                "p_perm": round(p_full_solo, 6),
            },
        },
    }


def summarize_stat_test(
    res: dict[str, Any],
    battery: str,
    inventory: str,
    target_class: str,
    control_class: str,
    subset: str,
    metric: str,
    is_powered: bool,
) -> dict[str, Any]:
    """Format a stratified permutation result with provenance and power tier metadata."""
    return {
        "battery": battery,
        "inventory": inventory,
        "target_class": target_class,
        "control_class": control_class,
        "subset": subset,
        "metric": metric,
        "is_powered": is_powered,
        "n_target_matched": res["n_target"],
        "n_control_matched": res["n_control"],
        "obs_target_mean": round(res["obs_target_mean"], 6) if res.get("obs_target_mean") is not None else None,
        "obs_control_mean": round(res["obs_control_mean"], 6) if res.get("obs_control_mean") is not None else None,
        "obs_diff": round(res["obs_diff"], 6) if res.get("obs_diff") is not None else None,
        "null_diff_mean": round(res["null_diff_mean"], 6) if res.get("null_diff_mean") is not None else None,
        "null_diff_sd": round(res["null_diff_sd"], 6) if res.get("null_diff_sd") is not None else None,
        "z_score": round(res["z_score"], 4) if res.get("z_score") is not None else None,
        "p_perm": round(res["p_perm"], 6),
    }


def build_sheet07_export(
    raw_corpora: dict[str, Any],
    seal_s_bg_counts: collections.Counter,
) -> dict[str, Any]:
    """Export Sheet 07 records: ALL 7 linear IMPL, 5 excluded T/B IMPL, top 10 BNGL, top 12 POT, top 10 ROD."""
    regs = raw_corpora["registers"]
    ss = raw_corpora["sign_sets"]
    sa = ss["stroke_all"]
    jar_tok = ss["jar"]
    vessel_tok = ss["vessel"]

    def format_rec(r: dict[str, Any]) -> dict[str, Any]:
        seq = list(r["seq"])
        matched_2g = [
            [a, b]
            for a, b in zip(seq, seq[1:])
            if seal_s_bg_counts.get((a, b), 0) >= 1
        ]
        return {
            "id": r["id"],
            "site": r["site"],
            "raw_type": r["raw_type"],
            "dir_clean": r.get("dir_clean", "R/L"),
            "length": len(seq),
            "seq": seq,
            "seal_s_2gram_match": len(matched_2g) > 0,
            "matched_2grams": matched_2g,
            "has_740_final": bool(len(seq) > 0 and seq[-1] == jar_tok),
            "has_700": bool(vessel_tok in seq),
            "has_stroke": bool(any(t in sa for t in seq)),
        }

    # ALL 7 linear IMPL
    impl_linear = [format_rec(r) for r in regs["IMPL"]]

    # 5 intact T/B vertical-engraved IMPL excluded by linear filtering
    impl_tb = [
        format_rec(r)
        for r in raw_corpora["excluded_nonlinear_domestic_intact"]
        if r["raw_type"] == "IMPL"
    ]

    # Top 10 dedup BNGL (prioritizing L >= 2 longest/richest first, then L = 1)
    bngl_sorted = sorted(
        regs["BNGL"],
        key=lambda r: (-len(r["seq"]), r["site"], r["id"]),
    )[:10]
    bngl_top10 = [format_rec(r) for r in bngl_sorted]

    # Top 12 dedup POT: mix of L >= 2 POT:T:g (8) and top L = 1 solo marks by physical corpus frequency (4)
    pot_all = regs["POT"]
    pot_l1_full_counts = collections.Counter(
        r["seq"][0] for r in raw_corpora["full_registers"]["POT"] if len(r["seq"]) == 1
    )
    pot_l2_graf = sorted(
        [r for r in pot_all if len(r["seq"]) >= 2 and r["raw_type"] in {"POT:T:g", "POsT:T:g"}],
        key=lambda r: (-len(r["seq"]), r["site"], r["id"]),
    )
    pot_l1 = sorted(
        [r for r in pot_all if len(r["seq"]) == 1],
        key=lambda r: (-pot_l1_full_counts[r["seq"][0]], r["seq"][0], r["id"]),
    )
    pot_top12 = [format_rec(r) for r in (pot_l2_graf[:8] + pot_l1[:4])]

    # Top 10 dedup ROD (longest first)
    rod_sorted = sorted(
        regs["ROD"],
        key=lambda r: (-len(r["seq"]), r["site"], r["id"]),
    )[:10]
    rod_top10 = [format_rec(r) for r in rod_sorted]

    return {
        "note": (
            "All sequences in Raw_ICIT (ICIT: prefix) globally deduplicated within class; "
            "impl_nonlinear_tb documents the 5 intact T/B vertical-engraved IMPL records "
            "excluded by linear Corpus_Clean filtering."
        ),
        "impl_linear": impl_linear,
        "impl_nonlinear_tb": impl_tb,
        "bngl_top10": bngl_top10,
        "pot_top12": pot_top12,
        "rod_top10": rod_top10,
    }


def apply_fdr_and_verdicts(tests: list[dict[str, Any]], label: str) -> None:
    """Apply BH-FDR over powered confirmatory tests only; mark underpowered tests clearly."""
    powered_idx = [i for i, t in enumerate(tests) if t["is_powered"]]
    p_vals = [tests[i]["p_perm"] for i in powered_idx]
    q_vals = cc.benjamini_hochberg(p_vals)
    for i, qv in zip(powered_idx, q_vals):
        tests[i]["q_bh"] = round(qv, 6)
        tests[i]["fdr_family"] = label
        tests[i]["verdict"] = "SIGNIFICANT" if qv <= Q_FDR else "FALSIFIED / NULL"
    for i, t in enumerate(tests):
        if not t["is_powered"]:
            t["q_bh"] = None
            t["fdr_family"] = "EXCLUDED_UNDERPOWERED"
            t["verdict"] = "UNDERPOWERED_DESCRIPTIVE"


def run_inventory_analysis(
    inv_name: str,
    inv_data: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Cross-Register Summary + Batteries 13A, 13B, 13C, 13D for one inventory."""
    regs = inv_data["registers"]
    full_regs = inv_data["full_registers"]
    ss = inv_data["sign_sets"]

    seal_s_all = regs["SEAL:S"]
    seal_s_l2 = [r for r in seal_s_all if len(r["seq"]) >= 2]
    seal_s_l1 = [r for r in seal_s_all if len(r["seq"]) == 1]
    full_seal_s_l1 = [r for r in full_regs["SEAL:S"] if len(r["seq"]) == 1]

    seal_s_lm = cc.build_lm_counts([r["seq"] for r in seal_s_all])
    seal_s_bg_counts = collections.Counter(
        bg for r in seal_s_l2 for bg in zip(r["seq"], r["seq"][1:])
    )

    # Pre-compute 13A metrics on L >= 2 for all 11 registers
    metrics_13a: dict[str, dict[str, list[float]]] = {}
    recs_l2_by_reg: dict[str, list[dict[str, Any]]] = {}
    recs_l1_by_reg: dict[str, list[dict[str, Any]]] = {}
    for rname in REGISTER_ORDER:
        recs = regs[rname]
        rl2 = [r for r in recs if len(r["seq"]) >= 2]
        rl1 = [r for r in recs if len(r["seq"]) == 1]
        recs_l2_by_reg[rname] = rl2
        recs_l1_by_reg[rname] = rl1
        metrics_13a[rname] = compute_13a_record_metrics(
            rl2,
            is_seal_s=(rname == "SEAL:S"),
            seal_s_lm=seal_s_lm,
            seal_s_bg_counts=seal_s_bg_counts,
            jar_tok=ss["jar"],
        )

    # Pre-compute 13B metrics on L >= 2 and L >= 1 for all 11 registers
    metrics_13b_l2: dict[str, dict[str, Any]] = {}
    metrics_13b_l1p: dict[str, dict[str, Any]] = {}
    for rname in REGISTER_ORDER:
        metrics_13b_l2[rname] = compute_13b_record_metrics(recs_l2_by_reg[rname], ss)
        metrics_13b_l1p[rname] = compute_13b_record_metrics(regs[rname], ss)

    # Pre-compute 13C L >= 2 metrics for all 11 registers
    metrics_13c_l2: dict[str, dict[str, Any]] = {}
    for rname in REGISTER_ORDER:
        metrics_13c_l2[rname] = compute_13c_l2_metrics(recs_l2_by_reg[rname], ss)

    # Cross-Register Summary Table
    summary_table: list[dict[str, Any]] = []
    for rname in REGISTER_ORDER:
        recs = regs[rname]
        rl2 = recs_l2_by_reg[rname]
        rl1 = recs_l1_by_reg[rname]
        lens = [len(r["seq"]) for r in recs]
        m13a = metrics_13a[rname]
        m13b_all = metrics_13b_l1p[rname]
        m13c = metrics_13c_l2[rname]
        n_dedup = len(recs)
        power_tier = (
            "POWERED (n>=15)"
            if n_dedup >= 15
            else ("UNDERPOWERED_DESCRIPTIVE (5<=n<15)" if n_dedup >= 5 else "SPARSE (n<5)")
        )
        summary_table.append({
            "register": rname,
            "n_dedup": n_dedup,
            "n_L1": len(rl1),
            "n_L2_plus": len(rl2),
            "mean_L": round(float(np.mean(lens)), 3) if lens else 0.0,
            "power_tier": power_tier,
            "jar_740_final_rate_L2plus": round(float(np.mean(m13a["jar_740_final_rate"])), 4) if rl2 else None,
            "jar_740_final_rate_all": round(float(np.mean([1.0 if r["seq"][-1] == ss["jar"] else 0.0 for r in recs])), 4) if recs else None,
            "vessel_700_rate_all": round(float(np.mean(m13b_all["has_700"])), 4) if recs else None,
            "stroke_plus_700_rate_L2plus": round(float(np.mean(metrics_13b_l2[rname]["stroke_plus_700"])), 4) if rl2 else None,
            "stroke_density_pooled_tokens": round(m13b_all["pooled_token_shares"]["stroke_all"], 4),
            "stroke_text_prev_all": round(float(np.mean(m13b_all["prevalences"]["stroke_all"])), 4) if recs else None,
            "seal_s_2gram_overlap_L2plus": round(float(np.mean(m13a["stem_2gram_overlap"])), 4) if rl2 else None,
            "seal_s_surprisal_internal_L2plus": round(float(np.mean(m13a["bg_internal_surprisal"])), 4) if rl2 else None,
            "seal_s_surprisal_boundary_L2plus": round(float(np.mean(m13a["bg_boundary_surprisal"])), 4) if rl2 else None,
            "fish_share_L2plus": round(m13c["pooled_token_shares"]["fish"], 4),
            "nonfish13_share_L2plus": round(m13c["pooled_token_shares"]["nonfish13"], 4),
            "fish13_share_L2plus": round(m13c["pooled_token_shares"]["fish13"], 4),
            "fish13_text_prev_L2plus": round(float(np.mean(m13c["prevalences"]["fish13_prev"])), 4) if rl2 else None,
        })

    # ------------------------------------------------------------------
    # Battery 13A: Everyday L >= 2 vs SEAL:S and SEAL:R
    # ------------------------------------------------------------------
    tests_13a: list[dict[str, Any]] = []
    for cls in EVERYDAY_ALL:
        t_recs = recs_l2_by_reg[cls]
        is_pow = len(t_recs) >= 15
        for ctrl in ["SEAL:S", "SEAL:R"]:
            c_recs = recs_l2_by_reg[ctrl]
            for mname in ["bg_internal_surprisal", "bg_boundary_surprisal", "stem_2gram_overlap", "jar_740_final_rate"]:
                t_by_l = group_by_length(t_recs, metrics_13a[cls][mname])
                c_by_l = group_by_length(c_recs, metrics_13a[ctrl][mname])
                res = cc.stratified_permutation_test(t_by_l, c_by_l, rng, n_perm=N_PERM, alternative="two-sided")
                tests_13a.append(summarize_stat_test(res, "13A", inv_name, cls, ctrl, "L>=2", mname, is_pow))

    # ------------------------------------------------------------------
    # Battery 13B: Stroke numerals & [Stroke]+700 vs SEAL:S and TAB:I/B
    # ------------------------------------------------------------------
    tests_13b: list[dict[str, Any]] = []
    for subset_label, recs_map, m_map in [
        ("L>=2", recs_l2_by_reg, metrics_13b_l2),
        ("L>=1", regs, metrics_13b_l1p),
    ]:
        for cls in EVERYDAY_ALL:
            t_recs = recs_map[cls]
            is_pow = len(t_recs) >= 15
            for ctrl in ["SEAL:S", "TAB:I/B"]:
                c_recs = recs_map[ctrl]
                for sm in ["stroke_partial_all", "stroke_full_all", "stroke_higher", "stroke_all"]:
                    t_by_l = group_by_length(t_recs, m_map[cls]["densities"][sm])
                    c_by_l = group_by_length(c_recs, m_map[ctrl]["densities"][sm])
                    res = cc.stratified_permutation_test(t_by_l, c_by_l, rng, n_perm=N_PERM, alternative="two-sided")
                    tests_13b.append(summarize_stat_test(res, "13B", inv_name, cls, ctrl, subset_label, f"{sm}_density", is_pow))

                # [Stroke] + ICIT:700 adjacent formula prevalence
                t_by_l = group_by_length(t_recs, m_map[cls]["stroke_plus_700"])
                c_by_l = group_by_length(c_recs, m_map[ctrl]["stroke_plus_700"])
                res_700 = cc.stratified_permutation_test(t_by_l, c_by_l, rng, n_perm=N_PERM, alternative="two-sided")
                tests_13b.append(summarize_stat_test(res_700, "13B", inv_name, cls, ctrl, subset_label, "stroke_plus_700_prev", is_pow))

    # ------------------------------------------------------------------
    # Battery 13C: Fish+13 slot (L >= 2) & L = 1 JSD
    # ------------------------------------------------------------------
    tests_13c_l2: list[dict[str, Any]] = []
    for cls in EVERYDAY_ALL:
        t_recs = recs_l2_by_reg[cls]
        is_pow = len(t_recs) >= 15
        c_recs = recs_l2_by_reg["SEAL:S"]
        for mkind, mkey in [
            ("shares", "fish_share"),
            ("shares", "nonfish13_share"),
            ("shares", "fish13_share"),
            ("prevalences", "fish13_prev"),
        ]:
            t_by_l = group_by_length(t_recs, metrics_13c_l2[cls][mkind][mkey])
            c_by_l = group_by_length(c_recs, metrics_13c_l2["SEAL:S"][mkind][mkey])
            res = cc.stratified_permutation_test(t_by_l, c_by_l, rng, n_perm=N_PERM, alternative="two-sided")
            tests_13c_l2.append(summarize_stat_test(res, "13C_L2", inv_name, cls, "SEAL:S", "L>=2", mkey, is_pow))

    l1_jsd_results: dict[str, Any] = {}
    tests_13c_l1_flat: list[dict[str, Any]] = []
    for cls in ["SEAL:S", "POT", "POT:T:g", "MISC", "BNGL", "ROD", "IMPL", "TAB:I/B", "TAB:C", "SEAL:R", "TAG"]:
        rl1 = recs_l1_by_reg[cls]
        full_rl1 = [r for r in full_regs[cls] if len(r["seq"]) == 1]
        jres = run_l1_jsd_tests(rl1, full_rl1, seal_s_all, seal_s_l1, full_seal_s_l1, rng, N_PERM)
        is_pow_l1 = (cls in {"POT", "POT:T:g", "MISC"}) and (len(rl1) >= 15)
        jres["is_powered_l1"] = is_pow_l1
        l1_jsd_results[cls] = jres

        if cls in {"POT", "POT:T:g", "MISC", "BNGL", "ROD", "IMPL"} and len(rl1) > 0:
            for ref_key, ctrl_name in [("vs_seal_s_unigram", "SEAL:S_unigram"), ("vs_seal_s_l1_solo", "SEAL:S_L1")]:
                sub = jres[ref_key]
                tests_13c_l1_flat.append({
                    "battery": "13C_L1_JSD",
                    "inventory": inv_name,
                    "target_class": cls,
                    "control_class": ctrl_name,
                    "subset": "L=1",
                    "metric": f"JSD_{ctrl_name}",
                    "is_powered": is_pow_l1,
                    "n_target_matched": jres["n_l1"],
                    "n_control_matched": len(seal_s_all) if ctrl_name == "SEAL:S_unigram" else len(seal_s_l1),
                    "obs_target_mean": sub["obs_jsd_bits"],
                    "obs_control_mean": sub["null_mean_jsd_bits"],
                    "obs_diff": round(sub["obs_jsd_bits"] - sub["null_mean_jsd_bits"], 6),
                    "null_diff_mean": 0.0,
                    "null_diff_sd": sub["null_sd_jsd_bits"],
                    "z_score": sub["z_score"],
                    "p_perm": sub["p_perm"],
                })

    # ------------------------------------------------------------------
    # Battery 13D: TAG positive control vs POT and SEAL:S (L >= 2)
    # ------------------------------------------------------------------
    tests_13d: list[dict[str, Any]] = []
    tag_recs_l2 = recs_l2_by_reg["TAG"]
    tag_pow = len(tag_recs_l2) >= 15
    for ctrl in ["POT", "SEAL:S"]:
        c_recs = recs_l2_by_reg[ctrl]
        is_pow = tag_pow and (len(c_recs) >= 15)
        for mname in ["bg_internal_surprisal", "bg_boundary_surprisal", "stem_2gram_overlap", "jar_740_final_rate"]:
            t_by_l = group_by_length(tag_recs_l2, metrics_13a["TAG"][mname])
            c_by_l = group_by_length(c_recs, metrics_13a[ctrl][mname])
            res = cc.stratified_permutation_test(t_by_l, c_by_l, rng, n_perm=N_PERM, alternative="two-sided")
            tests_13d.append(summarize_stat_test(res, "13D", inv_name, "TAG", ctrl, "L>=2", mname, is_pow))

    # Apply inventory-wide BH-FDR across all powered tests in this inventory
    all_tests = tests_13a + tests_13b + tests_13c_l2 + tests_13c_l1_flat + tests_13d
    apply_fdr_and_verdicts(all_tests, f"{inv_name}_all_powered")

    return {
        "inventory": inv_name,
        "summary_table": summary_table,
        "battery_13a": tests_13a,
        "battery_13b": tests_13b,
        "battery_13c_l2": tests_13c_l2,
        "battery_13c_l1_jsd": l1_jsd_results,
        "battery_13c_l1_tests": tests_13c_l1_flat,
        "battery_13d": tests_13d,
        "n_powered_tests": sum(1 for t in all_tests if t["is_powered"]),
        "n_significant_q01": sum(1 for t in all_tests if t["verdict"] == "SIGNIFICANT"),
    }


def generate_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise, audit-grade Markdown summary of all Exp 13 findings."""
    raw = payload["inventories"]["Raw_ICIT"]
    hyb = payload["inventories"]["HYB"]
    hyb2 = payload["inventories"]["HYB2"]
    m77p = payload["inventories"]["M77_projected"]

    lines: list[str] = [
        "# Experiment 13: Everyday Objects & Tools Cross-Register Analysis (`POT`, `BNGL`, `ROD`, `MISC`, `IMPL`)",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}`",
        f"- **Seed:** `{payload['protocol']['seed']}` | **Permutations:** `n = {payload['protocol']['n_perm']:,}` length-matched without-replacement | **BH-FDR:** `q_BH <= {payload['protocol']['q_fdr']}`",
        f"- **Corpus Isolation:** Globally deduplicated linear intact domestic faces (`Corpus_Clean.py`) across `Raw_ICIT`, `HYB`, `HYB2`, and `M77_projected` (unambiguous `ICIT -> M77` via `icit_to_m77_unambiguous`).",
        f"- **Raw M77 Provenance Disclosure:** {payload['protocol']['raw_m77_disclosure']}",
        f"- **Hard Power Floor (`n >= 15`):** `IMPL` (`n = 7` linear, `L >= 2: 6`) is **STRICTLY DESCRIPTIVE / UNDERPOWERED** and excluded from the confirmatory BH-FDR family. Also note `POT:T:g` includes `POsT:T:g` (`609.1`, Harappa clay graffito typo -> `n = 113`; strict `POT:T:g` string alone is `n = 112`).",
        f"- **Confirmatory BH-FDR Totals (`Raw_ICIT`):** `{raw['n_significant_q01']} / {raw['n_powered_tests']}` powered tests survive `q_BH <= 0.01` (`HYB`: `{hyb['n_significant_q01']}/{hyb['n_powered_tests']}`, `HYB2`: `{hyb2['n_significant_q01']}/{hyb2['n_powered_tests']}`, `M77_projected`: `{m77p['n_significant_q01']}/{m77p['n_powered_tests']}`).",
        "",
        "---",
        "",
        "## 1. Cross-Register Summary Table (`Raw_ICIT`, Global Exact-Sequence Dedup)",
        "",
        "| Register | `n_dedup` (`L=1` / `L>=2`) | Mean `L` | `740` Final (`L>=2`) | `700` Rate (`All`) | `[Stroke]+700` (`L>=2`) | Stroke Density | `SEAL:S` 2-gram Overlap (`L>=2`) | `SEAL:S` Surp (Int / Bnd, bits) | `Fish+13` Share (`L>=2`) | Power Tier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in raw["summary_table"]:
        s740 = f"{row['jar_740_final_rate_L2plus']:.3f}" if row["jar_740_final_rate_L2plus"] is not None else "—"
        s700 = f"{row['vessel_700_rate_all']:.3f}" if row["vessel_700_rate_all"] is not None else "—"
        s_strk700 = f"{row['stroke_plus_700_rate_L2plus']:.3f}" if row["stroke_plus_700_rate_L2plus"] is not None else "—"
        sov = f"{row['seal_s_2gram_overlap_L2plus']:.3f}" if row["seal_s_2gram_overlap_L2plus"] is not None else "—"
        surp = (
            f"{row['seal_s_surprisal_internal_L2plus']:.2f} / {row['seal_s_surprisal_boundary_L2plus']:.2f}"
            if row["seal_s_surprisal_internal_L2plus"] is not None
            else "—"
        )
        lines.append(
            f"| `{row['register']}` | {row['n_dedup']} ({row['n_L1']} / {row['n_L2_plus']}) | {row['mean_L']:.2f} | "
            f"{s740} | {s700} | {s_strk700} | {row['stroke_density_pooled_tokens']:.3f} | "
            f"{sov} | {surp} | {row['fish13_share_L2plus']:.3f} | {row['power_tier']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Battery 13A: Personal Ownership vs. Bureaucratic Code (`Raw_ICIT`, `L >= 2`)",
        "",
        "Length-matched permutation tests (`n = 2,000`) comparing each everyday class against `SEAL:S` (with LOO for `SEAL:S` self-surprisal and 2-gram overlap) and `SEAL:R`.",
        "",
        "| Class | Control | `n_t` / `n_c` | Int Surp (Obs vs Ctrl, `q_BH`) | Bnd Surp (Obs vs Ctrl, `q_BH`) | 2-gram Overlap (Obs vs Ctrl, `q_BH`) | `740` Final (Obs vs Ctrl, `q_BH`) |",
        "|---|---|---:|---|---|---|---|",
    ]
    by_13a = {(t["target_class"], t["control_class"], t["metric"]): t for t in raw["battery_13a"]}
    for cls in EVERYDAY_ALL:
        for ctrl in ["SEAL:S", "SEAL:R"]:
            t_int = by_13a[(cls, ctrl, "bg_internal_surprisal")]
            t_bnd = by_13a[(cls, ctrl, "bg_boundary_surprisal")]
            t_ov = by_13a[(cls, ctrl, "stem_2gram_overlap")]
            t_740 = by_13a[(cls, ctrl, "jar_740_final_rate")]
            def fmt_q(t: dict[str, Any]) -> str:
                return f"`q={t['q_bh']:.4f}`" if t["q_bh"] is not None else f"`p={t['p_perm']:.4f}` (UP)"
            lines.append(
                f"| `{cls}` | `{ctrl}` | {t_int['n_target_matched']} / {t_int['n_control_matched']} | "
                f"{t_int['obs_target_mean']:.2f} vs {t_int['obs_control_mean']:.2f} ({fmt_q(t_int)}) | "
                f"{t_bnd['obs_target_mean']:.2f} vs {t_bnd['obs_control_mean']:.2f} ({fmt_q(t_bnd)}) | "
                f"{t_ov['obs_target_mean']:.3f} vs {t_ov['obs_control_mean']:.3f} ({fmt_q(t_ov)}) | "
                f"{t_740['obs_target_mean']:.3f} vs {t_740['obs_control_mean']:.3f} ({fmt_q(t_740)}) |"
            )

    lines += [
        "",
        "---",
        "",
        "## 3. Battery 13B: Foundry / Capacity Tally Hypothesis (`Raw_ICIT`, `L >= 2` & Pooled `L >= 1`)",
        "",
        "| Subset | Class | Control | `stroke_partial` Density (`q_BH`) | `stroke_full` Density (`q_BH`) | `stroke_higher` Density (`q_BH`) | `stroke_all` Density (`q_BH`) | `[Stroke]+700` Prev (`q_BH`) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    by_13b = {(t["subset"], t["target_class"], t["control_class"], t["metric"]): t for t in raw["battery_13b"]}
    for sub in ["L>=2", "L>=1"]:
        for cls in EVERYDAY_ALL:
            for ctrl in ["SEAL:S", "TAB:I/B"]:
                cells = []
                for m in [
                    "stroke_partial_all_density",
                    "stroke_full_all_density",
                    "stroke_higher_density",
                    "stroke_all_density",
                    "stroke_plus_700_prev",
                ]:
                    t = by_13b[(sub, cls, ctrl, m)]
                    qstr = f"`q={t['q_bh']:.4f}`" if t["q_bh"] is not None else f"`p={t['p_perm']:.4f}` (UP)"
                    cells.append(f"{t['obs_target_mean']:.3f} vs {t['obs_control_mean']:.3f} ({qstr})")
                lines.append(f"| `{sub}` | `{cls}` | `{ctrl}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "---",
        "",
        "## 4. Battery 13C: `Exp 8C` `Fish+13` Slot (`L >= 2`) & `L = 1` Solo-Mark JSD (`Raw_ICIT`)",
        "",
        "### 4A. `Fish`, `NonFish-13`, and Combined `Fish+13` Slot (`L >= 2` vs Length-Matched `SEAL:S`)",
        "",
        "| Class | `n_t` / `n_c` | `Fish` Share (Obs vs `SEAL:S`, `q_BH`) | `NonFish-13` Share (Obs vs `SEAL:S`, `q_BH`) | `Fish+13` Share (Obs vs `SEAL:S`, `q_BH`) | `Fish+13` Text Prev (Obs vs `SEAL:S`, `q_BH`) |",
        "|---|---:|---|---|---|---|",
    ]
    by_13c2 = {(t["target_class"], t["metric"]): t for t in raw["battery_13c_l2"]}
    for cls in EVERYDAY_ALL:
        tf = by_13c2[(cls, "fish_share")]
        tn = by_13c2[(cls, "nonfish13_share")]
        tc = by_13c2[(cls, "fish13_share")]
        tp = by_13c2[(cls, "fish13_prev")]
        def fmt_c(t: dict[str, Any]) -> str:
            qstr = f"`q={t['q_bh']:.4f}`" if t["q_bh"] is not None else f"`p={t['p_perm']:.4f}` (UP)"
            return f"{t['obs_target_mean']:.3f} vs {t['obs_control_mean']:.3f} ({qstr})"
        lines.append(
            f"| `{cls}` | {tf['n_target_matched']} / {tf['n_control_matched']} | "
            f"{fmt_c(tf)} | {fmt_c(tn)} | {fmt_c(tc)} | {fmt_c(tp)} |"
        )

    lines += [
        "",
        "### 4B. `L = 1` Solo-Mark JSD (Dedup Primary & Full-Corpus Sensitivity) & Top Solo Marks (`Raw_ICIT`)",
        "",
        "| Class | `n_L1` (Dedup / Full) | JSD Dedup vs `SEAL:S` Uni (`Null`, `q_BH` / `p`) | JSD Dedup vs `SEAL:S` `L=1` (`Null`, `q_BH` / `p`) | JSD Full `L=1` vs `SEAL:S` `L=1` (`Null`, `p`) | Top 5 Solo Marks (Full Count) |",
        "|---|---:|---|---|---|---|",
    ]
    l1_q_lookup = {(t["target_class"], t["control_class"]): t for t in raw["battery_13c_l1_tests"]}
    for cls in ["SEAL:S", "POT", "POT:T:g", "MISC", "BNGL", "ROD", "IMPL"]:
        jr = raw["battery_13c_l1_jsd"][cls]
        u = jr["vs_seal_s_unigram"]
        s = jr["vs_seal_s_l1_solo"]
        sf = jr["full_l1_sensitivity"]["vs_seal_s_l1_solo_full"]
        qu = l1_q_lookup.get((cls, "SEAL:S_unigram"), {}).get("q_bh")
        qs = l1_q_lookup.get((cls, "SEAL:S_L1"), {}).get("q_bh")
        qu_str = f"`q={qu:.4f}`" if qu is not None else f"`p={u['p_perm']:.4f}`"
        qs_str = f"`q={qs:.4f}`" if qs is not None else f"`p={s['p_perm']:.4f}`"
        top_str = ", ".join(f"`{m['sign']}` ({m['full_count']})" for m in jr["top_solo_marks"][:5])
        lines.append(
            f"| `{cls}` | {jr['n_l1']} / {jr['n_l1_full']} | "
            f"{u['obs_jsd_bits']:.3f} ({u['null_mean_jsd_bits']:.3f}, {qu_str}) | "
            f"{s['obs_jsd_bits']:.3f} ({s['null_mean_jsd_bits']:.3f}, {qs_str}) | "
            f"{sf['obs_jsd_bits']:.3f} ({sf['null_mean_jsd_bits']:.3f}, `p={sf['p_perm']:.4f}`) | {top_str} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Battery 13D: `TAG` Positive Control Validation (`Raw_ICIT`, `L >= 2`)",
        "",
        "| Comparison | `n_TAG` / `n_Ctrl` | Int Surp (TAG vs Ctrl, `q_BH`) | Bnd Surp (TAG vs Ctrl, `q_BH`) | 2-gram Overlap (TAG vs Ctrl, `q_BH`) | `740` Final (TAG vs Ctrl, `q_BH`) |",
        "|---|---:|---|---|---|---|",
    ]
    by_13d = {(t["control_class"], t["metric"]): t for t in raw["battery_13d"]}
    for ctrl in ["POT", "SEAL:S"]:
        ti = by_13d[(ctrl, "bg_internal_surprisal")]
        tb = by_13d[(ctrl, "bg_boundary_surprisal")]
        to = by_13d[(ctrl, "stem_2gram_overlap")]
        t7 = by_13d[(ctrl, "jar_740_final_rate")]
        lines.append(
            f"| `TAG` vs `{ctrl}` | {ti['n_target_matched']} / {ti['n_control_matched']} | "
            f"{ti['obs_target_mean']:.2f} vs {ti['obs_control_mean']:.2f} (`q={ti['q_bh']:.4f}`) | "
            f"{tb['obs_target_mean']:.2f} vs {tb['obs_control_mean']:.2f} (`q={tb['q_bh']:.4f}`) | "
            f"{to['obs_target_mean']:.3f} vs {to['obs_control_mean']:.3f} (`q={to['q_bh']:.4f}`) | "
            f"{t7['obs_target_mean']:.3f} vs {t7['obs_control_mean']:.3f} (`q={t7['q_bh']:.4f}`) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. Sensitivity Replication Across `HYB`, `HYB2`, and `M77_projected`",
        "",
        "| Inventory | Powered Tests | Significant (`q_BH <= 0.01`) | `POT` vs `SEAL:S` Bnd Surp (`q_BH`) | `POT` vs `SEAL:S` `740` Final (`q_BH`) | `POT` vs `SEAL:S` `Fish+13` (`q_BH`) | `TAG` vs `POT` `740` Final (`q_BH`) |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for inv in ["Raw_ICIT", "HYB", "HYB2", "M77_projected"]:
        idict = payload["inventories"][inv]
        d13a = {(t["target_class"], t["control_class"], t["metric"]): t for t in idict["battery_13a"]}
        d13c = {(t["target_class"], t["metric"]): t for t in idict["battery_13c_l2"]}
        d13d = {(t["control_class"], t["metric"]): t for t in idict["battery_13d"]}
        ps = d13a[("POT", "SEAL:S", "bg_boundary_surprisal")]
        p7 = d13a[("POT", "SEAL:S", "jar_740_final_rate")]
        pf = d13c[("POT", "fish13_share")]
        td = d13d[("POT", "jar_740_final_rate")]
        td_q = f"`q={td['q_bh']:.4f}`" if td["q_bh"] is not None else f"`p={td['p_perm']:.4f}` (UP)"
        lines.append(
            f"| `{inv}` | {idict['n_powered_tests']} | {idict['n_significant_q01']} | "
            f"{ps['obs_target_mean']:.2f} vs {ps['obs_control_mean']:.2f} (`q={ps['q_bh']:.4f}`) | "
            f"{p7['obs_target_mean']:.3f} vs {p7['obs_control_mean']:.3f} (`q={p7['q_bh']:.4f}`) | "
            f"{pf['obs_target_mean']:.3f} vs {pf['obs_control_mean']:.3f} (`q={pf['q_bh']:.4f}`) | "
            f"{td['obs_target_mean']:.3f} vs {td['obs_control_mean']:.3f} ({td_q}) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 7. Descriptive Note on `IMPL` (`n = 7` Linear + `5` Excluded `T/B` Vertical-Engraved)",
        "",
        "- **Linear `IMPL` (`n = 7`, `L >= 2: 6`, `L = 1: 1`):** Strictly below the `n >= 15` power floor (`UNDERPOWERED_DESCRIPTIVE`).",
        "- **Excluded Non-Linear `T/B` `IMPL` (`n = 5`):** `1966.1` (`Kalibangan`), `2362.2` (`Mohenjo-daro`), `2370.1` (`Mohenjo-daro`, duplicate sequence of linear `2362.1`/`2368.1`), `2370.2` (`Mohenjo-daro`), `2421.1` (`Mohenjo-daro`). Notice `4/5` `T/B` `IMPL` records contain stroke numerals (`ICIT:006`, `ICIT:001`, `ICIT:004`/`005`, `ICIT:002`).",
        f"- Full Sheet 07 record exports (`impl_linear`, `impl_nonlinear_tb`, `bngl_top10`, `pot_top12`, `rod_top10`) are saved in `{OUT_JSON.name}`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    signlist = cc.load_signlist()
    corpora = build_inventory_corpora(signlist)

    inventories_out: dict[str, Any] = {}
    for inv in ["Raw_ICIT", "HYB", "HYB2", "M77_projected"]:
        inventories_out[inv] = run_inventory_analysis(inv, corpora[inv], rng)

    # Build Sheet 07 export on Raw_ICIT
    raw_regs = corpora["Raw_ICIT"]["registers"]
    raw_ss_l2 = [r for r in raw_regs["SEAL:S"] if len(r["seq"]) >= 2]
    raw_ss_bg_counts = collections.Counter(bg for r in raw_ss_l2 for bg in zip(r["seq"], r["seq"][1:]))
    sheet07 = build_sheet07_export(corpora["Raw_ICIT"], raw_ss_bg_counts)

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "protocol": {
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "power_floor_n": 15,
            "pot_tg_note": "POT:T:g pools raw_type in {'POT:T:g', 'POsT:T:g'} (609.1 Harappa clay typo -> n=113 dedup; strict POT:T:g=112).",
            "raw_m77_disclosure": (
                "Raw_M77 sets site='unknown' and object_type='unknown' for all 3,573 rows and therefore "
                "lacks native artifact-class stratification. M77_projected maps intact linear domestic ICIT "
                "sequences unambiguously via signlist['icit_to_m77_unambiguous'] (406 signs; ICIT:003 is unmapped "
                "so M77_projected nonfish13 uses the 12 unambiguously mapped M77 signs)."
            ),
        },
        "inventories": inventories_out,
        "sheet07_everyday_export": sheet07,
    }

    clean_payload = cc.sanitize_json(payload)
    json_str = json.dumps(clean_payload, indent=2, ensure_ascii=False)
    assert "NaN" not in json_str and "Infinity" not in json_str, "NaN/Inf leaked into JSON!"
    OUT_JSON.write_text(json_str, encoding="utf-8")

    md_str = generate_markdown_report(clean_payload)
    OUT_MD.write_text(md_str, encoding="utf-8")

    dt = time.perf_counter() - t0
    print(f"Exp 13 finished cleanly in {dt:.2f}s. Wrote {OUT_JSON} and {OUT_MD}")
    for inv in ["Raw_ICIT", "HYB", "HYB2", "M77_projected"]:
        r = inventories_out[inv]
        print(f"  {inv:14s}: {r['n_significant_q01']} / {r['n_powered_tests']} powered tests significant (q_BH <= {Q_FDR})")


if __name__ == "__main__":
    main()
