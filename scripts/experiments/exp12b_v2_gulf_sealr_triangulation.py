"""Experiment 12B v2: Rule-2 Laursen-Verified Gulf SEAL:C vs. Mature SEAL:S & Late SEAL:R Triangulation.

Corrects Phase 6 taxonomic mislabeling of SEAL:R:
- SEAL:S = Mature Harappan square stamp seals with iconography (n = 1,089 L >= 2)
- SEAL:R = Late Harappan rectangular bar seals, text-only c. 2000-1900 BCE (n = 240 L >= 2)
- SEAL:C = Domestic circular seals (n = 4, reported separately as SPARSE/DESCRIPTIVE)
- SEAL:CY = Domestic cylinder seals (n = 3, reported separately as SPARSE/DESCRIPTIVE)

Uses data/parsed/seals_gulf_primary_v3.json (directly verified from Laursen 2010 Table 1 + Figs. 1/8/9/11)
to test Tier 1 Laursen-Verified External Gulf SEAL:C (n = 6 ICIT, n = 5 M77) and SEAL:C + SEAL:CY (n = 7 ICIT, n = 6 M77)
against BOTH Mature SEAL:S and Late SEAL:R (n_perm = 2,000, seed = 20261412, q_BH <= 0.01).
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

SEED = 20261412
N_PERM = 2000
Q_FDR = 0.01

V3_JSON = ROOT / "data" / "parsed" / "seals_gulf_primary_v3.json"
OUT_JSON = ROOT / "reports" / "exp12b_v2_gulf_sealr_triangulation.json"
OUT_MD = ROOT / "reports" / "exp12b_v2_gulf_sealr_triangulation.md"
INVENTORIES = ["Raw_ICIT", "HYB", "HYB2"]


def _shannon_entropy(tokens: list[str]) -> float:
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


def _score_corpus(
    seqs: list[tuple[str, ...]],
    counts: dict[str, Any],
    train_set: set[tuple[str, ...]],
) -> list[dict[str, float]]:
    return [cc.score_sequence(s, counts, is_loo=(s in train_set), alpha=0.1) for s in seqs]


def _run_comparison(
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
    alt_delta_bnd: str = "two-sided",
) -> dict[str, Any]:
    if len(target_seqs) < 5:
        return {
            "label": label,
            "status": f"UNDERPOWERED (n={len(target_seqs)} < 5)",
            "n_target": len(target_seqs),
            "n_control": len(control_seqs),
        }

    t_sc_s = _score_corpus(target_seqs, lm_s, train_s_set)
    c_sc_s = _score_corpus(control_seqs, lm_s, train_s_set)
    t_sc_r = _score_corpus(target_seqs, lm_r, train_r_set)
    c_sc_r = _score_corpus(control_seqs, lm_r, train_r_set)

    t_delta_bnd = [
        xs["bigram_surprisal_boundary_bits"] - xr["bigram_surprisal_boundary_bits"]
        for xs, xr in zip(t_sc_s, t_sc_r)
    ]
    c_delta_bnd = [
        xs["bigram_surprisal_boundary_bits"] - xr["bigram_surprisal_boundary_bits"]
        for xs, xr in zip(c_sc_s, c_sc_r)
    ]
    t_delta_int = [
        xs["bigram_surprisal_internal_bits"] - xr["bigram_surprisal_internal_bits"]
        for xs, xr in zip(t_sc_s, t_sc_r)
    ]
    c_delta_int = [
        xs["bigram_surprisal_internal_bits"] - xr["bigram_surprisal_internal_bits"]
        for xs, xr in zip(c_sc_s, c_sc_r)
    ]

    def _grp(seqs: list[tuple[str, ...]], vals: list[float]) -> dict[int, list[float]]:
        out: dict[int, list[float]] = collections.defaultdict(list)
        for s, v in zip(seqs, vals):
            out[len(s)].append(float(v))
        return out

    specs = [
        ("bg_int_S", [x["bigram_surprisal_internal_bits"] for x in t_sc_s],
         [x["bigram_surprisal_internal_bits"] for x in c_sc_s], "greater"),
        ("bg_bnd_S", [x["bigram_surprisal_boundary_bits"] for x in t_sc_s],
         [x["bigram_surprisal_boundary_bits"] for x in c_sc_s], "greater"),
        ("bg_int_R", [x["bigram_surprisal_internal_bits"] for x in t_sc_r],
         [x["bigram_surprisal_internal_bits"] for x in c_sc_r], alt_lm_r),
        ("bg_bnd_R", [x["bigram_surprisal_boundary_bits"] for x in t_sc_r],
         [x["bigram_surprisal_boundary_bits"] for x in c_sc_r], alt_lm_r),
        ("delta_bnd_S_minus_R", t_delta_bnd, c_delta_bnd, alt_delta_bnd),
        ("delta_int_S_minus_R", t_delta_int, c_delta_int, alt_delta_bnd),
        ("top5_ret_S", [1.0 if s[-1] in top5_s else 0.0 for s in target_seqs],
         [1.0 if s[-1] in top5_s else 0.0 for s in control_seqs], "less"),
        ("top5_ret_R", [1.0 if s[-1] in top5_r else 0.0 for s in target_seqs],
         [1.0 if s[-1] in top5_r else 0.0 for s in control_seqs], alt_top5_r),
    ]

    strat_res: dict[str, Any] = {}
    for mkey, tv, cv, alt in specs:
        r = cc.stratified_permutation_test(_grp(target_seqs, tv), _grp(control_seqs, cv), rng, n_perm=N_PERM, alternative=alt)
        r["alternative"] = alt
        strat_res[mkey] = r

    # Distributional P1 H_final & P3 D_KL
    ctrl_init_cnt = collections.Counter(s[0] for s in control_seqs)
    ctrl_fin_cnt = collections.Counter(s[-1] for s in control_seqs)
    ctrl_vocab = {t for s in control_seqs for t in s} | {"<END>", "<UNK>"}
    ctrl_vsize = len(ctrl_vocab)
    ctrl_n = len(control_seqs)

    obs_h_fin = _shannon_entropy([s[-1] for s in target_seqs])
    obs_kl_init = _kl_bits([s[0] for s in target_seqs], ctrl_init_cnt, ctrl_n, ctrl_vsize)
    obs_kl_fin = _kl_bits([s[-1] for s in target_seqs], ctrl_fin_cnt, ctrl_n, ctrl_vsize)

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
            chosen = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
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

    # BH-FDR across the 11 metrics in this comparison
    raw_ps = [
        strat_res["bg_int_S"]["p_perm"],
        strat_res["bg_bnd_S"]["p_perm"],
        strat_res["bg_int_R"]["p_perm"],
        strat_res["bg_bnd_R"]["p_perm"],
        strat_res["delta_bnd_S_minus_R"]["p_perm"],
        strat_res["delta_int_S_minus_R"]["p_perm"],
        strat_res["top5_ret_S"]["p_perm"],
        strat_res["top5_ret_R"]["p_perm"],
        p_h,
        p_kl_i,
        p_kl_f,
    ]
    q_bhs = cc.benjamini_hochberg(raw_ps)
    for i, k in enumerate([
        "bg_int_S", "bg_bnd_S", "bg_int_R", "bg_bnd_R",
        "delta_bnd_S_minus_R", "delta_int_S_minus_R", "top5_ret_S", "top5_ret_R"
    ]):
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
            "q_bh": round(float(q_bhs[8]), 6),
            "significant_q01": bool(q_bhs[8] <= Q_FDR),
            "verdict": "PASS" if q_bhs[8] <= Q_FDR else "FALSIFIED / NULL",
        },
        "p3_d_kl_init": {
            "obs_bits": round(obs_kl_init, 4),
            "null_mean_bits": round(float(np.mean(null_kl_i)), 4),
            "null_sd_bits": round(float(np.std(null_kl_i)), 4),
            "z_score": round(cc.z_score(obs_kl_init, null_kl_i), 3),
            "p_perm": round(p_kl_i, 6),
            "q_bh": round(float(q_bhs[9]), 6),
            "significant_q01": bool(q_bhs[9] <= Q_FDR),
            "verdict": "PASS" if q_bhs[9] <= Q_FDR else "FALSIFIED / NULL",
        },
        "p3_d_kl_final": {
            "obs_bits": round(obs_kl_fin, 4),
            "null_mean_bits": round(float(np.mean(null_kl_f)), 4),
            "null_sd_bits": round(float(np.std(null_kl_f)), 4),
            "z_score": round(cc.z_score(obs_kl_fin, null_kl_f), 3),
            "p_perm": round(p_kl_f, 6),
            "q_bh": round(float(q_bhs[10]), 6),
            "significant_q01": bool(q_bhs[10] <= Q_FDR),
            "verdict": "PASS" if q_bhs[10] <= Q_FDR else "FALSIFIED / NULL",
        },
    }


def _describe_sparse(records: list[dict[str, Any]], lm_s: dict[str, Any], lm_r: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        seq = r["seq"]
        sc_s = cc.score_sequence(seq, lm_s, is_loo=False, alpha=0.1)
        sc_r = cc.score_sequence(seq, lm_r, is_loo=False, alpha=0.1)
        out.append({
            "id": f"ICIT:{r['id']}",
            "site": r["site"],
            "artifact_class": r["artifact_class"],
            "symbol": r["symbol"],
            "length": len(seq),
            "seq": list(seq),
            "bg_int_S": round(sc_s["bigram_surprisal_internal_bits"], 4),
            "bg_bnd_S": round(sc_s["bigram_surprisal_boundary_bits"], 4),
            "bg_int_R": round(sc_r["bigram_surprisal_internal_bits"], 4),
            "bg_bnd_R": round(sc_r["bigram_surprisal_boundary_bits"], 4),
        })
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    signlist = cc.load_signlist()
    v3 = json.loads(V3_JSON.read_text(encoding="utf-8"))

    # Map v3 records by ICIT id and M77 id
    v3_by_icit: dict[str, dict[str, Any]] = {}
    v3_by_m77: dict[str, dict[str, Any]] = {}
    for rec in v3["records"]:
        if rec.get("corpus_icit_id"):
            v3_by_icit[rec["corpus_icit_id"]] = rec
        if rec.get("corpus_m77_id"):
            v3_by_m77[rec["corpus_m77_id"]] = rec

    tier1_icit_c_ids = set(v3["tier1_summary"]["icit_verified_intact_external_seal_c"])
    tier1_icit_cy_ids = set(v3["tier1_summary"]["icit_verified_intact_external_seal_cy"])
    tier1_m77_c_ids = set(v3["tier1_summary"]["m77_verified_intact_external_seal_c"])
    tier1_m77_cy_ids = set(v3["tier1_summary"]["m77_verified_intact_external_seal_cy"])

    by_inv: dict[str, Any] = {}
    for inv in INVENTORIES:
        ds = cc.load_icit_clean(signlist, inventory=inv, exclude_nonlinear=True)
        dom_s_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S" and len(f["seq"]) >= 2]
        )
        # STRICT TAXONOMIC CORRECTION: SEAL:R ONLY (exclude SEAL:C and SEAL:CY!)
        dom_r_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:R" and len(f["seq"]) >= 2]
        )
        dom_c_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:C" and len(f["seq"]) >= 2]
        )
        dom_cy_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:CY" and len(f["seq"]) >= 2]
        )

        dom_s_seqs = [r["seq"] for r in dom_s_recs]
        dom_r_seqs = [r["seq"] for r in dom_r_recs]
        train_s_set = set(dom_s_seqs)
        train_r_set = set(dom_r_seqs)

        lm_s = cc.build_lm_counts(dom_s_seqs)
        lm_r = cc.build_lm_counts(dom_r_seqs)
        top5_s = {k for k, _ in collections.Counter(s[-1] for s in dom_s_seqs).most_common(5)}
        top5_r = {k for k, _ in collections.Counter(s[-1] for s in dom_r_seqs).most_common(5)}

        # External Tier 1 (Laursen-verified intact) & Tier 2 (all intact non-pseudo SEAL:C, excl SEAL:R 5586.1)
        t1_c_recs: list[dict[str, Any]] = []
        t1_c_plate_recs: list[dict[str, Any]] = []
        t1_cy_recs: list[dict[str, Any]] = []
        t2_c_recs: list[dict[str, Any]] = []
        ext_sq_recs: list[dict[str, Any]] = []

        for f in ds["faces_external_linear"]:
            if len(f["seq"]) < 2:
                continue
            icid = f"ICIT:{f['id']}"
            vrec = v3_by_icit.get(icid)
            if vrec and vrec.get("is_pseudo_script"):
                continue

            if icid in tier1_icit_c_ids:
                t1_c_recs.append(f)
                # Sensitivity: apply Laursen Fig. 11/7 R->L plate order on ICIT:3863.1
                if vrec and "icit_dir_override_rl_plate" in vrec:
                    f_ov = dict(f)
                    f_ov["seq"] = cc.map_icit_seq(tuple(vrec["icit_dir_override_rl_plate"]), inv, signlist)
                    t1_c_plate_recs.append(f_ov)
                else:
                    t1_c_plate_recs.append(f)
            if icid in tier1_icit_cy_ids:
                t1_cy_recs.append(f)

            if f["artifact_class"] == "SEAL:C":
                if not (vrec and vrec.get("completeness_status") == "worn_uncertain"):
                    t2_c_recs.append(f)
            elif f["artifact_class"] == "SEAL:S":
                ext_sq_recs.append(f)

        t1_c_dedup = cc.dedup_records_global(t1_c_recs)
        t1_c_plate_dedup = cc.dedup_records_global(t1_c_plate_recs)
        t1_c_cy_dedup = cc.dedup_records_global(t1_c_recs + t1_cy_recs)
        t2_c_dedup = cc.dedup_records_global(t2_c_recs)
        ext_sq_dedup = cc.dedup_records_global(ext_sq_recs)

        comps = {
            "1_dom_R_vs_dom_S": _run_comparison(
                f"{inv}: (1) Late Rectangular SEAL:R vs Mature Square SEAL:S",
                dom_r_seqs, dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng, alt_lm_r="less", alt_top5_r="greater", alt_h_final="two_sided",
            ),
            "2a_tier1_gulf_C_vs_dom_R": _run_comparison(
                f"{inv}: (2a) Tier-1 Laursen Gulf SEAL:C vs Late SEAL:R",
                [r["seq"] for r in t1_c_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "2b_tier1_gulf_C_plate3863_vs_dom_R": _run_comparison(
                f"{inv}: (2b) Tier-1 Laursen Gulf SEAL:C (3863.1 R->L plate order) vs Late SEAL:R",
                [r["seq"] for r in t1_c_plate_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "2c_tier1_gulf_C_plus_CY_vs_dom_R": _run_comparison(
                f"{inv}: (2c) Tier-1 Laursen Gulf SEAL:C+CY vs Late SEAL:R",
                [r["seq"] for r in t1_c_cy_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "3a_tier1_gulf_C_vs_dom_S": _run_comparison(
                f"{inv}: (3a) Tier-1 Laursen Gulf SEAL:C vs Mature SEAL:S",
                [r["seq"] for r in t1_c_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "3b_tier1_gulf_C_plate3863_vs_dom_S": _run_comparison(
                f"{inv}: (3b) Tier-1 Laursen Gulf SEAL:C (3863.1 R->L plate order) vs Mature SEAL:S",
                [r["seq"] for r in t1_c_plate_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "3c_tier1_gulf_C_plus_CY_vs_dom_S": _run_comparison(
                f"{inv}: (3c) Tier-1 Laursen Gulf SEAL:C+CY vs Mature SEAL:S",
                [r["seq"] for r in t1_c_cy_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "4a_tier2_all_intact_C_vs_dom_R": _run_comparison(
                f"{inv}: (4a) Tier-2 Exploratory Intact External SEAL:C vs Late SEAL:R",
                [r["seq"] for r in t2_c_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "4b_tier2_all_intact_C_vs_dom_S": _run_comparison(
                f"{inv}: (4b) Tier-2 Exploratory Intact External SEAL:C vs Mature SEAL:S",
                [r["seq"] for r in t2_c_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "pos_ctrl_ext_square_vs_dom_S": _run_comparison(
                f"{inv}: (PosCtrl) External Square SEAL:S vs Domestic SEAL:S",
                [r["seq"] for r in ext_sq_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng, alt_lm_r="two_sided", alt_top5_r="two_sided",
            ),
            "pos_ctrl_ext_square_vs_dom_R": _run_comparison(
                f"{inv}: (PosCtrl) External Square SEAL:S vs Late SEAL:R",
                [r["seq"] for r in ext_sq_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
        }

        by_inv[inv] = {
            "counts": {
                "dom_seal_s_L2_plus": len(dom_s_seqs),
                "dom_seal_r_L2_plus": len(dom_r_seqs),
                "dom_seal_c_L2_plus_sparse": len(dom_c_recs),
                "dom_seal_cy_L2_plus_sparse": len(dom_cy_recs),
                "tier1_gulf_c_n": len(t1_c_dedup),
                "tier1_gulf_c_plus_cy_n": len(t1_c_cy_dedup),
                "tier2_gulf_c_n": len(t2_c_dedup),
                "ext_square_s_n": len(ext_sq_dedup),
            },
            "tier1_ids": [f"ICIT:{r['id']}" for r in t1_c_dedup],
            "tier1_plus_cy_ids": [f"ICIT:{r['id']}" for r in t1_c_cy_dedup],
            "tier2_ids": [f"ICIT:{r['id']}" for r in t2_c_dedup],
            "top5_terminals_S": collections.Counter(s[-1] for s in dom_s_seqs).most_common(5),
            "top5_terminals_R": collections.Counter(s[-1] for s in dom_r_seqs).most_common(5),
            "sparse_domestic_C": _describe_sparse(dom_c_recs, lm_s, lm_r),
            "sparse_domestic_CY": _describe_sparse(dom_cy_recs, lm_s, lm_r),
            "comparisons": comps,
        }

    # --- M77 Tier 1 Laursen-Verified Sensitivity ---
    u_map = signlist["icit_to_m77_unambiguous"]
    raw_ds = cc.load_icit_clean(signlist, inventory="Raw_ICIT", exclude_nonlinear=True)
    raw_dom_s = cc.dedup_records_global(
        [f for f in raw_ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S" and len(f["seq"]) >= 2]
    )
    raw_dom_r = cc.dedup_records_global(
        [f for f in raw_ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:R" and len(f["seq"]) >= 2]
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
    m77_t1_c = [f for f in m77_clean["external_intact"] if f"M77:{f['id']}" in tier1_m77_c_ids and len(f["seq"]) >= 2]
    m77_t1_cy = [f for f in m77_clean["external_intact"] if f"M77:{f['id']}" in tier1_m77_cy_ids and len(f["seq"]) >= 2]
    m77_nat_sf = cc.dedup_records_global([f for f in m77_clean["single_face_0"] if len(f["seq"]) >= 2])
    m77_nat_seqs = [f["seq"] for f in m77_nat_sf]
    m77_nat_set = set(m77_nat_seqs)
    lm_m77_nat = cc.build_lm_counts(m77_nat_seqs)
    top5_m77_nat = {k for k, _ in collections.Counter(s[-1] for s in m77_nat_seqs).most_common(5)}

    proj_r_vocab = {t for s in m77_r_seqs for t in s}
    n_tok_m77 = sum(len(f["seq"]) for f in m77_t1_c)
    n_oov_r = sum(1 for f in m77_t1_c for t in f["seq"] if t not in proj_r_vocab)

    m77_res = {
        "counts": {
            "m77_proj_S": len(m77_s_seqs),
            "m77_proj_R": len(m77_r_seqs),
            "m77_nat_singleface": len(m77_nat_seqs),
            "m77_tier1_c_n": len(m77_t1_c),
            "m77_tier1_c_plus_cy_n": len(m77_t1_c) + len(m77_t1_cy),
            "m77_tier1_c_ids": [f"M77:{f['id']}" for f in m77_t1_c],
            "oov_tokens_in_proj_R": f"{n_oov_r}/{n_tok_m77}",
        },
        "comparisons": {
            "1_m77_tier1_c_vs_proj_R": _run_comparison(
                "M77: Tier-1 Gulf SEAL:C vs M77_proj_SEAL:R",
                [f["seq"] for f in m77_t1_c], m77_r_seqs, lm_m77_s, lm_m77_r, m77_s_set, m77_r_set, top5_m77_s, top5_m77_r,
                "M77_proj_SEAL:R", rng,
            ),
            "2_m77_tier1_c_vs_proj_S": _run_comparison(
                "M77: Tier-1 Gulf SEAL:C vs M77_proj_SEAL:S",
                [f["seq"] for f in m77_t1_c], m77_s_seqs, lm_m77_s, lm_m77_r, m77_s_set, m77_r_set, top5_m77_s, top5_m77_r,
                "M77_proj_SEAL:S", rng,
            ),
            "3_m77_tier1_c_plus_cy_vs_proj_R": _run_comparison(
                "M77: Tier-1 Gulf SEAL:C+CY vs M77_proj_SEAL:R",
                [f["seq"] for f in (m77_t1_c + m77_t1_cy)], m77_r_seqs, lm_m77_s, lm_m77_r, m77_s_set, m77_r_set, top5_m77_s, top5_m77_r,
                "M77_proj_SEAL:R", rng,
            ),
            "4_m77_tier1_c_vs_nat_singleface": _run_comparison(
                "M77: Tier-1 Gulf SEAL:C vs M77_native_singleface",
                [f["seq"] for f in m77_t1_c], m77_nat_seqs, lm_m77_nat, lm_m77_r, m77_nat_set, m77_r_set, top5_m77_nat, top5_m77_r,
                "M77_native_singleface", rng,
            ),
        },
    }

    payload = cc.sanitize_json({
        "metadata": {
            "experiment": "Exp 12B v2: Rule-2 Laursen-Verified Gulf SEAL:C vs Mature SEAL:S & Late Rectangular SEAL:R",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "v3_tier1_summary": v3["tier1_summary"],
        "by_inventory": by_inv,
        "m77_sensitivity": m77_res,
    })

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate concise Markdown
    raw = by_inv["Raw_ICIT"]
    lines = [
        "# Experiment 12B v2: Laursen-Verified Gulf `SEAL:C` vs. Mature `SEAL:S` & Late Rectangular `SEAL:R` Triangulation",
        "",
        f"- **Generated (UTC):** `{payload['metadata']['generated_utc']}` | **Seed:** `{SEED}` | **Permutations:** `n = {N_PERM}` | **BH-FDR:** `q_BH <= {Q_FDR}`",
        "- **ICIT Taxonomy Correction:** `SEAL:S` = Mature square seals with animal iconography (`n = 1,089` `L>=2`); `SEAL:R` = Late Harappan rectangular bar seals (`c. 2000–1900 BCE`, text-only, `n = 240` `L>=2`); Domestic `SEAL:C` (`n = 3` `L>=2`, `n = 4` all) and `SEAL:CY` (`n = 3`) are cleanly separated as `SPARSE / DESCRIPTIVE`.",
        f"- **Laursen (2010) Tier-1 Expansion:** External verified intact Gulf `SEAL:C` rises from `n = 0` (`n = 1` with Susa `SEAL:CY`) in Phase 6 to **`n = {raw['counts']['tier1_gulf_c_n']}`** in `ICIT` (`{', '.join(raw['tier1_ids'])}`, **`n = {raw['counts']['tier1_gulf_c_plus_cy_n']}`** with `SEAL:CY` `ICIT:3882.1`) and **`n = {m77_res['counts']['m77_tier1_c_n']}`** in `M77` (`{', '.join(m77_res['counts']['m77_tier1_c_ids'])}`, **`n = {m77_res['counts']['m77_tier1_c_plus_cy_n']}`** with `M77:9801.0`). All `pseudo_script` (`5228.1`, `5230.1`), damaged (`5225.1`, `3881.1`, `5222.1` in ICIT), worn/uncertain (`5232.1`), and hybrid-iconography (`M77:9845.1`) seals are strictly excluded from Tier 1.",
        "",
        "## 1. Triangulation Matrix (`Raw_ICIT`, `HYB`, `HYB2`, `M77`)",
        "",
        "| Inventory & Comparison (`n_t` vs `n_c`) | `bg_int_S` (`q_BH`) | `bg_bnd_S` (`q_BH`) | `bg_int_R` (`q_BH`) | `bg_bnd_R` (`q_BH`) | `Δ_bnd (S−R)` (`q_BH`) | `top5_S` (`q_BH`) | `top5_R` (`q_BH`) | `P1 H_fin` (`q_BH`) | `P3 D_KL(init)` (`q_BH`) | `P3 D_KL(fin)` (`q_BH`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fs(d: dict[str, Any]) -> str:
        return f"{d['obs_target_mean']:.3f} vs {d['obs_control_mean']:.3f} (`{d['q_bh']:.4f}`)"

    def _fd(d: dict[str, Any]) -> str:
        return f"{d['obs_bits']:.3f} vs {d['null_mean_bits']:.3f} (`{d['q_bh']:.4f}`)"

    for inv in INVENTORIES:
        for ckey, c in by_inv[inv]["comparisons"].items():
            if c["status"] != "POWERED":
                continue
            st = c["stratified_tests"]
            lines.append(
                f"| `{inv}` `{ckey}` ({c['n_target']} vs {c['n_control']}) | "
                f"{_fs(st['bg_int_S'])} | {_fs(st['bg_bnd_S'])} | "
                f"{_fs(st['bg_int_R'])} | {_fs(st['bg_bnd_R'])} | "
                f"{_fs(st['delta_bnd_S_minus_R'])} | "
                f"{_fs(st['top5_ret_S'])} | {_fs(st['top5_ret_R'])} | "
                f"{_fd(c['p1_h_final'])} | {_fd(c['p3_d_kl_init'])} | {_fd(c['p3_d_kl_final'])} |"
            )

    for ckey, c in m77_res["comparisons"].items():
        if c["status"] != "POWERED":
            continue
        st = c["stratified_tests"]
        lines.append(
            f"| `M77` `{ckey}` ({c['n_target']} vs {c['n_control']}) | "
            f"{_fs(st['bg_int_S'])} | {_fs(st['bg_bnd_S'])} | "
            f"{_fs(st['bg_int_R'])} | {_fs(st['bg_bnd_R'])} | "
            f"{_fs(st['delta_bnd_S_minus_R'])} | "
            f"{_fs(st['top5_ret_S'])} | {_fs(st['top5_ret_R'])} | "
            f"{_fd(c['p1_h_final'])} | {_fd(c['p3_d_kl_init'])} | {_fd(c['p3_d_kl_final'])} |"
        )

    lines.extend([
        "",
        "## 2. Sparse Domestic `SEAL:C` & `SEAL:CY` Descriptive Records (`n < 5`, Zero Confirmatory p-values)",
        "",
        "| ID | Site | Class | Motif | `L` | Sequence (`Raw_ICIT`) | `bg_int_S` / `bg_bnd_S` | `bg_int_R` / `bg_bnd_R` |",
        "|---|---|---|---|---:|---|---|---|",
    ])
    for rec in raw["sparse_domestic_C"] + raw["sparse_domestic_CY"]:
        lines.append(
            f"| `{rec['id']}` | {rec['site']} | `{rec['artifact_class']}` | `{rec['symbol']}` | {rec['length']} | "
            f"`{' '.join(rec['seq'])}` | {rec['bg_int_S']} / {rec['bg_bnd_S']} | {rec['bg_int_R']} / {rec['bg_bnd_R']} |"
        )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exp 12B v2 completed in {time.time() - t0:.2f}s -> {OUT_MD}")


if __name__ == "__main__":
    main()
