#!/usr/bin/env python3
"""
Experiment 21: Bounded 3-Cycle Autonomous Structural Explorer (Phase 9 Track 3)
Decoding the Disjoint Left/Right Vocabularies of Medial Bridges `ICIT:741`, `002`, `001`.

Cycle 1 (Sequential Hypothesis-Driven Baseline Partition Test):
  Tests Left-of-Bridge (`L_block = seq[:i]`) vs. Right-of-Bridge (`R_block = seq[i+1:]`)
  AND Left-of-Bridge vs. Right-Core (`R_core = seq[i+1:-1]`, stripping terminal closer)
  across Raw_ICIT and HYB (n_perm = 2,000, BH-FDR q_BH <= 0.01, TOL = 1e-12) on:
    1. BNGL non-framing L=1 bare cores
    2. Fish vs. NonFish-13 medial classes
    3. Yadav & Vahia exact Table-6 compounds, Mod-905, all Table-2 modified, unmodified
    4. Stroke-numeral classes (partial 1-4, full 1-4, higher 5+, all)
    5. Cross-register enrichment (TAB:I/B, TAB:C, POT, SEAL:R, BNGL)
    6. Block length, internal bigram PMI, bridge relative position, and terminal closer attachment
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import argparse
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
import exp16_diachronic_stratigraphy_and_origins as e16  # noqa: E402

SEED = 20262121
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12

OUT_C1_JSON = ROOT / "reports" / "exp21_cycle1_baseline.json"
OUT_C2_JSON = ROOT / "reports" / "exp21_cycle2_headers_and_741_vs_740.json"
OUT_C3_JSON = ROOT / "reports" / "exp21_cycle3_sealr_fate_and_grounding.json"
OUT_LOG_MD = ROOT / "reports" / "exp21_autonomous_explorer_log.md"

BNGL_NONFRAMING_L1_CODES = ("840", "790", "405", "820", "836", "850", "032", "033")
TOP5_CLOSER_CODES = ("740", "520", "390", "090", "151")
BRIDGE_CODES = ("741", "002", "001")


def p_perm_two_sided_safe(obs: float, arr: np.ndarray) -> tuple[float, float, str]:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - mu) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_val = float((int(np.sum(np.abs(arr - mu) >= abs(obs - mu) - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - mu) / sd) if sd > TOL else 0.0
    return p_val, z, "OK"


def paired_flip_perm_test(
    vals_a: list[float],
    vals_b: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Exact paired sign-flip permutation test on mean(vals_a - vals_b)."""
    n = len(vals_a)
    if n == 0:
        return {"n_pairs": 0, "mean_a": 0.0, "mean_b": 0.0, "obs_diff": 0.0, "z_score": 0.0, "p_perm": 1.0, "flag": "EMPTY"}
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    obs_diff = float(np.mean(diffs))
    if float(np.max(np.abs(diffs))) <= TOL:
        return {
            "n_pairs": n,
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "obs_diff": 0.0,
            "z_score": 0.0,
            "p_perm": 1.0,
            "flag": "DEGENERATE_ZERO_VAR",
        }
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null_diffs = (signs @ diffs) / float(n)
    p_val, z_v, flg = p_perm_two_sided_safe(obs_diff, null_diffs)
    return {
        "n_pairs": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "obs_diff": obs_diff,
        "null_sd": float(np.std(null_diffs)),
        "z_score": z_v,
        "p_perm": p_val,
        "flag": flg if n >= 15 else f"{flg}_SPARSE_N_{n}",
    }


def build_tok_to_m77_unambiguous(inv: str, sl: dict[str, Any]) -> dict[str, str]:
    u_map: dict[str, str] = sl["icit_to_m77_unambiguous"]
    if inv == "Raw_ICIT":
        return dict(u_map)
    if inv == "HYB":
        out: dict[str, str] = {}
        hyb_to_icit: dict[str, list[str]] = sl.get("hyb_to_icit", {})
        for h_tok, icit_list in hyb_to_icit.items():
            m_vals = {u_map[ic] for ic in icit_list if ic in u_map}
            if len(m_vals) == 1 and len(icit_list) == sum(1 for ic in icit_list if ic in u_map):
                out[h_tok] = next(iter(m_vals))
        # Also include direct 1-to-1 ICIT tokens not listed in hyb_to_icit
        icit_to_hyb: dict[str, str] = sl.get("icit_to_hyb", {})
        by_hyb: dict[str, list[str]] = collections.defaultdict(list)
        for ic, hy in icit_to_hyb.items():
            by_hyb[hy].append(ic)
        for hy, ics in by_hyb.items():
            if hy not in out:
                m_vals = {u_map[ic] for ic in ics if ic in u_map}
                if len(m_vals) == 1 and len(ics) == sum(1 for ic in ics if ic in u_map):
                    out[hy] = next(iter(m_vals))
        return out
    raise ValueError(f"Unsupported inv {inv}")


def compute_seal_s_pmi(recs: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    uni: collections.Counter[str] = collections.Counter()
    bg: collections.Counter[tuple[str, str]] = collections.Counter()
    n_tok = 0
    n_bg = 0
    for r in recs:
        seq = r["seq"]
        for t in seq:
            uni[t] += 1
            n_tok += 1
        for a, b in zip(seq, seq[1:]):
            bg[(a, b)] += 1
            n_bg += 1
    pmi: dict[tuple[str, str], float] = {}
    for (a, b), c_ab in bg.items():
        pa = uni[a] / n_tok
        pb = uni[b] / n_tok
        pab = c_ab / n_bg
        pmi[(a, b)] = math.log2(pab / (pa * pb))
    return pmi


def run_cycle_1_for_inventory(inv: str, sl: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    dom = cc.load_icit_clean(sl, inv, exclude_nonlinear=True)["faces_domestic_linear"]
    pfx = cc.inventory_prefix(inv)
    ss = cc.get_sign_sets(inv)

    # Deduplicate each register globally (L >= 1 for register token enrichment, L >= 4 for SEAL:S bridges)
    reg_ded: dict[str, list[dict[str, Any]]] = {}
    for cls, recs in [
        ("SEAL:S", [r for r in dom if r["artifact_class"] == "SEAL:S"]),
        ("SEAL:R", [r for r in dom if r["artifact_class"] == "SEAL:R"]),
        ("TAB:I/B", [r for r in dom if r["artifact_class"] in {"TAB:I", "TAB:B"}]),
        ("TAB:C", [r for r in dom if r["artifact_class"] == "TAB:C"]),
        ("POT", [r for r in dom if r["artifact_class"] == "POT"]),
        ("BNGL", [r for r in dom if r["artifact_class"] == "BNGL"]),
    ]:
        reg_ded[cls] = cc.dedup_records_global(recs)

    seal_s_ge4 = [r for r in reg_ded["SEAL:S"] if len(r["seq"]) >= 4]
    seal_s_ge2 = [r for r in reg_ded["SEAL:S"] if len(r["seq"]) >= 2]
    pmi_map = compute_seal_s_pmi(seal_s_ge2)

    # Build token frequencies & log-odds enrichment per external register vs SEAL:S (L>=1 dedup)
    reg_vocab: dict[str, set[str]] = {}
    reg_logodds: dict[str, dict[str, float]] = {}
    s_counts = collections.Counter(t for r in reg_ded["SEAL:S"] for t in r["seq"])
    s_tot = max(1, sum(s_counts.values()))
    eps = 1e-4
    for rname in ["TAB:I/B", "TAB:C", "POT", "SEAL:R", "BNGL"]:
        rc = collections.Counter(t for r in reg_ded[rname] for t in r["seq"])
        rt = max(1, sum(rc.values()))
        reg_vocab[rname] = set(rc.keys())
        all_t = set(rc.keys()) | set(s_counts.keys())
        reg_logodds[rname] = {
            t: math.log2(((rc[t] / rt) + eps) / ((s_counts[t] / s_tot) + eps))
            for t in all_t
        }

    # Sign classes in current inventory
    bngl_l1_cores = set(cc.map_icit_seq(tuple(f"ICIT:{c}" for c in BNGL_NONFRAMING_L1_CODES), inv, sl))
    top5_closers = set(cc.map_icit_seq(tuple(f"ICIT:{c}" for c in TOP5_CLOSER_CODES), inv, sl))
    closer_map = {
        c: cc.map_icit_seq((f"ICIT:{c}",), inv, sl)[0]
        for c in TOP5_CLOSER_CODES
    }
    tok_to_m77 = build_tok_to_m77_unambiguous(inv, sl)

    def tok_is_yv_t6(t: str) -> float:
        m = tok_to_m77.get(t)
        return 1.0 if (m is not None and m in e16.YV_COMPOUND_M77) else 0.0

    def tok_is_yv_mod905(t: str) -> float:
        m = tok_to_m77.get(t)
        return 1.0 if (m is not None and m in e16.YV_MOD905_M77) else 0.0

    def tok_is_yv_allmod(t: str) -> float:
        m = tok_to_m77.get(t)
        return 1.0 if (m is not None and m in e16.YV_ALL_MODIFIED_M77) else 0.0

    def tok_is_yv_unmod_mapped(t: str) -> float:
        m = tok_to_m77.get(t)
        return 1.0 if (m is not None and m not in e16.YV_COMPOUND_M77 and m not in e16.YV_ALL_MODIFIED_M77) else 0.0

    def block_features(blk: tuple[str, ...]) -> dict[str, float]:
        n = float(len(blk))
        bg_pmis = [pmi_map.get((a, b), 0.0) for a, b in zip(blk, blk[1:])]
        return {
            "block_len": n,
            "prop_bngl_l1_core": sum(1.0 for t in blk if t in bngl_l1_cores) / n,
            "prop_fish": sum(1.0 for t in blk if t in ss["fish"]) / n,
            "prop_nonfish13": sum(1.0 for t in blk if t in ss["nonfish13"]) / n,
            "prop_yv_table6_compound": sum(tok_is_yv_t6(t) for t in blk) / n,
            "prop_yv_mod905": sum(tok_is_yv_mod905(t) for t in blk) / n,
            "prop_yv_all_modified": sum(tok_is_yv_allmod(t) for t in blk) / n,
            "prop_yv_unmodified_mapped": sum(tok_is_yv_unmod_mapped(t) for t in blk) / n,
            "prop_stroke_partial_1_4": sum(1.0 for t in blk if t in ss["stroke_partial_1_4"]) / n,
            "prop_stroke_full_1_4": sum(1.0 for t in blk if t in ss["stroke_full_1_4"]) / n,
            "prop_stroke_higher": sum(1.0 for t in blk if t in ss["stroke_higher"]) / n,
            "prop_stroke_all": sum(1.0 for t in blk if t in ss["stroke_all"]) / n,
            "prop_in_TAB_IB": sum(1.0 for t in blk if t in reg_vocab["TAB:I/B"]) / n,
            "prop_in_TAB_C": sum(1.0 for t in blk if t in reg_vocab["TAB:C"]) / n,
            "prop_in_POT": sum(1.0 for t in blk if t in reg_vocab["POT"]) / n,
            "prop_in_SEAL_R": sum(1.0 for t in blk if t in reg_vocab["SEAL:R"]) / n,
            "prop_in_BNGL": sum(1.0 for t in blk if t in reg_vocab["BNGL"]) / n,
            "logodds_TAB_IB": sum(reg_logodds["TAB:I/B"].get(t, 0.0) for t in blk) / n,
            "logodds_TAB_C": sum(reg_logodds["TAB:C"].get(t, 0.0) for t in blk) / n,
            "logodds_POT": sum(reg_logodds["POT"].get(t, 0.0) for t in blk) / n,
            "logodds_SEAL_R": sum(reg_logodds["SEAL:R"].get(t, 0.0) for t in blk) / n,
            "logodds_BNGL": sum(reg_logodds["BNGL"].get(t, 0.0) for t in blk) / n,
            "mean_internal_pmi": float(np.mean(bg_pmis)) if bg_pmis else 0.0,
        }

    # Pool SEAL:S >=4 by length for closer baseline
    seal_s_by_L: dict[int, list[tuple[str, ...]]] = collections.defaultdict(list)
    for r in seal_s_ge4:
        seal_s_by_L[len(r["seq"])].append(tuple(r["seq"]))

    feat_names = [
        "block_len",
        "prop_bngl_l1_core",
        "prop_fish",
        "prop_nonfish13",
        "prop_yv_table6_compound",
        "prop_yv_mod905",
        "prop_yv_all_modified",
        "prop_yv_unmodified_mapped",
        "prop_stroke_partial_1_4",
        "prop_stroke_full_1_4",
        "prop_stroke_higher",
        "prop_stroke_all",
        "prop_in_TAB_IB",
        "prop_in_TAB_C",
        "prop_in_POT",
        "prop_in_SEAL_R",
        "prop_in_BNGL",
        "logodds_TAB_IB",
        "logodds_TAB_C",
        "logodds_POT",
        "logodds_SEAL_R",
        "logodds_BNGL",
    ]

    bridge_toks = {code: cc.map_icit_seq((f"ICIT:{code}",), inv, sl)[0] for code in BRIDGE_CODES}

    # Collect occurrences per bridge
    occ_by_bridge: dict[str, list[dict[str, Any]]] = {}
    pool_sets: dict[str, dict[str, set[str]]] = {}
    for code, btok in bridge_toks.items():
        occs = []
        l_toks = collections.Counter()
        r_toks = collections.Counter()
        rc_toks = collections.Counter()
        l_imm = collections.Counter()
        r_imm = collections.Counter()
        rel_positions = []
        for rec in seal_s_ge4:
            seq = tuple(rec["seq"])
            L = len(seq)
            for i in range(1, L - 1):
                if seq[i] == btok:
                    lb = seq[:i]
                    rb = seq[i + 1 :]
                    rc = seq[i + 1 : -1]
                    occs.append({"id": rec["id"], "seq": seq, "L": L, "i": i, "L_block": lb, "R_block": rb, "R_core": rc})
                    l_toks.update(lb)
                    r_toks.update(rb)
                    rc_toks.update(rc)
                    l_imm[seq[i - 1]] += 1
                    r_imm[seq[i + 1]] += 1
                    rel_positions.append(float(i) / float(L - 1))

        pool_sets[btok] = {"L_pool": set(l_toks), "R_pool": set(r_toks), "R_core_pool": set(rc_toks)}

        # Run paired tests: L_block vs R_block AND L_block vs R_core
        def run_mode(pairs: list[tuple[tuple[str, ...], tuple[str, ...]]], include_closer: bool) -> list[dict[str, Any]]:
            feats_a = [block_features(pa) for pa, _ in pairs]
            feats_b = [block_features(pb) for _, pb in pairs]
            out_rows: list[dict[str, Any]] = []
            for fn in feat_names:
                res_p = paired_flip_perm_test([fa[fn] for fa in feats_a], [fb[fn] for fb in feats_b], rng)
                out_rows.append({"feature": fn, **res_p})

            # Internal PMI only on pairs where BOTH blocks have len >= 2
            pmi_pairs = [(fa["mean_internal_pmi"], fb["mean_internal_pmi"]) for (pa, pb), fa, fb in zip(pairs, feats_a, feats_b) if len(pa) >= 2 and len(pb) >= 2]
            res_pmi = paired_flip_perm_test([x[0] for x in pmi_pairs], [x[1] for x in pmi_pairs], rng)
            out_rows.append({"feature": "mean_internal_pmi_ge2", **res_pmi})

            if include_closer:
                # Compare edge tokens: L_block[0] vs R_block[-1]
                for cname, ctok in closer_map.items():
                    va = [1.0 if pa[0] == ctok else 0.0 for pa, _ in pairs]
                    vb = [1.0 if pb[-1] == ctok else 0.0 for _, pb in pairs]
                    res_c = paired_flip_perm_test(va, vb, rng)
                    out_rows.append({"feature": f"edge_is_{cname}", **res_c})
                va_t5 = [1.0 if pa[0] in top5_closers else 0.0 for pa, _ in pairs]
                vb_t5 = [1.0 if pb[-1] in top5_closers else 0.0 for _, pb in pairs]
                out_rows.append({"feature": "edge_is_top5_closer", **paired_flip_perm_test(va_t5, vb_t5, rng)})

            qs = cc.benjamini_hochberg([r["p_perm"] for r in out_rows])
            for r, q in zip(out_rows, qs):
                r["q_BH"] = q
                r["sig"] = q <= Q_FDR
            return out_rows

        mode_full = run_mode([(o["L_block"], o["R_block"]) for o in occs], include_closer=True)
        core_occs = [o for o in occs if len(o["R_core"]) >= 1]
        mode_core = run_mode([(o["L_block"], o["R_core"]) for o in core_occs], include_closer=False)

        # Length-matched SEAL:S closer baseline for R_block[-1]
        len_cnts = collections.Counter(o["L"] for o in occs)
        closer_baseline = []
        closer_specs = [(f"ends_{cname}", {ctok}) for cname, ctok in closer_map.items()] + [("ends_top5_closer", top5_closers)]
        for lbl, cset in closer_specs:
            obs_rate = float(np.mean([1.0 if o["R_block"][-1] in cset else 0.0 for o in occs]))
            null_rates = np.empty(N_PERM, dtype=np.float64)
            for k_idx in range(N_PERM):
                hits = 0
                tot = 0
                for L_val, cnt in len_cnts.items():
                    pool_l = seal_s_by_L[L_val]
                    chosen = rng.choice(len(pool_l), size=cnt, replace=False)
                    for ci in chosen:
                        if pool_l[int(ci)][-1] in cset:
                            hits += 1
                        tot += 1
                null_rates[k_idx] = hits / max(1, tot)
            p_v, z_v, flg = p_perm_two_sided_safe(obs_rate, null_rates)
            closer_baseline.append({
                "closer": lbl,
                "obs_R_rate": obs_rate,
                "len_matched_SEAL_S_mean": float(np.mean(null_rates)),
                "len_matched_SEAL_S_sd": float(np.std(null_rates)),
                "z_score": z_v,
                "p_perm": p_v,
                "flag": flg,
            })
        qs_cb = cc.benjamini_hochberg([r["p_perm"] for r in closer_baseline])
        for r, q in zip(closer_baseline, qs_cb):
            r["q_BH"] = q
            r["sig"] = q <= Q_FDR

        # Disjointness summary
        l_set, r_set = set(l_toks), set(r_toks)
        rc_set = set(rc_toks)
        occ_by_bridge[btok] = {
            "bridge_tok": btok,
            "n_occurrences": len(occs),
            "n_with_R_core": len(core_occs),
            "mean_rel_pos": float(np.mean(rel_positions)) if rel_positions else 0.0,
            "sd_rel_pos": float(np.std(rel_positions)) if rel_positions else 0.0,
            "n_L_types": len(l_set),
            "n_R_types": len(r_set),
            "n_R_core_types": len(rc_set),
            "jaccard_L_vs_R": float(len(l_set & r_set) / max(1, len(l_set | r_set))),
            "jaccard_L_vs_R_core": float(len(l_set & rc_set) / max(1, len(l_set | rc_set))),
            "top15_L_pool": l_toks.most_common(15),
            "top15_R_pool": r_toks.most_common(15),
            "top15_R_core_pool": rc_toks.most_common(15),
            "top15_L_imm": l_imm.most_common(15),
            "top15_R_imm": r_imm.most_common(15),
            "L_vs_R_full_paired": mode_full,
            "L_vs_R_core_paired": mode_core,
            "R_closer_vs_SEAL_S_len_matched": closer_baseline,
        }

    # Cross-bridge Jaccard overlaps
    bt_list = [bridge_toks[c] for c in BRIDGE_CODES]
    cross_bridge_jaccard = {}
    for i in range(len(bt_list)):
        for j in range(i + 1, len(bt_list)):
            b1, b2 = bt_list[i], bt_list[j]
            row = {}
            for pname in ["L_pool", "R_pool", "R_core_pool"]:
                s1, s2 = pool_sets[b1][pname], pool_sets[b2][pname]
                row[pname] = {
                    "n1": len(s1),
                    "n2": len(s2),
                    "intersection": len(s1 & s2),
                    "jaccard": float(len(s1 & s2) / max(1, len(s1 | s2))),
                    "shared_sample": sorted(s1 & s2)[:12],
                }
            cross_bridge_jaccard[f"{b1}_vs_{b2}"] = row

    return {
        "inventory": inv,
        "n_seal_s_ge4": len(seal_s_ge4),
        "bridges": occ_by_bridge,
        "cross_bridge_jaccard": cross_bridge_jaccard,
    }


def render_cycle1_log(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    lines = [
        "# Experiment 21: Bounded 3-Cycle Autonomous Bridge Anatomy Log",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}`",
        "",
        "## Cycle 1: Sequential Hypothesis-Driven Baseline Partition Test (`L_block` vs. `R_block` & `R_core`)",
        "",
        "### Sequential Hypothesis (`H1`)",
        "Across globally deduplicated `SEAL:S` (`L >= 4`, `Raw_ICIT` and `HYB`), the nearly disjoint Left-of-Bridge (`seq[:i]`) and Right-of-Bridge (`seq[i+1:]`, plus `R_core = seq[i+1:-1]` excluding the final closer) vocabularies around `ICIT:741`, `ICIT:002`, and `ICIT:001` partition along functional/morphological classes (`BNGL` `L=1` bare cores, `Fish` vs `NonFish-13`, Yadav & Vahia Table-6 compounds vs `Mod-905`/modified/unmodified, stroke numerals, cross-register enrichment, block length, internal PMI, and terminal closer attachment).",
        "",
    ]

    for inv in ["Raw_ICIT", "HYB"]:
        blk = rep["inventories"][inv]
        lines.append(f"### Results — `{inv}` (`SEAL:S` `L >= 4`, `n = {blk['n_seal_s_ge4']}`)")
        lines.append("")
        for btok, bd in blk["bridges"].items():
            lines.append(
                f"#### Bridge `{btok}` (`n_occ = {bd['n_occurrences']}`, `n_with_R_core = {bd['n_with_R_core']}`, "
                f"`rel_pos = {bd['mean_rel_pos']:.3f}±{bd['sd_rel_pos']:.3f}`, "
                f"`Jaccard(L,R) = {bd['jaccard_L_vs_R']:.3f}`, `Jaccard(L,R_core) = {bd['jaccard_L_vs_R_core']:.3f}`)"
            )
            lines.append("")
            lines.append("**Significant (`q_BH <= 0.01`) & Key Partition Features (`L_block` vs. `R_block`):**")
            lines.append("")
            lines.append("| Feature | `mean_L` | `mean_R` | `diff (L-R)` | `z` | `q_BH` | Verdict |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for r in bd["L_vs_R_full_paired"]:
                if r["sig"] or r["feature"] in {"block_len", "prop_bngl_l1_core", "prop_fish", "prop_nonfish13", "prop_yv_table6_compound", "prop_stroke_all", "mean_internal_pmi_ge2", "edge_is_740", "edge_is_top5_closer"}:
                    vrd = "CONFIRMED" if r["sig"] else "FALSIFIED / NULL"
                    lines.append(
                        f"| `{r['feature']}` | {r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['obs_diff']:+.4f} | {r['z_score']:+.2f} | {r['q_BH']:.4f} | {vrd} |"
                    )
            lines.append("")
            lines.append("**Sensitivity Control (`L_block` vs. `R_core`, excluding `pos -1` closer, `q_BH <= 0.01`):**")
            sig_core = [r for r in bd["L_vs_R_core_paired"] if r["sig"]]
            if sig_core:
                for r in sig_core:
                    lines.append(
                        f"- `{r['feature']}`: `L={r['mean_a']:.4f}` vs `R_core={r['mean_b']:.4f}` (`diff={r['obs_diff']:+.4f}`, `z={r['z_score']:+.2f}`, `q_BH={r['q_BH']:.4f}` — **CONFIRMED**)"
                    )
            else:
                lines.append("- None reached `q_BH <= 0.01` (`FALSIFIED / NULL` once final closer stripped).")
            lines.append("")
            lines.append("**`R_block[-1]` Terminal Closer vs. Length-Matched `SEAL:S` Baseline:**")
            for cb in bd["R_closer_vs_SEAL_S_len_matched"]:
                if cb["sig"] or cb["closer"] in {"ends_740", "ends_520", "ends_top5_closer"}:
                    lines.append(
                        f"- `{cb['closer']}`: obs=`{100*cb['obs_R_rate']:.1f}%` vs `SEAL:S`=`{100*cb['len_matched_SEAL_S_mean']:.1f}%` (`z={cb['z_score']:+.2f}`, `q_BH={cb['q_BH']:.4f}`, sig=`{cb['sig']}`)"
                    )
            lines.append("")
            lines.append(f"- Top `L_imm`: `{bd['top15_L_imm'][:8]}`")
            lines.append(f"- Top `R_imm`: `{bd['top15_R_imm'][:8]}`")
            lines.append(f"- Top `R_core`: `{bd['top15_R_core_pool'][:8]}`")
            lines.append("")

        lines.append(f"#### Cross-Bridge Jaccard Overlaps (`{inv}`)")
        lines.append("")
        for pair_lbl, jblk in blk["cross_bridge_jaccard"].items():
            lines.append(
                f"- `{pair_lbl}`: `L_pool` J=`{jblk['L_pool']['jaccard']:.3f}` (`{jblk['L_pool']['intersection']}` shared), "
                f"`R_pool` J=`{jblk['R_pool']['jaccard']:.3f}` (`{jblk['R_pool']['intersection']}` shared), "
                f"`R_core_pool` J=`{jblk['R_core_pool']['jaccard']:.3f}` (`{jblk['R_core_pool']['intersection']}` shared)"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycle", choices=["1", "2", "3", "all"], default="1")
    args = parser.parse_args()

    sl = cc.load_signlist()

    if args.cycle in {"1", "all"}:
        t0 = time.perf_counter()
        rng = np.random.default_rng(SEED)
        inv_res = {}
        for inv in ["Raw_ICIT", "HYB"]:
            inv_res[inv] = run_cycle_1_for_inventory(inv, sl, rng)

        runtime = time.perf_counter() - t0
        report = {
            "metadata": {
                "experiment": "exp21_cycle1_baseline",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "seed": SEED,
                "n_perm": N_PERM,
                "q_fdr": Q_FDR,
                "tie_tolerance": TOL,
                "runtime_seconds": runtime,
            },
            "inventories": inv_res,
        }
        clean = cc.sanitize_json(report)
        OUT_C1_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
        OUT_LOG_MD.write_text(render_cycle1_log(clean), encoding="utf-8")
        print(f"Exp 21 Cycle 1 completed in {runtime:.2f}s -> {OUT_C1_JSON} & {OUT_LOG_MD}", flush=True)

    if args.cycle in {"2", "all"}:
        import exp21_cycle2_module as c2  # noqa: E402

        t0 = time.perf_counter()
        inv_c2 = c2.run_cycle_2_all(sl)
        runtime2 = time.perf_counter() - t0
        c2_rep = {
            "metadata": {
                "experiment": "exp21_cycle2_headers_and_741_vs_740",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "seed": c2.SEED_C2,
                "n_perm": c2.N_PERM,
                "q_fdr": c2.Q_FDR,
                "tie_tolerance": c2.TOL,
                "runtime_seconds": runtime2,
            },
            "inventories": inv_c2,
        }
        clean2 = cc.sanitize_json(c2_rep)
        OUT_C2_JSON.write_text(json.dumps(clean2, indent=2, ensure_ascii=False), encoding="utf-8")
        existing_log = OUT_LOG_MD.read_text(encoding="utf-8") if OUT_LOG_MD.exists() else ""
        # Strip any prior Cycle 2 section before appending cleanly
        marker = "\n---\n\n## Cycle 2:"
        if marker in existing_log:
            existing_log = existing_log.split(marker, 1)[0]
        OUT_LOG_MD.write_text(existing_log + c2.render_cycle2_append_md(clean2), encoding="utf-8")
        print(f"Exp 21 Cycle 2 completed in {runtime2:.2f}s -> {OUT_C2_JSON} & {OUT_LOG_MD}", flush=True)

    if args.cycle in {"3", "all"}:
        import exp21_cycle3_module as c3  # noqa: E402

        t0 = time.perf_counter()
        inv_c3 = c3.run_cycle_3_all(sl)
        runtime3 = time.perf_counter() - t0
        c3_rep = {
            "metadata": {
                "experiment": "exp21_cycle3_sealr_fate_and_grounding",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "seed": c3.SEED_C3,
                "n_perm": c3.N_PERM,
                "q_fdr": c3.Q_FDR,
                "tie_tolerance": c3.TOL,
                "runtime_seconds": runtime3,
            },
            "inventories": inv_c3,
        }
        clean3 = cc.sanitize_json(c3_rep)
        OUT_C3_JSON.write_text(json.dumps(clean3, indent=2, ensure_ascii=False), encoding="utf-8")
        existing_log = OUT_LOG_MD.read_text(encoding="utf-8") if OUT_LOG_MD.exists() else ""
        marker3 = "\n---\n\n## Cycle 3:"
        if marker3 in existing_log:
            existing_log = existing_log.split(marker3, 1)[0]
        OUT_LOG_MD.write_text(existing_log + c3.render_cycle3_append_md(clean3), encoding="utf-8")
        print(f"Exp 21 Cycle 3 completed in {runtime3:.2f}s -> {OUT_C3_JSON} & {OUT_LOG_MD}", flush=True)


if __name__ == "__main__":
    main()
