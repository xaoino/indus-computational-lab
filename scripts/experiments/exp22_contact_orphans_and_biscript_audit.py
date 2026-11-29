#!/usr/bin/env python3
"""
Experiment 22: Orphaned Contact-Zone Audit, Unlocalized ICIT/M77 Hunt,
Phase 9 Compositional-Grammar Fingerprinting, & Biscript/Multi-Seal Ledger.

  - 22A: Cross-archive scan of ALL 64 external/Unknown ICIT rows, borderland rows
         (Sibri, Miri Qalat), and ALL 18 M77 98xx/99xx rows against
         contact_orphans_v1.json and seals_gulf_primary_v4.json (testing both
         R->L and L->R for dir=L/R entries such as Altyn-Depe ICIT:16.1).
  - 22B: Phase 9 Product Grammar fingerprinting across cleanly isolated corridors:
         Gulf_v4_SEAL_C (n=7, +CY n=8, +3863.1 plate-order sensitivity),
         External_Square_SEAL_S (n=5 L>=2, +Tell Umma 3884.1 sensitivity),
         BMAC_Central_Asia (n=3 UNDERPOWERED/DESCRIPTIVE),
         Iran_Borderlands (n=4 UNDERPOWERED/DESCRIPTIVE).
         Tests Left Header, Medial Bridge/SEAL:R Swap, Core, & Right Closer retention
         against length-matched draws from domestic SEAL:S and SEAL:R (n_perm=2,000,
         q_BH <= 0.01, TOL=1e-12).
  - 22C: Forensic Biscript & Multi-Seal Bulla Ledger with SEAL:S/SEAL:R LM scoring.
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
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402
import exp16_diachronic_stratigraphy_and_origins as e16  # noqa: E402
import exp21_autonomous_bridge_anatomy as e21  # noqa: E402

SEED = 20262222
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12

CONTACT_JSON = ROOT / "data" / "parsed" / "contact_orphans_v1.json"
V4_JSON = ROOT / "data" / "parsed" / "seals_gulf_primary_v4.json"
OUT_JSON = ROOT / "reports" / "exp22_contact_orphans_and_biscript_audit.json"
OUT_MD = ROOT / "reports" / "exp22_contact_orphans_and_biscript_audit.md"

INVENTORIES = ["Raw_ICIT", "HYB"]


def parse_m77_seq_raw(raw_str: str) -> tuple[str, ...]:
    toks = [t for t in str(raw_str).strip().split() if t]
    return tuple(f"M77:{int(t[3:]):03d}" for t in toks if t != "MSg0" and t.startswith("MSg"))


def build_tok_to_m77(inv: str, sl: dict[str, Any]) -> dict[str, str]:
    return e21.build_tok_to_m77_unambiguous(inv, sl)


def len_matched_perm_test(
    target_seqs: list[tuple[str, ...]],
    control_seqs: list[tuple[str, ...]],
    target_vals: list[float],
    control_vals: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Exact within-length stratified permutation test matching target length profile."""
    na = len(target_seqs)
    nb = len(control_seqs)
    obs_a = float(np.mean(target_vals)) if na > 0 else 0.0
    obs_b = float(np.mean(control_vals)) if nb > 0 else 0.0
    obs_diff = obs_a - obs_b

    if na < 5:
        # Compute descriptive control baseline matched by length anyway, flag UNDERPOWERED
        by_l_c: dict[int, list[float]] = collections.defaultdict(list)
        for s, v in zip(control_seqs, control_vals):
            by_l_c[len(s)].append(float(v))
        t_lens = [len(s) for s in target_seqs]
        matched_c = [float(np.mean(by_l_c[L])) for L in t_lens if by_l_c[L]]
        return {
            "n_target": na,
            "n_control": nb,
            "obs_target": obs_a,
            "obs_control_matched_mean": float(np.mean(matched_c)) if matched_c else obs_b,
            "obs_control_unweighted": obs_b,
            "obs_diff": obs_a - (float(np.mean(matched_c)) if matched_c else obs_b),
            "z_score": 0.0,
            "p_perm": 1.0,
            "q_BH": 1.0,
            "flag": f"UNDERPOWERED_DESCRIPTIVE_N_{na}",
        }

    by_l_t: dict[int, list[float]] = collections.defaultdict(list)
    by_l_c = collections.defaultdict(list)
    for s, v in zip(target_seqs, target_vals):
        by_l_t[len(s)].append(float(v))
    for s, v in zip(control_seqs, control_vals):
        by_l_c[len(s)].append(float(v))

    common_ls = sorted(set(by_l_t) & set(by_l_c))
    strata: list[tuple[np.ndarray, int]] = []
    t_used: list[float] = []
    c_matched_means: list[float] = []
    for L in common_ls:
        lt = by_l_t[L]
        lc = by_l_c[L]
        t_used.extend(lt)
        c_matched_means.extend([float(np.mean(lc))] * len(lt))
        strata.append((np.array(lt + lc, dtype=np.float64), len(lt)))

    n_used = len(t_used)
    obs_t_used = float(np.mean(t_used))
    obs_c_matched = float(np.mean(c_matched_means))
    obs_d = obs_t_used - obs_c_matched

    if all(float(np.ptp(arr)) <= TOL for arr, _ in strata):
        return {
            "n_target": n_used,
            "n_control": nb,
            "obs_target": obs_t_used,
            "obs_control_matched_mean": obs_c_matched,
            "obs_control_unweighted": obs_b,
            "obs_diff": obs_d,
            "z_score": 0.0,
            "p_perm": 1.0,
            "q_BH": 1.0,
            "flag": "DEGENERATE_ZERO_VAR",
        }

    # Within-length label-permutation contrasting sampled target vs remaining controls of same length
    null_diffs = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        sum_t = 0.0
        sum_c_exp = 0.0
        for arr, k_t in strata:
            n_s = len(arr)
            idx = rng.choice(n_s, size=k_t, replace=False)
            # Remainder mean for same-L pool
            tot_s = float(np.sum(arr))
            sum_t_s = float(np.sum(arr[idx]))
            sum_t += sum_t_s
            sum_c_exp += k_t * ((tot_s - sum_t_s) / float(n_s - k_t))
        null_diffs[p_i] = (sum_t - sum_c_exp) / float(n_used)

    # Compare obs_d against exact paired same-L pool remainder mean
    obs_sum_t = 0.0
    obs_sum_c = 0.0
    for arr, k_t in strata:
        obs_sum_t += float(np.sum(arr[:k_t]))
        obs_sum_c += k_t * float(np.mean(arr[k_t:]))
    obs_d_pool = (obs_sum_t - obs_sum_c) / float(n_used)

    mu = float(np.mean(null_diffs))
    sd = float(np.std(null_diffs))
    if sd <= TOL and abs(obs_d_pool - mu) <= TOL:
        p_val, z_v, flg = 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    else:
        p_val = float((int(np.sum(np.abs(null_diffs - mu) >= abs(obs_d_pool - mu) - TOL)) + 1) / (n_perm + 1))
        z_v = float((obs_d_pool - mu) / sd) if sd > TOL else 0.0
        flg = "OK"

    return {
        "n_target": n_used,
        "n_control": nb,
        "obs_target": obs_t_used,
        "obs_control_matched_mean": obs_c_matched,
        "obs_control_unweighted": obs_b,
        "obs_diff": obs_d_pool,
        "z_score": z_v,
        "p_perm": p_val,
        "q_BH": p_val,
        "flag": flg,
    }


def run_22a_cross_archive_hunt(
    sl: dict[str, Any],
    contact_data: dict[str, Any],
    v4_data: dict[str, Any],
) -> dict[str, Any]:
    df_icit = pd.read_csv(cc.RAW_ICIT, dtype=str, keep_default_na=False)
    df_m77 = pd.read_csv(cc.RAW_M77, dtype=str, keep_default_na=False)
    u_map = sl["icit_to_m77_unambiguous"]
    c_map = sl["icit_to_m77_candidates"]

    # Map M77 -> ICIT candidates
    m77_to_icit: dict[str, list[str]] = collections.defaultdict(list)
    for ic, m_list in c_map.items():
        for m in m_list:
            m77_to_icit[m].append(ic)

    # Index domestic ICIT sequences in both R->L (parsed) and L->R (reversed)
    ds_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)
    dom_seqs_set = {tuple(f["seq"]) for f in ds_raw["faces_domestic_linear"]}
    dom_s_seqs = [
        tuple(f["seq"])
        for f in cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:S"])
    ]
    dom_bg = collections.Counter((a, b) for s in dom_s_seqs for a, b in zip(s, s[1:]))
    dom_tg = collections.Counter((a, b, c) for s in dom_s_seqs for a, b, c in zip(s, s[1:], s[2:]))

    # Scan all external / Unknown / borderland ICIT rows
    border_sites = {"Sibri", "Miri Qalat", "Pirak", "Jhukar"}
    ext_mask = df_icit["site"].isin(cc.EXTERNAL_ICIT_SITES) | (df_icit["region"] == "Other") | df_icit["site"].isin(border_sites)
    ext_rows = df_icit[ext_mask].copy()

    # Build M77 98xx/99xx lookup
    m77_ext_rows = df_m77[df_m77["inscription_id"].str.match(r"^(98|99)\d+")].copy()
    m77_ext_list = []
    for _, r in m77_ext_rows.iterrows():
        mseq = parse_m77_seq_raw(r["sign_sequence"])
        m77_ext_list.append({
            "m77_id": f"M77:{r['inscription_id']}",
            "damaged": r["damaged"] == "True",
            "seq": list(mseq),
            "raw": r["sign_sequence"],
        })

    # Link ICIT external rows to M77 98xx/99xx via unambiguous or candidate token matching
    def match_m77_id(icit_seq: tuple[str, ...]) -> list[str]:
        hits = []
        for mr in m77_ext_list:
            mseq = tuple(mr["seq"])
            if len(mseq) != len(icit_seq) or len(mseq) == 0:
                continue
            ok_fwd = all(m in c_map.get(ic, []) or u_map.get(ic) == m for ic, m in zip(icit_seq, mseq))
            ok_rev = all(m in c_map.get(ic, []) or u_map.get(ic) == m for ic, m in zip(reversed(icit_seq), mseq))
            if ok_fwd or ok_rev:
                hits.append(f"{mr['m77_id']}({'fwd' if ok_fwd else 'rev'})")
        return hits

    v4_by_icit = {r["corpus_icit_id"]: r for r in v4_data["records"] if r.get("corpus_icit_id")}

    audit_rows: list[dict[str, Any]] = []
    newly_highlighted_recoveries: list[dict[str, Any]] = []
    unknown_rows_scan: list[dict[str, Any]] = []

    for _, row in ext_rows.iterrows():
        parsed = cc.parse_icit_face_row(row)
        icid = f"ICIT:{parsed['id']}"
        seq = tuple(parsed["seq"])
        seq_lr = tuple(reversed(seq))
        m77_matches = match_m77_id(seq)
        in_v4 = icid in v4_by_icit
        v4_ref = v4_by_icit[icid]["Catalog_Ref"] if in_v4 else None

        in_dom_rl = seq in dom_seqs_set if parsed["is_intact_linear"] else False
        in_dom_lr = seq_lr in dom_seqs_set if parsed["is_intact_linear"] else False

        bg_hits_rl = sum(1 for a, b in zip(seq, seq[1:]) if dom_bg[(a, b)] > 0)
        tg_hits_rl = sum(1 for a, b, c in zip(seq, seq[1:], seq[2:]) if dom_tg[(a, b, c)] > 0)

        rec_out = {
            "icit_id": icid,
            "site": parsed["site"],
            "region": parsed["region"],
            "type": parsed["raw_type"],
            "cisi": parsed["cisi"],
            "symbol": parsed["symbol"],
            "complete": row["complete"],
            "dir": parsed["dir_clean"],
            "is_intact_linear": parsed["is_intact_linear"],
            "seq_rl": list(seq),
            "seq_lr": list(seq_lr),
            "m77_matches": m77_matches,
            "in_gulf_v4": in_v4,
            "gulf_v4_ref": v4_ref,
            "attested_in_domestic_rl": in_dom_rl,
            "attested_in_domestic_lr": in_dom_lr,
            "dom_seal_s_bigram_hits_rl": bg_hits_rl,
            "dom_seal_s_trigram_hits_rl": tg_hits_rl,
        }
        audit_rows.append(rec_out)
        if parsed["site"] == "Unknown":
            unknown_rows_scan.append(rec_out)
        if parsed["site"] in {"Altyn Depe", "Gonur Depe", "Shortughai", "Salut", "Tell Umma", "Kish", "Tepe Yahya", "Ra's al-Junayz", "Miri Qalat", "Sibri", "Susa", "Luristan", "Nippur", "Tello", "Girsu", "Kalba", "Murda Sang"}:
            newly_highlighted_recoveries.append(rec_out)

    # Check if any Unknown ICIT row or M77 99xx matches NMI 2698 variants
    nmi_rec = next(r for r in contact_data["records"] if "NMI 2698" in r["artifact_name"])
    nmi_variants = [tuple(v["icit_signs"]) for v in nmi_rec["candidate_reading_variants"]]
    nmi_matches_in_icit = []
    for r in audit_rows:
        s = tuple(r["seq_rl"])
        for v in nmi_variants:
            if s == v or tuple(reversed(s)) == v:
                nmi_matches_in_icit.append({"icit_id": r["icit_id"], "variant": list(v)})

    # Also check M77:9903, 9904, 9905 against Cook seal (6 signs, fish + 3-stroke + terminal man) or Unknown ICIT
    m77_unlocalized_99xx = [m for m in m77_ext_list if m["m77_id"].startswith("M77:99")]

    # Detailed Gonur 4155.1 & Altyn-Depe 16.1 diagnostics
    gonur_seq = ("ICIT:285", "ICIT:002", "ICIT:235", "ICIT:220", "ICIT:125", "ICIT:590", "ICIT:390", "ICIT:740")
    gonur_bgs = [
        {"pair": [a, b], "dom_seal_s_count": dom_bg[(a, b)]}
        for a, b in zip(gonur_seq, gonur_seq[1:])
    ]
    gonur_tgs = [
        {"triple": [a, b, c], "dom_seal_s_count": dom_tg[(a, b, c)]}
        for a, b, c in zip(gonur_seq, gonur_seq[1:], gonur_seq[2:])
    ]

    altyn_rl = ("ICIT:415", "ICIT:390")
    altyn_lr = ("ICIT:390", "ICIT:415")
    altyn_check = {
        "icit_id": "ICIT:16.1",
        "dir_recorded": "L/R",
        "raw_text": "+390-415+",
        "exact_seq_rl_in_domestic": altyn_rl in dom_seqs_set,
        "exact_seq_lr_in_domestic": altyn_lr in dom_seqs_set,
        "substring_rl_count_in_domestic": sum(1 for s in dom_seqs_set if any(s[i:i+2] == altyn_rl for i in range(len(s)-1))),
        "substring_lr_count_in_domestic": sum(1 for s in dom_seqs_set if any(s[i:i+2] == altyn_lr for i in range(len(s)-1))),
    }

    return {
        "n_icit_external_unknown_borderland_scanned": len(audit_rows),
        "n_icit_unknown_site_scanned": len(unknown_rows_scan),
        "n_m77_98xx_99xx_scanned": len(m77_ext_list),
        "nmi_2698_matches_in_icit_external": nmi_matches_in_icit,
        "altyn_depe_16_1_orientation_check": altyn_check,
        "gonur_depe_4155_1_sequence_check": {
            "icit_id": "ICIT:4155.1",
            "seq_rl": list(gonur_seq),
            "bigrams_in_dom_seal_s": gonur_bgs,
            "trigrams_in_dom_seal_s": gonur_tgs,
        },
        "highlighted_non_bahrain_icit_rows": newly_highlighted_recoveries,
        "unknown_site_rows": unknown_rows_scan,
        "m77_99xx_unlocalized_rows": m77_unlocalized_99xx,
    }


def extract_seal_grammar_features(
    seq: tuple[str, ...],
    inv: str,
    sl: dict[str, Any],
    ss: dict[str, Any],
    tok_to_m77: dict[str, str],
    top10_init_s: set[str],
    top5_final_s: set[str],
    top3_inst_final_s: set[str],
    tab_c_vocab: set[str],
    bngl_l1_cores: set[str],
    lm_s: dict[str, Any],
    lm_r: dict[str, Any],
    train_s_set: set[tuple[str, ...]],
    train_r_set: set[tuple[str, ...]],
) -> dict[str, Any]:
    m = lambda c: cc.map_icit_seq((f"ICIT:{c}",), inv, sl)[0]
    t920, t060 = m("920"), m("060")
    t861, t817, t820 = m("861"), m("817"), m("820")
    t741, t002, t001 = m("741"), m("002"), m("001")
    t013, t742, t745 = m("013"), m("742"), m("745")
    t806, t154, t407 = m("806"), m("154"), m("407")
    t740, t090 = m("740"), m("090")

    med = seq[1:-1] if len(seq) >= 3 else ()
    left_zone = seq[:-1] if len(seq) >= 2 else seq

    # Slot decomposition summary
    sc_s = cc.score_sequence(seq, lm_s, is_loo=(seq in train_s_set), alpha=0.1)
    sc_r = cc.score_sequence(seq, lm_r, is_loo=(seq in train_r_set), alpha=0.1)

    # Init and final 1-token LM surprisals (S & R)
    def init_surp(lm: dict[str, Any]) -> float:
        c = lm["bg"][("<START>", seq[0])]
        ctx = lm["bg_ctx"]["<START>"]
        return float(-math.log2((c + 0.1) / (ctx + 0.1 * lm["vocab_size"])))

    def final_surp(lm: dict[str, Any]) -> float:
        c = lm["bg"][(seq[-1], "<END>")]
        ctx = lm["bg_ctx"][seq[-1]]
        if ctx <= 0:
            p1 = (lm["uni"]["<END>"] + 0.1) / (lm["n1"] + 0.1 * lm["vocab_size"])
            return float(-math.log2(p1))
        return float(-math.log2((c + 0.1) / (ctx + 0.1 * lm["vocab_size"])))

    yv_t6 = [1.0 if tok_to_m77.get(t) in e16.YV_COMPOUND_M77 else 0.0 for t in seq]

    has_920_060 = any(a == t920 and b == t060 for a, b in zip(seq, seq[1:]))
    has_861_817_820_init = seq[0] in {t861, t817, t820}
    has_060_left = t060 in left_zone
    has_bngl_l1_left = any(t in bngl_l1_cores for t in left_zone)
    has_any_left_header = has_920_060 or has_861_817_820_init or has_060_left or has_bngl_l1_left

    has_741_med = t741 in med
    has_002_med = t002 in med
    has_001_med = t001 in med
    has_any_s_bridge = has_741_med or has_002_med or has_001_med

    has_013_med = t013 in med
    has_742_745_med = any(t in {t742, t745} for t in med)
    has_806_154_407 = any(t in {t806, t154, t407} for t in seq)
    has_740_090_med = any(a == t740 and b == t090 for a, b in zip(seq[1:], seq[2:]))

    prop_fish = float(np.mean([1.0 if t in ss["fish"] else 0.0 for t in seq]))
    prop_nf13 = float(np.mean([1.0 if t in ss["nonfish13"] else 0.0 for t in seq]))
    prop_tabc = float(np.mean([1.0 if t in tab_c_vocab else 0.0 for t in seq]))
    prop_stroke = float(np.mean([1.0 if t in ss["stroke_all"] else 0.0 for t in seq]))

    return {
        "has_920_060": 1.0 if has_920_060 else 0.0,
        "has_861_817_820_init": 1.0 if has_861_817_820_init else 0.0,
        "has_060_left": 1.0 if has_060_left else 0.0,
        "has_bngl_l1_left": 1.0 if has_bngl_l1_left else 0.0,
        "has_any_left_header_module": 1.0 if has_any_left_header else 0.0,
        "init_in_top10_S": 1.0 if seq[0] in top10_init_s else 0.0,
        "init_surprisal_S": init_surp(lm_s),
        "init_surprisal_R": init_surp(lm_r),
        "has_741_medial": 1.0 if has_741_med else 0.0,
        "has_002_medial": 1.0 if has_002_med else 0.0,
        "has_001_medial": 1.0 if has_001_med else 0.0,
        "has_any_S_bridge": 1.0 if has_any_s_bridge else 0.0,
        "has_013_medial": 1.0 if has_013_med else 0.0,
        "has_742_745_medial": 1.0 if has_742_745_med else 0.0,
        "has_806_154_407": 1.0 if has_806_154_407 else 0.0,
        "prop_yv_t6_compound": float(np.mean(yv_t6)),
        "has_740_090_medial": 1.0 if has_740_090_med else 0.0,
        "prop_fish": prop_fish,
        "prop_nonfish13": prop_nf13,
        "prop_tab_c_vocab": prop_tabc,
        "prop_stroke_all": prop_stroke,
        "final_in_top5_S": 1.0 if seq[-1] in top5_final_s else 0.0,
        "final_in_top3_inst_S": 1.0 if seq[-1] in top3_inst_final_s else 0.0,
        "final_surprisal_S": final_surp(lm_s),
        "final_surprisal_R": final_surp(lm_r),
        "bg_int_S": sc_s["bigram_surprisal_internal_bits"],
        "bg_bnd_S": sc_s["bigram_surprisal_boundary_bits"],
        "bg_int_R": sc_r["bigram_surprisal_internal_bits"],
        "bg_bnd_R": sc_r["bigram_surprisal_boundary_bits"],
    }


def run_22b_grammar_fingerprinting(
    sl: dict[str, Any],
    v4_data: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    out_by_inv: dict[str, Any] = {}
    bngl_l1_codes = ("840", "790", "405", "820", "836", "850", "032", "033")

    for inv in INVENTORIES:
        ds = cc.load_icit_clean(sl, inv, exclude_nonlinear=True)
        ss = cc.get_sign_sets(inv)
        tok_to_m77 = build_tok_to_m77(inv, sl)
        dom_s_recs = cc.dedup_records_global([x for x in ds["faces_domestic_linear"] if x["artifact_class"] == "SEAL:S" and len(x["seq"]) >= 2])
        dom_r_recs = cc.dedup_records_global([x for x in ds["faces_domestic_linear"] if x["artifact_class"] == "SEAL:R" and len(x["seq"]) >= 2])
        tab_c_recs = cc.dedup_records_global([x for x in ds["faces_domestic_linear"] if x["artifact_class"] == "TAB:C"])
        tab_c_vocab = {t for r in tab_c_recs for t in r["seq"]}

        dom_s_seqs = [tuple(r["seq"]) for r in dom_s_recs]
        dom_r_seqs = [tuple(r["seq"]) for r in dom_r_recs]
        train_s_set = set(dom_s_seqs)
        train_r_set = set(dom_r_seqs)
        lm_s = cc.build_lm_counts(dom_s_seqs)
        lm_r = cc.build_lm_counts(dom_r_seqs)

        top10_init_s = {k for k, _ in collections.Counter(s[0] for s in dom_s_seqs).most_common(10)}
        top5_final_s = {k for k, _ in collections.Counter(s[-1] for s in dom_s_seqs).most_common(5)}
        top3_inst_final_s = set(cc.map_icit_seq(("ICIT:740", "ICIT:520", "ICIT:390"), inv, sl))
        bngl_l1_cores = set(cc.map_icit_seq(tuple(f"ICIT:{c}" for c in bngl_l1_codes), inv, sl))

        def score_rec_list(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
            feats = []
            for r in recs:
                f = extract_seal_grammar_features(
                    tuple(r["seq"]), inv, sl, ss, tok_to_m77,
                    top10_init_s, top5_final_s, top3_inst_final_s,
                    tab_c_vocab, bngl_l1_cores, lm_s, lm_r, train_s_set, train_r_set
                )
                feats.append(f)
            return feats

        s_feats = score_rec_list(dom_s_recs)
        r_feats = score_rec_list(dom_r_recs)

        # Build clean, non-double-counted external cohorts from ICIT + v4
        v4_by_icit = {r["corpus_icit_id"]: r for r in v4_data["records"] if r.get("corpus_icit_id")}
        t1_c_ids = set(v4_data["tier1_summary"]["icit_verified_intact_external_seal_c"])
        t1_cy_ids = set(v4_data["tier1_summary"]["icit_verified_intact_external_seal_cy"])

        ext_by_id = {f"ICIT:{f['id']}": f for f in ds["faces_external_linear"] if len(f["seq"]) >= 2}
        all_by_id = {f"ICIT:{f['id']}": f for f in (ds["faces_domestic_linear"] + ds["faces_external_linear"]) if len(f["seq"]) >= 2}

        gulf_c_recs = cc.dedup_records_global([ext_by_id[i] for i in sorted(t1_c_ids) if i in ext_by_id])
        gulf_ccy_recs = cc.dedup_records_global([ext_by_id[i] for i in sorted(t1_c_ids | t1_cy_ids) if i in ext_by_id])

        # Plate-order sensitivity for 3863.1
        gulf_c_plate_recs = []
        for r in gulf_c_recs:
            icid = f"ICIT:{r['id']}"
            vrec = v4_by_icit.get(icid)
            if vrec and "icit_dir_override_rl_plate" in vrec:
                rc = dict(r)
                rc["seq"] = cc.map_icit_seq(tuple(vrec["icit_dir_override_rl_plate"]), inv, sl)
                gulf_c_plate_recs.append(rc)
            else:
                gulf_c_plate_recs.append(r)

        # External Square SEAL:S (intact L>=2, excluding Bahrain/Gulf circular)
        ext_sq_ids = ["ICIT:4155.1", "ICIT:1971.1", "ICIT:4173.1", "ICIT:3874.1", "ICIT:16.1"]
        ext_sq_recs = [ext_by_id[i] for i in ext_sq_ids if i in ext_by_id]
        # Sensitivity reversing 16.1 (Altyn-Depe dir=L/R)
        ext_sq_lr16_recs = []
        for r in ext_sq_recs:
            if f"ICIT:{r['id']}" == "ICIT:16.1":
                rc = dict(r)
                rc["seq"] = tuple(reversed(r["seq"]))
                ext_sq_lr16_recs.append(rc)
            else:
                ext_sq_lr16_recs.append(r)
        ext_sq_plus_umma_recs = ext_sq_recs + ([ext_by_id["ICIT:3884.1"]] if "ICIT:3884.1" in ext_by_id else [])

        bmac_recs = [all_by_id[i] for i in ("ICIT:4155.1", "ICIT:3874.1", "ICIT:16.1") if i in all_by_id]
        # Iran/Borderlands: Luristan SEAL:C (2153.1), Susa SEAL:CY (3882.1), Miri Qalat SEAL:S (5442.1, 5444.1)
        iran_recs = [all_by_id[i] for i in ("ICIT:2153.1", "ICIT:3882.1", "ICIT:5442.1", "ICIT:5444.1") if i in all_by_id]

        cohorts = [
            ("Gulf_v4_SEAL_C", gulf_c_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("Gulf_v4_SEAL_C_vs_R", gulf_c_recs, "SEAL:R", dom_r_seqs, r_feats),
            ("Gulf_v4_C_plus_CY", gulf_ccy_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("Gulf_v4_C_plate3863_sens", gulf_c_plate_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("External_Square_SEAL_S", ext_sq_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("External_Square_SEAL_S_dir16_LR_sens", ext_sq_lr16_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("External_Square_plus_Umma_TAGL", ext_sq_plus_umma_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("BMAC_Central_Asia", bmac_recs, "SEAL:S", dom_s_seqs, s_feats),
            ("Iran_Borderlands", iran_recs, "SEAL:S", dom_s_seqs, s_feats),
        ]

        test_metrics = [
            "has_920_060", "has_861_817_820_init", "has_060_left", "has_bngl_l1_left",
            "has_any_left_header_module", "init_in_top10_S", "init_surprisal_S",
            "has_741_medial", "has_002_medial", "has_001_medial", "has_any_S_bridge",
            "has_013_medial", "has_742_745_medial", "has_806_154_407", "prop_yv_t6_compound",
            "has_740_090_medial", "prop_fish", "prop_nonfish13", "prop_tab_c_vocab", "prop_stroke_all",
            "final_in_top5_S", "final_in_top3_inst_S", "final_surprisal_S", "bg_int_S", "bg_bnd_S",
        ]

        cohort_results: dict[str, Any] = {}
        powered_tests_p: list[tuple[str, str, float]] = []

        for cname, t_recs, ctrl_name, c_seqs, c_feats in cohorts:
            t_seqs = [tuple(r["seq"]) for r in t_recs]
            t_feats = score_rec_list(t_recs)
            metrics_out: dict[str, Any] = {}
            for mkey in test_metrics:
                t_vals = [f[mkey] for f in t_feats]
                c_vals = [f[mkey] for f in c_feats]
                res = len_matched_perm_test(t_seqs, c_seqs, t_vals, c_vals, rng, n_perm=N_PERM)
                metrics_out[mkey] = res
                if res["flag"] == "OK":
                    powered_tests_p.append((cname, mkey, res["p_perm"]))

            # Per-seal detailed slot breakdown
            per_seal = []
            for r, f in zip(t_recs, t_feats):
                per_seal.append({
                    "id": f"ICIT:{r['id']}",
                    "site": r["site"],
                    "type": r["raw_type"],
                    "dir": r["dir_clean"],
                    "L": len(r["seq"]),
                    "seq": list(r["seq"]),
                    "left_header_hit": bool(f["has_any_left_header_module"]),
                    "init_top10_S": bool(f["init_in_top10_S"]),
                    "s_bridge_hit": bool(f["has_any_S_bridge"]),
                    "sealr_swap_hit": bool(f["has_013_medial"] or f["has_742_745_medial"] or f["has_806_154_407"]),
                    "final_top5_S": bool(f["final_in_top5_S"]),
                    "final_top3_inst": bool(f["final_in_top3_inst_S"]),
                    "init_surp_S": round(f["init_surprisal_S"], 3),
                    "final_surp_S": round(f["final_surprisal_S"], 3),
                    "bg_bnd_S": round(f["bg_bnd_S"], 3),
                })

            cohort_results[cname] = {
                "n_seals": len(t_recs),
                "control": ctrl_name,
                "status": "POWERED" if len(t_recs) >= 5 else f"UNDERPOWERED_DESCRIPTIVE (n={len(t_recs)} < 5)",
                "metrics": metrics_out,
                "per_seal": per_seal,
            }

        # Apply BH-FDR across all powered tests in this inventory
        if powered_tests_p:
            q_vals = cc.benjamini_hochberg([x[2] for x in powered_tests_p])
            for (cname, mkey, _), qv in zip(powered_tests_p, q_vals):
                cohort_results[cname]["metrics"][mkey]["q_BH"] = float(qv)

        out_by_inv[inv] = {
            "n_dom_SEAL_S": len(dom_s_seqs),
            "n_dom_SEAL_R": len(dom_r_seqs),
            "n_powered_tests_bh": len(powered_tests_p),
            "cohorts": cohort_results,
        }
    return out_by_inv


def run_22c_biscript_ledger(
    sl: dict[str, Any],
    contact_data: dict[str, Any],
) -> dict[str, Any]:
    ds_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)
    dom_s_seqs = [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:S" and len(x["seq"]) >= 2])]
    dom_r_seqs = [tuple(r["seq"]) for r in cc.dedup_records_global([x for x in ds_raw["faces_domestic_linear"] if x["artifact_class"] == "SEAL:R" and len(x["seq"]) >= 2])]
    lm_s = cc.build_lm_counts(dom_s_seqs)
    lm_r = cc.build_lm_counts(dom_r_seqs)
    train_s = set(dom_s_seqs)
    train_r = set(dom_r_seqs)

    # Categorize cross-script / multi-seal entries from contact_orphans_v1.json
    ledger: dict[str, list[dict[str, Any]]] = {
        "Verified_Script_Swapped_Carriers": [],
        "Verified_Tri_Cultural_Hybrids": [],
        "Verified_Multi_Seal_CoOccurrence": [],
        "Needs_Primary_Check_Cross_Script_Leads": [],
    }
    for r in contact_data["records"]:
        if not r["cross_script_flag"]:
            continue
        item = {
            "artifact_id": r["artifact_id"],
            "artifact_name": r["artifact_name"],
            "site": r["site"],
            "region": r["region"],
            "cross_script_class": r["cross_script_class"],
            "museum_id": r["museum_id"],
            "audit_status": r["audit_status"],
            "sequence_verified": r["sequence_verified"],
            "sign_sequence_raw": r["sign_sequence_raw"],
        }
        if r["audit_status"] != "verified":
            ledger["Needs_Primary_Check_Cross_Script_Leads"].append(item)
        elif r["cross_script_class"] in {"cuneiform_on_indus_carrier", "linear_elamite_on_gulf_carrier"}:
            ledger["Verified_Script_Swapped_Carriers"].append(item)
        elif r["cross_script_class"] == "tri_cultural_hybrid":
            ledger["Verified_Tri_Cultural_Hybrids"].append(item)
        else:
            ledger["Verified_Multi_Seal_CoOccurrence"].append(item)

    # LM scoring on all verified contact Indus sequences (from NMI 2698 variants + ICIT external intact L>=2)
    scored_strings: list[dict[str, Any]] = []
    nmi_rec = next(r for r in contact_data["records"] if "NMI 2698" in r["artifact_name"])
    for var in nmi_rec["candidate_reading_variants"]:
        seq = tuple(var["icit_signs"])
        ss = cc.score_sequence(seq, lm_s, is_loo=(seq in train_s), alpha=0.1)
        sr = cc.score_sequence(seq, lm_r, is_loo=(seq in train_r), alpha=0.1)
        scored_strings.append({
            "label": f"Jalalabad_NMI_2698 ({var['label']})",
            "source_tier": "Dossier_04_Verified",
            "orientation": var["orientation"],
            "seq": list(seq),
            "in_dom_S": seq in train_s,
            "in_dom_R": seq in train_r,
            "bg_int_S": ss["bigram_surprisal_internal_bits"],
            "bg_bnd_S": ss["bigram_surprisal_boundary_bits"],
            "bg_int_R": sr["bigram_surprisal_internal_bits"],
            "bg_bnd_R": sr["bigram_surprisal_boundary_bits"],
        })

    ext_targets = [
        ("Gonur_Depe (ICIT:4155.1, SEAL:S)", ("ICIT:285", "ICIT:002", "ICIT:235", "ICIT:220", "ICIT:125", "ICIT:590", "ICIT:390", "ICIT:740"), "R->L"),
        ("Kish (ICIT:1971.1, SEAL:S, M77:9822)", ("ICIT:416", "ICIT:840", "ICIT:060", "ICIT:003", "ICIT:220", "ICIT:590", "ICIT:390", "ICIT:740"), "R->L"),
        ("Salut_ST1 (ICIT:4173.1, SEAL:S)", ("ICIT:595", "ICIT:278", "ICIT:002", "ICIT:004", "ICIT:392"), "R->L"),
        ("Tell_Umma (ICIT:3884.1, TAG:L, M77:9811)", ("ICIT:127", "ICIT:705", "ICIT:002", "ICIT:004", "ICIT:390"), "R->L"),
        ("Shortughai (ICIT:3874.1, SEAL:S, Sh-69)", ("ICIT:003", "ICIT:426"), "R->L"),
        ("Altyn_Depe_RL (ICIT:16.1, Alt-90)", ("ICIT:415", "ICIT:390"), "R->L_parsed"),
        ("Altyn_Depe_LR (ICIT:16.1, Alt-90)", ("ICIT:390", "ICIT:415"), "L->R_recorded"),
        ("Miri_Qalat_MQ11 (ICIT:5442.1, SEAL:S)", ("ICIT:742", "ICIT:740"), "L->R_recorded_reversed"),
        ("Miri_Qalat_MQ12 (ICIT:5444.1, SEAL:S)", ("ICIT:013", "ICIT:520"), "L->R_recorded_reversed"),
    ]
    for lbl, seq, orient in ext_targets:
        ss = cc.score_sequence(seq, lm_s, is_loo=(seq in train_s), alpha=0.1)
        sr = cc.score_sequence(seq, lm_r, is_loo=(seq in train_r), alpha=0.1)
        scored_strings.append({
            "label": lbl,
            "source_tier": "ICIT_Corpus_Verified",
            "orientation": orient,
            "seq": list(seq),
            "in_dom_S": seq in train_s,
            "in_dom_R": seq in train_r,
            "bg_int_S": ss["bigram_surprisal_internal_bits"],
            "bg_bnd_S": ss["bigram_surprisal_boundary_bits"],
            "bg_int_R": sr["bigram_surprisal_internal_bits"],
            "bg_bnd_R": sr["bigram_surprisal_boundary_bits"],
        })

    return {
        "ledger_categories": ledger,
        "scored_contact_indus_strings": scored_strings,
    }


def render_md(res: dict[str, Any]) -> str:
    lines = [
        "# Experiment 22: Orphaned Contact-Zone Audit, Cross-Archive Hunt & Biscript Ledger",
        "",
        f"- **Generated (UTC):** `{res['generated_utc']}` | `n_perm = {N_PERM}` | `q_BH <= {Q_FDR}` | `0 NaN/Inf`",
        "",
        "## 1. Exp 22A: Cross-Archive Unlocalized Recovery Hunt",
        f"- Scanned `{res['exp22A_cross_archive_hunt']['n_icit_external_unknown_borderland_scanned']}` external/`Unknown`/borderland ICIT rows (including `{res['exp22A_cross_archive_hunt']['n_icit_unknown_site_scanned']}` `site == 'Unknown'` rows) and `{res['exp22A_cross_archive_hunt']['n_m77_98xx_99xx_scanned']}` `M77:98xx/99xx` rows.",
        f"- **Altyn-Depe (`ICIT:16.1`, `Alt-90`, `dir=L/R`):** exact domestic attestations `R->L = {res['exp22A_cross_archive_hunt']['altyn_depe_16_1_orientation_check']['exact_seq_rl_in_domestic']}`, `L->R = {res['exp22A_cross_archive_hunt']['altyn_depe_16_1_orientation_check']['exact_seq_lr_in_domestic']}` (substring hits: `R->L = {res['exp22A_cross_archive_hunt']['altyn_depe_16_1_orientation_check']['substring_rl_count_in_domestic']}`, `L->R = {res['exp22A_cross_archive_hunt']['altyn_depe_16_1_orientation_check']['substring_lr_count_in_domestic']}`).",
        f"- **Gonur Depe (`ICIT:4155.1`, `L=8`):** `{sum(1 for b in res['exp22A_cross_archive_hunt']['gonur_depe_4155_1_sequence_check']['bigrams_in_dom_seal_s'] if b['dom_seal_s_count']>0)}/7` bigrams attested in domestic `SEAL:S`.",
        "",
        "## 2. Exp 22B: Phase 9 Compositional-Grammar Fingerprinting (`Raw_ICIT`)",
        "",
        "| Cohort | `n` | Status | `has_any_left_header_module` (`obs vs ctrl`, `q_BH`) | `has_any_S_bridge` (`obs vs ctrl`, `q_BH`) | `final_in_top5_S` (`obs vs ctrl`, `q_BH`) | `final_in_top3_inst_S` (`obs vs ctrl`, `q_BH`) | `bg_bnd_S` (`obs vs ctrl`, `q_BH`) |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    raw_c = res["exp22B_grammar_fingerprinting"]["Raw_ICIT"]["cohorts"]
    for cname in ["Gulf_v4_SEAL_C", "Gulf_v4_C_plus_CY", "Gulf_v4_C_plate3863_sens", "External_Square_SEAL_S", "External_Square_plus_Umma_TAGL", "BMAC_Central_Asia", "Iran_Borderlands"]:
        c = raw_c[cname]
        m = c["metrics"]
        def fmt_m(mk: str) -> str:
            r = m[mk]
            return f"{r['obs_target']:.3f} vs {r['obs_control_matched_mean']:.3f} (q={r['q_BH']:.4f}, {r['flag']})"
        lines.append(
            f"| `{cname}` | {c['n_seals']} | {c['status']} | {fmt_m('has_any_left_header_module')} | {fmt_m('has_any_S_bridge')} | {fmt_m('final_in_top5_S')} | {fmt_m('final_in_top3_inst_S')} | {fmt_m('bg_bnd_S')} |"
        )
    lines.extend([
        "",
        "## 3. Exp 22C: Scored Contact & Biscript Indus Strings (`SEAL:S` vs `SEAL:R` LMs)",
        "",
        "| Label | Tier | Orient | `L` | `in_dom_S` | `bg_int_S` | `bg_bnd_S` | `bg_int_R` | `bg_bnd_R` |",
        "|---|---|---|---:|---|---:|---:|---:|---:|",
    ])
    for s in res["exp22C_biscript_ledger"]["scored_contact_indus_strings"]:
        lines.append(
            f"| {s['label']} | {s['source_tier']} | {s['orientation']} | {len(s['seq'])} | {s['in_dom_S']} | {s['bg_int_S']:.2f} | {s['bg_bnd_S']:.2f} | {s['bg_int_R']:.2f} | {s['bg_bnd_R']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()
    contact_data = json.loads(CONTACT_JSON.read_text(encoding="utf-8"))
    v4_data = json.loads(V4_JSON.read_text(encoding="utf-8"))

    res_22a = run_22a_cross_archive_hunt(sl, contact_data, v4_data)
    res_22b = run_22b_grammar_fingerprinting(sl, v4_data, rng)
    res_22c = run_22c_biscript_ledger(sl, contact_data)

    payload = cc.sanitize_json({
        "experiment": "exp22_contact_orphans_and_biscript_audit",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "n_perm": N_PERM,
        "q_fdr": Q_FDR,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "exp22A_cross_archive_hunt": res_22a,
        "exp22B_grammar_fingerprinting": res_22b,
        "exp22C_biscript_ledger": res_22c,
    })
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(payload), encoding="utf-8")
    print(f"Exp 22 done in {payload['elapsed_sec']}s -> {OUT_JSON.name}", flush=True)


if __name__ == "__main__":
    main()
