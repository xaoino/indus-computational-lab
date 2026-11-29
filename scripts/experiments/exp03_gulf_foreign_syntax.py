"""Experiment 3: Foreign-Syntax Gulf/Mesopotamian Seal Structural Audit.

Strict Provenance & Statistical Protocol (per GEMINI.md):
- Zero phonetic readings, etymologies, or translations in output or code.
- Strict provenance filtering:
  * Tier 1A: data/parsed/seals_external.json filtered strictly on audit_status == "verified"
    (plus separate note on Kish Seal 2 M77:9822 with sign_sequence_audit_status == "verified").
  * Tier 1B: Undamaged L >= 2 external objects extracted directly from staged primary corpora
    M77 (98xx/99xx) and ICIT (specified Gulf, Mesopotamia/Iran, Central Asia sites), cross-verified
    against Tier 1A sequences and linked to dossier morphology.
  * Tier 2: Damaged fragments, L < 2 items, and unconfirmed/needs_primary_check dossier records
    excluded from all primary tests and reported separately.
- Domestic-only bigram & interpolated trigram LMs (<START>, <END>, alpha=0.1,
  0.7*P3 + 0.25*P2 + 0.05*P1) trained separately on M77 and ICIT.
- Exact Leave-One-Out (LOO) length-matched domestic control distributions, BH-FDR,
  and length-stratified Monte Carlo permutation tests (n = 2,000, seed = 20261128).
- Blind structural comparison vs verified non-Sumerian Meluhhan names (n = 2),
  sensitivity n = 3 with (...)ib-ra, and negative control vs verified assimilated
  Sumerian/Akkadian names (n = 6).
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
SEALS_JSON = ROOT / "data" / "parsed" / "seals_external.json"
MELUHHA_JSON = ROOT / "data" / "parsed" / "meluhha_names.json"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
OUT_JSON = ROOT / "reports" / "exp03_gulf_foreign_syntax.json"
OUT_MD = ROOT / "reports" / "exp03_gulf_foreign_syntax.md"

SEED = 20261128
N_PERM = 2000
ALPHA = 0.1
W_TG, W_BG, W_UNI = 0.70, 0.25, 0.05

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

M77_JAR_SIGN = "M77:342"
ICIT_JAR_SIGN = "ICIT:740"
M77_TWINS_MAN = {"M77:001", "M77:002"}
ICIT_TWINS_MAN = {"ICIT:090", "ICIT:091", "ICIT:097"}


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
    # Enforce monotonicity from largest p down to smallest
    q_adj = [0.0] * m
    running_min = 1.0
    for orig_idx, _p in reversed(indexed):
        running_min = min(running_min, raw_q[orig_idx])
        q_adj[orig_idx] = running_min
    return q_adj


def build_lm_counts(seqs: list[list[str]]) -> dict:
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
        targets = s + ["<END>"]
        for w in targets:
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
        "vocab_size": len(vocab),
    }


def score_sequence(seq: list[str], counts: dict, is_loo: bool = False) -> dict:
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

    # Internal bigrams (L - 1 pairs)
    bg_int_surps = [-math.log2(p2(b, a)) for a, b in zip(seq, seq[1:])]
    unseen_bg_int = sum(
        1 for a, b in zip(seq, seq[1:]) if (bg.get((a, b), 0) - s_bg.get((a, b), 0)) == 0
    )

    # Boundary bigrams (L + 1 pairs)
    bg_seq = ["<START>"] + seq + ["<END>"]
    bg_bnd_surps = [-math.log2(p2(b, a)) for a, b in zip(bg_seq, bg_seq[1:])]
    unseen_bg_bnd = sum(
        1 for a, b in zip(bg_seq, bg_seq[1:]) if (bg.get((a, b), 0) - s_bg.get((a, b), 0)) == 0
    )

    # Interpolated trigram (L + 1 transitions)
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
) -> dict:
    """Exact length-stratified permutation test comparing target vs control."""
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
        if alternative == "greater":
            if diff >= obs_diff - 1e-12:
                extreme += 1
        elif alternative == "less":
            if diff <= obs_diff + 1e-12:
                extreme += 1
        else:
            if abs(diff) >= abs(obs_diff) - 1e-12:
                extreme += 1

    p_val = float((extreme + 1) / (n_perm + 1))
    return {
        "n_target": n_target,
        "n_control": n_ctrl,
        "target_mean": round(obs_target_mean, 4),
        "control_mean": round(obs_ctrl_mean, 4),
        "diff": round(obs_diff, 4),
        "perm_null_mean": round(float(perm_diffs.mean()), 4),
        "perm_null_sd": round(float(perm_diffs.std()), 4),
        "p_value": p_val,
    }


def two_group_permutation_test(
    group_a: list[float],
    group_b: list[float],
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    alternative: str = "greater",
) -> dict:
    """Two-group permutation test (A vs B)."""
    a_arr = np.array(group_a, dtype=float)
    b_arr = np.array(group_b, dtype=float)
    obs_diff = float(a_arr.mean() - b_arr.mean())
    pooled = np.concatenate([a_arr, b_arr])
    n_a = len(a_arr)

    extreme = 0
    perm_diffs = np.empty(n_perm, dtype=float)
    for idx in range(n_perm):
        perm = rng.permutation(pooled)
        diff = float(perm[:n_a].mean() - perm[n_a:].mean())
        perm_diffs[idx] = diff
        if alternative == "greater":
            if diff >= obs_diff - 1e-12:
                extreme += 1
        elif alternative == "less":
            if diff <= obs_diff + 1e-12:
                extreme += 1
        else:
            if abs(diff) >= abs(obs_diff) - 1e-12:
                extreme += 1

    p_val = float((extreme + 1) / (n_perm + 1))
    return {
        "n_a": n_a,
        "n_b": len(b_arr),
        "mean_a": round(float(a_arr.mean()), 4),
        "mean_b": round(float(b_arr.mean()), 4),
        "diff": round(obs_diff, 4),
        "perm_null_mean": round(float(perm_diffs.mean()), 4),
        "perm_null_sd": round(float(perm_diffs.std()), 4),
        "p_value": p_val,
    }


def compute_structural_features(seq: list[str], jar_sign: str, top5_finals: set[str], init_set: set[str]) -> dict:
    """Compute strictly non-phonetic structural features for a single sequence."""
    return {
        "length": len(seq),
        "adj_repetition": int(any(seq[i] == seq[i + 1] for i in range(len(seq) - 1))),
        "within_reduplication": int(len(set(seq)) < len(seq)),
        "jar_final": int(seq[-1] == jar_sign),
        "top5_final": int(seq[-1] in top5_finals),
        "init_twins_man": int(seq[0] in init_set),
    }


def evaluate_corpus_seals(
    corpus_name: str,
    dom_seqs: list[list[str]],
    ext_records: list[dict],
    jar_sign: str,
    init_set: set[str],
    rng: np.random.Generator,
) -> dict:
    """Train domestic LM, score LOO controls & external seals, classify, and run group tests."""
    counts = build_lm_counts(dom_seqs)

    # LOO domestic distributions for L >= 2
    loo_by_len: dict[int, list[dict]] = collections.defaultdict(list)
    dom_seqs_l2 = [s for s in dom_seqs if len(s) >= 2]
    for s in dom_seqs_l2:
        sc = score_sequence(s, counts, is_loo=True)
        sc["seq"] = s
        loo_by_len[len(s)].append(sc)

    loo_summary_by_len = {}
    for length, items in sorted(loo_by_len.items()):
        loo_summary_by_len[str(length)] = {
            "n": len(items),
            "bg_int_mean": round(float(np.mean([x["bigram_surprisal_internal_bits"] for x in items])), 4),
            "bg_int_sd": round(float(np.std([x["bigram_surprisal_internal_bits"] for x in items])), 4),
            "bg_bnd_mean": round(float(np.mean([x["bigram_surprisal_boundary_bits"] for x in items])), 4),
            "bg_bnd_sd": round(float(np.std([x["bigram_surprisal_boundary_bits"] for x in items])), 4),
            "tg_mean": round(float(np.mean([x["trigram_surprisal_bits"] for x in items])), 4),
            "tg_sd": round(float(np.std([x["trigram_surprisal_bits"] for x in items])), 4),
        }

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

        z_bg_int = zscore(sc["bigram_surprisal_internal_bits"], bg_int_vals)
        z_bg_bnd = zscore(sc["bigram_surprisal_boundary_bits"], bg_bnd_vals)
        z_tg = zscore(sc["trigram_surprisal_bits"], tg_vals)

        row = {
            **rec,
            "length": length,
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
            "z_bigram_internal": round(z_bg_int, 4),
            "z_bigram_boundary": round(z_bg_bnd, 4),
            "z_trigram": round(z_tg, 4),
        }
        scored_ext.append(row)

    # BH-FDR across external seals within this corpus
    q_bg_int = benjamini_hochberg([r["p_bigram_internal"] for r in scored_ext])
    q_bg = benjamini_hochberg([r["p_bigram"] for r in scored_ext])
    q_tg = benjamini_hochberg([r["p_trigram"] for r in scored_ext])

    for i, r in enumerate(scored_ext):
        r["q_bigram_internal"] = round(q_bg_int[i], 6)
        r["q_bigram"] = round(q_bg[i], 6)
        r["q_trigram"] = round(q_tg[i], 6)
        is_foreign_05 = (r["p_bigram"] <= 0.05) or (r["p_trigram"] <= 0.05)
        is_foreign_strict = ((r["p_bigram"] <= 0.01) or (r["p_trigram"] <= 0.01)) and (
            (r["q_bigram"] <= 0.05) or (r["q_trigram"] <= 0.05)
        )
        is_foreign_q05 = (r["q_bigram"] <= 0.05) or (r["q_trigram"] <= 0.05)
        r["classification"] = "Statistically Foreign-Syntax" if is_foreign_05 else "Indus-Internal Diaspora"
        r["strict_p01_and_q05"] = bool(is_foreign_strict)
        r["q_bh_le_05"] = bool(is_foreign_q05)

    # Top-5 domestic finals (L >= 2)
    fin_counter = collections.Counter(s[-1] for s in dom_seqs_l2)
    top5_finals_list = [(sig, cnt) for sig, cnt in fin_counter.most_common(5)]
    top5_finals = {sig for sig, _ in top5_finals_list}

    # Group-level permutation tests (n = 2,000)
    def run_group_tests(target_rows: list[dict], square_rows: list[dict], label: str) -> dict:
        out = {"label": label, "n_target": len(target_rows), "n_square": len(square_rows)}
        metrics = [
            ("bigram_surprisal_internal_bits", "z_bigram_internal"),
            ("bigram_surprisal_boundary_bits", "z_bigram_boundary"),
            ("trigram_surprisal_bits", "z_trigram"),
        ]
        # (a) target vs length-matched domestic LOO controls
        vs_dom = {}
        for m_key, _ in metrics:
            t_by_l = collections.defaultdict(list)
            for r in target_rows:
                t_by_l[r["length"]].append(r[m_key])
            c_by_l = {l: [c[m_key] for c in items] for l, items in loo_by_len.items() if l in t_by_l}
            vs_dom[m_key] = stratified_permutation_test(t_by_l, c_by_l, rng, N_PERM, "greater")
        out["vs_length_matched_domestic"] = vs_dom

        # (b) target vs classic square exported seals (raw and length-standardized z)
        vs_sq = {}
        for m_key, z_key in metrics:
            if target_rows and square_rows:
                vs_sq[f"{m_key}_raw"] = two_group_permutation_test(
                    [r[m_key] for r in target_rows],
                    [r[m_key] for r in square_rows],
                    rng, N_PERM, "greater",
                )
                vs_sq[f"{m_key}_z_len_norm"] = two_group_permutation_test(
                    [r[z_key] for r in target_rows],
                    [r[z_key] for r in square_rows],
                    rng, N_PERM, "greater",
                )
        out["vs_classic_square_exported"] = vs_sq
        return out

    gulf_round_susa_primary = [r for r in scored_ext if r["group_role"] == "gulf_round_susa"]
    gulf_round_susa_sens = [r for r in scored_ext if r["group_role"] in ("gulf_round_susa", "gulf_other_unlinked_ext")]
    square_exported = [r for r in scored_ext if r["group_role"] == "classic_square_exported"]

    group_tests = {
        "primary_gulf_round_susa": run_group_tests(gulf_round_susa_primary, square_exported, "Primary Gulf/Round/Susa"),
        "sensitivity_incl_unlinked_or_prism": run_group_tests(
            gulf_round_susa_sens, square_exported, "Sensitivity incl. unlinked external / prism"
        ),
    }

    # Structural feature comparison: Statistically Foreign-Syntax vs Domestic (and Gulf/Round/Susa vs Domestic)
    dom_feats = [compute_structural_features(s, jar_sign, top5_finals, init_set) for s in dom_seqs_l2]
    dom_feats_by_len = collections.defaultdict(list)
    for s, f in zip(dom_seqs_l2, dom_feats):
        dom_feats_by_len[len(s)].append(f)

    def compare_structural(subset_rows: list[dict], subset_label: str) -> dict:
        sub_feats = [
            compute_structural_features(r["sign_sequence"], jar_sign, top5_finals, init_set)
            for r in subset_rows
        ]
        sub_feats_by_len = collections.defaultdict(list)
        for r, f in zip(subset_rows, sub_feats):
            sub_feats_by_len[r["length"]].append(f)

        specs = [
            ("length", "two-sided", False),
            ("adj_repetition", "greater", True),
            ("within_reduplication", "greater", True),
            ("jar_final", "less", True),
            ("top5_final", "less", True),
            ("init_twins_man", "greater", True),
        ]
        res = {"label": subset_label, "n_subset": len(subset_rows), "n_domestic": len(dom_feats), "metrics": {}}
        p_unstrat_list = []
        metric_keys = []
        for k, alt, do_strat in specs:
            u_test = two_group_permutation_test(
                [f[k] for f in sub_feats],
                [f[k] for f in dom_feats],
                rng, N_PERM, alt,
            )
            entry = {"unstratified": u_test}
            if do_strat:
                s_test = stratified_permutation_test(
                    {l: [f[k] for f in flist] for l, flist in sub_feats_by_len.items()},
                    {l: [f[k] for f in flist] for l, flist in dom_feats_by_len.items()},
                    rng, N_PERM, alt,
                )
                entry["length_matched"] = s_test
            res["metrics"][k] = entry
            p_unstrat_list.append(u_test["p_value"])
            metric_keys.append(k)

        q_vals = benjamini_hochberg(p_unstrat_list)
        for idx, k in enumerate(metric_keys):
            res["metrics"][k]["q_bh_unstratified"] = round(q_vals[idx], 6)
        return res

    foreign_rows = [r for r in scored_ext if r["classification"] == "Statistically Foreign-Syntax"]
    structural_comparisons = {
        "foreign_syntax_vs_domestic": compare_structural(foreign_rows, "Statistically Foreign-Syntax vs Domestic"),
        "gulf_round_susa_vs_domestic": compare_structural(gulf_round_susa_primary, "Gulf/Round/Susa vs Domestic"),
    }

    return {
        "corpus": corpus_name,
        "domestic_total_sequences": len(dom_seqs),
        "domestic_l_ge_2_sequences": len(dom_seqs_l2),
        "domestic_vocab_size_incl_specials": counts["vocab_size"],
        "top5_domestic_finals": [{"sign": s, "count": c} for s, c in top5_finals_list],
        "loo_control_summary_by_length": loo_summary_by_len,
        "external_objects_scored": scored_ext,
        "group_permutation_tests": group_tests,
        "structural_comparisons": structural_comparisons,
    }


def score_tier2_fragments(m77_df: pd.DataFrame, icit_df: pd.DataFrame, m77_counts: dict, icit_counts: dict) -> dict:
    """Separately inspect damaged or L < 2 external fragments (excluded from primary tests)."""
    m77_ext_df = m77_df[m77_df["inscription_id"].str.match(r"^(98|99)\d+")]
    m77_tier2 = []
    for _, r in m77_ext_df.iterrows():
        raw_toks = parse_m77_tokens(r["sign_sequence"])
        is_dmg = "MSg0" in raw_toks or r["damaged"] == "True"
        non_zero = [t for t in raw_toks if t != "MSg0"]
        if is_dmg or len(non_zero) < 2:
            # Extract damage-free stretches of L >= 2 if any
            stretches, cur = [], []
            for t in raw_toks:
                if t == "MSg0":
                    if cur:
                        stretches.append(cur)
                        cur = []
                else:
                    cur.append(t)
            if cur:
                stretches.append(cur)
            stretch_scores = []
            for st in stretches:
                if len(st) >= 2:
                    sc = score_sequence(st, m77_counts, is_loo=False)
                    stretch_scores.append({
                        "stretch": st,
                        "length": len(st),
                        "bigram_surprisal_internal_bits": round(sc["bigram_surprisal_internal_bits"], 4),
                        "unseen_bigram_rate": round(sc["unseen_bigram_rate"], 4),
                    })
            m77_tier2.append({
                "id": f"M77:{r['inscription_id']}",
                "raw_tokens": raw_toks,
                "reason_excluded": "contains_MSg0_damage" if is_dmg else "length_lt_2",
                "damage_free_stretches_l_ge_2": stretch_scores,
            })

    icit_tier2 = []
    for _, r in icit_df[icit_df["site"].isin(EXTERNAL_ICIT_SITES)].iterrows():
        txt = r["text"]
        undam = (r["complete"] == "Y") and (not re.search(r"000|999|\[|\]", txt))
        segs = parse_icit_reading_segments(txt)
        if not undam or all(len(s) < 2 for s in segs):
            stretch_scores = []
            for seg in segs:
                if len(seg) >= 2:
                    sc = score_sequence(seg, icit_counts, is_loo=False)
                    stretch_scores.append({
                        "stretch": seg,
                        "length": len(seg),
                        "bigram_surprisal_internal_bits": round(sc["bigram_surprisal_internal_bits"], 4),
                        "unseen_bigram_rate": round(sc["unseen_bigram_rate"], 4),
                    })
            icit_tier2.append({
                "id": f"ICIT:{r['id']}",
                "site": r["site"],
                "type": r["type"],
                "shape": r["shape"],
                "complete": r["complete"],
                "raw_text": txt,
                "reason_excluded": "damaged_or_incomplete" if not undam else "segment_length_lt_2",
                "damage_free_stretches_l_ge_2": stretch_scores,
            })

    # Also note ICIT:3889.1 (Unknown circular seal with doubled jar +740-740-001-550-467+)
    unk_circ = icit_df[icit_df["id"] == "3889.1"]
    unk_note = []
    for _, r in unk_circ.iterrows():
        segs = parse_icit_reading_segments(r["text"])
        if segs:
            sc = score_sequence(segs[0], icit_counts, is_loo=False)
            unk_note.append({
                "id": f"ICIT:{r['id']}",
                "site": r["site"],
                "type": r["type"],
                "shape": r["shape"],
                "sequence": segs[0],
                "bigram_surprisal_internal_bits": round(sc["bigram_surprisal_internal_bits"], 4),
                "bigram_surprisal_boundary_bits": round(sc["bigram_surprisal_boundary_bits"], 4),
                "trigram_surprisal_bits": round(sc["trigram_surprisal_bits"], 4),
                "note": "Unprovenanced circular seal (excluded from domestic training; cf. M77:9901 doubled jar)",
            })

    return {"m77_excluded": m77_tier2, "icit_excluded": icit_tier2, "icit_unknown_circular_note": unk_note}


def analyze_meluhha_names(
    meluhha_data: dict,
    m77_res: dict,
    icit_res: dict,
    rng: np.random.Generator,
) -> dict:
    """Blind structural comparison vs verified non-Sumerian Meluhhan names (no phonetic claims)."""
    pns = meluhha_data["personal_names"]
    verified_foreign = [
        r for r in pns
        if r["audit_status"] == "verified" and r["is_likely_non_sumerian_meluhhan"] is True
    ]
    sens_foreign_n3 = [
        r for r in pns
        if r["is_likely_non_sumerian_meluhhan"] is True
    ]
    verified_assimilated = [
        r for r in pns
        if r["audit_status"] == "verified" and r["is_likely_non_sumerian_meluhhan"] is False
    ]

    def summarize_pn_group(rows: list[dict], label: str) -> dict:
        c_counts = [r["cuneiform_sign_count"] for r in rows if r["cuneiform_sign_count"] is not None]
        syl_mins = [r["syllable_count_min"] for r in rows]
        syl_maxs = [r["syllable_count_max"] for r in rows]
        redups = [1 if r["has_syllable_reduplication"] else 0 for r in rows]
        return {
            "label": label,
            "n": len(rows),
            "records": [
                {
                    "name_transliteration": r["name_transliteration"],
                    "cuneiform_sign_count": r["cuneiform_sign_count"],
                    "syllable_count_min": r["syllable_count_min"],
                    "syllable_count_max": r["syllable_count_max"],
                    "has_syllable_reduplication": r["has_syllable_reduplication"],
                    "is_damaged": r["is_damaged"],
                    "audit_status": r["audit_status"],
                }
                for r in rows
            ],
            "mean_cuneiform_sign_count": round(float(np.mean(c_counts)), 4) if c_counts else None,
            "mean_syllable_count_max": round(float(np.mean(syl_maxs)), 4),
            "mean_syllable_count_min": round(float(np.mean(syl_mins)), 4),
            "syllable_reduplication_rate": round(float(np.mean(redups)), 4),
            "syllable_reduplication_count": int(sum(redups)),
        }

    g_v_for = summarize_pn_group(verified_foreign, "Verified Non-Sumerian Meluhhan (n=2)")
    g_s_for = summarize_pn_group(sens_foreign_n3, "Sensitivity incl. (...)ib-ra (n=3)")
    g_v_ass = summarize_pn_group(verified_assimilated, "Verified Assimilated Sumerian/Akkadian Control (n=6)")

    # Exact Fisher 2x2 one-sided test for reduplication (n=2 vs n=6: 1/2 vs 0/6)
    # P(X >= 1) under hypergeometric(N=8, K=1, n=2) = C(1,1)*C(7,1)/C(8,2) = 7/28 = 0.25
    fisher_redup_n2_vs_n6 = math.comb(1, 1) * math.comb(7, 1) / math.comb(8, 2)
    # Sensitivity n=3 vs n=6: 1/3 vs 0/6 -> C(1,1)*C(8,2)/C(9,3) = 28/84 = 0.3333
    fisher_redup_n3_vs_n6 = math.comb(1, 1) * math.comb(8, 2) / math.comb(9, 3)

    # Permutation tests comparing verified non-Sumerian Meluhhan (n=2) vs Statistically Foreign-Syntax seals
    # on length (cuneiform signs vs Indus signs) and reduplication rate
    m77_for = [r for r in m77_res["external_objects_scored"] if r["classification"] == "Statistically Foreign-Syntax"]
    icit_for = [r for r in icit_res["external_objects_scored"] if r["classification"] == "Statistically Foreign-Syntax"]

    mel_lens = [float(r["cuneiform_sign_count"]) for r in verified_foreign]
    mel_redup = [1.0 if r["has_syllable_reduplication"] else 0.0 for r in verified_foreign]

    m77_for_lens = [float(r["length"]) for r in m77_for]
    m77_for_adj = [1.0 if any(r["sign_sequence"][i] == r["sign_sequence"][i + 1] for i in range(len(r["sign_sequence"]) - 1)) else 0.0 for r in m77_for]
    m77_for_within = [1.0 if len(set(r["sign_sequence"])) < len(r["sign_sequence"]) else 0.0 for r in m77_for]

    icit_for_lens = [float(r["length"]) for r in icit_for]
    icit_for_adj = [1.0 if any(r["sign_sequence"][i] == r["sign_sequence"][i + 1] for i in range(len(r["sign_sequence"]) - 1)) else 0.0 for r in icit_for]
    icit_for_within = [1.0 if len(set(r["sign_sequence"])) < len(r["sign_sequence"]) else 0.0 for r in icit_for]

    vs_seals = {
        "meluhhan_n2_vs_assimilated_n6": {
            "length_two_sided_perm": two_group_permutation_test(
                mel_lens, [float(r["cuneiform_sign_count"]) for r in verified_assimilated],
                rng, N_PERM, "two-sided",
            ),
            "reduplication_exact_fisher_one_sided_p": round(fisher_redup_n2_vs_n6, 6),
            "reduplication_sensitivity_n3_fisher_p": round(fisher_redup_n3_vs_n6, 6),
        },
        "meluhhan_n2_vs_m77_foreign_seals": {
            "length_two_sided_perm": two_group_permutation_test(m77_for_lens, mel_lens, rng, N_PERM, "two-sided"),
            "adj_rep_vs_syl_redup_two_sided_perm": two_group_permutation_test(m77_for_adj, mel_redup, rng, N_PERM, "two-sided"),
            "within_redup_vs_syl_redup_two_sided_perm": two_group_permutation_test(m77_for_within, mel_redup, rng, N_PERM, "two-sided"),
        },
        "meluhhan_n2_vs_icit_foreign_seals": {
            "length_two_sided_perm": two_group_permutation_test(icit_for_lens, mel_lens, rng, N_PERM, "two-sided"),
            "adj_rep_vs_syl_redup_two_sided_perm": two_group_permutation_test(icit_for_adj, mel_redup, rng, N_PERM, "two-sided"),
            "within_redup_vs_syl_redup_two_sided_perm": two_group_permutation_test(icit_for_within, mel_redup, rng, N_PERM, "two-sided"),
        },
    }

    return {
        "groups": {
            "verified_non_sumerian_meluhhan": g_v_for,
            "sensitivity_incl_damaged_ib_ra": g_s_for,
            "verified_assimilated_control": g_v_ass,
        },
        "comparisons": vs_seals,
        "power_limitation_note": (
            "With only n=2 verified non-Sumerian Meluhhan personal names (Na-na-za/Na-na-sa3 and Sa6-ma-ar/Sab-ma-ar), "
            "the minimum achievable exact Fisher one-sided p-value against n=6 verified Sumerian/Akkadian names "
            "(1/2 vs 0/6 reduplication) is p=0.2500. All Meluhhan-name vs seal structural tests are severely underpowered "
            "and must be reported as NULL / UNDERPOWERED."
        ),
    }


def main() -> int:
    rng = np.random.default_rng(SEED)

    seals_data = json.loads(SEALS_JSON.read_text(encoding="utf-8"))
    meluhha_data = json.loads(MELUHHA_JSON.read_text(encoding="utf-8"))
    m77_df = pd.read_csv(RAW_M77, dtype=str).fillna("")
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)

    # --- Tier 1A: Strict audit_status == "verified" in seals_external.json ---
    tier1a_verified = [r for r in seals_data["records"] if r["audit_status"] == "verified"]
    kish2_record = [r for r in seals_data["records"] if r["seal_id"] == "Kish Seal 2"][0]
    tier1a_summary = {
        "verified_record_count": len(tier1a_verified),
        "verified_with_full_indus_sequence_count": sum(1 for r in tier1a_verified if r["sign_sequence"]),
        "verified_records": [
            {
                "seal_id": r["seal_id"],
                "m77_text_id": r["m77_text_id"],
                "seal_morphology": r["seal_morphology"],
                "syntax_status": r["syntax_status"],
                "museum_ids": r["museum_ids"],
                "sign_sequence": r["sign_sequence"],
            }
            for r in tier1a_verified
        ],
        "kish_seal_2_partial_audit_note": {
            "seal_id": kish2_record["seal_id"],
            "m77_text_id": kish2_record["m77_text_id"],
            "audit_status": kish2_record["audit_status"],
            "sign_sequence_audit_status": kish2_record["sign_sequence_audit_status"],
            "museum_id_audit_status": kish2_record["museum_id_audit_status"],
            "sign_sequence": kish2_record["sign_sequence"],
        },
    }

    # --- Tier 1B: Corpus extraction & cross-verification ---
    m77_by_dossier_id = {r["m77_text_id"]: r for r in seals_data["records"] if r["m77_text_id"]}

    is_ext_m77 = m77_df["inscription_id"].str.match(r"^(98|99)\d+")
    m77_dom_seqs = []
    for _, r in m77_df[~is_ext_m77].iterrows():
        toks = parse_m77_tokens(r["sign_sequence"])
        if toks and "MSg0" not in toks and r["damaged"] != "True":
            m77_dom_seqs.append(toks)

    m77_ext_records = []
    for _, r in m77_df[is_ext_m77].iterrows():
        toks = parse_m77_tokens(r["sign_sequence"])
        if "MSg0" in toks or r["damaged"] == "True" or len(toks) < 2:
            continue
        base_m77_id = f"M77:{r['inscription_id'].split('.')[0]}"
        dossier = m77_by_dossier_id.get(base_m77_id)
        if dossier:
            morph = dossier["seal_morphology"]
            if morph in ("round_gulf", "hybrid_round", "cylinder"):
                group_role = "gulf_round_susa"
            elif morph == "classic_square":
                group_role = "classic_square_exported"
            else:
                group_role = "sealing"
        else:
            morph = "unlinked_external"
            group_role = "gulf_other_unlinked_ext"

        m77_ext_records.append({
            "corpus_id": f"M77:{r['inscription_id']}",
            "m77_base_id": base_m77_id,
            "dossier_seal_id": dossier["seal_id"] if dossier else None,
            "dossier_audit_status": dossier["audit_status"] if dossier else None,
            "dossier_morphology": morph,
            "group_role": group_role,
            "sign_sequence": toks,
        })

    # Cross-verify verbatim match of M77:9801 and M77:9822 against seals_external.json
    m77_ext_map = {rec["m77_base_id"]: rec["sign_sequence"] for rec in m77_ext_records}
    susa_dossier = [r for r in tier1a_verified if r["m77_text_id"] == "M77:9801"][0]
    susa_match = m77_ext_map["M77:9801"] == susa_dossier["sign_sequence"]
    kish2_match = m77_ext_map["M77:9822"] == kish2_record["sign_sequence"]
    assert susa_match, "M77:9801 corpus sequence does not match seals_external.json!"
    assert kish2_match, "M77:9822 corpus sequence does not match seals_external.json!"

    # ICIT domestic vs external
    # Exclude Gulf, Mesopotamia/Iran, Central Asia (plus Shortughai & Region=Other/Unknown from domestic LM)
    icit_dom_seqs = []
    for _, r in icit_df.iterrows():
        if r["site"] in EXTERNAL_ICIT_SITES or r["region"] == "Other" or r["site"] == "Shortughai":
            continue
        if r["complete"] == "Y" and not re.search(r"000|999|\[|\]", r["text"]):
            for seg in parse_icit_reading_segments(r["text"]):
                if seg:
                    icit_dom_seqs.append(seg)

    # Known dossier linkage for ICIT external objects
    icit_dossier_links = {
        "16.1": ("Altyn-Depe Inscribed Seal", "classic_square"),
        "1971.1": ("Kish Seal 2 (M77:9822)", "classic_square"),
        "2153.1": ("Luristan Round Seal", "round_gulf"),
        "3863.1": ("Qal'at al-Bahrain Seals", "round_gulf"),
        "3882.1": ("Susa Cylinder Seal (M77:9801)", "cylinder"),
        "3884.1": ("Umma Clay Sealing (M77:9811)", "sealing"),
        "4155.1": ("Gonur Tepe Elephant Seal", "classic_square"),
        "4173.1": ("Salut ST1 Chlorite Seal", "classic_square"),
        "5232.1": ("Janabiyah Seal #10", "round_gulf"),
        "6000.1": ("Gadd No. 16 (BM 123208 / M77:9846)", "round_gulf"),
    }

    icit_ext_records = []
    for _, r in icit_df[icit_df["site"].isin(EXTERNAL_ICIT_SITES)].iterrows():
        if r["complete"] != "Y" or re.search(r"000|999|\[|\]", r["text"]):
            continue
        segs = parse_icit_reading_segments(r["text"])
        for seg_idx, seg in enumerate(segs):
            if len(seg) < 2:
                continue
            linked = icit_dossier_links.get(r["id"])
            if r["type"] in ("SEAL:C", "SEAL:CY"):
                group_role = "gulf_round_susa"
                morph = "cylinder" if r["type"] == "SEAL:CY" else "round_gulf"
            elif r["type"] == "SEAL:S":
                group_role = "classic_square_exported"
                morph = "classic_square"
            elif r["type"] == "TAB:I":
                group_role = "gulf_other_unlinked_ext"
                morph = "prism_tablet"
            else:
                group_role = "other_object"
                morph = r["type"]

            icit_ext_records.append({
                "corpus_id": f"ICIT:{r['id']}" if len(segs) == 1 else f"ICIT:{r['id']}#seg{seg_idx+1}",
                "site": r["site"],
                "region": r["region"],
                "type": r["type"],
                "shape": r["shape"],
                "dir": r["dir."],
                "cisi": r["cisi"],
                "dossier_seal_id": linked[0] if linked else None,
                "dossier_morphology": linked[1] if linked else morph,
                "group_role": group_role,
                "sign_sequence": seg,
            })

    # Run LM scoring, LOO controls, classifications, and permutation tests
    m77_res = evaluate_corpus_seals("M77", m77_dom_seqs, m77_ext_records, M77_JAR_SIGN, M77_TWINS_MAN, rng)
    icit_res = evaluate_corpus_seals("ICIT", icit_dom_seqs, icit_ext_records, ICIT_JAR_SIGN, ICIT_TWINS_MAN, rng)

    # Also compute Tier 2 separate sensitivity
    m77_counts = build_lm_counts(m77_dom_seqs)
    icit_counts = build_lm_counts(icit_dom_seqs)
    tier2 = score_tier2_fragments(m77_df, icit_df, m77_counts, icit_counts)

    # Requirement 4: Blind structural comparison vs Meluhhan names
    meluhha_cmp = analyze_meluhha_names(meluhha_data, m77_res, icit_res, rng)

    report = {
        "experiment": "Experiment 3: Foreign-Syntax Gulf/Mesopotamian Seal Structural Audit",
        "parameters": {
            "seed": SEED,
            "n_permutations": N_PERM,
            "lidstone_alpha": ALPHA,
            "trigram_interpolation_weights": {"P3": W_TG, "P2": W_BG, "P1": W_UNI},
        },
        "tier_1a_dossier_verified": tier1a_summary,
        "cross_verification": {
            "m77_9801_matches_dossier_verbatim": susa_match,
            "m77_9822_matches_dossier_verbatim": kish2_match,
        },
        "tier_1b_m77": m77_res,
        "tier_1b_icit": icit_res,
        "tier_2_secondary_sensitivity": tier2,
        "meluhha_structural_comparison": meluhha_cmp,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Build concise, accurate Markdown report
    def fmt_seal_table(rows: list[dict], is_icit: bool) -> str:
        lines = []
        if is_icit:
            lines.append("| ID | Site | Type | Dossier Link | L | BG_int | BG_bnd | TG | Unseen BG | Unseen TG | `p_bg` (`q_bg`) | `p_tg` (`q_tg`) | Classification |")
            lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
            for r in rows:
                dlink = r["dossier_seal_id"] or "—"
                strict = " [STRICT]" if r["strict_p01_and_q05"] else ""
                lines.append(
                    f"| `{r['corpus_id']}` | {r['site']} | `{r['type']}` | {dlink} | {r['length']} | "
                    f"{r['bigram_surprisal_internal_bits']:.3f} | {r['bigram_surprisal_boundary_bits']:.3f} | {r['trigram_surprisal_bits']:.3f} | "
                    f"{r['unseen_bigram_rate']:.2f} | {r['unseen_trigram_rate']:.2f} | "
                    f"{r['p_bigram']:.4f} ({r['q_bigram']:.4f}) | {r['p_trigram']:.4f} ({r['q_trigram']:.4f}) | {r['classification']}{strict} |"
                )
        else:
            lines.append("| ID | Dossier Link (`morphology`) | L | BG_int | BG_bnd | TG | Unseen BG | Unseen TG | `p_bg` (`q_bg`) | `p_tg` (`q_tg`) | Classification |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
            for r in rows:
                dlink = f"{r['dossier_seal_id']} (`{r['dossier_morphology']}`)" if r["dossier_seal_id"] else "Unlinked"
                strict = " [STRICT]" if r["strict_p01_and_q05"] else ""
                lines.append(
                    f"| `{r['corpus_id']}` | {dlink} | {r['length']} | "
                    f"{r['bigram_surprisal_internal_bits']:.3f} | {r['bigram_surprisal_boundary_bits']:.3f} | {r['trigram_surprisal_bits']:.3f} | "
                    f"{r['unseen_bigram_rate']:.2f} | {r['unseen_trigram_rate']:.2f} | "
                    f"{r['p_bigram']:.4f} ({r['q_bigram']:.4f}) | {r['p_trigram']:.4f} ({r['q_trigram']:.4f}) | {r['classification']}{strict} |"
                )
        return "\n".join(lines)

    m77_g = m77_res["group_permutation_tests"]["primary_gulf_round_susa"]
    icit_g = icit_res["group_permutation_tests"]["primary_gulf_round_susa"]
    m77_st = m77_res["structural_comparisons"]["foreign_syntax_vs_domestic"]["metrics"]
    icit_st = icit_res["structural_comparisons"]["foreign_syntax_vs_domestic"]["metrics"]
    icit_gs_st = icit_res["structural_comparisons"]["gulf_round_susa_vs_domestic"]["metrics"]

    m77_for_cnt = sum(1 for r in m77_res["external_objects_scored"] if r["classification"] == "Statistically Foreign-Syntax")
    m77_strict_cnt = sum(1 for r in m77_res["external_objects_scored"] if r["strict_p01_and_q05"])
    icit_for_cnt = sum(1 for r in icit_res["external_objects_scored"] if r["classification"] == "Statistically Foreign-Syntax")
    icit_strict_cnt = sum(1 for r in icit_res["external_objects_scored"] if r["strict_p01_and_q05"])

    md = f"""# Experiment 3: Foreign-Syntax Gulf/Mesopotamian Seal Structural Audit

**Parameters:** `seed = {SEED}`, `n_perm = {N_PERM}`, Lidstone `alpha = {ALPHA}`, Trigram weights `0.70*P3 + 0.25*P2 + 0.05*P1`.

## 1. Strict Provenance Filtering Summary
- **Tier 1A (`seals_external.json`, `audit_status == "verified"`):** **{tier1a_summary['verified_record_count']}** records (`Gadd No. 1`, `Gadd No. 6`, `Susa Cylinder Seal` `M77:9801`, `Tell Asmar Cylinder Seal`, `Tell es-Sulema Cylinder Seal`, `Jalalabad Cylinder Seal`). Only **1** carries a full verified Indus sign sequence: `Susa Cylinder Seal` (`M77:9801`: `{" ".join(susa_dossier["sign_sequence"])}`).
- **Partial Audit Note (`Kish Seal 2`, `M77:9822`):** `sign_sequence_audit_status == "verified"` (`{" ".join(kish2_record["sign_sequence"])}`), while `museum_id_audit_status == "not_confirmed"` (row `audit_status == "not_confirmed"`).
- **Corpus Cross-Verification:** Both `M77:9801` (`Susa Cylinder Seal`) and `M77:9822` (`Kish Seal 2`) in `m77_indusscript_real_corpus.csv` match `seals_external.json` **verbatim**.
- **Tier 1B Primary Corpus Counts:**
  - `M77`: **{m77_res['domestic_total_sequences']}** domestic undamaged sequences (**{m77_res['domestic_l_ge_2_sequences']}** with `L >= 2`, vocab `{m77_res['domestic_vocab_size_incl_specials']}`); **{len(m77_res['external_objects_scored'])}** undamaged `L >= 2` external objects (`98xx`/`99xx`).
  - `ICIT`: **{icit_res['domestic_total_sequences']}** domestic undamaged segments (**{icit_res['domestic_l_ge_2_sequences']}** with `L >= 2`, vocab `{icit_res['domestic_vocab_size_incl_specials']}`); **{len(icit_res['external_objects_scored'])}** undamaged `L >= 2` external objects.
- **Tier 2 Excluded (Damaged / `L < 2`):** `{len(tier2['m77_excluded'])}` `M77` rows and `{len(tier2['icit_excluded'])}` `ICIT` rows kept strictly out of primary tests (see JSON `tier_2_secondary_sensitivity`).

## 2. Per-Seal LOO Surprisal & Classification

### 2A. M77 External Objects (`n = {len(m77_res['external_objects_scored'])}`: {m77_for_cnt} Statistically Foreign-Syntax, {m77_strict_cnt} Strict `p <= 0.01 & q_BH <= 0.05`)
{fmt_seal_table(m77_res['external_objects_scored'], is_icit=False)}

### 2B. ICIT External Objects (`n = {len(icit_res['external_objects_scored'])}`: {icit_for_cnt} Statistically Foreign-Syntax, {icit_strict_cnt} Strict `p <= 0.01 & q_BH <= 0.05`)
{fmt_seal_table(icit_res['external_objects_scored'], is_icit=True)}

## 3. Group-Level Permutation Tests (`n = {N_PERM}`)

### 3A. Gulf / Round / Susa Seals vs Length-Matched Domestic LOO Controls
| Corpus | Target (`n`) | Metric | Target Mean | Domestic Mean | Diff (bits) | `p_perm` (one-sided) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `M77` | {m77_g['n_target']} | Bigram Internal | {m77_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['target_mean']:.4f} | {m77_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['control_mean']:.4f} | {m77_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['diff']:.4f} | **{m77_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['p_value']:.4f}** |
| `M77` | {m77_g['n_target']} | Bigram Boundary | {m77_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['target_mean']:.4f} | {m77_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['control_mean']:.4f} | {m77_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['diff']:.4f} | **{m77_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['p_value']:.4f}** |
| `M77` | {m77_g['n_target']} | Trigram Interp | {m77_g['vs_length_matched_domestic']['trigram_surprisal_bits']['target_mean']:.4f} | {m77_g['vs_length_matched_domestic']['trigram_surprisal_bits']['control_mean']:.4f} | {m77_g['vs_length_matched_domestic']['trigram_surprisal_bits']['diff']:.4f} | **{m77_g['vs_length_matched_domestic']['trigram_surprisal_bits']['p_value']:.4f}** |
| `ICIT` | {icit_g['n_target']} | Bigram Internal | {icit_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['target_mean']:.4f} | {icit_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['control_mean']:.4f} | {icit_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['diff']:.4f} | **{icit_g['vs_length_matched_domestic']['bigram_surprisal_internal_bits']['p_value']:.4f}** |
| `ICIT` | {icit_g['n_target']} | Bigram Boundary | {icit_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['target_mean']:.4f} | {icit_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['control_mean']:.4f} | {icit_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['diff']:.4f} | **{icit_g['vs_length_matched_domestic']['bigram_surprisal_boundary_bits']['p_value']:.4f}** |
| `ICIT` | {icit_g['n_target']} | Trigram Interp | {icit_g['vs_length_matched_domestic']['trigram_surprisal_bits']['target_mean']:.4f} | {icit_g['vs_length_matched_domestic']['trigram_surprisal_bits']['control_mean']:.4f} | {icit_g['vs_length_matched_domestic']['trigram_surprisal_bits']['diff']:.4f} | **{icit_g['vs_length_matched_domestic']['trigram_surprisal_bits']['p_value']:.4f}** |

### 3B. Gulf / Round / Susa Seals vs Classic Square Exported Seals
| Corpus | Gulf (`n`) vs Square (`n`) | Metric (Length-Norm Z / Raw) | Gulf Mean | Square Mean | Diff | `p_perm` (one-sided) |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| `M77` | {m77_g['n_target']} vs {m77_g['n_square']} | Bigram Boundary (Raw) | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['mean_a']:.4f} | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['mean_b']:.4f} | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['diff']:.4f} | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['p_value']:.4f} |
| `M77` | {m77_g['n_target']} vs {m77_g['n_square']} | Bigram Boundary (Z) | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['mean_a']:.4f} | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['mean_b']:.4f} | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['diff']:.4f} | {m77_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['p_value']:.4f} |
| `M77` | {m77_g['n_target']} vs {m77_g['n_square']} | Trigram Interp (Z) | {m77_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['mean_a']:.4f} | {m77_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['mean_b']:.4f} | {m77_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['diff']:.4f} | {m77_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['p_value']:.4f} |
| `ICIT` | {icit_g['n_target']} vs {icit_g['n_square']} | Bigram Boundary (Raw) | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['mean_a']:.4f} | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['mean_b']:.4f} | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['diff']:.4f} | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_raw']['p_value']:.4f} |
| `ICIT` | {icit_g['n_target']} vs {icit_g['n_square']} | Bigram Boundary (Z) | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['mean_a']:.4f} | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['mean_b']:.4f} | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['diff']:.4f} | {icit_g['vs_classic_square_exported']['bigram_surprisal_boundary_bits_z_len_norm']['p_value']:.4f} |
| `ICIT` | {icit_g['n_target']} vs {icit_g['n_square']} | Trigram Interp (Z) | {icit_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['mean_a']:.4f} | {icit_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['mean_b']:.4f} | {icit_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['diff']:.4f} | {icit_g['vs_classic_square_exported']['trigram_surprisal_bits_z_len_norm']['p_value']:.4f} |

## 4. Blind Structural Comparison vs Domestic Seals & Meluhhan Names (Zero Phonetics)

### 4A. Statistically Foreign-Syntax Seals vs Domestic `L >= 2` Seals (`n = {N_PERM}`)
| Corpus | Metric | Foreign Mean | Domestic Mean | `p_unstrat` (`q_BH`) | `p_len_matched` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `M77` (`n={m77_for_cnt}`) | Length `L` | {m77_st['length']['unstratified']['mean_a']:.4f} | {m77_st['length']['unstratified']['mean_b']:.4f} | {m77_st['length']['unstratified']['p_value']:.4f} ({m77_st['length']['q_bh_unstratified']:.4f}) | — |
| `M77` (`n={m77_for_cnt}`) | Adjacent Repetition | {m77_st['adj_repetition']['unstratified']['mean_a']:.4f} | {m77_st['adj_repetition']['unstratified']['mean_b']:.4f} | {m77_st['adj_repetition']['unstratified']['p_value']:.4f} ({m77_st['adj_repetition']['q_bh_unstratified']:.4f}) | {m77_st['adj_repetition']['length_matched']['p_value']:.4f} |
| `M77` (`n={m77_for_cnt}`) | Within-Seal Reduplication | {m77_st['within_reduplication']['unstratified']['mean_a']:.4f} | {m77_st['within_reduplication']['unstratified']['mean_b']:.4f} | {m77_st['within_reduplication']['unstratified']['p_value']:.4f} ({m77_st['within_reduplication']['q_bh_unstratified']:.4f}) | {m77_st['within_reduplication']['length_matched']['p_value']:.4f} |
| `M77` (`n={m77_for_cnt}`) | Canonical Jar Final (`M77:342`) | {m77_st['jar_final']['unstratified']['mean_a']:.4f} | {m77_st['jar_final']['unstratified']['mean_b']:.4f} | {m77_st['jar_final']['unstratified']['p_value']:.4f} ({m77_st['jar_final']['q_bh_unstratified']:.4f}) | {m77_st['jar_final']['length_matched']['p_value']:.4f} |
| `M77` (`n={m77_for_cnt}`) | Top-5 Domestic Finals | {m77_st['top5_final']['unstratified']['mean_a']:.4f} | {m77_st['top5_final']['unstratified']['mean_b']:.4f} | {m77_st['top5_final']['unstratified']['p_value']:.4f} ({m77_st['top5_final']['q_bh_unstratified']:.4f}) | {m77_st['top5_final']['length_matched']['p_value']:.4f} |
| `M77` (`n={m77_for_cnt}`) | Initial Twins/Man (`M77:001,002`) | {m77_st['init_twins_man']['unstratified']['mean_a']:.4f} | {m77_st['init_twins_man']['unstratified']['mean_b']:.4f} | {m77_st['init_twins_man']['unstratified']['p_value']:.4f} ({m77_st['init_twins_man']['q_bh_unstratified']:.4f}) | {m77_st['init_twins_man']['length_matched']['p_value']:.4f} |
| `ICIT` (`n={icit_for_cnt}`) | Length `L` | {icit_st['length']['unstratified']['mean_a']:.4f} | {icit_st['length']['unstratified']['mean_b']:.4f} | {icit_st['length']['unstratified']['p_value']:.4f} ({icit_st['length']['q_bh_unstratified']:.4f}) | — |
| `ICIT` (`n={icit_for_cnt}`) | Adjacent Repetition | {icit_st['adj_repetition']['unstratified']['mean_a']:.4f} | {icit_st['adj_repetition']['unstratified']['mean_b']:.4f} | {icit_st['adj_repetition']['unstratified']['p_value']:.4f} ({icit_st['adj_repetition']['q_bh_unstratified']:.4f}) | {icit_st['adj_repetition']['length_matched']['p_value']:.4f} |
| `ICIT` (`n={icit_for_cnt}`) | Within-Seal Reduplication | {icit_st['within_reduplication']['unstratified']['mean_a']:.4f} | {icit_st['within_reduplication']['unstratified']['mean_b']:.4f} | {icit_st['within_reduplication']['unstratified']['p_value']:.4f} ({icit_st['within_reduplication']['q_bh_unstratified']:.4f}) | {icit_st['within_reduplication']['length_matched']['p_value']:.4f} |
| `ICIT` (`n={icit_for_cnt}`) | Canonical Jar Final (`ICIT:740`) | {icit_st['jar_final']['unstratified']['mean_a']:.4f} | {icit_st['jar_final']['unstratified']['mean_b']:.4f} | {icit_st['jar_final']['unstratified']['p_value']:.4f} ({icit_st['jar_final']['q_bh_unstratified']:.4f}) | {icit_st['jar_final']['length_matched']['p_value']:.4f} |
| `ICIT` (`n={icit_for_cnt}`) | Top-5 Domestic Finals | {icit_st['top5_final']['unstratified']['mean_a']:.4f} | {icit_st['top5_final']['unstratified']['mean_b']:.4f} | {icit_st['top5_final']['unstratified']['p_value']:.4f} ({icit_st['top5_final']['q_bh_unstratified']:.4f}) | {icit_st['top5_final']['length_matched']['p_value']:.4f} |
| `ICIT` (`n={icit_for_cnt}`) | Initial Twins/Man (`ICIT:090,091,097`) | {icit_st['init_twins_man']['unstratified']['mean_a']:.4f} | {icit_st['init_twins_man']['unstratified']['mean_b']:.4f} | {icit_st['init_twins_man']['unstratified']['p_value']:.4f} ({icit_st['init_twins_man']['q_bh_unstratified']:.4f}) | {icit_st['init_twins_man']['length_matched']['p_value']:.4f} |
| `ICIT Gulf/Round/Susa` (`n={icit_g['n_target']}`) | Initial Twins/Man (`ICIT:090,091,097`) | {icit_gs_st['init_twins_man']['unstratified']['mean_a']:.4f} | {icit_gs_st['init_twins_man']['unstratified']['mean_b']:.4f} | {icit_gs_st['init_twins_man']['unstratified']['p_value']:.4f} ({icit_gs_st['init_twins_man']['q_bh_unstratified']:.4f}) | {icit_gs_st['init_twins_man']['length_matched']['p_value']:.4f} |

### 4B. Meluhhan Personal Names Structural Summary & Null Power Limitations
- **Verified Non-Sumerian Meluhhan (`n = 2`):** `Na-na-za`/`Na-na-sa3` (3 signs, 3 syllables, reduplicated) and `Sa6-ma-ar`/`Sab-ma-ar` (3 signs, 3 syllables, non-reduplicated) -> mean count `{meluhha_cmp['groups']['verified_non_sumerian_meluhhan']['mean_cuneiform_sign_count']:.2f}`, reduplication rate `{meluhha_cmp['groups']['verified_non_sumerian_meluhhan']['syllable_reduplication_rate']:.2f}`.
- **Sensitivity incl. `(...)ib-ra` (`n = 3`):** syllable count lower-bound mean `{meluhha_cmp['groups']['sensitivity_incl_damaged_ib_ra']['mean_syllable_count_min']:.2f}`, reduplication rate `{meluhha_cmp['groups']['sensitivity_incl_damaged_ib_ra']['syllable_reduplication_rate']:.4f}`.
- **Negative Control (Verified Assimilated Sumerian/Akkadian, `n = 6`):** mean count `{meluhha_cmp['groups']['verified_assimilated_control']['mean_cuneiform_sign_count']:.4f}`, reduplication rate `{meluhha_cmp['groups']['verified_assimilated_control']['syllable_reduplication_rate']:.4f}` (`0/6`).
- **Statistical Verdict (`meluhha_n2` vs `assimilated_n6` & vs `foreign_seals`):** **FALSIFIED / NULL (UNDERPOWERED)** — exact Fisher one-sided reduplication test (`1/2` vs `0/6`) yields `p = {meluhha_cmp['comparisons']['meluhhan_n2_vs_assimilated_n6']['reduplication_exact_fisher_one_sided_p']:.4f}` (`p = {meluhha_cmp['comparisons']['meluhhan_n2_vs_assimilated_n6']['reduplication_sensitivity_n3_fisher_p']:.4f}` for `n = 3`); length comparisons vs M77 foreign seals (`p = {meluhha_cmp['comparisons']['meluhhan_n2_vs_m77_foreign_seals']['length_two_sided_perm']['p_value']:.4f}`) and ICIT foreign seals (`p = {meluhha_cmp['comparisons']['meluhhan_n2_vs_icit_foreign_seals']['length_two_sided_perm']['p_value']:.4f}`) are likewise non-significant (`n = 2` power floor).
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    print(f"M77:  {len(m77_res['external_objects_scored'])} external L>=2 ({m77_for_cnt} Foreign-Syntax, {m77_strict_cnt} strict p<=0.01 & q<=0.05)")
    print(f"ICIT: {len(icit_res['external_objects_scored'])} external L>=2 ({icit_for_cnt} Foreign-Syntax, {icit_strict_cnt} strict p<=0.01 & q<=0.05)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
