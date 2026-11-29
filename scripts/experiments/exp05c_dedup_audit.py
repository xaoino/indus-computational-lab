"""Step 0: Molded-Duplicate Confound Gate (Exp 5C Strict Deduplication Audit).

Mandatory Protocol (per GEMINI.md & Phase 5 Plan):
- Zero prose decipherment, zero phonetic readings, etymologies, or translations.
- Strict sign-system prefix isolation (ICIT:, HYB:, M77:, Parpola:).
- Fixed seed = 20261200, n_perm = 2,000 Monte Carlo permutations, BH-FDR (q <= 0.01).
- Dual-Level Accounting: Full Token Corpus vs. Strict Exact-Text Deduplicated Corpus
  (collapsing identical (type, site, seq) to 1 copy in ICIT/HYB, plus global (type, seq)
  sensitivity, and collapsing identical seq to 1 copy in M77).
- Stratified checks: All Intact Domestic, TAB:I+TAB:B Only, and SEAL:S Only.
- Explicit staircase & duplicate-multiplicity audit for [Stroke 1-4] -> [M77:328 / ICIT:700].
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import exp05_ventris_site_paradigms_and_strokes as exp05  # noqa: E402

SIGNLIST_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"
OUT_JSON = ROOT / "reports" / "exp05c_dedup_audit.json"
OUT_MD = ROOT / "reports" / "exp05c_dedup_audit.md"

SEED = 20261200
N_PERM = 2000
Q_FDR = 0.01


def deduplicate_icit_records(
    records: list[dict[str, Any]],
    key_mode: str = "type_site_seq",
) -> list[dict[str, Any]]:
    """Collapse exact-text duplicates deterministically, preserving first record metadata."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for rec in records:
        seq_t = tuple(rec["seq"])
        if key_mode == "type_site_seq":
            key = (rec["type"], rec["site"], seq_t)
        elif key_mode == "type_seq":
            key = (rec["type"], seq_t)
        else:
            raise ValueError(f"Unknown key_mode: {key_mode}")
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def deduplicate_seqs(seqs: list[list[str]]) -> list[list[str]]:
    """Collapse exact-text duplicates for raw sequence lists (e.g., Raw M77)."""
    seen: set[tuple[str, ...]] = set()
    out: list[list[str]] = []
    for seq in seqs:
        t = tuple(seq)
        if t in seen:
            continue
        seen.add(t)
        out.append(seq)
    return out


def summarize_5c_verdict(p5c: dict[str, Any]) -> dict[str, Any]:
    """Extract key metrics and survival status from a run_part_5c_inventory result."""
    pe = p5c["positional_and_entropy_test"]
    co = p5c["cooccurrence_test"]
    ha = co["height_assortativity"]
    ac = p5c["artifact_class_test"]

    slot_map = {r["slot"]: r for r in pe["positional_shares"]}
    ent_map = {r["metric"]: r for r in pe["neighbor_branching_entropy"]}
    cooc_map = {r["metric"]: r for r in co["group_rate_comparisons"]}

    pos_sig = (pe["p_perm_positional_g"] <= Q_FDR) and (
        slot_map["initial"]["significant_q01"] or slot_map["medial"]["significant_q01"]
    )
    hr_sig = ent_map["H(X_{t+1}|g)_incl_END"]["significant_q01"]
    adj_sig = cooc_map["adj_either_any_stroke"]["significant_q01"]
    art_sig = (ac is not None) and (ac["p_perm_g"] <= Q_FDR)

    return {
        "n_segments": p5c["n_segments"],
        "n_partial_tokens": p5c["n_partial_tokens"],
        "n_full_tokens": p5c["n_full_tokens"],
        "artifact_g": ac["g_stat"] if ac else None,
        "artifact_p_perm_g": ac["p_perm_g"] if ac else None,
        "artifact_sig_q01": art_sig if ac else None,
        "pos_g": pe["positional_contingency_g"],
        "pos_p_perm_g": pe["p_perm_positional_g"],
        "pos_sig_q01": bool(pos_sig),
        "partial_medial_share": slot_map["medial"]["partial_share"],
        "full_medial_share": slot_map["medial"]["full_share"],
        "medial_q_bh": slot_map["medial"]["q_bh"],
        "partial_initial_share": slot_map["initial"]["partial_share"],
        "full_initial_share": slot_map["initial"]["full_share"],
        "initial_q_bh": slot_map["initial"]["q_bh"],
        "adj_any_partial": cooc_map["adj_either_any_stroke"]["partial_rate"],
        "adj_any_full": cooc_map["adj_either_any_stroke"]["full_rate"],
        "adj_any_q_bh": cooc_map["adj_either_any_stroke"]["q_bh"],
        "adj_same_pair_frac": ha["adj_same_height_pair_frac"],
        "adj_same_pair_p_perm": ha["p_perm_adj_assortative_greater"],
        "h_right_partial_bits": ent_map["H(X_{t+1}|g)_incl_END"]["partial_bits"],
        "h_right_full_bits": ent_map["H(X_{t+1}|g)_incl_END"]["full_bits"],
        "h_right_q_bh": ent_map["H(X_{t+1}|g)_incl_END"]["q_bh"],
        "h_right_sig_q01": bool(hr_sig),
        "core_split_survives_q01": bool(pos_sig and hr_sig and adj_sig),
    }


def compute_staircase(
    seqs: list[list[str]],
    stroke_specs: list[tuple[int, str]],
    target_sign: str,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Audit [Full-Height Stroke 1-4] -> [target_sign] transition staircase."""
    rows = []
    counts_vec = []
    rates_vec = []

    # Prepare token-level indicators for Spearman permutation across the 4 stroke types
    tok_stroke_num: list[int] = []
    tok_followed_by_target: list[int] = []

    for stroke_n, sign_id in stroke_specs:
        total_occ = 0
        followed_target = 0
        initial_occ = 0
        right_neighbors = collections.Counter()
        for seq in seqs:
            for idx, tok in enumerate(seq):
                if tok == sign_id:
                    total_occ += 1
                    if idx == 0:
                        initial_occ += 1
                    r_tok = seq[idx + 1] if idx + 1 < len(seq) else "<END>"
                    right_neighbors[r_tok] += 1
                    is_tgt = 1 if r_tok == target_sign else 0
                    followed_target += is_tgt
                    tok_stroke_num.append(stroke_n)
                    tok_followed_by_target.append(is_tgt)
        rate = (followed_target / total_occ) if total_occ > 0 else 0.0
        rows.append({
            "stroke_count": stroke_n,
            "sign_id": sign_id,
            "total_occurrences": total_occ,
            "initial_occurrences": initial_occ,
            "initial_share": round(initial_occ / total_occ, 4) if total_occ else 0.0,
            "followed_by_target": followed_target,
            "target_rate": round(rate, 4),
            "top_right_neighbors": [
                {"token": k, "count": int(v)} for k, v in right_neighbors.most_common(5)
            ],
        })
        if total_occ > 0:
            counts_vec.append(stroke_n)
            rates_vec.append(rate)

    # Aggregate 4-point Spearman + token-level Spearman permutation (n_perm = 2000)
    if len(counts_vec) >= 3 and len(set(rates_vec)) > 1:
        rho_4pt = float(spearmanr(counts_vec, rates_vec).statistic)
        if np.isnan(rho_4pt):
            rho_4pt = 0.0
    else:
        rho_4pt = 0.0
    arr_n = np.array(tok_stroke_num, dtype=np.float64)
    arr_y = np.array(tok_followed_by_target, dtype=np.float64)
    if len(arr_n) >= 4 and np.std(arr_n) > 0 and np.std(arr_y) > 0:
        obs_r_tok = float(spearmanr(arr_n, arr_y).statistic)
        exceed = 0
        # Rank-transform once for exact fast Spearman permutation
        rx = np.argsort(np.argsort(arr_n)).astype(np.float64)
        ry = np.argsort(np.argsort(arr_y)).astype(np.float64)
        # Handle ties via scipy ranks for exact match
        from scipy.stats import rankdata
        rx = rankdata(arr_n)
        ry = rankdata(arr_y)
        rx_c = rx - rx.mean()
        ry_c = ry - ry.mean()
        denom = float(np.sqrt(np.sum(rx_c ** 2) * np.sum(ry_c ** 2)))
        obs_r_tok = float(np.sum(rx_c * ry_c) / denom) if denom > 0 else 0.0
        for _ in range(n_perm):
            ry_perm = rng.permutation(ry_c)
            r_p = float(np.sum(rx_c * ry_perm) / denom) if denom > 0 else 0.0
            if r_p >= obs_r_tok - 1e-12:
                exceed += 1
        p_perm_tok = float((1 + exceed) / (n_perm + 1))
    else:
        obs_r_tok = 0.0
        p_perm_tok = 1.0

    # Also test 4-stroke -> target vs strokes 1-3 -> target via Fisher exact
    from scipy.stats import fisher_exact
    c4 = rows[3]["followed_by_target"]
    n4 = rows[3]["total_occurrences"]
    c13 = sum(r["followed_by_target"] for r in rows[:3])
    n13 = sum(r["total_occurrences"] for r in rows[:3])
    if n4 > 0 and n13 > 0:
        or_4_vs_13, p_fisher_4_vs_13 = fisher_exact(
            [[c4, n4 - c4], [c13, n13 - c13]], alternative="greater"
        )
    else:
        or_4_vs_13, p_fisher_4_vs_13 = 1.0, 1.0

    return {
        "target_sign": target_sign,
        "steps": rows,
        "spearman_4point_rho": round(rho_4pt, 4),
        "token_level_spearman_rho": round(obs_r_tok, 4),
        "token_level_spearman_p_perm_greater": round(p_perm_tok, 6),
        "stroke4_vs_1to3_fisher_or": None if (np.isinf(or_4_vs_13) or np.isnan(or_4_vs_13)) else round(float(or_4_vs_13), 4),
        "stroke4_vs_1to3_fisher_p": float(p_fisher_4_vs_13),
    }


def extract_duplicate_multiplicity_icit(
    records: list[dict[str, Any]],
    target_sign: str,
    right_partner: str,
) -> dict[str, Any]:
    """List every unique text containing target_sign and its exact duplicate multiplicity."""
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        if target_sign in rec["seq"]:
            groups[tuple(rec["seq"])].append(rec)

    unique_rows = []
    for seq_t, recs in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        has_bigram = any(a == target_sign and b == right_partner for a, b in zip(seq_t, seq_t[1:]))
        by_type = collections.Counter(r["type"] for r in recs)
        by_site = collections.Counter(r["site"] for r in recs)
        by_type_site = collections.Counter((r["type"], r["site"]) for r in recs)
        unique_rows.append({
            "seq": list(seq_t),
            "full_copy_count": len(recs),
            "type_site_dedup_count": len(by_type_site),
            "has_target_to_partner_bigram": has_bigram,
            "artifact_types": dict(by_type),
            "sites": dict(by_site),
            "sample_ids": [r["id"] for r in recs[:6]],
        })

    total_full = sum(len(v) for v in groups.values())
    total_full_bigram = sum(r["full_copy_count"] for r in unique_rows if r["has_target_to_partner_bigram"])
    total_ts_dedup = sum(r["type_site_dedup_count"] for r in unique_rows)
    total_ts_dedup_bigram = sum(r["type_site_dedup_count"] for r in unique_rows if r["has_target_to_partner_bigram"])
    total_global_dedup = len(unique_rows)
    total_global_dedup_bigram = sum(1 for r in unique_rows if r["has_target_to_partner_bigram"])

    return {
        "sign": target_sign,
        "right_partner": right_partner,
        "full_inscriptions": total_full,
        "full_with_bigram": total_full_bigram,
        "type_site_dedup_inscriptions": total_ts_dedup,
        "type_site_dedup_with_bigram": total_ts_dedup_bigram,
        "global_unique_texts": total_global_dedup,
        "global_unique_with_bigram": total_global_dedup_bigram,
        "unique_text_details": unique_rows,
    }


def extract_duplicate_multiplicity_m77(
    seqs: list[list[str]],
    target_sign: str,
    right_partner: str,
) -> dict[str, Any]:
    """List every unique M77 text containing target_sign and its exact multiplicity."""
    counts = collections.Counter(tuple(s) for s in seqs if target_sign in s)
    unique_rows = []
    for seq_t, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        has_bigram = any(a == target_sign and b == right_partner for a, b in zip(seq_t, seq_t[1:]))
        unique_rows.append({
            "seq": list(seq_t),
            "full_copy_count": int(cnt),
            "has_target_to_partner_bigram": has_bigram,
        })
    return {
        "sign": target_sign,
        "right_partner": right_partner,
        "full_inscriptions": sum(counts.values()),
        "full_with_bigram": sum(r["full_copy_count"] for r in unique_rows if r["has_target_to_partner_bigram"]),
        "global_unique_texts": len(unique_rows),
        "global_unique_with_bigram": sum(1 for r in unique_rows if r["has_target_to_partner_bigram"]),
        "unique_text_details": unique_rows,
    }


def generate_markdown(res: dict[str, Any]) -> str:
    lines = [
        "# Step 0: Molded-Duplicate Confound Gate (`Exp 5C` Strict Deduplication Audit)",
        "",
        f"- **Generated UTC:** `{res['metadata']['generated_utc']}`",
        f"- **Seed:** `{res['metadata']['seed']}` | **Permutations:** `n = {res['metadata']['n_perm']}` | **FDR Threshold:** `q_BH <= {res['metadata']['q_fdr']}`",
        f"- **Deduplication Definition:** Strict exact-text deduplication collapses identical `(type, site, seq)` to `1` copy in `ICIT`/`HYB` (with global `(type, seq)` sensitivity reported alongside), and identical `seq` to `1` copy in `M77`.",
        "",
        "---",
        "## 1. Executive Gate Verdicts",
        "",
        "| Question | Full Corpus Result | Strict Deduplicated Result | Gate Verdict |",
        "|---|---|---|---|",
    ]
    v = res["verdicts"]
    lines.append(
        f"| **Partial (`Parpola:121-124`) vs. Full (`Parpola:144-150`) Stroke-Height Split (All Intact)** | {v['stroke_split_full_summary']} | {v['stroke_split_dedup_summary']} | **`{v['stroke_split_overall_verdict']}`** |"
    )
    lines.append(
        f"| **Within-`TAB:I/B` Stroke-Height Split** | {v['tab_ib_full_summary']} | {v['tab_ib_dedup_summary']} | **`{v['tab_ib_verdict']}`** |"
    )
    lines.append(
        f"| **Within-`SEAL:S` Stroke-Height Split** | {v['seal_s_full_summary']} | {v['seal_s_dedup_summary']} | **`{v['seal_s_verdict']}`** |"
    )
    lines.append(
        f"| **Monotonic `[Stroke 1-4] -> [M77:328 / ICIT:700]` Staircase & `M77:095 -> M77:328` (`58/60`)** | {v['staircase_full_summary']} | {v['staircase_dedup_summary']} | **`{v['staircase_verdict']}`** |"
    )
    lines.extend([
        "",
        "---",
        "## 2. Full vs. Strict Deduplicated Stroke-Height Comparison Matrix",
        "",
        "| Stratum & Inventory | Mode | `n_segs` | `n_part` / `n_full` | Art. `G` (`p`) | Pos. `G` (`p`) | Med. `P` vs `F` (`q_BH`) | Init. `P` vs `F` (`q_BH`) | Adj-Stroke `P` vs `F` (`q_BH`) | `H_right` `P` vs `F` (`q_BH`) | Survives `q<=0.01`? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in res["comparison_table"]:
        art_str = f"{row['artifact_g']:.1f} ({row['artifact_p_perm_g']:.4f})" if row["artifact_g"] is not None else "n/a"
        lines.append(
            f"| `{row['stratum']}` ({row['inventory']}) | `{row['mode']}` | {row['n_segments']} | {row['n_partial_tokens']} / {row['n_full_tokens']} | "
            f"{art_str} | {row['pos_g']:.1f} ({row['pos_p_perm_g']:.4f}) | "
            f"{row['partial_medial_share']:.3f} vs {row['full_medial_share']:.3f} ({row['medial_q_bh']:.4f}) | "
            f"{row['partial_initial_share']:.3f} vs {row['full_initial_share']:.3f} ({row['initial_q_bh']:.4f}) | "
            f"{row['adj_any_partial']:.3f} vs {row['adj_any_full']:.3f} ({row['adj_any_q_bh']:.4f}) | "
            f"{row['h_right_partial_bits']:.2f} vs {row['h_right_full_bits']:.2f} ({row['h_right_q_bh']:.4f}) | "
            f"{'YES' if row['core_split_survives_q01'] else 'NO'} |"
        )

    lines.extend([
        "",
        "---",
        "## 3. Monotonic `[Full-Height Stroke 1-4] -> [M77:328 / ICIT:700]` Staircase & `M77:095 -> M77:328` Duplicate Audit",
        "",
    ])
    for key, title in [
        ("raw_m77", "Raw M77 (`M77:086/087/089/095 -> M77:328`)"),
        ("raw_icit_all", "Raw ICIT All Intact (`ICIT:031/032/033/034 -> ICIT:700`)"),
        ("hyb_all", "Canonical Hybrid HYB All Intact (`HYB:031/032/033/034 -> HYB:700`)"),
        ("raw_icit_tab_ib", "Raw ICIT `TAB:I/B`-Only (`ICIT:031/032/033/034 -> ICIT:700`)"),
        ("raw_icit_seal_s", "Raw ICIT `SEAL:S`-Only (`ICIT:031/032/033/034 -> ICIT:700`)"),
    ]:
        sc_pair = res["staircases"][key]
        sf = sc_pair["full"]
        sd = sc_pair["dedup"]
        lines.extend([
            f"### {title}",
            f"- **Full:** 4-pt Spearman $\\rho$ = `{sf['spearman_4point_rho']}`, token-level $\\rho$ = `{sf['token_level_spearman_rho']}` (`p_perm = {sf['token_level_spearman_p_perm_greater']}`), Stroke-4 vs 1–3 Fisher `OR = {sf['stroke4_vs_1to3_fisher_or']}` (`p = {sf['stroke4_vs_1to3_fisher_p']:.6g}`).",
            f"- **Strict Dedup:** 4-pt Spearman $\\rho$ = `{sd['spearman_4point_rho']}`, token-level $\\rho$ = `{sd['token_level_spearman_rho']}` (`p_perm = {sd['token_level_spearman_p_perm_greater']}`), Stroke-4 vs 1–3 Fisher `OR = {sd['stroke4_vs_1to3_fisher_or']}` (`p = {sd['stroke4_vs_1to3_fisher_p']:.6g}`).",
            "",
            "| Stroke | Sign ID | Full `target/total` (Rate) | Full Init% | Dedup `target/total` (Rate) | Dedup Init% |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for rf, rd in zip(sf["steps"], sd["steps"]):
            lines.append(
                f"| {rf['stroke_count']} | `{rf['sign_id']}` | {rf['followed_by_target']}/{rf['total_occurrences']} ({rf['target_rate']:.3f}) | {rf['initial_share']:.3f} | "
                f"{rd['followed_by_target']}/{rd['total_occurrences']} ({rd['target_rate']:.3f}) | {rd['initial_share']:.3f} |"
            )
        lines.append("")

    # Duplicate multiplicity tables for M77:095 and ICIT:034
    m95 = res["duplicate_multiplicity"]["m77_095_to_328"]
    i34 = res["duplicate_multiplicity"]["icit_034_to_700"]
    lines.extend([
        "### Exact Duplicate Multiplicity Driving `M77:095 -> M77:328` and `ICIT:034 -> ICIT:700`",
        f"- **`M77:095 -> M77:328`:** Full = `{m95['full_with_bigram']}/{m95['full_inscriptions']}` (`{100*m95['full_with_bigram']/m95['full_inscriptions']:.1f}%`) across `{m95['global_unique_texts']}` unique text types (`{m95['global_unique_with_bigram']}/{m95['global_unique_texts']}` unique types contain `M77:095 -> M77:328`).",
        f"- **`ICIT:034 -> ICIT:700`:** Full = `{i34['full_with_bigram']}/{i34['full_inscriptions']}` (`{100*i34['full_with_bigram']/i34['full_inscriptions']:.1f}%`); `(type, site)`-dedup = `{i34['type_site_dedup_with_bigram']}/{i34['type_site_dedup_inscriptions']}`; global unique texts = `{i34['global_unique_with_bigram']}/{i34['global_unique_texts']}`.",
        "",
        "**All Unique `M77:095` Text Types:**",
        "",
        "| Unique `M77` Sequence (R->L) | Copy Count | Has `M77:095 -> M77:328`? |",
        "|---|---:|---|",
    ])
    for r in m95["unique_text_details"]:
        lines.append(f"| `{' '.join(r['seq'])}` | {r['full_copy_count']} | {'YES' if r['has_target_to_partner_bigram'] else 'NO'} |")

    lines.extend([
        "",
        "**Top Unique `ICIT:034` Text Types (ordered by duplicate copy count):**",
        "",
        "| Unique `ICIT` Sequence (R->L) | Full Copies | `(type, site)` Copies | Has `ICIT:034 -> ICIT:700`? | Artifact Types | Sites |",
        "|---|---:|---:|---|---|---|",
    ])
    for r in i34["unique_text_details"][:20]:
        lines.append(
            f"| `{' '.join(r['seq'])}` | {r['full_copy_count']} | {r['type_site_dedup_count']} | "
            f"{'YES' if r['has_target_to_partner_bigram'] else 'NO'} | `{r['artifact_types']}` | `{r['sites']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    signlist = json.loads(SIGNLIST_PATH.read_text(encoding="utf-8"))
    corpora = exp05.load_corpora(signlist)
    rng = np.random.default_rng(SEED)

    ps = signlist["protected_splits"]
    p_icit = ps["stroke_numerals_partial"]["icit"]
    f_icit = ps["stroke_numerals_full"]["icit"]
    p_hyb = ps["stroke_numerals_partial"]["hyb"]
    f_hyb = ps["stroke_numerals_full"]["hyb"]
    p_m77 = ps["stroke_numerals_partial"]["m77"]
    f_m77 = ps["stroke_numerals_full"]["m77"]

    icit_full = corpora["icit_records"]
    hyb_full = corpora["hyb_records"]
    m77_full = corpora["m77_undam_seqs"]

    icit_dedup = deduplicate_icit_records(icit_full, "type_site_seq")
    hyb_dedup = deduplicate_icit_records(hyb_full, "type_site_seq")
    icit_global_dedup = deduplicate_icit_records(icit_full, "type_seq")
    hyb_global_dedup = deduplicate_icit_records(hyb_full, "type_seq")
    m77_dedup = deduplicate_seqs(m77_full)

    # Stratified subsets
    def filter_bucket(recs: list[dict[str, Any]], buckets: set[str]) -> list[dict[str, Any]]:
        return [r for r in recs if r["type"] in buckets]

    icit_tab_full = filter_bucket(icit_full, {"TAB:I", "TAB:B"})
    icit_tab_dedup = filter_bucket(icit_dedup, {"TAB:I", "TAB:B"})
    hyb_tab_full = filter_bucket(hyb_full, {"TAB:I", "TAB:B"})
    hyb_tab_dedup = filter_bucket(hyb_dedup, {"TAB:I", "TAB:B"})

    icit_seal_full = filter_bucket(icit_full, {"SEAL:S"})
    icit_seal_dedup = filter_bucket(icit_dedup, {"SEAL:S"})
    hyb_seal_full = filter_bucket(hyb_full, {"SEAL:S"})
    hyb_seal_dedup = filter_bucket(hyb_dedup, {"SEAL:S"})

    runs: dict[str, dict[str, Any]] = {}
    configs = [
        ("all_domestic", "Raw ICIT", "full", [r["seq"] for r in icit_full], p_icit, f_icit, icit_full),
        ("all_domestic", "Raw ICIT", "dedup_type_site", [r["seq"] for r in icit_dedup], p_icit, f_icit, icit_dedup),
        ("all_domestic", "Raw ICIT", "dedup_global_type", [r["seq"] for r in icit_global_dedup], p_icit, f_icit, icit_global_dedup),
        ("all_domestic", "HYB", "full", [r["seq"] for r in hyb_full], p_hyb, f_hyb, hyb_full),
        ("all_domestic", "HYB", "dedup_type_site", [r["seq"] for r in hyb_dedup], p_hyb, f_hyb, hyb_dedup),
        ("all_domestic", "HYB", "dedup_global_type", [r["seq"] for r in hyb_global_dedup], p_hyb, f_hyb, hyb_global_dedup),
        ("all_domestic", "Raw M77", "full", m77_full, p_m77, f_m77, None),
        ("all_domestic", "Raw M77", "dedup_seq", m77_dedup, p_m77, f_m77, None),
        ("tab_ib_only", "Raw ICIT", "full", [r["seq"] for r in icit_tab_full], p_icit, f_icit, icit_tab_full),
        ("tab_ib_only", "Raw ICIT", "dedup_type_site", [r["seq"] for r in icit_tab_dedup], p_icit, f_icit, icit_tab_dedup),
        ("tab_ib_only", "HYB", "full", [r["seq"] for r in hyb_tab_full], p_hyb, f_hyb, hyb_tab_full),
        ("tab_ib_only", "HYB", "dedup_type_site", [r["seq"] for r in hyb_tab_dedup], p_hyb, f_hyb, hyb_tab_dedup),
        ("seal_s_only", "Raw ICIT", "full", [r["seq"] for r in icit_seal_full], p_icit, f_icit, None),
        ("seal_s_only", "Raw ICIT", "dedup_type_site", [r["seq"] for r in icit_seal_dedup], p_icit, f_icit, None),
        ("seal_s_only", "HYB", "full", [r["seq"] for r in hyb_seal_full], p_hyb, f_hyb, None),
        ("seal_s_only", "HYB", "dedup_type_site", [r["seq"] for r in hyb_seal_dedup], p_hyb, f_hyb, None),
    ]

    comparison_table = []
    for stratum, inv, mode, seqs, ps_list, fs_list, meta in configs:
        key = f"{stratum}__{inv}__{mode}".lower().replace(" ", "_")
        res_5c = exp05.run_part_5c_inventory(f"{stratum} | {inv} | {mode}", seqs, ps_list, fs_list, rng, meta_list=meta, n_perm=N_PERM)
        # Drop large per_sign export from comparison table; keep full res_5c in runs
        runs[key] = res_5c
        summary = summarize_5c_verdict(res_5c)
        comparison_table.append({"stratum": stratum, "inventory": inv, "mode": mode, **summary})

    # Staircase audit
    m77_specs = [(1, "M77:086"), (2, "M77:087"), (3, "M77:089"), (4, "M77:095")]
    icit_specs = [(1, "ICIT:031"), (2, "ICIT:032"), (3, "ICIT:033"), (4, "ICIT:034")]
    hyb_specs = [(1, "HYB:031"), (2, "HYB:032"), (3, "HYB:033"), (4, "HYB:034")]

    staircases = {
        "raw_m77": {
            "full": compute_staircase(m77_full, m77_specs, "M77:328", rng),
            "dedup": compute_staircase(m77_dedup, m77_specs, "M77:328", rng),
        },
        "raw_icit_all": {
            "full": compute_staircase([r["seq"] for r in icit_full], icit_specs, "ICIT:700", rng),
            "dedup": compute_staircase([r["seq"] for r in icit_dedup], icit_specs, "ICIT:700", rng),
        },
        "hyb_all": {
            "full": compute_staircase([r["seq"] for r in hyb_full], hyb_specs, "HYB:700", rng),
            "dedup": compute_staircase([r["seq"] for r in hyb_dedup], hyb_specs, "HYB:700", rng),
        },
        "raw_icit_tab_ib": {
            "full": compute_staircase([r["seq"] for r in icit_tab_full], icit_specs, "ICIT:700", rng),
            "dedup": compute_staircase([r["seq"] for r in icit_tab_dedup], icit_specs, "ICIT:700", rng),
        },
        "raw_icit_seal_s": {
            "full": compute_staircase([r["seq"] for r in icit_seal_full], icit_specs, "ICIT:700", rng),
            "dedup": compute_staircase([r["seq"] for r in icit_seal_dedup], icit_specs, "ICIT:700", rng),
        },
    }

    dup_mult = {
        "m77_095_to_328": extract_duplicate_multiplicity_m77(m77_full, "M77:095", "M77:328"),
        "icit_034_to_700": extract_duplicate_multiplicity_icit(icit_full, "ICIT:034", "ICIT:700"),
    }

    # Build objective verdicts
    tbl_lookup = {(r["stratum"], r["inventory"], r["mode"]): r for r in comparison_table}
    all_ic_f = tbl_lookup[("all_domestic", "Raw ICIT", "full")]
    all_ic_d = tbl_lookup[("all_domestic", "Raw ICIT", "dedup_type_site")]
    all_m_f = tbl_lookup[("all_domestic", "Raw M77", "full")]
    all_m_d = tbl_lookup[("all_domestic", "Raw M77", "dedup_seq")]
    tab_ic_f = tbl_lookup[("tab_ib_only", "Raw ICIT", "full")]
    tab_ic_d = tbl_lookup[("tab_ib_only", "Raw ICIT", "dedup_type_site")]
    seal_ic_f = tbl_lookup[("seal_s_only", "Raw ICIT", "full")]
    seal_ic_d = tbl_lookup[("seal_s_only", "Raw ICIT", "dedup_type_site")]

    all_survive = (
        all_ic_d["core_split_survives_q01"]
        and all_ic_d["artifact_sig_q01"]
        and tbl_lookup[("all_domestic", "HYB", "dedup_type_site")]["core_split_survives_q01"]
        and all_m_d["core_split_survives_q01"]
    )
    tab_survive = tab_ic_d["core_split_survives_q01"] and tbl_lookup[("tab_ib_only", "HYB", "dedup_type_site")]["core_split_survives_q01"]
    seal_survive = seal_ic_d["core_split_survives_q01"] and tbl_lookup[("seal_s_only", "HYB", "dedup_type_site")]["core_split_survives_q01"]

    sc_m_d = staircases["raw_m77"]["dedup"]
    sc_ic_d = staircases["raw_icit_all"]["dedup"]
    staircase_survive = (
        sc_m_d["token_level_spearman_p_perm_greater"] <= Q_FDR
        and sc_ic_d["token_level_spearman_p_perm_greater"] <= Q_FDR
    )

    m95_d = dup_mult["m77_095_to_328"]
    i34_d = dup_mult["icit_034_to_700"]

    verdicts = {
        "stroke_split_overall_verdict": "ROBUST SIGNAL" if all_survive else "MOLD-DUPLICATE CONFOUND",
        "stroke_split_full_summary": (
            f"ICIT Pos G={all_ic_f['pos_g']:.1f} (p={all_ic_f['pos_p_perm_g']}), Art G={all_ic_f['artifact_g']:.1f} (p={all_ic_f['artifact_p_perm_g']}), "
            f"H_right {all_ic_f['h_right_partial_bits']:.2f} vs {all_ic_f['h_right_full_bits']:.2f}b; M77 Pos G={all_m_f['pos_g']:.1f}"
        ),
        "stroke_split_dedup_summary": (
            f"ICIT Pos G={all_ic_d['pos_g']:.1f} (p={all_ic_d['pos_p_perm_g']}), Art G={all_ic_d['artifact_g']:.1f} (p={all_ic_d['artifact_p_perm_g']}), "
            f"H_right {all_ic_d['h_right_partial_bits']:.2f} vs {all_ic_d['h_right_full_bits']:.2f}b; M77 Pos G={all_m_d['pos_g']:.1f} (p={all_m_d['pos_p_perm_g']})"
        ),
        "tab_ib_verdict": "ROBUST SIGNAL" if tab_survive else ("PARTIAL SIGNAL" if tab_ic_d["pos_sig_q01"] else "FALSIFIED / NULL"),
        "tab_ib_full_summary": f"Pos G={tab_ic_f['pos_g']:.1f} (p={tab_ic_f['pos_p_perm_g']}), H_right {tab_ic_f['h_right_partial_bits']:.2f} vs {tab_ic_f['h_right_full_bits']:.2f}b (q={tab_ic_f['h_right_q_bh']})",
        "tab_ib_dedup_summary": f"Pos G={tab_ic_d['pos_g']:.1f} (p={tab_ic_d['pos_p_perm_g']}), H_right {tab_ic_d['h_right_partial_bits']:.2f} vs {tab_ic_d['h_right_full_bits']:.2f}b (q={tab_ic_d['h_right_q_bh']})",
        "seal_s_verdict": "ROBUST SIGNAL" if seal_survive else ("PARTIAL SIGNAL" if seal_ic_d["pos_sig_q01"] else "FALSIFIED / NULL"),
        "seal_s_full_summary": f"Pos G={seal_ic_f['pos_g']:.1f} (p={seal_ic_f['pos_p_perm_g']}), H_right {seal_ic_f['h_right_partial_bits']:.2f} vs {seal_ic_f['h_right_full_bits']:.2f}b (q={seal_ic_f['h_right_q_bh']})",
        "seal_s_dedup_summary": f"Pos G={seal_ic_d['pos_g']:.1f} (p={seal_ic_d['pos_p_perm_g']}), H_right {seal_ic_d['h_right_partial_bits']:.2f} vs {seal_ic_d['h_right_full_bits']:.2f}b (q={seal_ic_d['h_right_q_bh']})",
        "staircase_verdict": "ROBUST SIGNAL" if staircase_survive else "MOLD-DUPLICATE CONFOUND",
        "staircase_full_summary": (
            f"M77:095 -> M77:328={m95_d['full_with_bigram']}/{m95_d['full_inscriptions']} ({100*m95_d['full_with_bigram']/m95_d['full_inscriptions']:.1f}%), "
            f"rho_tok={staircases['raw_m77']['full']['token_level_spearman_rho']} (p={staircases['raw_m77']['full']['token_level_spearman_p_perm_greater']}); "
            f"ICIT:034 -> ICIT:700={i34_d['full_with_bigram']}/{i34_d['full_inscriptions']}"
        ),
        "staircase_dedup_summary": (
            f"M77:095 -> M77:328={m95_d['global_unique_with_bigram']}/{m95_d['global_unique_texts']} ({100*m95_d['global_unique_with_bigram']/m95_d['global_unique_texts']:.1f}%), "
            f"rho_tok={sc_m_d['token_level_spearman_rho']} (p={sc_m_d['token_level_spearman_p_perm_greater']}); "
            f"ICIT:034 -> ICIT:700={i34_d['type_site_dedup_with_bigram']}/{i34_d['type_site_dedup_inscriptions']} "
            f"(global {i34_d['global_unique_with_bigram']}/{i34_d['global_unique_texts']}), "
            f"rho_tok={sc_ic_d['token_level_spearman_rho']} (p={sc_ic_d['token_level_spearman_p_perm_greater']})"
        ),
    }

    out = {
        "metadata": {
            "experiment": "exp05c_dedup_audit",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
        },
        "verdicts": verdicts,
        "comparison_table": comparison_table,
        "staircases": staircases,
        "duplicate_multiplicity": dup_mult,
        "detailed_runs": runs,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(generate_markdown(out), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
