#!/usr/bin/env python3
"""
Experiment 24A-M77: Sign-List Granularity Sensitivity Check (~417-sign Raw_M77 vs. ~700-sign ICIT).

Tests whether Exp 24A's 3-axis polarity battery (Affix_Conc_Asym, Branch_H_Asym,
Delta_bridge = MI_L_imm - MI_R_imm on blind Top-3 bridges, L = 4..8, n_perm = 2,000,
q_BH <= 0.01, TOL = 1e-12) survives collapsing ~700 ICIT graphemes to Mahadevan's
~417 M77 signs across:
  1. Raw_M77_SingleFace: globally deduplicated intact single-face .0 M77 records
     (noting native M77 CSV sets object_type='unknown' and pools SEAL:S + SEAL:R).
  2. M77_Projected_SEAL_S_Canonical: pure Raw_ICIT SEAL:S (L = 4..8) projected
     deterministically to M77:NNN via canonical_hybrid_signlist.json
     (unambiguous 1:1 map + canonical candidates[0] for 1-to-many ICIT -> M77 signs).
  3. M77_Projected_SEAL_S_StrictUnambig (diagnostic only): strict 1:1
     icit_to_m77_unambiguous projection, which drops ICIT:002, 390, and 001.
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
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

import corpus_clean as cc  # noqa: E402
import exp10_nonlocal_agreement_and_generative_ceiling as e10  # noqa: E402
import exp18_relational_bridge_and_slot_anatomy as e18  # noqa: E402
import exp21_cycle2_module as c2  # noqa: E402
import exp24_typological_constraint_falsifier as e24  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SEED = 20262425
N_PERM = 2000
N_NULL3_REALIZATIONS = 200
Q_FDR = 0.01
TOL = 1e-12
MIN_LEN, MAX_LEN = 4, 8
M77_TOK_RE = re.compile(r"^M77:\d{3}$")


def resolve_default_csv(rel_parts: tuple[str, ...]) -> Path:
    """Resolve raw CSV inside release_v1/ first, falling back to parent workspace."""
    cand_local = ROOT.joinpath(*rel_parts)
    if cand_local.exists():
        return cand_local
    cand_parent = ROOT.parent.joinpath(*rel_parts)
    if cand_parent.exists():
        return cand_parent
    return cand_local


def assert_strict_m77_seqs(seqs: list[tuple[str, ...]], label: str) -> None:
    """Verify every token in every sequence carries strict M77:NNN prefixing."""
    for s in seqs:
        for tok in s:
            if not M77_TOK_RE.match(tok):
                raise ValueError(f"{label}: non-M77 token detected: {tok!r}")


def project_icit_to_m77(
    records: list[dict[str, Any]],
    sl: dict[str, Any],
    allow_canonical_fallback: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project Raw_ICIT records into M77:NNN sequences and report exact retention stats."""
    u_map: dict[str, str] = sl["icit_to_m77_unambiguous"]
    c_map: dict[str, list[str]] = sl["icit_to_m77_candidates"]
    projected: list[dict[str, Any]] = []
    n_total = len(records)
    n_seq_unambig = 0
    n_seq_canon_fb = 0
    n_dropped = 0
    dropped_tokens: collections.Counter[str] = collections.Counter()

    for r in records:
        out_toks: list[str] = []
        used_fb = False
        ok = True
        for tok in r["seq"]:
            if tok in u_map:
                out_toks.append(u_map[tok])
            elif allow_canonical_fallback and tok in c_map and len(c_map[tok]) > 0:
                out_toks.append(c_map[tok][0])
                used_fb = True
            else:
                ok = False
                dropped_tokens[tok] += 1
        if not ok:
            n_dropped += 1
            continue
        if used_fb:
            n_seq_canon_fb += 1
        else:
            n_seq_unambig += 1
        rec_copy = dict(r)
        rec_copy["seq"] = tuple(out_toks)
        projected.append(rec_copy)

    deduped = cc.dedup_records_global(projected)
    meta = {
        "input_icit_dedup_L4_8": n_total,
        "projected_pre_dedup": len(projected),
        "projected_dedup": len(deduped),
        "retention_frac_pre_dedup": float(len(projected) / max(1, n_total)),
        "exact_unambig_seqs": n_seq_unambig,
        "canonical_candidate0_seqs": n_seq_canon_fb,
        "dropped_seqs": n_dropped,
        "top_unmapped_icit_tokens": dropped_tokens.most_common(10),
    }
    return deduped, meta


def eval_m77_corpus(
    cname: str,
    seqs_4_8: list[tuple[str, ...]],
    min_mf: int,
    named_bridges: set[str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Exp 24A 3-axis polarity battery on a single M77:-prefixed corpus."""
    assert_strict_m77_seqs(seqs_4_8, cname)
    aff = e24.eval_affix_polarity_with_rev_perm(seqs_4_8, rng)
    _, id2tok, mats = e10.encode_corpora(seqs_4_8)
    bridges = e18.scan_bridges_on_mats(
        mats,
        len(id2tok),
        id2tok,
        min_medial_freq=min_mf,
        n_perm_cmi=50,
        rng=rng,
        top_k_cmi_only=10,
    )
    top3_blind = [b["tok"] for b in bridges[:3]]
    bdir_blind = e24.eval_bridge_directionality(seqs_4_8, set(top3_blind), rng)
    bdir_named = e24.eval_bridge_directionality(seqs_4_8, named_bridges, rng) if named_bridges else None
    return {
        "affix_polarity": aff,
        "blind_top3_bridges": top3_blind,
        "blind_top5_candidates": [
            {
                "tok": b["tok"],
                "medial_freq": b["medial_freq"],
                "B_geom": b["B_geom"],
                "D_disjoint": b["D_disjoint"],
                "BD_score": b["BD_score"],
                "S_bridge": b["S_bridge"],
            }
            for b in bridges[:5]
        ],
        "bridge_directionality_blind_top3": bdir_blind,
        "bridge_directionality_named": bdir_named,
    }


def eval_null3_m77(
    seqs_4_8: list[tuple[str, ...]],
    blind3_set: set[str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run symmetric Null 3 modular-block baseline on Raw_M77_SingleFace (L = 4..8)."""
    tok2id, id2tok, _ = e10.encode_corpora(seqs_4_8)
    n3_corpora, _, n3_diag = e10._sample_unique_modular_block(
        seqs_4_8, tok2id, rng, n_perm=N_NULL3_REALIZATIONS
    )
    log2_v = math.log2(max(2, len(id2tok)))
    n3_aff_conc: list[float] = []
    n3_branch_h: list[float] = []
    n3_delta_br: list[float] = []

    btoks = sorted(blind3_set)
    bmap = {b: idx for idx, b in enumerate(btoks)}
    n_cls = len(btoks)

    for mats in n3_corpora:
        cur_seqs: list[tuple[str, ...]] = []
        for _, mat in sorted(mats.items()):
            for row in mat.tolist():
                cur_seqs.append(tuple(id2tok[t] for t in row))
        st = e24.compute_affix_polarity_stats(cur_seqs, log2_v)
        n3_aff_conc.append(st["Affix_Conc_Asym"])
        n3_branch_h.append(st["Branch_H_Asym"])

        if n_cls >= 2:
            l_i, r_i, lb = [], [], []
            for sq in cur_seqs:
                hits = [(i, sq[i]) for i in range(1, len(sq) - 1) if sq[i] in blind3_set]
                if len(hits) == 1:
                    l_i.append((sq[hits[0][0] - 1],))
                    r_i.append((sq[hits[0][0] + 1],))
                    lb.append(bmap[hits[0][1]])
            if len(lb) >= 10 and len(set(lb)) >= 2:
                ya = np.array(lb, dtype=np.int32)
                n3_delta_br.append(
                    c2.compute_mi_bits_occ_tokens(l_i, ya, n_cls)
                    - c2.compute_mi_bits_occ_tokens(r_i, ya, n_cls)
                )

    return {
        "n_realizations": N_NULL3_REALIZATIONS,
        "null3_diag": n3_diag,
        "Affix_Conc_Asym_mean": float(np.mean(n3_aff_conc)),
        "Affix_Conc_Asym_sd": float(np.std(n3_aff_conc)),
        "Branch_H_Asym_mean": float(np.mean(n3_branch_h)),
        "Branch_H_Asym_sd": float(np.std(n3_branch_h)),
        "Delta_bridge_blind3_mean": float(np.mean(n3_delta_br)) if n3_delta_br else 0.0,
        "Delta_bridge_blind3_sd": float(np.std(n3_delta_br)) if n3_delta_br else 0.0,
    }


def apply_bh(results: dict[str, Any], cohort_names: list[str], field_name: str = "q_BH") -> None:
    """Compute Benjamini-Hochberg q-values across the selected cohorts' 3-axis tests."""
    p_rows: list[tuple[str, str, float]] = []
    for cname in cohort_names:
        cd = results[cname]
        p_rows.append((cname, "Affix_Conc_Asym", cd["affix_polarity"]["Affix_Conc_Asym_test"]["p_perm"]))
        p_rows.append((cname, "Branch_H_Asym", cd["affix_polarity"]["Branch_H_Asym_test"]["p_perm"]))
        bd = cd["bridge_directionality_blind_top3"]
        if bd["side_flip_test"]["flag"] == "OK":
            p_rows.append((cname, "Delta_bridge_blind3", bd["side_flip_test"]["p_perm"]))
    qs = cc.benjamini_hochberg([x[2] for x in p_rows])
    for (cname, mkey, _), qv in zip(p_rows, qs):
        if mkey == "Affix_Conc_Asym":
            results[cname]["affix_polarity"]["Affix_Conc_Asym_test"][field_name] = float(qv)
        elif mkey == "Branch_H_Asym":
            results[cname]["affix_polarity"]["Branch_H_Asym_test"][field_name] = float(qv)
        elif mkey == "Delta_bridge_blind3":
            results[cname]["bridge_directionality_blind_top3"]["side_flip_test"][field_name] = float(qv)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Exp 24A Raw_M77 (~417-sign) sensitivity check.")
    parser.add_argument("--m77-csv", type=Path, default=None, help="Optional path to m77_indusscript_real_corpus.csv")
    parser.add_argument("--icit-csv", type=Path, default=None, help="Optional path to icit_lipi/inscriptions.csv")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "results" / "json" / "exp24a_m77_sensitivity.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    m77_csv = args.m77_csv or resolve_default_csv(("external_corpora", "raw_corpora", "m77", "m77_indusscript_real_corpus.csv"))
    icit_csv = args.icit_csv or resolve_default_csv(("external_corpora", "raw_corpora", "icit_lipi", "inscriptions.csv"))
    if not m77_csv.exists():
        raise FileNotFoundError(f"M77 CSV not found at {m77_csv}")
    if not icit_csv.exists():
        raise FileNotFoundError(f"ICIT CSV not found at {icit_csv}")

    cc.RAW_M77 = m77_csv
    cc.RAW_ICIT = icit_csv

    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()

    # 1. Native Raw_M77 single-face .0 corpus (L = 4..8, globally dedup)
    m77_clean = cc.load_m77_clean()
    sf0_dedup = cc.dedup_records_global(m77_clean["single_face_0"])
    raw_m77_48 = [tuple(r["seq"]) for r in sf0_dedup if MIN_LEN <= len(r["seq"]) <= MAX_LEN]

    # 2. Pure Raw_ICIT SEAL:S (L = 4..8, globally dedup) projected to M77
    ic_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    seal_s_icit = cc.dedup_records_global([x for x in ic_raw if x["artifact_class"] == "SEAL:S"])
    seal_s_icit_48 = [r for r in seal_s_icit if MIN_LEN <= len(r["seq"]) <= MAX_LEN]

    proj_canon_recs, proj_canon_meta = project_icit_to_m77(seal_s_icit_48, sl, allow_canonical_fallback=True)
    proj_canon_48 = [tuple(r["seq"]) for r in proj_canon_recs]

    proj_strict_recs, proj_strict_meta = project_icit_to_m77(seal_s_icit_48, sl, allow_canonical_fallback=False)
    proj_strict_48 = [tuple(r["seq"]) for r in proj_strict_recs]

    results: dict[str, Any] = {}
    results["Raw_M77_SingleFace"] = eval_m77_corpus(
        "Raw_M77_SingleFace",
        raw_m77_48,
        min_mf=10,
        named_bridges={"M77:343", "M77:099", "M77:100", "M77:097", "M77:098"},
        rng=rng,
    )
    results["Raw_M77_SingleFace"]["provenance_note"] = (
        "Native M77 single-face .0 intact records (globally deduplicated, L=4..8). "
        "Note: M77 CSV assigns object_type='unknown' and pools square SEAL:S and rectangular SEAL:R."
    )

    results["M77_Projected_SEAL_S_Canonical"] = eval_m77_corpus(
        "M77_Projected_SEAL_S_Canonical",
        proj_canon_48,
        min_mf=10,
        named_bridges={"M77:343", "M77:099", "M77:097"},
        rng=rng,
    )
    results["M77_Projected_SEAL_S_Canonical"]["projection_metadata"] = proj_canon_meta
    results["M77_Projected_SEAL_S_Canonical"]["provenance_note"] = (
        "Pure Raw_ICIT SEAL:S (L=4..8) projected deterministically to M77:NNN via "
        "icit_to_m77_unambiguous + icit_to_m77_candidates[0] for 1-to-many signs "
        "(e.g. ICIT:002->M77:099, ICIT:001->M77:097, ICIT:390->M77:161)."
    )

    results["M77_Projected_SEAL_S_StrictUnambig"] = eval_m77_corpus(
        "M77_Projected_SEAL_S_StrictUnambig",
        proj_strict_48,
        min_mf=6,
        named_bridges={"M77:343"},
        rng=rng,
    )
    results["M77_Projected_SEAL_S_StrictUnambig"]["projection_metadata"] = proj_strict_meta
    results["M77_Projected_SEAL_S_StrictUnambig"]["caveat"] = (
        "Diagnostic only: strict 1:1 icit_to_m77_unambiguous drops ICIT:002 (307 tokens), "
        "ICIT:390 (96 tokens), and ICIT:001 (52 tokens), retaining only 24.6% of SEAL:S L=4..8 "
        "sequences and removing two of the three primary bridges plus a top-5 closer."
    )

    # Primary BH-FDR across the two primary sensitivity cohorts, plus all-3 BH-FDR
    apply_bh(results, ["Raw_M77_SingleFace", "M77_Projected_SEAL_S_Canonical"], field_name="q_BH")
    apply_bh(
        results,
        ["Raw_M77_SingleFace", "M77_Projected_SEAL_S_Canonical", "M77_Projected_SEAL_S_StrictUnambig"],
        field_name="q_BH_all3",
    )

    # Null 3 on Raw_M77_SingleFace
    null3_m77 = eval_null3_m77(
        raw_m77_48,
        set(results["Raw_M77_SingleFace"]["blind_top3_bridges"]),
        rng,
    )

    payload = cc.sanitize_json(
        {
            "experiment": "exp24a_m77_sensitivity",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "tol": TOL,
            "length_window": [MIN_LEN, MAX_LEN],
            "m77_counts_summary": m77_clean["counts"],
            "corpora": results,
            "Null3_Raw_M77_SingleFace_summary": null3_m77,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Exp 24A-M77 sensitivity done in {payload['elapsed_sec']}s -> {args.out_json.name}")
    for cname in ("Raw_M77_SingleFace", "M77_Projected_SEAL_S_Canonical", "M77_Projected_SEAL_S_StrictUnambig"):
        cd = payload["corpora"][cname]
        af = cd["affix_polarity"]
        bd = cd["bridge_directionality_blind_top3"]
        print(
            f"  {cname}: n={af['n_seqs']}, V={af['vocab_size']} | "
            f"Affix_Conc_Asym={af['Affix_Conc_Asym']:+.3f} (p={af['Affix_Conc_Asym_test']['p_perm']:.4f}, q={af['Affix_Conc_Asym_test'].get('q_BH', af['Affix_Conc_Asym_test'].get('q_BH_all3')):.4f}) | "
            f"Branch_H_Asym={af['Branch_H_Asym']:+.3f} (p={af['Branch_H_Asym_test']['p_perm']:.4f}, q={af['Branch_H_Asym_test'].get('q_BH', af['Branch_H_Asym_test'].get('q_BH_all3')):.4f}) | "
            f"blind3={cd['blind_top3_bridges']} Delta_bridge={bd['Delta_bridge']:+.3f} (p={bd['side_flip_test']['p_perm']:.4f}, q={bd['side_flip_test'].get('q_BH', bd['side_flip_test'].get('q_BH_all3', 1.0)):.4f}, flag={bd['side_flip_test']['flag']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
