"""Build data/derived/canonical_hybrid_signlist.json from Phase 3 Exp 2 findings.

Strict rules (GEMINI.md):
- Never merge raw integer IDs across catalogs. Keep explicit prefixes:
  M77:, Parpola:, ICIT:, HYB:.
- Merge ONLY the 6 distributionally interchangeable ICIT allograph pairs
  sharing a Parpola parent identified in Exp 2a:
    ICIT:070/072 -> HYB:070
    ICIT:435/436 -> HYB:435
    ICIT:526/527 -> HYB:526
    ICIT:705/706 -> HYB:705
    ICIT:803/806 -> HYB:803
    ICIT:904/927 -> HYB:904
- Strictly preserve partial-height (Parpola:121-124) vs. full-height
  (Parpola:144-150) stroke numerals AND the ICIT:350 vs. ICIT:353 split.
- Quantify corpus entropy impact on Raw ICIT vs. Canonical Hybrid (HYB).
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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = ROOT / "external_corpora" / "indus-valley-script-corpus" / "features"
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
OUT_PATH = ROOT / "data" / "derived" / "canonical_hybrid_signlist.json"

ALLOGRAPH_MERGES: dict[str, dict[str, Any]] = {
    "ICIT:070": {"hyb": "HYB:070", "partner": "ICIT:072", "parpola_parent": "Parpola:114", "m77_refs": ["M77:155"]},
    "ICIT:072": {"hyb": "HYB:070", "partner": "ICIT:070", "parpola_parent": "Parpola:114", "m77_refs": ["M77:155"]},
    "ICIT:435": {"hyb": "HYB:435", "partner": "ICIT:436", "parpola_parent": "Parpola:188", "m77_refs": ["M77:130"]},
    "ICIT:436": {"hyb": "HYB:435", "partner": "ICIT:435", "parpola_parent": "Parpola:188", "m77_refs": ["M77:130"]},
    "ICIT:526": {"hyb": "HYB:526", "partner": "ICIT:527", "parpola_parent": "Parpola:301", "m77_refs": ["M77:254"]},
    "ICIT:527": {"hyb": "HYB:526", "partner": "ICIT:526", "parpola_parent": "Parpola:301", "m77_refs": ["M77:254"]},
    "ICIT:705": {"hyb": "HYB:705", "partner": "ICIT:706", "parpola_parent": "Parpola:316", "m77_refs": ["M77:336"]},
    "ICIT:706": {"hyb": "HYB:705", "partner": "ICIT:705", "parpola_parent": "Parpola:316", "m77_refs": ["M77:336"]},
    "ICIT:803": {"hyb": "HYB:803", "partner": "ICIT:806", "parpola_parent": "Parpola:364", "m77_refs": ["M77:387"]},
    "ICIT:806": {"hyb": "HYB:803", "partner": "ICIT:803", "parpola_parent": "Parpola:364", "m77_refs": ["M77:387"]},
    "ICIT:904": {"hyb": "HYB:904", "partner": "ICIT:927", "parpola_parent": "Parpola:172", "m77_refs": ["M77:294"]},
    "ICIT:927": {"hyb": "HYB:904", "partner": "ICIT:904", "parpola_parent": "Parpola:172", "m77_refs": ["M77:294"]},
}

SEED = 20261129
N_SHUF = 1000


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


def compute_entropy_stats(seqs: list[list[str]], rng: np.random.Generator) -> dict[str, Any]:
    """Compute H_uni, conditional bigram entropy H(X_t | X_{t-1}), and within-text shuffle null."""
    uni = collections.Counter()
    bg = collections.Counter()
    bg_ctx = collections.Counter()
    for s in seqs:
        for w in s:
            uni[w] += 1
        for a, b in zip(s, s[1:]):
            bg[(a, b)] += 1
            bg_ctx[a] += 1

    n_tok = sum(uni.values())
    n_bg = sum(bg.values())
    h_uni = -sum((c / n_tok) * math.log2(c / n_tok) for c in uni.values())

    def cond_h(bg_c: collections.Counter, ctx_c: collections.Counter, total_bg: int) -> float:
        h = 0.0
        for (a, _b), cab in bg_c.items():
            ca = ctx_c[a]
            h -= (cab / total_bg) * math.log2(cab / ca)
        return h

    h_cond = cond_h(bg, bg_ctx, n_bg)

    # Monte Carlo within-segment shuffle null (n=1,000)
    shuf_vals = np.empty(N_SHUF, dtype=float)
    seqs_l2 = [list(s) for s in seqs if len(s) >= 2]
    for i in range(N_SHUF):
        s_bg = collections.Counter()
        s_ctx = collections.Counter()
        for s in seqs_l2:
            perm = list(s)
            rng.shuffle(perm)
            for a, b in zip(perm, perm[1:]):
                s_bg[(a, b)] += 1
                s_ctx[a] += 1
        shuf_vals[i] = cond_h(s_bg, s_ctx, n_bg)

    p_lower = float((1 + np.sum(shuf_vals <= h_cond)) / (N_SHUF + 1))
    return {
        "n_segments": len(seqs),
        "n_tokens": n_tok,
        "n_types": len(uni),
        "n_internal_bigrams": n_bg,
        "h_uni_bits": round(h_uni, 6),
        "h_cond_bigram_bits": round(h_cond, 6),
        "shuffle_h_cond_mean_bits": round(float(shuf_vals.mean()), 6),
        "shuffle_h_cond_sd_bits": round(float(shuf_vals.std()), 6),
        "entropy_drop_bits": round(float(shuf_vals.mean() - h_cond), 6),
        "p_shuffle_lower": p_lower,
    }


def main() -> None:
    p_files = sorted(FEATURES_DIR.glob("P*.json"))
    parpola_to_m77: dict[str, list[str]] = {}
    parpola_to_icit: dict[str, list[str]] = {}
    m77_to_parpola: dict[str, list[str]] = collections.defaultdict(list)
    icit_to_parpola: dict[str, list[str]] = collections.defaultdict(list)
    parpola_desc: dict[str, str] = {}

    for fp in p_files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        pid = f"Parpola:{d['id'][1:]}"
        if pid == "Parpola:000":
            continue
        parpola_desc[pid] = d.get("description", "")
        ms = [f"M77:{m[1:].zfill(3)}" for m in d.get("mahadevan_graphemes", [])]
        ws = [f"ICIT:{w[1:].zfill(3)}" for w in d.get("wells_graphemes", [])]
        parpola_to_m77[pid] = ms
        parpola_to_icit[pid] = ws
        for m in ms:
            if pid not in m77_to_parpola[m]:
                m77_to_parpola[m].append(pid)
        for w in ws:
            if pid not in icit_to_parpola[w]:
                icit_to_parpola[w].append(pid)

    icit_to_m77_candidates: dict[str, list[str]] = {}
    icit_to_m77_unambiguous: dict[str, str] = {}
    for w, pids in sorted(icit_to_parpola.items()):
        cands = sorted({m for pid in pids for m in parpola_to_m77.get(pid, [])})
        if cands:
            icit_to_m77_candidates[w] = cands
            if len(cands) == 1:
                icit_to_m77_unambiguous[w] = cands[0]

    # Collect full ICIT vocabulary from inscriptions.csv + features
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)
    raw_seqs: list[list[str]] = []
    icit_vocab_corpus: set[str] = set()
    icit_counts: collections.Counter[str] = collections.Counter()
    for _, row in icit_df.iterrows():
        txt = row["text"]
        undam = (row["complete"] == "Y") and ("/" not in txt) and (not re.search(r"000|999|\[|\]", txt))
        segs = parse_icit_reading_segments(txt)
        for seg in segs:
            for tok in seg:
                icit_vocab_corpus.add(tok)
                icit_counts[tok] += 1
        if undam and segs:
            for seg in segs:
                if seg:
                    raw_seqs.append(seg)

    all_icit = sorted(icit_vocab_corpus | set(icit_to_parpola.keys()) | set(ALLOGRAPH_MERGES.keys()))
    icit_to_hyb: dict[str, str] = {}
    hyb_to_icit: dict[str, list[str]] = collections.defaultdict(list)
    for w in all_icit:
        if w in ALLOGRAPH_MERGES:
            hyb = ALLOGRAPH_MERGES[w]["hyb"]
        else:
            hyb = f"HYB:{w.split(':')[1]}"
        icit_to_hyb[w] = hyb
        if w not in hyb_to_icit[hyb]:
            hyb_to_icit[hyb].append(w)

    # Assert protected splits remain strictly unmerged
    partial_icit = sorted({w for pid in ("Parpola:121", "Parpola:122", "Parpola:123", "Parpola:124") for w in parpola_to_icit.get(pid, [])})
    full_icit = sorted({w for pid in ("Parpola:144", "Parpola:145", "Parpola:146", "Parpola:147", "Parpola:148", "Parpola:149", "Parpola:150") for w in parpola_to_icit.get(pid, [])})
    partial_hyb = {icit_to_hyb[w] for w in partial_icit}
    full_hyb = {icit_to_hyb[w] for w in full_icit}
    assert not (partial_hyb & full_hyb), f"Protected stroke split violated: {partial_hyb & full_hyb}"
    assert icit_to_hyb["ICIT:350"] != icit_to_hyb["ICIT:353"], "Protected ICIT:350 vs 353 split violated"

    # Build HYB sequences and measure entropy impact
    hyb_seqs = [[icit_to_hyb[w] for w in s] for s in raw_seqs]
    rng1 = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED)
    raw_stats = compute_entropy_stats(raw_seqs, rng1)
    hyb_stats = compute_entropy_stats(hyb_seqs, rng2)

    merge_groups = []
    seen_hyb = set()
    for w, info in sorted(ALLOGRAPH_MERGES.items()):
        hyb = info["hyb"]
        if hyb in seen_hyb:
            continue
        seen_hyb.add(hyb)
        members = sorted(hyb_to_icit[hyb])
        merge_groups.append({
            "hyb_id": hyb,
            "merged_icit_signs": members,
            "parpola_parent": info["parpola_parent"],
            "m77_refs": info["m77_refs"],
            "description": parpola_desc.get(info["parpola_parent"], ""),
            "corpus_counts_by_member": {m: int(icit_counts[m]) for m in members},
            "merged_total_count": int(sum(icit_counts[m] for m in members)),
        })

    out = {
        "schema_version": "1.0",
        "source_concordance": "external_corpora/indus-valley-script-corpus/features/P*.json",
        "source_icit": "external_corpora/raw_corpora/icit_lipi/inscriptions.csv",
        "source_m77": "external_corpora/raw_corpora/m77/m77_indusscript_real_corpus.csv",
        "merge_count": len(merge_groups),
        "merged_allograph_groups": merge_groups,
        "protected_splits": {
            "stroke_numerals_partial": {
                "parpola": ["Parpola:121", "Parpola:122", "Parpola:123", "Parpola:124"],
                "icit": partial_icit,
                "hyb": sorted(partial_hyb),
                "m77": sorted({m for pid in ("Parpola:121", "Parpola:122", "Parpola:123", "Parpola:124") for m in parpola_to_m77.get(pid, [])}),
            },
            "stroke_numerals_full": {
                "parpola": ["Parpola:144", "Parpola:145", "Parpola:146", "Parpola:147", "Parpola:148", "Parpola:149", "Parpola:150"],
                "icit": full_icit,
                "hyb": sorted(full_hyb),
                "m77": sorted({m for pid in ("Parpola:144", "Parpola:145", "Parpola:146", "Parpola:147", "Parpola:148", "Parpola:149", "Parpola:150") for m in parpola_to_m77.get(pid, [])}),
            },
            "under_split_comb_u_bar": {
                "parpola_parent": "Parpola:091",
                "m77_refs": ["M77:174", "M77:175"],
                "icit_preserved_split": ["ICIT:350", "ICIT:353"],
                "hyb_preserved_split": [icit_to_hyb["ICIT:350"], icit_to_hyb["ICIT:353"]],
            },
        },
        "icit_to_hyb": dict(sorted(icit_to_hyb.items())),
        "hyb_to_icit": {k: sorted(v) for k, v in sorted(hyb_to_icit.items())},
        "parpola_to_m77": dict(sorted(parpola_to_m77.items())),
        "parpola_to_icit": dict(sorted(parpola_to_icit.items())),
        "icit_to_m77_unambiguous": dict(sorted(icit_to_m77_unambiguous.items())),
        "icit_to_m77_candidates": dict(sorted(icit_to_m77_candidates.items())),
        "corpus_entropy_impact_undamaged_icit": {
            "raw_icit": raw_stats,
            "canonical_hybrid_hyb": hyb_stats,
            "delta_types": hyb_stats["n_types"] - raw_stats["n_types"],
            "delta_h_uni_bits": round(hyb_stats["h_uni_bits"] - raw_stats["h_uni_bits"], 6),
            "delta_h_cond_bigram_bits": round(hyb_stats["h_cond_bigram_bits"] - raw_stats["h_cond_bigram_bits"], 6),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} | Raw ICIT types={raw_stats['n_types']}, HYB types={hyb_stats['n_types']} | H_uni: {raw_stats['h_uni_bits']} -> {hyb_stats['h_uni_bits']} | H_cond: {raw_stats['h_cond_bigram_bits']} -> {hyb_stats['h_cond_bigram_bits']}")


if __name__ == "__main__":
    main()
