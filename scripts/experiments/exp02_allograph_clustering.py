"""Experiment 2: Feature-Vector x Distributional Allograph Audit.

Tests whether sign distinctions across M77, Parpola (mayig), and ICIT (Wells)
correspond to genuine distributional divergence or allographic over-/under-splitting,
including an explicit Parpola stroke-numeral height audit (Parpola:121-124 vs 144-150).

Strict rules (GEMINI.md):
- Never merge raw integers across catalogs; always prefix M77:, Parpola:, ICIT:.
- No phonetic readings, etymologies, or translations.
- Fixed random seed (20261127) and n_perm = 2,000 Monte Carlo permutations.
- Honest reporting of null / falsified / confounded results; no post-hoc tuning.
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import glob
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

SEED = 20261127
N_PERM = 2000
MIN_FREQ = 10
SIM_STRUCT_THRESH = 0.60

ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = ROOT / "external_corpora" / "indus-valley-script-corpus" / "features"
MAYIG_CORPUS_DIR = ROOT / "external_corpora" / "indus-valley-script-corpus" / "corpus"
RAW_M77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
RAW_ICIT = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"

OUT_JSON = ROOT / "reports" / "exp02_allograph_clustering.json"
OUT_MD = ROOT / "reports" / "exp02_allograph_clustering.md"

STOPWORDS = {
    "a", "an", "the", "of", "with", "in", "on", "to", "and", "or", "from",
    "at", "as", "by", "is", "are", "be", "like", "that", "this", "which",
    "into", "over", "under", "near", "its", "it",
}
SLOTS = ("solo", "initial", "medial", "final")


def bh_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving original order."""
    ps = np.asarray(p_values, dtype=float)
    n = len(ps)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(ps)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank, idx in reversed(list(enumerate(order, start=1))):
        prev = min(prev, float(ps[idx]) * n / rank)
        q[idx] = prev
    return np.clip(q, 0.0, 1.0)


def jsd_base2(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (base-2, in [0, 1]) between two count/prob vectors."""
    sp = float(np.sum(p))
    sq = float(np.sum(q))
    if sp <= 0.0 or sq <= 0.0:
        return 0.0
    pn = np.asarray(p, dtype=float) / sp
    qn = np.asarray(q, dtype=float) / sq
    m = 0.5 * (pn + qn)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    val = 0.5 * _kl(pn, m) + 0.5 * _kl(qn, m)
    return float(max(0.0, min(1.0, val)))


def shannon_entropy_bits(counts: np.ndarray) -> float:
    """Shannon entropy in bits of a count vector."""
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 0.0
    p = np.asarray(counts, dtype=float) / tot
    p = p[p > 0.0]
    return float(-np.sum(p * np.log2(p)))


def g_stat_contingency(table: np.ndarray) -> tuple[float, float]:
    """Compute G-test (log-likelihood ratio) statistic and p-value, dropping empty cols/rows."""
    t = np.asarray(table, dtype=int)
    t = t[t.sum(axis=1) > 0, :]
    t = t[:, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0, 1.0
    stat, p, _, _ = chi2_contingency(t, lambda_="log-likelihood")
    return float(stat), float(p)


def chi2_stat_contingency(table: np.ndarray) -> tuple[float, float]:
    """Compute Pearson chi-square statistic and p-value, dropping empty cols/rows."""
    t = np.asarray(table, dtype=int)
    t = t[t.sum(axis=1) > 0, :]
    t = t[:, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0, 1.0
    stat, p, _, _ = chi2_contingency(t, correction=False)
    return float(stat), float(p)


def load_parpola_features() -> dict[str, Any]:
    """Load Parpola P*.json sign metadata, concordances, and TF-IDF structural vectors."""
    files = sorted(FEATURES_DIR.glob("*.json"))
    p_files = sorted(FEATURES_DIR.glob("P*.json"))

    p_meta: dict[str, dict[str, Any]] = {}
    p_tokens: dict[str, list[str]] = {}
    p2m: dict[str, list[str]] = collections.defaultdict(list)
    p2w: dict[str, list[str]] = collections.defaultdict(list)
    m2p: dict[str, set[str]] = collections.defaultdict(set)
    w2p: dict[str, set[str]] = collections.defaultdict(set)

    for fp in p_files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        raw_id = d["id"]
        pid = f"Parpola:{raw_id[1:]}"
        p_meta[pid] = d
        if pid == "Parpola:000":
            continue

        desc_toks = [
            tok for tok in re.findall(r"[a-z]+", d.get("description", "").lower())
            if tok not in STOPWORDS
        ]
        feat_keys = []
        for fd in d.get("features", []):
            for k in fd:
                if k != "description":
                    feat_keys.append(f"feat_{k.lower()}")
        p_tokens[pid] = desc_toks + feat_keys

        for m in d.get("mahadevan_graphemes", []):
            mid = f"M77:{m[1:].zfill(3)}"
            p2m[pid].append(mid)
            m2p[mid].add(pid)
        for w in d.get("wells_graphemes", []):
            wid = f"ICIT:{w[1:].zfill(3)}"
            p2w[pid].append(wid)
            w2p[wid].add(pid)

    pids = sorted(p_tokens)
    df_cnt: collections.Counter[str] = collections.Counter()
    for pid in pids:
        for tok in set(p_tokens[pid]):
            df_cnt[tok] += 1
    vocab = sorted(df_cnt)
    t2i = {t: i for i, t in enumerate(vocab)}
    n_docs = len(pids)
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df_cnt[t])) + 1.0 for t in vocab], dtype=float)
    mat = np.zeros((n_docs, len(vocab)), dtype=float)
    for row_i, pid in enumerate(pids):
        tf = collections.Counter(p_tokens[pid])
        for tok, cnt in tf.items():
            mat[row_i, t2i[tok]] = cnt * idf[t2i[tok]]
        norm = float(np.linalg.norm(mat[row_i]))
        if norm > 0.0:
            mat[row_i] /= norm

    p_idx = {pid: i for i, pid in enumerate(pids)}
    return {
        "total_feature_jsons": len(files),
        "parpola_sign_jsons": len(p_files),
        "p_meta": p_meta,
        "p_idx": p_idx,
        "tfidf_mat": mat,
        "p2m": dict(p2m),
        "p2w": dict(p2w),
        "m2p": {k: sorted(v) for k, v in m2p.items()},
        "w2p": {k: sorted(v) for k, v in w2p.items()},
    }


def load_corpora() -> dict[str, Any]:
    """Load mayig, M77, and ICIT corpora into reading-order undamaged segments."""
    # 1. mayig (visual L->R per side -> reverse each side -> split on P000)
    mayig_files = sorted(glob.glob(str(MAYIG_CORPUS_DIR / "**" / "*.json"), recursive=True))
    mayig_segs: list[list[str]] = []
    mayig_segs_clean: list[list[str]] = []
    mayig_feat_tokens: list[tuple[str, str, tuple[int, ...], int]] = []
    mayig_sides = 0
    for fp in mayig_files:
        sides = json.loads(Path(fp).read_text(encoding="utf-8"))
        for side in sides:
            mayig_sides += 1
            rev_g = list(reversed(side.get("graphemes", [])))
            has_p000 = any(g["id"] == "P000" for g in rev_g)
            has_dmg = any(g.get("features", [0])[0] > 0 for g in rev_g)
            cur: list[tuple[str, tuple[int, ...], int]] = []
            chunks: list[list[tuple[str, tuple[int, ...], int]]] = []
            for g in rev_g:
                if g["id"] == "P000":
                    if cur:
                        chunks.append(cur)
                        cur = []
                else:
                    pid = f"Parpola:{g['id'][1:]}"
                    feats = g.get("features", [])
                    dmg = int(feats[0]) if len(feats) > 0 else 0
                    non_def = tuple(int(x) for x in feats[3:])
                    cur.append((pid, non_def, dmg))
            if cur:
                chunks.append(cur)
            for ch in chunks:
                seg_ids = [x[0] for x in ch]
                mayig_segs.append(seg_ids)
                if not has_p000 and not has_dmg:
                    mayig_segs_clean.append(seg_ids)
                L = len(ch)
                for i, (pid, non_def, dmg) in enumerate(ch):
                    slot = "solo" if L == 1 else ("initial" if i == 0 else ("final" if i == L - 1 else "medial"))
                    mayig_feat_tokens.append((pid, slot, non_def, dmg))

    # 2. M77 (already reading order -> split on MSg0)
    m77_df = pd.read_csv(RAW_M77, dtype=str).fillna("")
    m77_segs: list[list[str]] = []
    m77_segs_clean: list[list[str]] = []
    for raw_seq in m77_df["sign_sequence"]:
        toks = raw_seq.split()
        has_brk = "MSg0" in toks
        cur_m: list[str] = []
        for tok in toks:
            if tok == "MSg0":
                if cur_m:
                    m77_segs.append(cur_m)
                    cur_m = []
            else:
                cur_m.append(f"M77:{tok[3:].zfill(3)}")
        if cur_m:
            m77_segs.append(cur_m)
        if not has_brk and toks:
            m77_segs_clean.append([f"M77:{t[3:].zfill(3)}" for t in toks])

    # 3. ICIT (visual L->R -> reverse each '/' part -> split on 000/999)
    icit_df = pd.read_csv(RAW_ICIT, dtype=str, keep_default_na=False)
    icit_segs: list[list[str]] = []
    icit_segs_clean: list[list[str]] = []
    for _, row in icit_df.iterrows():
        txt = row["text"]
        is_complete = (row["complete"] == "Y") and ("/" not in txt) and (not re.search(r"000|999", txt))
        for part in txt.split("/"):
            toks = list(reversed(re.findall(r"\d+", part)))
            cur_w: list[str] = []
            for tok in toks:
                if tok in ("000", "999"):
                    if cur_w:
                        icit_segs.append(cur_w)
                        cur_w = []
                else:
                    cur_w.append(f"ICIT:{tok.zfill(3)}")
            if cur_w:
                icit_segs.append(cur_w)
        if is_complete:
            toks = list(reversed(re.findall(r"\d+", txt)))
            if toks:
                icit_segs_clean.append([f"ICIT:{t.zfill(3)}" for t in toks])

    return {
        "mayig": {
            "files": len(mayig_files),
            "sides": mayig_sides,
            "segs": mayig_segs,
            "segs_clean": mayig_segs_clean,
            "feat_tokens": mayig_feat_tokens,
        },
        "M77": {
            "rows": int(len(m77_df)),
            "segs": m77_segs,
            "segs_clean": m77_segs_clean,
        },
        "ICIT": {
            "rows": int(len(icit_df)),
            "segs": icit_segs,
            "segs_clean": icit_segs_clean,
        },
    }


def build_representations(segs: list[list[str]]) -> dict[str, Any]:
    """Build positional vectors, H_pos, PPMI context matrices, and token occurrence list."""
    cnt: collections.Counter[str] = collections.Counter()
    pos: dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros(4, dtype=int))
    cL: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    cR: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    occ_by_sign: dict[str, list[tuple[int, str, str]]] = collections.defaultdict(list)

    for seg in segs:
        L = len(seg)
        for i, w in enumerate(seg):
            cnt[w] += 1
            slot_idx = 0 if L == 1 else (1 if i == 0 else (3 if i == L - 1 else 2))
            pos[w][slot_idx] += 1
            lc = seg[i - 1] if i > 0 else "<START>"
            rc = seg[i + 1] if i + 1 < L else "<END>"
            cL[w][lc] += 1
            cR[w][rc] += 1
            occ_by_sign[w].append((slot_idx, lc, rc))

    vocab_w = sorted(cnt)
    vocab_cL = sorted({c for w in cL for c in cL[w]})
    vocab_cR = sorted({c for w in cR for c in cR[w]})
    w2i = {w: i for i, w in enumerate(vocab_w)}
    cL2i = {c: i for i, c in enumerate(vocab_cL)}
    cR2i = {c: i for i, c in enumerate(vocab_cR)}

    def _ppmi_matrix(cdict: dict[str, collections.Counter[str]], c2i: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mat = np.zeros((len(vocab_w), len(c2i)), dtype=float)
        for w, d in cdict.items():
            wi = w2i[w]
            for c, val in d.items():
                mat[wi, c2i[c]] = val
        tot = float(mat.sum())
        rs = mat.sum(axis=1, keepdims=True)
        cs = mat.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log2((mat * tot) / (rs * cs))
        ppmi = np.where((mat > 0.0) & (pmi > 0.0), pmi, 0.0)
        norms = np.linalg.norm(ppmi, axis=1, keepdims=True)
        normed = ppmi / np.where(norms > 0.0, norms, 1.0)
        return mat, normed, cs.ravel(), tot

    NL, VL, colL, totL = _ppmi_matrix(cL, cL2i)
    NR, VR, colR, totR = _ppmi_matrix(cR, cR2i)

    h_pos = {w: shannon_entropy_bits(pos[w]) for w in vocab_w}

    return {
        "n_segments": len(segs),
        "n_tokens": int(sum(cnt.values())),
        "n_types": len(vocab_w),
        "cnt": cnt,
        "pos": dict(pos),
        "h_pos": h_pos,
        "vocab_w": vocab_w,
        "w2i": w2i,
        "cL2i": cL2i,
        "cR2i": cR2i,
        "VL": VL,
        "VR": VR,
        "colL": colL,
        "colR": colR,
        "totL": totL,
        "totR": totR,
        "occ_by_sign": dict(occ_by_sign),
    }


def cos_ctx_signs(rep: dict[str, Any], s1: str, s2: str) -> float:
    i1, i2 = rep["w2i"][s1], rep["w2i"][s2]
    cL = float(rep["VL"][i1] @ rep["VL"][i2])
    cR = float(rep["VR"][i1] @ rep["VR"][i2])
    return 0.5 * (cL + cR)


def group_ppmi_cos(
    rep: dict[str, Any],
    lc_a: np.ndarray,
    rc_a: np.ndarray,
    lc_b: np.ndarray,
    rc_b: np.ndarray,
) -> float:
    """Compute cos_ctx between two pooled sign groups against fixed corpus background."""
    def _vec(counts: np.ndarray, col_sums: np.ndarray, tot: float) -> np.ndarray:
        row_sum = float(counts.sum())
        if row_sum <= 0.0 or tot <= 0.0:
            return np.zeros_like(counts, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log2((counts * tot) / (row_sum * col_sums))
        ppmi = np.where((counts > 0.0) & (pmi > 0.0), pmi, 0.0)
        nm = float(np.linalg.norm(ppmi))
        return ppmi / nm if nm > 0.0 else ppmi

    vLa = _vec(lc_a, rep["colL"], rep["totL"])
    vLb = _vec(lc_b, rep["colL"], rep["totL"])
    vRa = _vec(rc_a, rep["colR"], rep["totR"])
    vRb = _vec(rc_b, rep["colR"], rep["totR"])
    return 0.5 * (float(vLa @ vLb) + float(vRa @ vRb))


def structural_vectors_for_corpus(
    signs: list[str],
    s2p: dict[str, list[str]],
    feat_data: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Build normalized structural TF-IDF vectors for mapped signs in a catalog."""
    p_idx = feat_data["p_idx"]
    mat = feat_data["tfidf_mat"]
    vecs: dict[str, np.ndarray] = {}
    for s in signs:
        parents = [p for p in s2p.get(s, []) if p in p_idx]
        if not parents:
            continue
        v = mat[[p_idx[p] for p in parents]].mean(axis=0)
        nm = float(np.linalg.norm(v))
        vecs[s] = v / nm if nm > 0.0 else v
    return vecs


def part_a_over_split_audit(
    corpus_name: str,
    rep: dict[str, Any],
    s2p: dict[str, list[str]],
    feat_data: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Part (a) global frequency-bin-matched null + pairwise structural/distributional audit."""
    cnt = rep["cnt"]
    pos = rep["pos"]
    w2i = rep["w2i"]
    VL = rep["VL"]
    VR = rep["VR"]

    freq10 = sorted(s for s, c in cnt.items() if c >= MIN_FREQ)
    mapped = [s for s in freq10 if s in s2p]
    svecs = structural_vectors_for_corpus(mapped, s2p, feat_data)

    # Frequency quantile bins (5 bins over freq >= 10 signs)
    freqs = np.array([cnt[s] for s in freq10], dtype=float)
    quantiles = np.quantile(freqs, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # Assign each sign to bin 0..4 cleanly
    bin_assign: dict[str, int] = {}
    bins: dict[int, list[str]] = collections.defaultdict(list)
    ranks = np.argsort(np.argsort(freqs))
    for s, rk in zip(freq10, ranks):
        b = min(4, int(5 * rk / len(freq10)))
        bin_assign[s] = b
        bins[b].append(s)

    # Identify all same_parpola_parent pairs and sim_struct >= 0.60 pairs
    same_parent_pairs: list[tuple[str, str]] = []
    cand_pairs: list[tuple[str, str, bool, float]] = []
    for i, s1 in enumerate(mapped):
        p1 = set(s2p[s1])
        for s2 in mapped[i + 1 :]:
            p2 = set(s2p[s2])
            sp = bool(p1 & p2)
            sim_s = float(svecs[s1] @ svecs[s2]) if (s1 in svecs and s2 in svecs) else 0.0
            if sp:
                same_parent_pairs.append((s1, s2))
            if sp or sim_s >= SIM_STRUCT_THRESH:
                cand_pairs.append((s1, s2, sp, sim_s))

    # Global test on same_parpola_parent pairs vs n=2,000 freq-bin-matched random distinct pairs
    obs_cos_list = [cos_ctx_signs(rep, s1, s2) for s1, s2 in same_parent_pairs]
    obs_jsd_list = [jsd_base2(pos[s1], pos[s2]) for s1, s2 in same_parent_pairs]
    obs_mean_cos = float(np.mean(obs_cos_list)) if obs_cos_list else 0.0
    obs_mean_jsd = float(np.mean(obs_jsd_list)) if obs_jsd_list else 0.0

    # Precompute all-pair cos_ctx and JSD_pos among freq10 for fast lookup
    idx10 = np.array([w2i[s] for s in freq10], dtype=int)
    s10_to_pos_idx = {s: idx for idx, s in enumerate(freq10)}
    cos_mat10 = 0.5 * (VL[idx10] @ VL[idx10].T + VR[idx10] @ VR[idx10].T)
    n10 = len(freq10)
    jsd_mat10 = np.zeros((n10, n10), dtype=float)
    for a in range(n10):
        for b in range(a + 1, n10):
            jv = jsd_base2(pos[freq10[a]], pos[freq10[b]])
            jsd_mat10[a, b] = jv
            jsd_mat10[b, a] = jv

    pair_bins = [(bin_assign[s1], bin_assign[s2]) for s1, s2 in same_parent_pairs]
    bins_idx = {b: np.array([s10_to_pos_idx[s] for s in slist], dtype=int) for b, slist in bins.items()}

    null_mean_cos = np.empty(N_PERM, dtype=float)
    null_mean_jsd = np.empty(N_PERM, dtype=float)
    for perm_i in range(N_PERM):
        drawn_cos = []
        drawn_jsd = []
        used_pairs: set[tuple[int, int]] = set()
        for b1, b2 in pair_bins:
            pool1 = bins_idx[b1]
            pool2 = bins_idx[b2]
            while True:
                u = int(pool1[rng.integers(0, len(pool1))])
                v = int(pool2[rng.integers(0, len(pool2))])
                if u == v:
                    continue
                key = (u, v) if u < v else (v, u)
                if key not in used_pairs:
                    used_pairs.add(key)
                    drawn_cos.append(float(cos_mat10[u, v]))
                    drawn_jsd.append(float(jsd_mat10[u, v]))
                    break
        null_mean_cos[perm_i] = float(np.mean(drawn_cos))
        null_mean_jsd[perm_i] = float(np.mean(drawn_jsd))

    p_global_cos = float((1 + np.sum(null_mean_cos >= obs_mean_cos)) / (N_PERM + 1))
    p_global_jsd = float((1 + np.sum(null_mean_jsd <= obs_mean_jsd)) / (N_PERM + 1))

    # Pairwise audit across all candidate pairs
    triu_i, triu_j = np.triu_indices(n10, k=1)
    all_pair_cos = cos_mat10[triu_i, triu_j]

    rows = []
    p_ctx_list = []
    p_pos_list = []
    for s1, s2, sp, sim_s in cand_pairs:
        i1, i2 = w2i[s1], w2i[s2]
        c_obs = float(0.5 * (VL[i1] @ VL[i2] + VR[i1] @ VR[i2]))
        j_obs = jsd_base2(pos[s1], pos[s2])
        tab = np.vstack([pos[s1], pos[s2]])
        g_stat, p_pos_g = g_stat_contingency(tab)
        chi2_stat, p_pos_chi2 = chi2_stat_contingency(tab)

        # n = 2,000 context-row permutation (permute context entries of s2's PPMI row vectors)
        vL1, vL2 = VL[i1], VL[i2]
        vR1, vR2 = VR[i1], VR[i2]
        batch_L = rng.permuted(np.broadcast_to(vL2, (N_PERM, len(vL2))).copy(), axis=1)
        batch_R = rng.permuted(np.broadcast_to(vR2, (N_PERM, len(vR2))).copy(), axis=1)
        c_perms = 0.5 * ((batch_L @ vL1) + (batch_R @ vR1))
        p_ctx = float((1 + np.sum(c_perms >= c_obs - 1e-15)) / (N_PERM + 1))

        # Reference: random freq>=10 pair draw
        pair_draws = rng.choice(all_pair_cos, size=N_PERM, replace=True)
        p_ctx_pair_null = float((1 + np.sum(pair_draws >= c_obs - 1e-15)) / (N_PERM + 1))

        p_ctx_list.append(p_ctx)
        p_pos_list.append(p_pos_g)
        rows.append({
            "corpus": corpus_name,
            "sign_1": s1,
            "sign_2": s2,
            "freq_1": int(cnt[s1]),
            "freq_2": int(cnt[s2]),
            "parpola_1": s2p[s1],
            "parpola_2": s2p[s2],
            "same_parpola_parent": sp,
            "sim_struct": round(sim_s, 6),
            "cos_ctx": round(c_obs, 6),
            "JSD_pos": round(j_obs, 6),
            "pos_1": [int(x) for x in pos[s1]],
            "pos_2": [int(x) for x in pos[s2]],
            "G_pos": round(g_stat, 6),
            "p_pos_G": float(p_pos_g),
            "p_pos_chi2": float(p_pos_chi2),
            "p_ctx_perm": float(p_ctx),
            "p_ctx_pair_null_ref": float(p_ctx_pair_null),
        })

    q_ctx = bh_fdr(p_ctx_list)
    q_pos = bh_fdr(p_pos_list)
    flagged = []
    for k, r in enumerate(rows):
        r["q_ctx"] = float(q_ctx[k])
        r["q_pos"] = float(q_pos[k])
        is_cand = bool((r["q_ctx"] <= 0.01) and (r["q_pos"] > 0.05) and (r["JSD_pos"] <= 0.10))
        r["candidate_over_split_allograph"] = is_cand
        if is_cand:
            flagged.append(r)

    rows.sort(key=lambda x: (not x["candidate_over_split_allograph"], x["q_ctx"], -x["cos_ctx"]))
    return {
        "corpus": corpus_name,
        "n_signs_freq_ge_10": len(freq10),
        "n_mapped_freq_ge_10": len(mapped),
        "global_test": {
            "n_same_parpola_pairs": len(same_parent_pairs),
            "obs_mean_cos_ctx": round(obs_mean_cos, 6),
            "null_mean_cos_ctx_mean": round(float(null_mean_cos.mean()), 6),
            "null_mean_cos_ctx_sd": round(float(null_mean_cos.std()), 6),
            "p_cos_ctx_higher": p_global_cos,
            "obs_mean_JSD_pos": round(obs_mean_jsd, 6),
            "null_mean_JSD_pos_mean": round(float(null_mean_jsd.mean()), 6),
            "null_mean_JSD_pos_sd": round(float(null_mean_jsd.std()), 6),
            "p_JSD_pos_lower": p_global_jsd,
        },
        "pairwise_audit": {
            "n_candidate_pairs": len(rows),
            "n_flagged_allographs": len(flagged),
            "flagged_pairs": flagged,
            "all_pairs": rows,
        },
    }


def fast_g_stat(table: np.ndarray) -> float:
    """Fast log-likelihood G-statistic for a 2D contingency table."""
    t = np.asarray(table, dtype=float)
    rs = t.sum(axis=1, keepdims=True)
    cs = t.sum(axis=0, keepdims=True)
    tot = float(t.sum())
    if tot <= 0.0:
        return 0.0
    exp = (rs * cs) / tot
    mask = (t > 0.0) & (exp > 0.0)
    return float(2.0 * np.sum(t[mask] * np.log(t[mask] / exp[mask])))


def two_group_token_test(
    label: str,
    corpus_name: str,
    group_a_signs: list[str],
    group_b_signs: list[str],
    rep: dict[str, Any],
    rng: np.random.Generator,
    permute_ctx: bool = True,
) -> dict[str, Any]:
    """Compare two disjoint sign sets using positional tests, JSD, cos_ctx, and 2,000 token perms."""
    occ_a = [occ for s in group_a_signs for occ in rep["occ_by_sign"].get(s, [])]
    occ_b = [occ for s in group_b_signs for occ in rep["occ_by_sign"].get(s, [])]
    na, nb = len(occ_a), len(occ_b)

    pos_a = np.bincount([o[0] for o in occ_a], minlength=4) if na > 0 else np.zeros(4, dtype=int)
    pos_b = np.bincount([o[0] for o in occ_b], minlength=4) if nb > 0 else np.zeros(4, dtype=int)

    if na == 0 or nb == 0:
        return {
            "label": label,
            "corpus": corpus_name,
            "group_a": group_a_signs,
            "group_b": group_b_signs,
            "n_a": na,
            "n_b": nb,
            "sufficient": False,
            "pos_a": [int(x) for x in pos_a],
            "pos_b": [int(x) for x in pos_b],
        }

    tab = np.vstack([pos_a, pos_b])
    chi2_obs, p_chi2 = chi2_stat_contingency(tab)
    g_obs, p_g = g_stat_contingency(tab)
    _, p_fisher_init = fisher_exact([[int(pos_a[1]), int(na - pos_a[1])], [int(pos_b[1]), int(nb - pos_b[1])]])
    _, p_fisher_med = fisher_exact([[int(pos_a[2]), int(na - pos_a[2])], [int(pos_b[2]), int(nb - pos_b[2])]])
    jsd_obs = jsd_base2(pos_a, pos_b)

    cL2i, cR2i = rep["cL2i"], rep["cR2i"]
    nL, nR = len(cL2i), len(cR2i)
    pooled = occ_a + occ_b
    lc_arr = np.array([cL2i[o[1]] for o in pooled], dtype=int)
    rc_arr = np.array([cR2i[o[2]] for o in pooled], dtype=int)

    lc_tot = np.bincount(lc_arr, minlength=nL).astype(float)
    rc_tot = np.bincount(rc_arr, minlength=nR).astype(float)

    lc_a_obs = np.bincount(lc_arr[:na], minlength=nL).astype(float)
    rc_a_obs = np.bincount(rc_arr[:na], minlength=nR).astype(float)
    cos_obs = group_ppmi_cos(rep, lc_a_obs, rc_a_obs, lc_tot - lc_a_obs, rc_tot - rc_a_obs)

    # Vectorized exact positional permutations via multivariate hypergeometric
    pos_tot = (pos_a + pos_b).astype(int)
    nz_pos = pos_tot > 0
    pa_perm = rng.multivariate_hypergeometric(pos_tot[nz_pos], na, size=N_PERM).astype(float)
    pb_perm = pos_tot[nz_pos][None, :].astype(float) - pa_perm
    pn = pa_perm / float(na)
    qn = pb_perm / float(nb)
    mn = 0.5 * (pn + qn)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(pn > 0.0, pn * np.log2(pn / mn), 0.0).sum(axis=1)
        kl_q = np.where(qn > 0.0, qn * np.log2(qn / mn), 0.0).sum(axis=1)
    perm_jsd = 0.5 * (kl_p + kl_q)

    n_tot = float(na + nb)
    exp_a = (float(na) * pos_tot[nz_pos][None, :]) / n_tot
    exp_b = (float(nb) * pos_tot[nz_pos][None, :]) / n_tot
    perm_chi2 = (((pa_perm - exp_a) ** 2) / exp_a + ((pb_perm - exp_b) ** 2) / exp_b).sum(axis=1)

    p_jsd_perm = float((1 + np.sum(perm_jsd >= jsd_obs - 1e-15)) / (N_PERM + 1))
    p_chi2_perm = float((1 + np.sum(perm_chi2 >= chi2_obs - 1e-12)) / (N_PERM + 1))

    out: dict[str, Any] = {
        "label": label,
        "corpus": corpus_name,
        "group_a": group_a_signs,
        "group_b": group_b_signs,
        "n_a": na,
        "n_b": nb,
        "sufficient": True,
        "pos_a": [int(x) for x in pos_a],
        "pos_b": [int(x) for x in pos_b],
        "initial_share_a": round(float(pos_a[1] / na), 4),
        "initial_share_b": round(float(pos_b[1] / nb), 4),
        "medial_share_a": round(float(pos_a[2] / na), 4),
        "medial_share_b": round(float(pos_b[2] / nb), 4),
        "JSD_pos": round(jsd_obs, 6),
        "cos_ctx": round(cos_obs, 6),
        "chi2_stat": round(chi2_obs, 6),
        "p_chi2": float(p_chi2),
        "G_stat": round(g_obs, 6),
        "p_G": float(p_g),
        "p_fisher_initial": float(p_fisher_init),
        "p_fisher_medial": float(p_fisher_med),
        "p_JSD_perm": p_jsd_perm,
        "p_chi2_perm": p_chi2_perm,
    }

    if permute_ctx:
        nzL = np.where(lc_tot > 0)[0]
        nzR = np.where(rc_tot > 0)[0]
        remapL = np.empty(nL, dtype=int)
        remapL[nzL] = np.arange(len(nzL))
        remapR = np.empty(nR, dtype=int)
        remapR[nzR] = np.arange(len(nzR))
        lc_act = remapL[lc_arr]
        rc_act = remapR[rc_arr]
        lc_tot_act = lc_tot[nzL]
        rc_tot_act = rc_tot[nzR]
        colL_act = rep["colL"][nzL]
        colR_act = rep["colR"][nzR]
        totL = rep["totL"]
        totR = rep["totR"]

        def _batch_cos(cnt_a: np.ndarray, cnt_tot: np.ndarray, col_sums: np.ndarray, tot: float, sum_a: float, sum_b: float) -> np.ndarray:
            cnt_b = cnt_tot[None, :] - cnt_a
            with np.errstate(divide="ignore", invalid="ignore"):
                pmi_a = np.log2((cnt_a * tot) / (sum_a * col_sums[None, :]))
                pmi_b = np.log2((cnt_b * tot) / (sum_b * col_sums[None, :]))
            va = np.where((cnt_a > 0.0) & (pmi_a > 0.0), pmi_a, 0.0)
            vb = np.where((cnt_b > 0.0) & (pmi_b > 0.0), pmi_b, 0.0)
            na_norm = np.linalg.norm(va, axis=1)
            nb_norm = np.linalg.norm(vb, axis=1)
            denom = np.where((na_norm > 0.0) & (nb_norm > 0.0), na_norm * nb_norm, 1.0)
            return (va * vb).sum(axis=1) / denom

        n_tot_i = na + nb
        mL, mR = len(nzL), len(nzR)
        lca_mat = np.zeros((N_PERM, mL), dtype=float)
        rca_mat = np.zeros((N_PERM, mR), dtype=float)
        batch_sz = 250
        for start in range(0, N_PERM, batch_sz):
            bs = min(batch_sz, N_PERM - start)
            keys = rng.random((bs, n_tot_i))
            idx_a = np.argpartition(keys, na, axis=1)[:, :na]
            l_sel = lc_act[idx_a]
            r_sel = rc_act[idx_a]
            for row_i in range(bs):
                lca_mat[start + row_i] = np.bincount(l_sel[row_i], minlength=mL)
                rca_mat[start + row_i] = np.bincount(r_sel[row_i], minlength=mR)

        cos_L_perm = _batch_cos(lca_mat, lc_tot_act, colL_act, totL, float(na), float(nb))
        cos_R_perm = _batch_cos(rca_mat, rc_tot_act, colR_act, totR, float(na), float(nb))
        perm_cos = 0.5 * (cos_L_perm + cos_R_perm)
        out["p_cos_ctx_lower_perm"] = float((1 + np.sum(perm_cos <= cos_obs + 1e-15)) / (N_PERM + 1))
        out["null_cos_ctx_mean"] = round(float(perm_cos.mean()), 6)

    return out


def part_b1_stroke_numeral_audit(
    feat_data: dict[str, Any],
    rep_mayig: dict[str, Any],
    rep_m77: dict[str, Any],
    rep_icit: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Explicit Parpola:121-124 (partial) vs Parpola:144-150 (full) stroke-numeral height audit."""
    p2m = feat_data["p2m"]
    p2w = feat_data["p2w"]

    partial_p = [f"Parpola:{i}" for i in range(121, 125)]
    full_p = [f"Parpola:{i}" for i in range(144, 151)]

    # Exact derived M77 and ICIT counterparts from features/P121..P124.json and P144..P150.json
    partial_m = sorted({m for p in partial_p for m in p2m.get(p, [])})
    full_m = sorted({m for p in full_p for m in p2m.get(p, [])})
    partial_w = sorted({w for p in partial_p for w in p2w.get(p, [])})
    full_w = sorted({w for p in full_p for w in p2w.get(p, [])})

    tests = [
        # mayig
        ("mayig_pooled_P121_124_vs_P144_150", "mayig", partial_p, full_p, rep_mayig),
        ("mayig_1stroke_P121_vs_P144", "mayig", ["Parpola:121"], ["Parpola:144"], rep_mayig),
        ("mayig_2stroke_P122_vs_P145", "mayig", ["Parpola:122"], ["Parpola:145"], rep_mayig),
        ("mayig_3stroke_P123_vs_P147", "mayig", ["Parpola:123"], ["Parpola:147"], rep_mayig),
        ("mayig_4stroke_P124_vs_P150", "mayig", ["Parpola:124"], ["Parpola:150"], rep_mayig),
        # M77
        ("M77_pooled_mapped_P121_124_vs_P144_150", "M77", partial_m, full_m, rep_m77),
        ("M77_1stroke_P121_vs_P144", "M77", sorted(p2m["Parpola:121"]), sorted(p2m["Parpola:144"]), rep_m77),
        ("M77_2stroke_P122_vs_P145", "M77", sorted(p2m["Parpola:122"]), sorted(p2m["Parpola:145"]), rep_m77),
        ("M77_3stroke_P123_vs_P147", "M77", sorted(p2m["Parpola:123"]), sorted(p2m["Parpola:147"]), rep_m77),
        ("M77_4stroke_P124_vs_P150", "M77", sorted(p2m["Parpola:124"]), sorted(p2m["Parpola:150"]), rep_m77),
        # ICIT (derived + explicit ICIT:001..004 vs ICIT:031..035)
        ("ICIT_pooled_mapped_P121_124_vs_P144_150", "ICIT", partial_w, full_w, rep_icit),
        ("ICIT_explicit_001_004_vs_031_035", "ICIT", ["ICIT:001", "ICIT:002", "ICIT:003", "ICIT:004"], ["ICIT:031", "ICIT:032", "ICIT:033", "ICIT:034", "ICIT:035"], rep_icit),
        ("ICIT_1stroke_001_vs_031", "ICIT", sorted(p2w["Parpola:121"]), sorted(p2w["Parpola:144"]), rep_icit),
        ("ICIT_2stroke_002_vs_032", "ICIT", sorted(p2w["Parpola:122"]), sorted(p2w["Parpola:145"]), rep_icit),
        ("ICIT_3stroke_003_vs_033", "ICIT", sorted(p2w["Parpola:123"]), sorted(p2w["Parpola:147"]), rep_icit),
        ("ICIT_4stroke_mapped_004_014_vs_034", "ICIT", sorted(p2w["Parpola:124"]), sorted(p2w["Parpola:150"]), rep_icit),
        ("ICIT_4stroke_strict_004_vs_034", "ICIT", ["ICIT:004"], ["ICIT:034"], rep_icit),
    ]

    results = [two_group_token_test(lbl, corp, ga, gb, rep, rng) for lbl, corp, ga, gb, rep in tests]
    suff_idx = [i for i, r in enumerate(results) if r["sufficient"]]
    q_jsd = bh_fdr([results[i]["p_JSD_perm"] for i in suff_idx])
    q_chi2 = bh_fdr([results[i]["p_chi2_perm"] for i in suff_idx])
    q_cos = bh_fdr([results[i]["p_cos_ctx_lower_perm"] for i in suff_idx])
    for pos_i, idx in enumerate(suff_idx):
        results[idx]["q_JSD_perm"] = float(q_jsd[pos_i])
        results[idx]["q_chi2_perm"] = float(q_chi2[pos_i])
        results[idx]["q_cos_ctx_lower_perm"] = float(q_cos[pos_i])

    return {
        "derived_mapping": {
            "partial_Parpola": partial_p,
            "full_Parpola": full_p,
            "partial_M77": partial_m,
            "full_M77": full_m,
            "partial_ICIT_mapped": partial_w,
            "full_ICIT_mapped": full_w,
            "note_ICIT_035": "ICIT:035 maps to Parpola:151 (Five adjacent simple tall vertical strokes; M77:096)",
        },
        "tests": results,
    }


def part_b2_intrasign_feature_split(
    feat_tokens: list[tuple[str, str, tuple[int, ...], int]],
    feat_data: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Test whether non-default Parpola feature-vector states partition {initial, medial, final}."""
    p_meta = feat_data["p_meta"]
    by_sign: dict[str, list[tuple[str, tuple[int, ...]]]] = collections.defaultdict(list)
    for pid, slot, state, _dmg in feat_tokens:
        by_sign[pid].append((slot, state))

    cands = []
    for pid, recs in sorted(by_sign.items()):
        if len(recs) < MIN_FREQ:
            continue
        if len(p_meta.get(pid, {}).get("features", [])) == 0:
            continue
        states = {st for _, st in recs}
        if len(states) >= 2:
            cands.append(pid)

    rows = []
    p_g_perm_list = []
    slot_map = {"initial": 0, "medial": 1, "final": 2}
    for pid in cands:
        recs = [(sl, st) for sl, st in by_sign[pid] if sl in slot_map]
        n_total = len(by_sign[pid])
        n_solo = n_total - len(recs)
        states_sorted = sorted({st for _, st in recs})
        st2i = {st: i for i, st in enumerate(states_sorted)}
        st_arr = np.array([st2i[st] for _, st in recs], dtype=int)
        sl_arr = np.array([slot_map[sl] for sl, _ in recs], dtype=int)

        tab = np.zeros((len(states_sorted), 3), dtype=int)
        for si, li in zip(st_arr, sl_arr):
            tab[si, li] += 1
        g_obs, p_g_asym = g_stat_contingency(tab)

        if g_obs == 0.0:
            p_perm = 1.0
        else:
            n_ge = 0
            for _ in range(N_PERM):
                perm_st = rng.permutation(st_arr)
                ptab = np.zeros((len(states_sorted), 3), dtype=int)
                np.add.at(ptab, (perm_st, sl_arr), 1)
                g_p = fast_g_stat(ptab)
                if g_p >= g_obs - 1e-12:
                    n_ge += 1
            p_perm = float((1 + n_ge) / (N_PERM + 1))

        p_g_perm_list.append(p_perm)
        rows.append({
            "sign": pid,
            "description": p_meta[pid].get("description", ""),
            "n_tokens_total": n_total,
            "n_solo": n_solo,
            "n_imf": len(recs),
            "n_feature_states": len(states_sorted),
            "slot_totals_imf": [int(x) for x in tab.sum(axis=0)],
            "G_stat": round(g_obs, 6),
            "p_G_asymptotic": float(p_g_asym),
            "p_G_perm": p_perm,
        })

    q_bh = bh_fdr(p_g_perm_list)
    flagged = []
    for k, r in enumerate(rows):
        r["q_BH"] = float(q_bh[k])
        r["significant_q_le_001"] = bool(r["q_BH"] <= 0.01)
        if r["significant_q_le_001"]:
            flagged.append(r)

    rows.sort(key=lambda x: (x["q_BH"], -x["G_stat"]))
    return {
        "n_signs_tested": len(rows),
        "n_significant_q_le_001": len(flagged),
        "significant_signs": flagged,
        "all_tested_signs": rows,
    }


def part_b3_cross_catalog_undersplit(
    feat_data: dict[str, Any],
    rep_icit: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Audit M77/Parpola entries mapping to >=2 ICIT signs (freq >= 10) for positional splits."""
    cnt = rep_icit["cnt"]
    pos = rep_icit["pos"]
    p2w = feat_data["p2w"]
    p2m = feat_data["p2m"]

    m2w: dict[str, set[str]] = collections.defaultdict(set)
    for pid, ms in p2m.items():
        ws = p2w.get(pid, [])
        for m in ms:
            m2w[m].update(ws)

    def _run_parent_map(parent_type: str, mapping: dict[str, list[str]]) -> dict[str, Any]:
        multi_parents = {}
        for parent, ws in sorted(mapping.items()):
            valid = sorted(w for w in set(ws) if cnt.get(w, 0) >= MIN_FREQ)
            if len(valid) >= 2:
                multi_parents[parent] = valid

        group_rows = []
        p_grp_list = []
        pair_rows = []
        p_pair_list = []
        for parent, ws in multi_parents.items():
            # Multi-way contingency across all children
            tab = np.vstack([pos[w] for w in ws])
            g_grp, p_g_grp = g_stat_contingency(tab)
            chi2_grp, p_chi2_grp = chi2_stat_contingency(tab)
            # Permutation test for multi-way G-stat
            pooled_slots = np.concatenate([
                np.array([o[0] for o in rep_icit["occ_by_sign"][w]], dtype=int) for w in ws
            ])
            labels = np.concatenate([
                np.full(cnt[w], idx, dtype=int) for idx, w in enumerate(ws)
            ])
            n_ge = 0
            for _ in range(N_PERM):
                plab = rng.permutation(labels)
                ptab = np.zeros((len(ws), 4), dtype=int)
                np.add.at(ptab, (plab, pooled_slots), 1)
                gp = fast_g_stat(ptab)
                if gp >= g_grp - 1e-12:
                    n_ge += 1
            p_grp_perm = float((1 + n_ge) / (N_PERM + 1))
            p_grp_list.append(p_grp_perm)
            group_rows.append({
                "parent_type": parent_type,
                "parent": parent,
                "icit_children": ws,
                "child_freqs": {w: int(cnt[w]) for w in ws},
                "G_stat": round(g_grp, 6),
                "p_G_asymptotic": float(p_g_grp),
                "chi2_stat": round(chi2_grp, 6),
                "p_chi2_asymptotic": float(p_chi2_grp),
                "p_G_perm": p_grp_perm,
            })

            # Pairwise tests within parent
            for i, w1 in enumerate(ws):
                for w2 in ws[i + 1 :]:
                    res = two_group_token_test(
                        f"{parent}:{w1}_vs_{w2}", "ICIT", [w1], [w2], rep_icit, rng, permute_ctx=False
                    )
                    res["parent_type"] = parent_type
                    res["parent"] = parent
                    pair_rows.append(res)
                    p_pair_list.append(res["p_JSD_perm"])

        q_grp = bh_fdr(p_grp_list)
        for k, r in enumerate(group_rows):
            r["q_BH_group"] = float(q_grp[k])

        q_pair = bh_fdr(p_pair_list)
        flagged = []
        for k, r in enumerate(pair_rows):
            r["q_BH"] = float(q_pair[k])
            is_under = bool((r["q_BH"] <= 0.01) and (r["JSD_pos"] >= 0.15))
            r["candidate_under_split"] = is_under
            if is_under:
                flagged.append(r)

        group_rows.sort(key=lambda x: (x["q_BH_group"], -x["G_stat"]))
        pair_rows.sort(key=lambda x: (not x["candidate_under_split"], x["q_BH"], -x["JSD_pos"]))
        return {
            "n_parents_multi_icit": len(group_rows),
            "n_pairwise_tests": len(pair_rows),
            "n_flagged_under_split_pairs": len(flagged),
            "flagged_pairs": flagged,
            "parent_multiway_tests": group_rows,
            "all_pairwise_tests": pair_rows,
        }

    parpola_res = _run_parent_map("Parpola", p2w)
    m77_res = _run_parent_map("M77", {m: sorted(ws) for m, ws in m2w.items()})
    return {"Parpola_to_ICIT": parpola_res, "M77_to_ICIT": m77_res}


def run_sensitivity_breaker_free(
    feat_data: dict[str, Any],
    corpora: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Secondary sensitivity check restricted to strictly breaker-free / complete inscriptions."""
    rep_m77_clean = build_representations(corpora["M77"]["segs_clean"])
    rep_icit_clean = build_representations(corpora["ICIT"]["segs_clean"])
    rep_mayig_clean = build_representations(corpora["mayig"]["segs_clean"])

    part_a_m77 = part_a_over_split_audit("M77_clean", rep_m77_clean, feat_data["m2p"], feat_data, rng)
    part_a_icit = part_a_over_split_audit("ICIT_clean", rep_icit_clean, feat_data["w2p"], feat_data, rng)
    stroke_clean = part_b1_stroke_numeral_audit(feat_data, rep_mayig_clean, rep_m77_clean, rep_icit_clean, rng)

    return {
        "corpus_sizes_clean": {
            "mayig_segments": rep_mayig_clean["n_segments"],
            "mayig_tokens": rep_mayig_clean["n_tokens"],
            "M77_segments": rep_m77_clean["n_segments"],
            "M77_tokens": rep_m77_clean["n_tokens"],
            "ICIT_segments": rep_icit_clean["n_segments"],
            "ICIT_tokens": rep_icit_clean["n_tokens"],
        },
        "part_a_global": {
            "M77_clean": part_a_m77["global_test"],
            "M77_clean_flagged_n": part_a_m77["pairwise_audit"]["n_flagged_allographs"],
            "ICIT_clean": part_a_icit["global_test"],
            "ICIT_clean_flagged_n": part_a_icit["pairwise_audit"]["n_flagged_allographs"],
        },
        "part_b1_stroke_pooled": [
            {
                "label": t["label"],
                "n_a": t["n_a"],
                "n_b": t["n_b"],
                "JSD_pos": t.get("JSD_pos"),
                "cos_ctx": t.get("cos_ctx"),
                "p_JSD_perm": t.get("p_JSD_perm"),
                "q_JSD_perm": t.get("q_JSD_perm"),
            }
            for t in stroke_clean["tests"]
            if "pooled" in t["label"] or "explicit" in t["label"]
        ],
    }


def write_markdown_report(report: dict[str, Any]) -> None:
    """Render concise, verifiable Markdown report from JSON output."""
    cs = report["corpus_summary"]
    pa_m77 = report["part_a_over_split"]["M77"]
    pa_icit = report["part_a_over_split"]["ICIT"]
    pb1 = report["part_b1_stroke_numeral_audit"]
    pb2 = report["part_b2_intrasign_feature_split"]
    pb3 = report["part_b3_cross_catalog_undersplit"]
    sens = report["sensitivity_breaker_free"]

    lines = [
        "# Experiment 2: Feature-Vector × Distributional Allograph Audit",
        "",
        f"- **Seed:** `{SEED}` | **Permutations:** `{N_PERM}` | **Min Frequency:** `{MIN_FREQ}` | **Structural Threshold:** `sim_struct >= {SIM_STRUCT_THRESH}`",
        "- **Strict Sign-System Isolation:** Raw IDs kept isolated with `M77:`, `Parpola:`, and `ICIT:` prefixes.",
        "",
        "## 1. Corpus & Feature Catalog Summary",
        "| Corpus | Undamaged Segments | Tokens | Sign Types | Types (`freq >= 10`) |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| `mayig` (CISI MD unicorn seals, reversed to reading order) | {cs['mayig']['n_segments']} | {cs['mayig']['n_tokens']} | {cs['mayig']['n_types']} | {cs['mayig']['n_types_freq_ge_10']} |",
        f"| `M77` (split on `MSg0`) | {cs['M77']['n_segments']} | {cs['M77']['n_tokens']} | {cs['M77']['n_types']} | {cs['M77']['n_types_freq_ge_10']} |",
        f"| `ICIT` (reversed `/` parts, split on `000`/`999`) | {cs['ICIT']['n_segments']} | {cs['ICIT']['n_tokens']} | {cs['ICIT']['n_types']} | {cs['ICIT']['n_types_freq_ge_10']} |",
        "",
        f"Feature JSON files loaded: `{cs['features']['total_feature_jsons']}` (`{cs['features']['parpola_sign_jsons']}` `P*.json`).",
        "",
        "## 2. Part (a): Over-Split Allograph Candidates (`same_parpola_parent` / `sim_struct >= 0.60`)",
        "### Global Test (Frequency-Bin-Matched Null, `n = 2,000`)",
        "| Corpus | `same_parpola_parent` Pairs | Obs Mean `cos_ctx` | Null Mean ± SD | `p_cos_ctx` | Obs Mean `JSD_pos` | Null Mean ± SD | `p_JSD_pos` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname, pa in [("M77", pa_m77), ("ICIT", pa_icit)]:
        g = pa["global_test"]
        lines.append(
            f"| `{cname}` | {g['n_same_parpola_pairs']} | {g['obs_mean_cos_ctx']:.4f} | "
            f"{g['null_mean_cos_ctx_mean']:.4f} ± {g['null_mean_cos_ctx_sd']:.4f} | {g['p_cos_ctx_higher']:.6f} | "
            f"{g['obs_mean_JSD_pos']:.4f} | {g['null_mean_JSD_pos_mean']:.4f} ± {g['null_mean_JSD_pos_sd']:.4f} | {g['p_JSD_pos_lower']:.6f} |"
        )

    lines.extend([
        "",
        "### Pairwise Allograph Audit (`q_ctx <= 0.01` AND `q_pos > 0.05` AND `JSD_pos <= 0.10`)",
        f"- **M77:** `{pa_m77['pairwise_audit']['n_candidate_pairs']}` candidate pairs tested -> **`{pa_m77['pairwise_audit']['n_flagged_allographs']}`** flagged.",
        f"- **ICIT:** `{pa_icit['pairwise_audit']['n_candidate_pairs']}` candidate pairs tested -> **`{pa_icit['pairwise_audit']['n_flagged_allographs']}`** flagged.",
        "",
    ])
    for cname, pa in [("M77", pa_m77), ("ICIT", pa_icit)]:
        fl = pa["pairwise_audit"]["flagged_pairs"]
        if fl:
            lines.append(f"#### Flagged Candidate Over-Split Allographs (`{cname}`)")
            lines.append("| Pair | Freqs | `same_parpola_parent` | `sim_struct` | `cos_ctx` | `q_ctx` | `JSD_pos` | `q_pos` |")
            lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |")
            for r in fl:
                lines.append(
                    f"| `{r['sign_1']}` vs `{r['sign_2']}` | {r['freq_1']} / {r['freq_2']} | {r['same_parpola_parent']} | "
                    f"{r['sim_struct']:.3f} | {r['cos_ctx']:.3f} | {r['q_ctx']:.4g} | {r['JSD_pos']:.3f} | {r['q_pos']:.4g} |"
                )
            lines.append("")

    lines.extend([
        "## 3. Part (b1): Explicit Parpola Stroke-Numeral Height Audit (`Parpola:121-124` Partial vs `Parpola:144-150` Full)",
        "| Test | Corpus | `n_partial` / `n_full` | Init % (P / F) | Med % (P / F) | `JSD_pos` | `cos_ctx` | `p_chi2` | `q_JSD_perm` | `q_cos_lower` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for t in pb1["tests"]:
        if not t["sufficient"]:
            lines.append(f"| `{t['label']}` | `{t['corpus']}` | {t['n_a']} / {t['n_b']} | — | — | — | — | — | insufficient | — |")
        else:
            lines.append(
                f"| `{t['label']}` | `{t['corpus']}` | {t['n_a']} / {t['n_b']} | "
                f"{100*t['initial_share_a']:.1f}% / {100*t['initial_share_b']:.1f}% | "
                f"{100*t['medial_share_a']:.1f}% / {100*t['medial_share_b']:.1f}% | "
                f"{t['JSD_pos']:.3f} | {t['cos_ctx']:.3f} | {t['p_chi2']:.4g} | {t['q_JSD_perm']:.4g} | {t['q_cos_ctx_lower_perm']:.4g} |"
            )

    lines.extend([
        "",
        "## 4. Part (b2): Intra-Sign Feature-Vector Split Audit (`mayig`)",
        f"- Signs tested (`freq >= 10` and `>= 2` non-default feature states, excluding `[damage, line, uncertainty]`): **`{pb2['n_signs_tested']}`**",
        f"- Significant at `q_BH <= 0.01`: **`{pb2['n_significant_q_le_001']}`**",
        "",
        "| Sign | `n_imf` (`n_total`) | Feature States | `G_stat` | `p_G_perm` | `q_BH` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in pb2["all_tested_signs"][:10]:
        lines.append(
            f"| `{r['sign']}` | {r['n_imf']} ({r['n_tokens_total']}) | {r['n_feature_states']} | "
            f"{r['G_stat']:.3f} | {r['p_G_perm']:.4f} | {r['q_BH']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Part (b3): Cross-Catalog Under-Split Audit (`M77`/`Parpola` -> Multiple `ICIT` Signs, `freq >= 10`)",
        f"- **`Parpola -> ICIT`:** `{pb3['Parpola_to_ICIT']['n_parents_multi_icit']}` Parpola signs (`{pb3['Parpola_to_ICIT']['n_pairwise_tests']}` pairs) -> **`{pb3['Parpola_to_ICIT']['n_flagged_under_split_pairs']}`** flagged (`q_BH <= 0.01` AND `JSD_pos >= 0.15`).",
        f"- **`M77 -> ICIT`:** `{pb3['M77_to_ICIT']['n_parents_multi_icit']}` M77 signs (`{pb3['M77_to_ICIT']['n_pairwise_tests']}` pairs) -> **`{pb3['M77_to_ICIT']['n_flagged_under_split_pairs']}`** flagged (`q_BH <= 0.01` AND `JSD_pos >= 0.15`).",
        "",
    ])
    for label, sub in [("Parpola -> ICIT", pb3["Parpola_to_ICIT"]), ("M77 -> ICIT", pb3["M77_to_ICIT"])]:
        fl = sub["flagged_pairs"]
        if fl:
            lines.append(f"#### Flagged Under-Split Pairs (`{label}`)")
            lines.append("| Parent | `ICIT` Pair | Freqs | `JSD_pos` | `cos_ctx` | `p_G` | `q_BH` |")
            lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
            for r in fl:
                lines.append(
                    f"| `{r['parent']}` | `{r['group_a'][0]}` vs `{r['group_b'][0]}` | {r['n_a']} / {r['n_b']} | "
                    f"{r['JSD_pos']:.3f} | {r['cos_ctx']:.3f} | {r['p_G']:.4g} | {r['q_BH']:.4g} |"
                )
            lines.append("")

    lines.extend([
        "## 6. Secondary Sensitivity Check (Strictly Breaker-Free & Complete Inscriptions)",
        f"- Clean segments: `mayig`={sens['corpus_sizes_clean']['mayig_segments']} ({sens['corpus_sizes_clean']['mayig_tokens']} tok), "
        f"`M77`={sens['corpus_sizes_clean']['M77_segments']} ({sens['corpus_sizes_clean']['M77_tokens']} tok), "
        f"`ICIT`={sens['corpus_sizes_clean']['ICIT_segments']} ({sens['corpus_sizes_clean']['ICIT_tokens']} tok).",
        f"- Clean Part (a) Global `M77`: `mean_cos_ctx={sens['part_a_global']['M77_clean']['obs_mean_cos_ctx']:.4f}` (`p={sens['part_a_global']['M77_clean']['p_cos_ctx_higher']:.6f}`), "
        f"`mean_JSD_pos={sens['part_a_global']['M77_clean']['obs_mean_JSD_pos']:.4f}` (`p={sens['part_a_global']['M77_clean']['p_JSD_pos_lower']:.6f}`); flagged={sens['part_a_global']['M77_clean_flagged_n']}.",
        f"- Clean Part (a) Global `ICIT`: `mean_cos_ctx={sens['part_a_global']['ICIT_clean']['obs_mean_cos_ctx']:.4f}` (`p={sens['part_a_global']['ICIT_clean']['p_cos_ctx_higher']:.6f}`), "
        f"`mean_JSD_pos={sens['part_a_global']['ICIT_clean']['obs_mean_JSD_pos']:.4f}` (`p={sens['part_a_global']['ICIT_clean']['p_JSD_pos_lower']:.6f}`); flagged={sens['part_a_global']['ICIT_clean_flagged_n']}.",
    ])
    for sp in sens["part_b1_stroke_pooled"]:
        lines.append(
            f"- Clean Stroke Pooled `{sp['label']}` (`n={sp['n_a']}/{sp['n_b']}`): `JSD_pos={sp['JSD_pos']:.3f}`, `cos_ctx={sp['cos_ctx']:.3f}`, `q_JSD_perm={sp['q_JSD_perm']:.4g}`."
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    rng = np.random.default_rng(SEED)
    feat_data = load_parpola_features()
    corpora = load_corpora()

    rep_mayig = build_representations(corpora["mayig"]["segs"])
    rep_m77 = build_representations(corpora["M77"]["segs"])
    rep_icit = build_representations(corpora["ICIT"]["segs"])

    part_a_m77 = part_a_over_split_audit("M77", rep_m77, feat_data["m2p"], feat_data, rng)
    part_a_icit = part_a_over_split_audit("ICIT", rep_icit, feat_data["w2p"], feat_data, rng)

    part_b1 = part_b1_stroke_numeral_audit(feat_data, rep_mayig, rep_m77, rep_icit, rng)
    part_b2 = part_b2_intrasign_feature_split(corpora["mayig"]["feat_tokens"], feat_data, rng)
    part_b3 = part_b3_cross_catalog_undersplit(feat_data, rep_icit, rng)
    sensitivity = run_sensitivity_breaker_free(feat_data, corpora, rng)

    report = {
        "experiment": "exp02_allograph_clustering",
        "seed": SEED,
        "n_perm": N_PERM,
        "min_freq": MIN_FREQ,
        "sim_struct_threshold": SIM_STRUCT_THRESH,
        "corpus_summary": {
            "features": {
                "total_feature_jsons": feat_data["total_feature_jsons"],
                "parpola_sign_jsons": feat_data["parpola_sign_jsons"],
            },
            "mayig": {
                "n_files": corpora["mayig"]["files"],
                "n_sides": corpora["mayig"]["sides"],
                "n_segments": rep_mayig["n_segments"],
                "n_tokens": rep_mayig["n_tokens"],
                "n_types": rep_mayig["n_types"],
                "n_types_freq_ge_10": sum(1 for c in rep_mayig["cnt"].values() if c >= MIN_FREQ),
            },
            "M77": {
                "n_rows": corpora["M77"]["rows"],
                "n_segments": rep_m77["n_segments"],
                "n_tokens": rep_m77["n_tokens"],
                "n_types": rep_m77["n_types"],
                "n_types_freq_ge_10": sum(1 for c in rep_m77["cnt"].values() if c >= MIN_FREQ),
            },
            "ICIT": {
                "n_rows": corpora["ICIT"]["rows"],
                "n_segments": rep_icit["n_segments"],
                "n_tokens": rep_icit["n_tokens"],
                "n_types": rep_icit["n_types"],
                "n_types_freq_ge_10": sum(1 for c in rep_icit["cnt"].values() if c >= MIN_FREQ),
            },
        },
        "part_a_over_split": {
            "M77": part_a_m77,
            "ICIT": part_a_icit,
        },
        "part_b1_stroke_numeral_audit": part_b1,
        "part_b2_intrasign_feature_split": part_b2,
        "part_b3_cross_catalog_undersplit": part_b3,
        "sensitivity_breaker_free": sensitivity,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(report)
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
