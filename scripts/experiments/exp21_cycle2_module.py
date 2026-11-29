"""
Cycle 2 Module for Experiment 21:
  - H2a: Bridge-Specific Left Headers x Shared/Interchangeable Right Core Pool
         (MI asymmetry, 5-fold stratified CV Multinomial NB with 2,000 perms, JSD asymmetry)
  - H2b: [Stem + 741] vs. [Stem + 740] Chained-Clause / Mod-905 Linker Test
         (L_imm JSD/cosine vs final_740/medial_740/002/001, verbatim stem reuse before 740,
          medial 740 bridge profile, top-15 exact L_block stem audit)
"""
from __future__ import annotations

import sys as _rel_sys, pathlib as _rel_pathlib
_REL_EXP_DIR = _rel_pathlib.Path(__file__).resolve().parent
_REL_SCRIPTS_DIR = _REL_EXP_DIR.parent
for _p in (str(_REL_SCRIPTS_DIR), str(_REL_EXP_DIR)):
    if _p not in _rel_sys.path:
        _rel_sys.path.insert(0, _p)

import collections
import math
from typing import Any

import numpy as np

import corpus_clean as cc  # noqa: E402
import exp21_autonomous_bridge_anatomy as e21  # noqa: E402

SEED_C2 = 20262122
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12


def p_perm_ge_safe(obs: float, arr: np.ndarray) -> tuple[float, float, str]:
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - mu) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_val = float((int(np.sum(arr >= obs - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - mu) / sd) if sd > TOL else 0.0
    return p_val, z, "OK"


def jsd_bits_from_counters(c1: collections.Counter[str], c2: collections.Counter[str]) -> float:
    n1 = float(sum(c1.values()))
    n2 = float(sum(c2.values()))
    if n1 <= 0 or n2 <= 0:
        return 0.0
    keys = set(c1.keys()) | set(c2.keys())
    jsd = 0.0
    for k in keys:
        p = c1[k] / n1
        q = c2[k] / n2
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return float(max(0.0, min(1.0, jsd)))


def cosine_from_counters(c1: collections.Counter[str], c2: collections.Counter[str]) -> float:
    keys = set(c1.keys()) & set(c2.keys())
    if not keys:
        return 0.0
    num = sum(float(c1[k]) * float(c2[k]) for k in keys)
    n1 = math.sqrt(sum(float(v) * float(v) for v in c1.values()))
    n2 = math.sqrt(sum(float(v) * float(v) for v in c2.values()))
    if n1 <= TOL or n2 <= TOL:
        return 0.0
    return float(num / (n1 * n2))


def compute_mi_bits_occ_tokens(
    token_lists: list[tuple[str, ...]],
    labels: np.ndarray,
    n_classes: int,
) -> float:
    """Plug-in MI(token; bridge_label) in bits across token occurrences."""
    # Map tokens to 0..V-1 once or dynamically via Counter
    joint: dict[str, np.ndarray] = {}
    tot_c = np.zeros(n_classes, dtype=np.float64)
    tot = 0.0
    for toks, lbl in zip(token_lists, labels.tolist()):
        for t in toks:
            arr = joint.get(t)
            if arr is None:
                arr = np.zeros(n_classes, dtype=np.float64)
                joint[t] = arr
            arr[lbl] += 1.0
            tot_c[lbl] += 1.0
            tot += 1.0
    if tot <= 0:
        return 0.0
    mi = 0.0
    for arr in joint.values():
        px = float(np.sum(arr)) / tot
        for c in range(n_classes):
            if arr[c] > 0:
                pxy = float(arr[c]) / tot
                py = float(tot_c[c]) / tot
                mi += pxy * math.log2(pxy / (px * py))
    return float(max(0.0, mi))


def encode_sparse_matrix(token_lists: list[tuple[str, ...]]) -> np.ndarray:
    vocab = sorted({t for tl in token_lists for t in tl})
    t2i = {t: i for i, t in enumerate(vocab)}
    mat = np.zeros((len(token_lists), len(vocab)), dtype=np.float64)
    for r_idx, tl in enumerate(token_lists):
        for t in tl:
            mat[r_idx, t2i[t]] += 1.0
    return mat


def stratified_k_folds(labels: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in sorted(set(labels.tolist())):
        idxs = np.where(labels == cls)[0]
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs.tolist()):
            folds[pos % k].append(idx)
    return [np.array(sorted(f), dtype=np.int32) for f in folds]


def eval_5fold_nb(
    mat: np.ndarray,
    labels: np.ndarray,
    folds: list[np.ndarray],
    n_classes: int = 3,
    alpha: float = 0.5,
) -> tuple[float, float, np.ndarray]:
    """Fast 5-fold CV Multinomial NB with uniform class prior and zero train-test leak."""
    n = len(labels)
    preds = np.empty(n, dtype=np.int32)
    y_onehot = np.zeros((n, n_classes), dtype=np.float64)
    y_onehot[np.arange(n), labels] = 1.0
    tot_counts = mat.T @ y_onehot  # (V, C)

    for f_idxs in folds:
        test_mat = mat[f_idxs]
        test_y = y_onehot[f_idxs]
        train_counts = tot_counts - (test_mat.T @ test_y)  # (V, C)
        v_train = float(np.sum(np.sum(train_counts, axis=1) > 0))
        v_train = max(1.0, v_train)
        col_sums = np.sum(train_counts, axis=0, keepdims=True)
        log_probs = np.log((train_counts + alpha) / (col_sums + alpha * v_train))
        scores = test_mat @ log_probs
        preds[f_idxs] = np.argmax(scores, axis=1)

    recalls = []
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((labels == c) & (preds == c)))
        fn = float(np.sum((labels == c) & (preds != c)))
        fp = float(np.sum((labels != c) & (preds == c)))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)

    bal_acc = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    correct_vec = (preds == labels).astype(np.float64)
    return bal_acc, macro_f1, correct_vec


def run_h2a_for_inventory(
    inv: str,
    seal_s_ge4: list[dict[str, Any]],
    bridge_codes: tuple[str, ...],
    sl: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    btoks = [cc.map_icit_seq((f"ICIT:{c}",), inv, sl)[0] for c in bridge_codes]
    b2idx = {b: i for i, b in enumerate(btoks)}
    bset = set(btoks)

    all_occs: list[dict[str, Any]] = []
    multi_bridge_seqs: list[dict[str, Any]] = []
    for rec in seal_s_ge4:
        seq = tuple(rec["seq"])
        L = len(seq)
        hits = [(i, seq[i]) for i in range(1, L - 1) if seq[i] in bset]
        if len(hits) > 1:
            multi_bridge_seqs.append({"id": rec["id"], "seq": list(seq), "hits": hits})
        is_excl = len(hits) == 1
        for i, btok in hits:
            all_occs.append({
                "id": rec["id"],
                "seq": seq,
                "bridge": btok,
                "b_idx": b2idx[btok],
                "exclusive": is_excl,
                "L_block": seq[:i],
                "L_imm": (seq[i - 1],),
                "R_core": seq[i + 1 : -1],
                "R_imm": (seq[i + 1],),
                "R_block": seq[i + 1 :],
            })

    excl_occs = [o for o in all_occs if o["exclusive"]]
    excl_core_occs = [o for o in excl_occs if len(o["R_core"]) >= 1]
    all_core_occs = [o for o in all_occs if len(o["R_core"]) >= 1]

    def analyze_occ_subset(sub_name: str, occs: list[dict[str, Any]]) -> dict[str, Any]:
        labels = np.array([o["b_idx"] for o in occs], dtype=np.int32)
        n_cls = len(btoks)
        l_blks = [o["L_block"] for o in occs]
        l_imms = [o["L_imm"] for o in occs]
        r_cores = [o["R_core"] for o in occs]
        r_imms = [o["R_imm"] for o in occs]
        r_blks = [o["R_block"] for o in occs]

        # Test 1: MI & MI asymmetry
        obs_mi = {
            "MI_L_imm": compute_mi_bits_occ_tokens(l_imms, labels, n_cls),
            "MI_R_imm": compute_mi_bits_occ_tokens(r_imms, labels, n_cls),
            "MI_L_block": compute_mi_bits_occ_tokens(l_blks, labels, n_cls),
            "MI_R_core": compute_mi_bits_occ_tokens(r_cores, labels, n_cls),
            "MI_R_block": compute_mi_bits_occ_tokens(r_blks, labels, n_cls),
        }
        obs_mi["Delta_MI_imm_L_minus_R"] = obs_mi["MI_L_imm"] - obs_mi["MI_R_imm"]
        obs_mi["Delta_MI_blk_L_minus_R_core"] = obs_mi["MI_L_block"] - obs_mi["MI_R_core"]

        # Pre-encode fast integer matrices for MI? Even simpler: fast joint bincount on integer token IDs
        def fast_mi_from_toks(tlists: list[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray]:
            vocab = sorted({t for tl in tlists for t in tl})
            t2i = {t: k for k, t in enumerate(vocab)}
            occ_tids = [np.array([t2i[t] for t in tl], dtype=np.int32) for tl in tlists]
            flat_t = np.concatenate(occ_tids) if occ_tids else np.zeros(0, dtype=np.int32)
            flat_occ = np.concatenate([np.full(len(tl), idx, dtype=np.int32) for idx, tl in enumerate(tlists)])
            return flat_t, flat_occ, len(vocab)

        enc_mi = {
            "MI_L_imm": fast_mi_from_toks(l_imms),
            "MI_R_imm": fast_mi_from_toks(r_imms),
            "MI_L_block": fast_mi_from_toks(l_blks),
            "MI_R_core": fast_mi_from_toks(r_cores),
            "MI_R_block": fast_mi_from_toks(r_blks),
        }

        def mi_from_encoded(flat_t: np.ndarray, flat_occ: np.ndarray, v_len: int, lbls: np.ndarray) -> float:
            tot = float(len(flat_t))
            if tot <= 0:
                return 0.0
            flat_y = lbls[flat_occ]
            joint = np.bincount(flat_t * n_cls + flat_y, minlength=v_len * n_cls).reshape(v_len, n_cls).astype(np.float64)
            px = np.sum(joint, axis=1, keepdims=True) / tot
            py = np.sum(joint, axis=0, keepdims=True) / tot
            pxy = joint / tot
            mask = pxy > 0
            return float(max(0.0, np.sum(pxy[mask] * np.log2(pxy[mask] / (px * py)[mask]))))

        null_mi: dict[str, list[float]] = {k: [] for k in obs_mi}
        null_flip_delta_blk: list[float] = []

        # Test 2: 5-fold Stratified CV Multinomial NB
        folds = stratified_k_folds(labels, 5, np.random.default_rng(SEED_C2))
        feat_mats = {
            "L_block": encode_sparse_matrix(l_blks),
            "L_imm": encode_sparse_matrix(l_imms),
            "R_core": encode_sparse_matrix(r_cores),
            "R_imm": encode_sparse_matrix(r_imms),
            "R_block": encode_sparse_matrix(r_blks),
        }
        obs_cv: dict[str, dict[str, Any]] = {}
        obs_correct: dict[str, np.ndarray] = {}
        for fn, fmat in feat_mats.items():
            bacc, mf1, cvec = eval_5fold_nb(fmat, labels, folds, n_classes=n_cls)
            obs_cv[fn] = {"bal_acc": bacc, "macro_f1": mf1}
            obs_correct[fn] = cvec

        obs_cv_diff_bal = obs_cv["L_block"]["bal_acc"] - obs_cv["R_core"]["bal_acc"]
        obs_cv_diff_imm = obs_cv["L_imm"]["bal_acc"] - obs_cv["R_imm"]["bal_acc"]
        null_cv_bal: dict[str, list[float]] = {fn: [] for fn in feat_mats}
        null_cv_f1: dict[str, list[float]] = {fn: [] for fn in feat_mats}
        null_cv_diff_bal: list[float] = []
        null_cv_diff_imm: list[float] = []

        # Test 3: Pairwise JSD(L_block) vs JSD(R_core)
        pairs_b = [(0, 1), (0, 2), (1, 2)]
        def compute_pair_jsd_diffs(lbls: np.ndarray) -> dict[str, tuple[float, float, float]]:
            out_j = {}
            l_cnts = [collections.Counter() for _ in range(n_cls)]
            r_cnts = [collections.Counter() for _ in range(n_cls)]
            for idx_o, c in enumerate(lbls.tolist()):
                l_cnts[c].update(l_blks[idx_o])
                r_cnts[c].update(r_cores[idx_o])
            for i1, i2 in pairs_b:
                jl = jsd_bits_from_counters(l_cnts[i1], l_cnts[i2])
                jr = jsd_bits_from_counters(r_cnts[i1], r_cnts[i2])
                out_j[f"{btoks[i1]}_vs_{btoks[i2]}"] = (jl, jr, jl - jr)
            return out_j

        obs_jsd = compute_pair_jsd_diffs(labels)
        null_jsd_diff: dict[str, list[float]] = {pk: [] for pk in obs_jsd}

        # Run n_perm = 2,000 label permutations across all 3 tests cleanly
        for _ in range(N_PERM):
            perm_lbls = rng.permutation(labels)
            m_li = mi_from_encoded(*enc_mi["MI_L_imm"], perm_lbls)
            m_ri = mi_from_encoded(*enc_mi["MI_R_imm"], perm_lbls)
            m_lb = mi_from_encoded(*enc_mi["MI_L_block"], perm_lbls)
            m_rc = mi_from_encoded(*enc_mi["MI_R_core"], perm_lbls)
            m_rb = mi_from_encoded(*enc_mi["MI_R_block"], perm_lbls)
            null_mi["MI_L_imm"].append(m_li)
            null_mi["MI_R_imm"].append(m_ri)
            null_mi["MI_L_block"].append(m_lb)
            null_mi["MI_R_core"].append(m_rc)
            null_mi["MI_R_block"].append(m_rb)
            null_mi["Delta_MI_imm_L_minus_R"].append(m_li - m_ri)
            null_mi["Delta_MI_blk_L_minus_R_core"].append(m_lb - m_rc)

            # Block-side flip for MI delta
            swaps = rng.random(len(occs)) < 0.5
            f_a = [r_cores[k] if swaps[k] else l_blks[k] for k in range(len(occs))]
            f_b = [l_blks[k] if swaps[k] else r_cores[k] for k in range(len(occs))]
            null_flip_delta_blk.append(
                compute_mi_bits_occ_tokens(f_a, labels, n_cls) - compute_mi_bits_occ_tokens(f_b, labels, n_cls)
            )

            # CV NB
            perm_folds = stratified_k_folds(perm_lbls, 5, rng)
            for fn, fmat in feat_mats.items():
                ba, f1, _ = eval_5fold_nb(fmat, perm_lbls, perm_folds, n_classes=n_cls)
                null_cv_bal[fn].append(ba)
                null_cv_f1[fn].append(f1)
            null_cv_diff_bal.append(null_cv_bal["L_block"][-1] - null_cv_bal["R_core"][-1])
            null_cv_diff_imm.append(null_cv_bal["L_imm"][-1] - null_cv_bal["R_imm"][-1])

            # JSD
            pj = compute_pair_jsd_diffs(perm_lbls)
            for pk, (_, _, d_val) in pj.items():
                null_jsd_diff[pk].append(d_val)

        mi_tests = []
        for k, ov in obs_mi.items():
            arr = np.asarray(null_mi[k], dtype=np.float64)
            if k.startswith("Delta_"):
                pv, zv, flg = e21.p_perm_two_sided_safe(ov, arr)
            else:
                pv, zv, flg = p_perm_ge_safe(ov, arr)
            mi_tests.append({
                "metric": k,
                "obs": ov,
                "null_mean": float(np.mean(arr)),
                "null_sd": float(np.std(arr)),
                "z_score": zv,
                "p_perm": pv,
                "flag": flg,
            })
        # Also add side-flip test for Delta_MI_blk
        pv_fl, zv_fl, flg_fl = e21.p_perm_two_sided_safe(obs_mi["Delta_MI_blk_L_minus_R_core"], np.asarray(null_flip_delta_blk))
        mi_tests.append({
            "metric": "Delta_MI_blk_side_flip_control",
            "obs": obs_mi["Delta_MI_blk_L_minus_R_core"],
            "null_mean": float(np.mean(null_flip_delta_blk)),
            "null_sd": float(np.std(null_flip_delta_blk)),
            "z_score": zv_fl,
            "p_perm": pv_fl,
            "flag": flg_fl,
        })
        qs_mi = cc.benjamini_hochberg([r["p_perm"] for r in mi_tests])
        for r, q in zip(mi_tests, qs_mi):
            r["q_BH"] = q
            r["sig"] = q <= Q_FDR

        cv_tests = []
        for fn in feat_mats:
            arr_b = np.asarray(null_cv_bal[fn], dtype=np.float64)
            arr_f = np.asarray(null_cv_f1[fn], dtype=np.float64)
            pb, zb, flgb = p_perm_ge_safe(obs_cv[fn]["bal_acc"], arr_b)
            pf, zf, flgf = p_perm_ge_safe(obs_cv[fn]["macro_f1"], arr_f)
            cv_tests.append({
                "feature_set": fn,
                "obs_bal_acc": obs_cv[fn]["bal_acc"],
                "null_bal_acc_mean": float(np.mean(arr_b)),
                "z_bal_acc": zb,
                "p_bal_acc": pb,
                "obs_macro_f1": obs_cv[fn]["macro_f1"],
                "null_macro_f1_mean": float(np.mean(arr_f)),
                "z_macro_f1": zf,
                "p_macro_f1": pf,
                "flag": flgb,
            })
        # Paired occurrence correctness flip + label-perm bal_acc diff
        paired_blk = e21.paired_flip_perm_test(obs_correct["L_block"].tolist(), obs_correct["R_core"].tolist(), rng)
        paired_imm = e21.paired_flip_perm_test(obs_correct["L_imm"].tolist(), obs_correct["R_imm"].tolist(), rng)
        p_db, z_db, flg_db = e21.p_perm_two_sided_safe(obs_cv_diff_bal, np.asarray(null_cv_diff_bal))
        p_di, z_di, flg_di = e21.p_perm_two_sided_safe(obs_cv_diff_imm, np.asarray(null_cv_diff_imm))

        cv_diff_tests = [
            {"comparison": "bal_acc_L_block_minus_R_core_labelperm", "obs_diff": obs_cv_diff_bal, "z_score": z_db, "p_perm": p_db, "flag": flg_db},
            {"comparison": "bal_acc_L_imm_minus_R_imm_labelperm", "obs_diff": obs_cv_diff_imm, "z_score": z_di, "p_perm": p_di, "flag": flg_di},
            {"comparison": "paired_occ_correct_L_block_vs_R_core", **paired_blk},
            {"comparison": "paired_occ_correct_L_imm_vs_R_imm", **paired_imm},
        ]
        all_cv_ps = [r["p_bal_acc"] for r in cv_tests] + [r["p_perm"] for r in cv_diff_tests]
        all_cv_qs = cc.benjamini_hochberg(all_cv_ps)
        for idx_r, r in enumerate(cv_tests):
            r["q_BH"] = all_cv_qs[idx_r]
            r["sig"] = r["q_BH"] <= Q_FDR
        for idx_r, r in enumerate(cv_diff_tests):
            r["q_BH"] = all_cv_qs[len(cv_tests) + idx_r]
            r["sig"] = r["q_BH"] <= Q_FDR

        jsd_tests = []
        for pk, (jl, jr, jd) in obs_jsd.items():
            arr_j = np.asarray(null_jsd_diff[pk], dtype=np.float64)
            pj, zj, flgj = e21.p_perm_two_sided_safe(jd, arr_j)
            jsd_tests.append({
                "pair": pk,
                "JSD_L_block": jl,
                "JSD_R_core": jr,
                "obs_diff_L_minus_R_core": jd,
                "null_diff_mean": float(np.mean(arr_j)),
                "null_diff_sd": float(np.std(arr_j)),
                "z_score": zj,
                "p_perm": pj,
                "flag": flgj,
            })
        qs_j = cc.benjamini_hochberg([r["p_perm"] for r in jsd_tests])
        for r, q in zip(jsd_tests, qs_j):
            r["q_BH"] = q
            r["sig"] = q <= Q_FDR

        cls_counts = {btoks[c]: int(np.sum(labels == c)) for c in range(n_cls)}
        return {
            "subset": sub_name,
            "n_occs": len(occs),
            "class_counts": cls_counts,
            "mi_tests": mi_tests,
            "cv_5fold_nb": cv_tests,
            "cv_diff_tests": cv_diff_tests,
            "jsd_L_vs_R_core": jsd_tests,
        }

    return {
        "n_total_medial_occs": len(all_occs),
        "n_multi_bridge_seqs": len(multi_bridge_seqs),
        "multi_bridge_seqs": multi_bridge_seqs,
        "primary_exclusive_with_R_core": analyze_occ_subset("exclusive_with_R_core", excl_core_occs),
        "sensitivity_all_with_R_core": analyze_occ_subset("all_with_R_core", all_core_occs),
    }


def run_h2b_for_inventory(
    inv: str,
    seal_s_ge2: list[dict[str, Any]],
    seal_s_ge4: list[dict[str, Any]],
    sl: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    tok_741 = cc.map_icit_seq(("ICIT:741",), inv, sl)[0]
    tok_740 = cc.map_icit_seq(("ICIT:740",), inv, sl)[0]
    tok_002 = cc.map_icit_seq(("ICIT:002",), inv, sl)[0]
    tok_001 = cc.map_icit_seq(("ICIT:001",), inv, sl)[0]

    # Build L >= 2 reference stem sets before 740 (tracking exact (id, pos) to prevent leave-one-out self-match on medial 740)
    standalone_740_stems: set[tuple[str, ...]] = set()
    suffix_740_occ_ids: collections.defaultdict[tuple[str, ...], set[tuple[str, int]]] = collections.defaultdict(set)
    imm_before_740_cnt: collections.Counter[str] = collections.Counter()
    all_tok_cnt: collections.Counter[str] = collections.Counter()

    for r in seal_s_ge2:
        seq = tuple(r["seq"])
        all_tok_cnt.update(seq)
        if seq[-1] == tok_740:
            standalone_740_stems.add(seq[:-1])
        for i in range(1, len(seq)):
            if seq[i] == tok_740:
                imm_before_740_cnt[seq[i - 1]] += 1
                occ_key = (r["id"], i)
                for k in range(1, 5):
                    if i - k >= 0:
                        suffix_740_occ_ids[seq[i - k : i]].add(occ_key)
    suffix_740_stems: set[tuple[str, ...]] = set(suffix_740_occ_ids.keys())

    imm_before_740_set = set(imm_before_740_cnt.keys())
    tot_before_740 = max(1, sum(imm_before_740_cnt.values()))

    def extract_medial_occs(target_tok: str) -> list[dict[str, Any]]:
        out = []
        for r in seal_s_ge4:
            seq = tuple(r["seq"])
            L = len(seq)
            for i in range(1, L - 1):
                if seq[i] == target_tok:
                    out.append({
                        "id": r["id"],
                        "seq": seq,
                        "L": L,
                        "i": i,
                        "L_block": seq[:i],
                        "L_imm": seq[i - 1],
                        "R_imm": seq[i + 1],
                        "R_block": seq[i + 1 :],
                        "R_core": seq[i + 1 : -1],
                    })
        return out

    pools = {
        "medial_741": extract_medial_occs(tok_741),
        "medial_740": extract_medial_occs(tok_740),
        "medial_002": extract_medial_occs(tok_002),
        "medial_001": extract_medial_occs(tok_001),
    }
    final_740_occs = [
        {"id": r["id"], "seq": tuple(r["seq"]), "L_block": tuple(r["seq"][:-1]), "L_imm": r["seq"][-2]}
        for r in seal_s_ge4
        if r["seq"][-1] == tok_740
    ]

    # L_imm Counters
    imm_cnts = {k: collections.Counter(o["L_imm"] for o in lst) for k, lst in pools.items()}
    imm_cnts["final_740"] = collections.Counter(o["L_imm"] for o in final_740_occs)

    # Test 1: Distributional proximity (JSD & Cosine) of L_imm(medial_741) vs final_740, medial_740, medial_002, medial_001
    prox_table = []
    for ref_name in ["final_740", "medial_740", "medial_002", "medial_001"]:
        jsd_v = jsd_bits_from_counters(imm_cnts["medial_741"], imm_cnts[ref_name])
        cos_v = cosine_from_counters(imm_cnts["medial_741"], imm_cnts[ref_name])
        cos_002_ref = cosine_from_counters(imm_cnts["medial_002"], imm_cnts[ref_name])
        cos_001_ref = cosine_from_counters(imm_cnts["medial_001"], imm_cnts[ref_name])
        prox_table.append({
            "target": "medial_741",
            "reference": ref_name,
            "JSD_bits": jsd_v,
            "cosine": cos_v,
            "ref_vs_002_cosine": cos_002_ref,
            "ref_vs_001_cosine": cos_001_ref,
        })

    # Permutation tests for Test 1:
    # (a) Disjoint medial_741 vs final_740 group-label permutation on JSD and Cosine
    ids_741 = {o["id"] for o in pools["medial_741"]}
    ids_f740 = {o["id"] for o in final_740_occs}
    disj_741 = [o["L_imm"] for o in pools["medial_741"] if o["id"] not in ids_f740]
    disj_f740 = [o["L_imm"] for o in final_740_occs if o["id"] not in ids_741]
    obs_jsd_741_f740 = jsd_bits_from_counters(collections.Counter(disj_741), collections.Counter(disj_f740))
    obs_cos_741_f740 = cosine_from_counters(collections.Counter(disj_741), collections.Counter(disj_f740))
    comb_disj = disj_741 + disj_f740
    n_d1 = len(disj_741)
    null_jsd_disj = np.empty(N_PERM, dtype=np.float64)
    null_cos_disj = np.empty(N_PERM, dtype=np.float64)
    for p_i in range(N_PERM):
        perm = rng.permutation(len(comb_disj))
        c_a = collections.Counter(comb_disj[idx] for idx in perm[:n_d1])
        c_b = collections.Counter(comb_disj[idx] for idx in perm[n_d1:])
        null_jsd_disj[p_i] = jsd_bits_from_counters(c_a, c_b)
        null_cos_disj[p_i] = cosine_from_counters(c_a, c_b)

    # (b) Does medial_741 have HIGHER cosine similarity to final_740 than medial_002 / medial_001 do?
    def perm_cos_vs_final740(m_name: str, m_toks_other: list[dict[str, Any]]) -> dict[str, Any]:
        ids_o = {o["id"] for o in m_toks_other}
        a_list = [o["L_imm"] for o in pools["medial_741"] if o["id"] not in ids_o]
        b_list = [o["L_imm"] for o in m_toks_other if o["id"] not in ids_741]
        obs_diff = cosine_from_counters(collections.Counter(a_list), imm_cnts["final_740"]) - cosine_from_counters(
            collections.Counter(b_list), imm_cnts["final_740"]
        )
        comb = a_list + b_list
        na = len(a_list)
        null_d = np.empty(N_PERM, dtype=np.float64)
        for p_i in range(N_PERM):
            perm = rng.permutation(len(comb))
            ca = collections.Counter(comb[idx] for idx in perm[:na])
            cb = collections.Counter(comb[idx] for idx in perm[na:])
            null_d[p_i] = cosine_from_counters(ca, imm_cnts["final_740"]) - cosine_from_counters(cb, imm_cnts["final_740"])
        pv, zv, flg = e21.p_perm_two_sided_safe(obs_diff, null_d)
        return {
            "comparison": f"cos(741, final_740) - cos({m_name}, final_740)",
            "n_741_disj": len(a_list),
            "n_other_disj": len(b_list),
            "obs_diff": obs_diff,
            "null_sd": float(np.std(null_d)),
            "z_score": zv,
            "p_perm": pv,
            "flag": flg,
        }

    p_jd, z_jd, flg_jd = e21.p_perm_two_sided_safe(obs_jsd_741_f740, null_jsd_disj)
    p_cd, z_cd, flg_cd = e21.p_perm_two_sided_safe(obs_cos_741_f740, null_cos_disj)
    test1_perm = [
        {"comparison": "disjoint_JSD(L_imm_741, L_imm_final_740)", "obs": obs_jsd_741_f740, "null_mean": float(np.mean(null_jsd_disj)), "z_score": z_jd, "p_perm": p_jd, "flag": flg_jd},
        {"comparison": "disjoint_Cosine(L_imm_741, L_imm_final_740)", "obs": obs_cos_741_f740, "null_mean": float(np.mean(null_cos_disj)), "z_score": z_cd, "p_perm": p_cd, "flag": flg_cd},
        perm_cos_vs_final740("medial_002", pools["medial_002"]),
        perm_cos_vs_final740("medial_001", pools["medial_001"]),
    ]

    # Test 2: Exact Verbatim Stem Reuse Before 740
    def stem_reuse_vec(occs: list[dict[str, Any]], exclude_self_imm_740: bool = False) -> dict[str, list[float]]:
        # For medial_740, exclude_self_imm_740=True computes leave-one-out counts on both L_imm and suffix_740_stems so an occurrence never matches its own (id, pos) slice!
        v_standalone = [1.0 if o["L_block"] in standalone_740_stems else 0.0 for o in occs]
        if exclude_self_imm_740:
            v_suffix = [
                1.0 if any(k != (o["id"], o["i"]) for k in suffix_740_occ_ids.get(o["L_block"], ())) else 0.0
                for o in occs
            ]
        else:
            v_suffix = [1.0 if o["L_block"] in suffix_740_stems else 0.0 for o in occs]
        v_imm_in = []
        v_p_before_given_tok = []
        v_p_tok_given_before = []
        for o in occs:
            t = o["L_imm"]
            c_b = imm_before_740_cnt[t] - (1 if exclude_self_imm_740 else 0)
            tot_t = all_tok_cnt[t] - (1 if exclude_self_imm_740 else 0)
            tot_b = tot_before_740 - (1 if exclude_self_imm_740 else 0)
            v_imm_in.append(1.0 if c_b > 0 else 0.0)
            v_p_before_given_tok.append(float(c_b / tot_t) if tot_t > 0 else 0.0)
            v_p_tok_given_before.append(float(c_b / tot_b) if tot_b > 0 else 0.0)
        return {
            "frac_L_block_in_standalone_740": v_standalone,
            "frac_L_block_in_suffix_740": v_suffix,
            "frac_L_imm_in_imm_before_740": v_imm_in,
            "mean_P_before740_given_L_imm": v_p_before_given_tok,
            "mean_P_L_imm_given_before740": v_p_tok_given_before,
        }

    reuse_vecs = {
        "medial_741": stem_reuse_vec(pools["medial_741"], exclude_self_imm_740=False),
        "medial_002": stem_reuse_vec(pools["medial_002"], exclude_self_imm_740=False),
        "medial_001": stem_reuse_vec(pools["medial_001"], exclude_self_imm_740=False),
        "medial_740": stem_reuse_vec(pools["medial_740"], exclude_self_imm_740=True),
    }
    reuse_summary = {
        pname: {m: float(np.mean(vals)) if vals else 0.0 for m, vals in vecs.items()}
        for pname, vecs in reuse_vecs.items()
    }

    # Permutation comparisons: medial_741 vs {medial_002, medial_001, medial_740}
    reuse_tests = []
    for ctrl_name in ["medial_002", "medial_001", "medial_740"]:
        ids_c = {o["id"] for o in pools[ctrl_name]}
        idx_741 = [idx for idx, o in enumerate(pools["medial_741"]) if o["id"] not in ids_c]
        idx_c = [idx for idx, o in enumerate(pools[ctrl_name]) if o["id"] not in ids_741]
        for mname in reuse_vecs["medial_741"]:
            va = [reuse_vecs["medial_741"][mname][idx] for idx in idx_741]
            vb = [reuse_vecs[ctrl_name][mname][idx] for idx in idx_c]
            comb = np.array(va + vb, dtype=np.float64)
            na = len(va)
            obs_d = float(np.mean(comb[:na]) - np.mean(comb[na:]))
            null_d = np.empty(N_PERM, dtype=np.float64)
            for p_i in range(N_PERM):
                perm = rng.permutation(len(comb))
                null_d[p_i] = float(np.mean(comb[perm[:na]]) - np.mean(comb[perm[na:]]))
            pv, zv, flg = e21.p_perm_two_sided_safe(obs_d, null_d)
            reuse_tests.append({
                "contrast": f"medial_741_vs_{ctrl_name}",
                "metric": mname,
                "n_741": na,
                "n_ctrl": len(vb),
                "mean_741": float(np.mean(comb[:na])),
                "mean_ctrl": float(np.mean(comb[na:])),
                "obs_diff": obs_d,
                "z_score": zv,
                "p_perm": pv,
                "flag": flg,
            })

    all_h2b_ps = [r["p_perm"] for r in test1_perm] + [r["p_perm"] for r in reuse_tests]
    all_h2b_qs = cc.benjamini_hochberg(all_h2b_ps)
    for idx_r, r in enumerate(test1_perm):
        r["q_BH"] = all_h2b_qs[idx_r]
        r["sig"] = r["q_BH"] <= Q_FDR
    for idx_r, r in enumerate(reuse_tests):
        r["q_BH"] = all_h2b_qs[len(test1_perm) + idx_r]
        r["sig"] = r["q_BH"] <= Q_FDR

    # Test 3: Medial 740 Bridge Profile (paired L_block vs R_core like Cycle 1)
    ss = cc.get_sign_sets(inv)
    dom = cc.load_icit_clean(sl, inv, exclude_nonlinear=True)["faces_domestic_linear"]
    tab_c_vocab = {t for r in cc.dedup_records_global([x for x in dom if x["artifact_class"] == "TAB:C"]) for t in r["seq"]}
    bngl_l1_cores = set(cc.map_icit_seq(tuple(f"ICIT:{c}" for c in e21.BNGL_NONFRAMING_L1_CODES), inv, sl))
    tok_to_m77 = e21.build_tok_to_m77_unambiguous(inv, sl)
    pmi_map = e21.compute_seal_s_pmi(seal_s_ge2)

    m740_occs = pools["medial_740"]
    m740_core_occs = [o for o in m740_occs if len(o["R_core"]) >= 1]
    l_set_740 = {t for o in m740_occs for t in o["L_block"]}
    r_set_740 = {t for o in m740_occs for t in o["R_block"]}

    def m740_blk_feats(blk: tuple[str, ...]) -> dict[str, float]:
        n = float(len(blk))
        bg_p = [pmi_map.get((a, b), 0.0) for a, b in zip(blk, blk[1:])]
        return {
            "block_len": n,
            "prop_fish": sum(1.0 for t in blk if t in ss["fish"]) / n,
            "prop_nonfish13": sum(1.0 for t in blk if t in ss["nonfish13"]) / n,
            "prop_in_TAB_C": sum(1.0 for t in blk if t in tab_c_vocab) / n,
            "prop_bngl_l1_core": sum(1.0 for t in blk if t in bngl_l1_cores) / n,
            "prop_yv_all_modified": sum(1.0 for t in blk if tok_to_m77.get(t) in e21.e16.YV_ALL_MODIFIED_M77) / n,
            "mean_internal_pmi": float(np.mean(bg_p)) if bg_p else 0.0,
        }

    m740_paired = []
    for fn in ["block_len", "prop_fish", "prop_nonfish13", "prop_in_TAB_C", "prop_bngl_l1_core", "prop_yv_all_modified"]:
        va = [m740_blk_feats(o["L_block"])[fn] for o in m740_core_occs]
        vb = [m740_blk_feats(o["R_core"])[fn] for o in m740_core_occs]
        m740_paired.append({"feature": fn, **e21.paired_flip_perm_test(va, vb, rng)})
    pmi_p_740 = [
        (m740_blk_feats(o["L_block"])["mean_internal_pmi"], m740_blk_feats(o["R_core"])["mean_internal_pmi"])
        for o in m740_core_occs
        if len(o["L_block"]) >= 2 and len(o["R_core"]) >= 2
    ]
    m740_paired.append({
        "feature": "mean_internal_pmi_ge2",
        **e21.paired_flip_perm_test([x[0] for x in pmi_p_740], [x[1] for x in pmi_p_740], rng),
    })
    qs_m740 = cc.benjamini_hochberg([r["p_perm"] for r in m740_paired])
    for r, q in zip(m740_paired, qs_m740):
        r["q_BH"] = q
        r["sig"] = q <= Q_FDR

    m740_profile = {
        "n_occ": len(m740_occs),
        "n_with_R_core": len(m740_core_occs),
        "mean_rel_pos": float(np.mean([o["i"] / float(o["L"] - 1) for o in m740_occs])) if m740_occs else 0.0,
        "jaccard_L_vs_R": float(len(l_set_740 & r_set_740) / max(1, len(l_set_740 | r_set_740))),
        "top10_L_imm": imm_cnts["medial_740"].most_common(10),
        "top10_R_imm": collections.Counter(o["R_imm"] for o in m740_occs).most_common(10),
        "top10_R_core": collections.Counter(t for o in m740_occs for t in o["R_core"]).most_common(10),
        "L_vs_R_core_paired": m740_paired,
    }

    # Test 4: Top-15 exact L_block stems before 741 with cross-bridge counts
    c_lbl_741 = collections.Counter(o["L_block"] for o in pools["medial_741"])
    c_lbl_f740 = collections.Counter(o["L_block"] for o in final_740_occs)
    c_lbl_m740 = collections.Counter(o["L_block"] for o in pools["medial_740"])
    c_lbl_002 = collections.Counter(o["L_block"] for o in pools["medial_002"])
    c_lbl_001 = collections.Counter(o["L_block"] for o in pools["medial_001"])
    # Also count in ALL SEAL:S L>=2 before 740
    c_lbl_all_f740 = collections.Counter(tuple(r["seq"][:-1]) for r in seal_s_ge2 if r["seq"][-1] == tok_740)

    top15_741_stems = []
    for stem, cnt741 in c_lbl_741.most_common(15):
        top15_741_stems.append({
            "L_block": list(stem),
            "cnt_medial_741": cnt741,
            "cnt_standalone_final_740_L2plus": c_lbl_all_f740[stem],
            "cnt_final_740_L4plus": c_lbl_f740[stem],
            "cnt_medial_740": c_lbl_m740[stem],
            "cnt_medial_002": c_lbl_002[stem],
            "cnt_medial_001": c_lbl_001[stem],
            "in_suffix_740_stems": stem in suffix_740_stems,
        })

    return {
        "counts": {
            "medial_741": len(pools["medial_741"]),
            "final_740_L4plus": len(final_740_occs),
            "standalone_740_stems_L2plus": len(standalone_740_stems),
            "medial_740": len(pools["medial_740"]),
            "medial_002": len(pools["medial_002"]),
            "medial_001": len(pools["medial_001"]),
        },
        "test1_L_imm_proximity_table": prox_table,
        "test1_perm_tests": test1_perm,
        "test2_stem_reuse_summary": reuse_summary,
        "test2_stem_reuse_perm_tests": reuse_tests,
        "test3_medial_740_profile": m740_profile,
        "test4_top15_741_L_blocks": top15_741_stems,
    }


def run_cycle_2_all(sl: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED_C2)
    inv_out = {}
    for inv in ["Raw_ICIT", "HYB"]:
        dom = cc.load_icit_clean(sl, inv, exclude_nonlinear=True)["faces_domestic_linear"]
        seal_s_ge2 = [r for r in cc.dedup_records_global([x for x in dom if x["artifact_class"] == "SEAL:S"]) if len(r["seq"]) >= 2]
        seal_s_ge4 = [r for r in seal_s_ge2 if len(r["seq"]) >= 4]
        inv_out[inv] = {
            "H2a_header_specificity_vs_shared_core": run_h2a_for_inventory(inv, seal_s_ge4, e21.BRIDGE_CODES, sl, rng),
            "H2b_741_vs_740_chained_clause": run_h2b_for_inventory(inv, seal_s_ge2, seal_s_ge4, sl, rng),
        }
    return inv_out


def render_cycle2_append_md(c2_rep: dict[str, Any]) -> str:
    m = c2_rep["metadata"]
    lines = [
        "",
        "---",
        "",
        "## Cycle 2: Autonomous Pivot — Left-Header Exclusivity × Shared Core (`H2a`) & `[Stem + 741]` vs. `[Stem + 740]` Chained Clause (`H2b`)",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}`",
        "",
        "### Autonomous Rationale & Pre-Registered Hypotheses (`H2a` & `H2b`)",
        "Cycle 1 revealed that `R_core` across `ICIT:741`, `002`, and `001` shares high overlap (`J = 0.24–0.38`) and identical right-side structural enrichment (`Fish`, `NonFish-13`, `TAB:C`, `stroke_all`, `YV_all_modified`), whereas `L_imm` separates sharply (`060/390` before `741` vs `861/817/820` before `002` vs `820/740` before `001`). Accordingly, Neon formulates:",
        "- **`H2a` (Asymmetric Header × Core Architecture):** Left contexts (`L_block`, `L_imm`) carry significantly higher mutual information, out-of-fold 5-fold CV classification accuracy, and pairwise `JSD` across `{741, 002, 001}` than Right cores (`R_core`, `R_imm`).",
        "- **`H2b` (`[Stem + 741]` vs. `[Stem + 740]` Chained-Clause Linker):** Because `ICIT:741` (`M77:343`) is `ICIT:740` (`M77:342`) + `Mod 905`, medial `741` converts a seal-final clause (`Stem + 740`) into a non-final clause linker (`[Stem + 741] + [Core + Closer]`), predicting higher `L_imm` proximity and verbatim `L_block` reuse with `740`-final stems than `002`/`001` controls.",
        "",
    ]

    for inv in ["Raw_ICIT", "HYB"]:
        blk = c2_rep["inventories"][inv]
        h2a = blk["H2a_header_specificity_vs_shared_core"]
        prim = h2a["primary_exclusive_with_R_core"]
        lines.extend([
            f"### Results — `{inv}`",
            "",
            f"#### `H2a` Primary Exclusive-Bridge Set (`n = {prim['n_occs']}`, counts=`{prim['class_counts']}`, multi-bridge seqs excluded=`{h2a['n_multi_bridge_seqs']}`)",
            "",
            "| Test / Metric | Observed | Null Mean | `z` | `q_BH` | Verdict |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for r in prim["mi_tests"]:
            vrd = "CONFIRMED" if r["sig"] else "FALSIFIED / NULL"
            lines.append(f"| `{r['metric']}` (bits) | {r['obs']:.4f} | {r['null_mean']:.4f} | {r['z_score']:+.2f} | {r['q_BH']:.4f} | {vrd} |")
        for r in prim["cv_5fold_nb"]:
            vrd = "CONFIRMED" if r["sig"] else "FALSIFIED / NULL"
            lines.append(f"| `5-fold CV {r['feature_set']}` (`bal_acc` / `F1`) | {r['obs_bal_acc']:.3f} / {r['obs_macro_f1']:.3f} | {r['null_bal_acc_mean']:.3f} | {r['z_bal_acc']:+.2f} | {r['q_BH']:.4f} | {vrd} |")
        for r in prim["cv_diff_tests"]:
            vrd = "CONFIRMED" if r["sig"] else "FALSIFIED / NULL"
            lines.append(f"| `{r['comparison']}` | {r['obs_diff']:+.4f} | - | {r['z_score']:+.2f} | {r['q_BH']:.4f} | {vrd} |")
        for r in prim["jsd_L_vs_R_core"]:
            vrd = "CONFIRMED" if r["sig"] else "FALSIFIED / NULL"
            lines.append(f"| `JSD {r['pair']}` (`L={r['JSD_L_block']:.3f}` vs `R_core={r['JSD_R_core']:.3f}`) | {r['obs_diff_L_minus_R_core']:+.4f} | {r['null_diff_mean']:+.4f} | {r['z_score']:+.2f} | {r['q_BH']:.4f} | {vrd} |")

        h2b = blk["H2b_741_vs_740_chained_clause"]
        lines.extend([
            "",
            f"#### `H2b` `[Stem + 741]` vs. `[Stem + 740]` (`counts={h2b['counts']}`)",
            "",
            "**Test 1 — `L_imm` Distributional Proximity (`medial 741` vs References):**",
            "",
            "| Reference | `JSD(741, ref)` | `cos(741, ref)` | `cos(002, ref)` | `cos(001, ref)` |",
            "|---|---:|---:|---:|---:|",
        ])
        for r in h2b["test1_L_imm_proximity_table"]:
            lines.append(f"| `{r['reference']}` | {r['JSD_bits']:.4f} | {r['cosine']:.4f} | {r['ref_vs_002_cosine']:.4f} | {r['ref_vs_001_cosine']:.4f} |")
        lines.append("")
        for r in h2b["test1_perm_tests"]:
            lines.append(f"- `{r['comparison']}`: obs=`{r.get('obs', r.get('obs_diff', 0.0)):+.4f}`, `z={r['z_score']:+.2f}`, `q_BH={r['q_BH']:.4f}` (**{'CONFIRMED' if r['sig'] else 'FALSIFIED / NULL'}**)")

        lines.extend([
            "",
            "**Test 2 — Verbatim Stem Reuse Before `740`:**",
            "",
            "| Pool | `standalone_740` | `suffix_740` | `imm_before_740` | `P(before740 | L_imm)` | `P(L_imm | before740)` |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for pname, sm in h2b["test2_stem_reuse_summary"].items():
            lines.append(
                f"| `{pname}` | {100*sm['frac_L_block_in_standalone_740']:.1f}% | {100*sm['frac_L_block_in_suffix_740']:.1f}% | "
                f"{100*sm['frac_L_imm_in_imm_before_740']:.1f}% | {sm['mean_P_before740_given_L_imm']:.4f} | {sm['mean_P_L_imm_given_before740']:.4f} |"
            )
        lines.append("")
        for r in h2b["test2_stem_reuse_perm_tests"]:
            if r["sig"] or r["metric"] in {"frac_L_block_in_standalone_740", "frac_L_block_in_suffix_740", "mean_P_before740_given_L_imm"}:
                lines.append(
                    f"- `{r['contrast']}` `{r['metric']}`: `741={r['mean_741']:.4f}` vs `ctrl={r['mean_ctrl']:.4f}` (`diff={r['obs_diff']:+.4f}`, `z={r['z_score']:+.2f}`, `q_BH={r['q_BH']:.4f}` — **{'CONFIRMED' if r['sig'] else 'FALSIFIED / NULL'}**)"
                )

        m740 = h2b["test3_medial_740_profile"]
        lines.extend([
            "",
            f"**Test 3 — Medial `740` Profile (`n={m740['n_occ']}`, `rel_pos={m740['mean_rel_pos']:.3f}`, `J(L,R)={m740['jaccard_L_vs_R']:.3f}`):**",
            f"- Top `L_imm`: `{m740['top10_L_imm'][:6]}` | Top `R_imm`: `{m740['top10_R_imm'][:6]}`",
        ])
        for r in m740["L_vs_R_core_paired"]:
            lines.append(f"- `L_block vs R_core` `{r['feature']}`: `L={r['mean_a']:.4f}` vs `R_core={r['mean_b']:.4f}` (`z={r['z_score']:+.2f}`, `q_BH={r['q_BH']:.4f}`, sig=`{r['sig']}`)")

        lines.extend(["", "**Test 4 — Top `L_block` Stems Before `741`:**", ""])
        for st in h2b["test4_top15_741_L_blocks"][:10]:
            lines.append(
                f"- `{' '.join(st['L_block'])}`: `741={st['cnt_medial_741']}`, `standalone_740={st['cnt_standalone_final_740_L2plus']}`, "
                f"`med_740={st['cnt_medial_740']}`, `002={st['cnt_medial_002']}`, `001={st['cnt_medial_001']}`, `in_suffix_740={st['in_suffix_740_stems']}`"
            )
        lines.append("")

    return "\n".join(lines)
