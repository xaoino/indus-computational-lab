#!/usr/bin/env python3
"""
Experiment 16: Diachronic Stratigraphy & Early Origins (Phase 8)

  - 16A: Harappa HARP `time` track (P3B -> P3B/C -> P3C -> P4+), strictly isolated
         from Mohenjo-daro. Tests SEAL:S, SEAL:R, TAB:I, TAB:B trajectories and
         Phase 7's open lead (early Period 3B+3B/C tablet origin of SEAL:R complex).
  - 16B: Mohenjo-daro Marshall/Mackay `period` track (Early -> Intermediate -> Late),
         strictly isolated from Harappa.
  - 16C: Early-origin continuity (M77:328/342/343/347 across Period 1-2, POT:T:g,
         POT:T:s, SEAL:S, SEAL:R, TAB:I, TAB:B) + primary-verified Yadav & Vahia (2011)
         morphological classification (Table 1, Table 2 Modifiers 901-921, Table 6
         Compound Ligatures) contrasting SEAL:R surging vs extinct signs.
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
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import corpus_clean as cc  # noqa: E402

SEED = 20261616
N_PERM = 2000
Q_FDR = 0.01
TOL = 1e-12
POWER_MIN_N = 15

OUT_JSON = ROOT / "reports" / "exp16_diachronic_stratigraphy_and_origins.json"
OUT_MD = ROOT / "reports" / "exp16_diachronic_stratigraphy_and_origins.md"

# ---------------------------------------------------------------------------
# Primary-Verified Yadav & Vahia (2011) M77 Sign-Design Tables (pp. 10-13, 20-27)
# ---------------------------------------------------------------------------
YV_TABLE2_MODIFIERS: dict[str, set[str]] = {
    "Mod901": {"M77:002", "M77:291", "M77:401", "M77:416"},
    "Mod902": {"M77:003", "M77:013", "M77:020", "M77:393"},
    "Mod903": {"M77:006", "M77:039", "M77:067", "M77:068", "M77:128", "M77:187", "M77:226", "M77:263"},
    "Mod904": {"M77:007", "M77:067", "M77:068", "M77:157", "M77:222", "M77:226", "M77:288", "M77:320", "M77:379"},
    "Mod905": {"M77:018", "M77:212", "M77:329", "M77:330", "M77:343", "M77:344", "M77:345", "M77:346"},
    "Mod906": {
        "M77:026", "M77:060", "M77:061", "M77:066", "M77:068", "M77:071", "M77:073",
        "M77:088", "M77:207", "M77:220", "M77:250", "M77:278", "M77:281", "M77:285",
        "M77:292", "M77:377", "M77:388", "M77:390", "M77:392", "M77:404",
    },
    "Mod907": {"M77:065", "M77:066", "M77:075", "M77:092", "M77:138", "M77:153", "M77:159", "M77:163", "M77:318", "M77:334", "M77:398"},
    "Mod908": {"M77:055", "M77:070", "M77:071", "M77:406"},
    "Mod909": {"M77:085"},
    "Mod910": {"M77:072", "M77:073"},
    "Mod911": {"M77:117", "M77:131", "M77:139", "M77:142", "M77:206", "M77:208", "M77:234", "M77:339"},
    "Mod912": {"M77:042", "M77:136", "M77:193", "M77:210", "M77:232", "M77:252", "M77:297", "M77:326", "M77:327", "M77:380", "M77:398"},
    "Mod913": {"M77:140", "M77:143", "M77:164", "M77:179", "M77:308"},
    "Mod914": {"M77:196", "M77:203", "M77:207", "M77:411"},
    "Mod915": {"M77:275", "M77:407"},
    "Mod916": {"M77:289"},
    "Mod917": {"M77:008", "M77:009"},
    "Mod918": {"M77:062", "M77:295", "M77:300", "M77:370", "M77:376"},
    "Mod919": {"M77:025", "M77:026", "M77:052", "M77:183", "M77:246", "M77:248", "M77:269", "M77:349", "M77:360", "M77:413"},
    "Mod920": {"M77:069", "M77:272", "M77:399"},
    "Mod921": {"M77:332", "M77:337"},
}
YV_ALL_MODIFIED_M77: frozenset[str] = frozenset().union(*YV_TABLE2_MODIFIERS.values())
YV_MOD905_M77: frozenset[str] = frozenset(YV_TABLE2_MODIFIERS["Mod905"])
YV_MOD906_M77: frozenset[str] = frozenset(YV_TABLE2_MODIFIERS["Mod906"])

# Exact 28 compound signs from Yadav & Vahia (2011) Table 6 (pp. 20-24)
YV_COMPOUND_M77: frozenset[str] = frozenset({
    "M77:015", "M77:021", "M77:022", "M77:038", "M77:041", "M77:141", "M77:152",
    "M77:165", "M77:166", "M77:219", "M77:221", "M77:236", "M77:270", "M77:273",
    "M77:274", "M77:276", "M77:282", "M77:305", "M77:324", "M77:350", "M77:352",
    "M77:356", "M77:378", "M77:387", "M77:389", "M77:394", "M77:403", "M77:417",
})
YV_HIGHFREQ_COMPOUNDS_M77: frozenset[str] = frozenset({"M77:015", "M77:387", "M77:389", "M77:403"})
YV_PROVISIONAL_HOST_M77: frozenset[str] = frozenset({
    "M77:034", "M77:044", "M77:045", "M77:046", "M77:075", "M77:131", "M77:178", "M77:179",
    "M77:195", "M77:196", "M77:199", "M77:200", "M77:265", "M77:278", "M77:279", "M77:316",
    "M77:317", "M77:318", "M77:335", "M77:336", "M77:337", "M77:354", "M77:393", "M77:395",
})


def map_harappa_time_bin(t: str) -> str:
    s = t.strip()
    if s in {"", "-", "--"}:
        return "Unrecorded"
    if s.startswith("Period 1") or s.startswith("Period 2"):
        return "Period 1-2"
    if s.startswith("Period 3A"):
        return "Period 3A"
    if s in {"Period 3B", "Period 3B-1", "Period 3B-2"}:
        return "Period 3B"
    if s == "Period 3B/C":
        return "Period 3B/C"
    if s in {"Period 3C", "Period 3C-1", "Period 3C-2", "Period 3C-3", "Period 3C-4"}:
        return "Period 3C"
    if s.startswith("Period 4") or s.startswith("Period 5"):
        return "Period 4+"
    return "Other_Time"


def map_md_period_bin(p: str) -> str:
    s = p.strip()
    if s in {"", "-", "--"}:
        return "Unrecorded"
    if s in {"Early", "Intermediate", "Late"}:
        return s
    return "Other_Period"


def p_perm_two_sided_safe(obs: float, arr: np.ndarray, mu: float | None = None) -> tuple[float, float, str]:
    m = float(np.mean(arr)) if mu is None else mu
    sd = float(np.std(arr))
    if sd <= TOL and abs(obs - m) <= TOL:
        return 1.0, 0.0, "DEGENERATE_ZERO_VAR"
    p_val = float((int(np.sum(np.abs(arr - m) >= abs(obs - m) - TOL)) + 1) / (len(arr) + 1))
    z = float((obs - m) / sd) if sd > TOL else 0.0
    return p_val, z, "OK"


def safe_stratified_perm_test(
    target_recs: list[dict[str, Any]],
    control_recs: list[dict[str, Any]],
    val_fn: Any,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    stratified_by_len: bool = True,
) -> dict[str, Any]:
    """Length-stratified (or flat) two-sided permutation test with 1e-12 tie guard."""
    t_by: dict[int, list[float]] = collections.defaultdict(list)
    c_by: dict[int, list[float]] = collections.defaultdict(list)
    for r in target_recs:
        k = len(r["seq"]) if stratified_by_len else 0
        t_by[k].append(float(val_fn(r)))
    for r in control_recs:
        k = len(r["seq"]) if stratified_by_len else 0
        c_by[k].append(float(val_fn(r)))

    strata = sorted(set(t_by.keys()) & set(c_by.keys()))
    t_vals: list[float] = []
    c_vals: list[float] = []
    pooled_strata: list[tuple[int, np.ndarray]] = []
    for L in strata:
        tl = t_by[L]
        cl = c_by[L]
        if not tl or not cl:
            continue
        t_vals.extend(tl)
        c_vals.extend(cl)
        pooled_strata.append((len(tl), np.array(tl + cl, dtype=np.float64)))

    n_t = len(t_vals)
    n_c = len(c_vals)
    if n_t == 0 or n_c == 0:
        return {
            "n_target": n_t,
            "n_control": n_c,
            "obs_target_mean": 0.0,
            "obs_control_mean": 0.0,
            "obs_diff": 0.0,
            "null_diff_mean": 0.0,
            "null_diff_sd": 0.0,
            "z_score": 0.0,
            "p_perm": 1.0,
            "flag": "EMPTY_SUPPORT",
        }

    obs_t = float(np.mean(t_vals))
    obs_c = float(np.mean(c_vals))
    obs_diff = obs_t - obs_c
    total_sum = float(sum(np.sum(p) for _, p in pooled_strata))
    null_t_sums = np.zeros(n_perm, dtype=np.float64)
    for k, pooled in pooled_strata:
        n_pool = len(pooled)
        rand_keys = rng.random((n_perm, n_pool))
        idx = np.argpartition(rand_keys, k - 1, axis=1)[:, :k]
        null_t_sums += np.sum(pooled[idx], axis=1)

    null_diffs = (null_t_sums / n_t) - ((total_sum - null_t_sums) / n_c)
    p_val, z, flag = p_perm_two_sided_safe(obs_diff, null_diffs)
    return {
        "n_target": n_t,
        "n_control": n_c,
        "obs_target_mean": obs_t,
        "obs_control_mean": obs_c,
        "obs_diff": obs_diff,
        "null_diff_mean": float(np.mean(null_diffs)),
        "null_diff_sd": float(np.std(null_diffs)),
        "z_score": z,
        "p_perm": p_val,
        "flag": flag,
    }


def ordered_trend_perm_test(
    recs_with_rank: list[tuple[int, dict[str, Any]]],
    val_fn: Any,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
    stratify_by_len: bool = True,
) -> dict[str, Any]:
    """Ordered Cochran-Armitage / Pearson r trend across chronological ranks (1 < 2 < ...)."""
    if len(recs_with_rank) < 6:
        return {"n": len(recs_with_rank), "r_trend": 0.0, "z_score": 0.0, "p_perm": 1.0, "flag": "UNDERPOWERED"}

    ranks_all = np.array([rk for rk, _ in recs_with_rank], dtype=np.float64)
    vals_all = np.array([float(val_fn(r)) for _, r in recs_with_rank], dtype=np.float64)
    if np.std(ranks_all) <= TOL or np.std(vals_all) <= TOL:
        return {"n": len(recs_with_rank), "r_trend": 0.0, "z_score": 0.0, "p_perm": 1.0, "flag": "DEGENERATE_ZERO_VAR"}

    if stratify_by_len:
        by_len: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
        for rk, r in recs_with_rank:
            by_len[len(r["seq"])].append((float(rk), float(val_fn(r))))
        valid_groups = [(np.array([x[0] for x in g]), np.array([x[1] for x in g])) for g in by_len.values() if len(g) >= 2]
        if not valid_groups:
            return {"n": len(recs_with_rank), "r_trend": 0.0, "z_score": 0.0, "p_perm": 1.0, "flag": "EMPTY_SUPPORT"}
        r_vec = np.concatenate([g[0] for g in valid_groups])
        v_vec = np.concatenate([g[1] for g in valid_groups])
        # Compute centered within-stratum dot product normalized by global centered norms
        obs_cov = 0.0
        null_covs = np.zeros(n_perm, dtype=np.float64)
        denom_sum_var = 0.0
        for rg, vg in valid_groups:
            rg_c = rg - np.mean(rg)
            vg_c = vg - np.mean(vg)
            obs_cov += float(np.dot(rg_c, vg_c))
            denom_sum_var += float(np.dot(rg_c, rg_c))
            if np.std(rg) > TOL and np.std(vg) > TOL:
                ords = np.argsort(rng.random((n_perm, len(rg))), axis=1)
                null_covs += rg_c[ords] @ vg_c
        denom = float(np.sqrt(max(TOL, denom_sum_var * float(np.sum((v_vec - np.mean(v_vec)) ** 2)))))
        obs_r = obs_cov / denom if denom > TOL else 0.0
        null_rs = null_covs / denom if denom > TOL else np.zeros(n_perm, dtype=np.float64)
    else:
        r_c = ranks_all - np.mean(ranks_all)
        v_c = vals_all - np.mean(vals_all)
        denom = float(np.sqrt(np.dot(r_c, r_c) * np.dot(v_c, v_c)))
        obs_r = float(np.dot(r_c, v_c) / denom) if denom > TOL else 0.0
        ords = np.argsort(rng.random((n_perm, len(r_c))), axis=1)
        null_rs = (r_c[ords] @ v_c) / denom if denom > TOL else np.zeros(n_perm, dtype=np.float64)

    p_val, z, flag = p_perm_two_sided_safe(obs_r, null_rs)
    return {
        "n": int(len(recs_with_rank)),
        "r_trend": float(obs_r),
        "z_score": z,
        "p_perm": p_val,
        "flag": flag,
    }


def make_tracked_features(inventory: str, top5_s_fin: set[str]) -> list[tuple[str, Any]]:
    ss = cc.get_sign_sets(inventory)
    pfx = cc.inventory_prefix(inventory)
    jar = ss["jar"]
    fish = ss["fish"]
    nf13 = ss["nonfish13"]
    tok806 = f"{pfx}803" if inventory in {"HYB", "HYB2"} else f"{pfx}806"
    t741 = f"{pfx}741"
    t151 = f"{pfx}151"
    t002 = f"{pfx}002"
    t013 = f"{pfx}013"
    t001 = f"{pfx}001"
    t407 = f"{pfx}407"
    t154 = f"{pfx}154"
    t390 = f"{pfx}390"
    t520 = f"{pfx}520"
    sealr_cpx = {t013, tok806, t407, t154}
    extinct_pair = {t741, t151}

    return [
        ("sign_741", lambda r: t741 in r["seq"]),
        ("sign_151", lambda r: t151 in r["seq"]),
        ("sign_002", lambda r: t002 in r["seq"]),
        ("sign_013", lambda r: t013 in r["seq"]),
        ("sign_001", lambda r: t001 in r["seq"]),
        ("sign_806_or_HYB803", lambda r: tok806 in r["seq"]),
        ("sign_407", lambda r: t407 in r["seq"]),
        ("sign_154", lambda r: t154 in r["seq"]),
        ("sign_390", lambda r: t390 in r["seq"]),
        ("sign_520", lambda r: t520 in r["seq"]),
        ("jar_740_final", lambda r: r["seq"][-1] == jar),
        ("jar_740_medial", lambda r: jar in r["seq"][:-1]),
        ("top5_S_final", lambda r: r["seq"][-1] in top5_s_fin),
        ("has_fish", lambda r: any(s in fish for s in r["seq"])),
        ("has_nonfish13", lambda r: any(s in nf13 for s in r["seq"])),
        ("has_806_154_bigram", lambda r: any(a == tok806 and b == t154 for a, b in zip(r["seq"], r["seq"][1:]))),
        ("has_sealr_complex_013_806_407_154", lambda r: any(s in sealr_cpx for s in r["seq"])),
        ("has_seals_extinct_741_151", lambda r: any(s in extinct_pair for s in r["seq"])),
    ]


def run_family(
    target_recs: list[dict[str, Any]],
    control_recs: list[dict[str, Any]],
    features: list[tuple[str, Any]],
    rng: np.random.Generator,
    stratified_by_len: bool = True,
) -> list[dict[str, Any]]:
    rows = []
    for fname, fn in features:
        res = safe_stratified_perm_test(target_recs, control_recs, fn, rng, n_perm=N_PERM, stratified_by_len=stratified_by_len)
        rows.append({"feature": fname, **res})
    qs = cc.benjamini_hochberg([r["p_perm"] for r in rows])
    for r, q in zip(rows, qs):
        r["q_BH"] = q
        r["sig"] = q <= Q_FDR
    return rows


def run_trend_family(
    recs_with_rank: list[tuple[int, dict[str, Any]]],
    features: list[tuple[str, Any]],
    rng: np.random.Generator,
    stratify_by_len: bool = True,
) -> list[dict[str, Any]]:
    rows = []
    for fname, fn in features:
        res = ordered_trend_perm_test(recs_with_rank, fn, rng, n_perm=N_PERM, stratify_by_len=stratify_by_len)
        rows.append({"feature": fname, **res})
    qs = cc.benjamini_hochberg([r["p_perm"] for r in rows])
    for r, q in zip(rows, qs):
        r["q_BH"] = q
        r["sig"] = q <= Q_FDR
    return rows


def descriptive_rates_table(
    bins: dict[str, list[dict[str, Any]]],
    features: list[tuple[str, Any]],
) -> dict[str, Any]:
    out = {}
    for bname, recs in bins.items():
        n = len(recs)
        rates = {fname: (float(np.mean([float(fn(r)) for r in recs])) if n else 0.0) for fname, fn in features}
        out[bname] = {
            "n": n,
            "power": "POWERED (n >= 15)" if n >= POWER_MIN_N else "UNDERPOWERED (n < 15)",
            "rates": rates,
        }
    return out


def run_16ab_for_inventory(
    inventory: str,
    sl: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    dom = cc.load_icit_clean(sl, inventory, exclude_nonlinear=True)["faces_domestic_linear"]
    ded_by_cls: dict[str, list[dict[str, Any]]] = {}
    for cls in ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B"]:
        ded_by_cls[cls] = [r for r in cc.dedup_records_global([x for x in dom if x["artifact_class"] == cls]) if len(r["seq"]) >= 2]

    top5_s_fin = {s for s, _ in collections.Counter(r["seq"][-1] for r in ded_by_cls["SEAL:S"]).most_common(5)}
    feats = make_tracked_features(inventory, top5_s_fin)

    # 16A: Harappa ONLY (HARP time column)
    h_bins_order = ["Period 3B", "Period 3B/C", "Period 3C", "Period 4+", "Unrecorded"]
    h_desc: dict[str, Any] = {}
    h_cls_bins: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cls in ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B"]:
        sub = [r for r in ded_by_cls[cls] if r["site"] == "Harappa"]
        bins = {b: [r for r in sub if map_harappa_time_bin(r["time"]) == b] for b in h_bins_order}
        h_cls_bins[cls] = bins
        h_desc[cls] = descriptive_rates_table(bins, feats)

    rank_map_h = {"Period 3B": 1, "Period 3B/C": 2, "Period 3C": 3, "Period 4+": 4}
    h_tests: dict[str, Any] = {}
    for cls in ["SEAL:S", "TAB:I", "TAB:B"]:
        bins = h_cls_bins[cls]
        h_tests[f"Harappa_{cls}_P3C_vs_P3BC_len_strat"] = run_family(bins["Period 3C"], bins["Period 3B/C"], feats, rng, True)
        ranked = [(rank_map_h[b], r) for b in ["Period 3B", "Period 3B/C", "Period 3C", "Period 4+"] for r in bins[b]]
        h_tests[f"Harappa_{cls}_ordered_trend_len_strat"] = run_trend_family(ranked, feats, rng, True)
        h_tests[f"Harappa_{cls}_ordered_trend_unstrat"] = run_trend_family(ranked, feats, rng, False)

    # Phase 7 Open Lead Test: Early Period 3B+3B/C TAB:I and TAB:B vs SEAL:S / SEAL:R
    early_tab_i = h_cls_bins["TAB:I"]["Period 3B"] + h_cls_bins["TAB:I"]["Period 3B/C"]
    early_tab_b = h_cls_bins["TAB:B"]["Period 3B"] + h_cls_bins["TAB:B"]["Period 3B/C"]
    early_seal_s = h_cls_bins["SEAL:S"]["Period 3B"] + h_cls_bins["SEAL:S"]["Period 3B/C"]
    late_seal_s = h_cls_bins["SEAL:S"]["Period 3C"]
    late_seal_r = h_cls_bins["SEAL:R"]["Period 3C"]

    open_lead_tests = {
        "P3B_3BC_TAB_I_vs_P3B_3BC_SEAL_S_len_strat": run_family(early_tab_i, early_seal_s, feats, rng, True),
        "P3B_3BC_TAB_I_vs_P3B_3BC_SEAL_S_unstrat": run_family(early_tab_i, early_seal_s, feats, rng, False),
        "P3B_3BC_TAB_B_vs_P3B_3BC_SEAL_S_len_strat": run_family(early_tab_b, early_seal_s, feats, rng, True),
        "P3B_3BC_TAB_B_vs_P3B_3BC_SEAL_S_unstrat": run_family(early_tab_b, early_seal_s, feats, rng, False),
        "P3B_3BC_TAB_I_vs_P3C_SEAL_R_len_strat": run_family(early_tab_i, late_seal_r, feats, rng, True),
        "P3B_3BC_TAB_B_vs_P3C_SEAL_R_len_strat": run_family(early_tab_b, late_seal_r, feats, rng, True),
        "P3B_3BC_TAB_I_vs_P3C_SEAL_S_len_strat": run_family(early_tab_i, late_seal_s, feats, rng, True),
        "P3B_3BC_TAB_B_vs_P3C_SEAL_S_len_strat": run_family(early_tab_b, late_seal_s, feats, rng, True),
    }

    # 16B: Mohenjo-daro ONLY (Marshall/Mackay period column)
    md_bins_order = ["Early", "Intermediate", "Late", "Unrecorded"]
    md_desc: dict[str, Any] = {}
    md_cls_bins: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cls in ["SEAL:S", "SEAL:R"]:
        sub = [r for r in ded_by_cls[cls] if r["site"] == "Mohenjo-daro"]
        bins = {b: [r for r in sub if map_md_period_bin(r["period"]) == b] for b in md_bins_order}
        md_cls_bins[cls] = bins
        md_desc[cls] = descriptive_rates_table(bins, feats)

    rank_map_md = {"Early": 1, "Intermediate": 2, "Late": 3}
    md_tests = {
        "MD_SEAL_S_Late_vs_Intermediate_len_strat": run_family(md_cls_bins["SEAL:S"]["Late"], md_cls_bins["SEAL:S"]["Intermediate"], feats, rng, True),
        "MD_SEAL_R_Late_vs_Intermediate_len_strat": run_family(md_cls_bins["SEAL:R"]["Late"], md_cls_bins["SEAL:R"]["Intermediate"], feats, rng, True),
        "MD_SEAL_S_ordered_trend_len_strat": run_trend_family(
            [(rank_map_md[b], r) for b in ["Early", "Intermediate", "Late"] for r in md_cls_bins["SEAL:S"][b]], feats, rng, True
        ),
        "MD_SEAL_R_ordered_trend_len_strat": run_trend_family(
            [(rank_map_md[b], r) for b in ["Early", "Intermediate", "Late"] for r in md_cls_bins["SEAL:R"][b]], feats, rng, True
        ),
        "MD_Intermediate_SEAL_R_vs_SEAL_S_len_strat": run_family(md_cls_bins["SEAL:R"]["Intermediate"], md_cls_bins["SEAL:S"]["Intermediate"], feats, rng, True),
        "MD_Late_SEAL_R_vs_SEAL_S_len_strat": run_family(md_cls_bins["SEAL:R"]["Late"], md_cls_bins["SEAL:S"]["Late"], feats, rng, True),
    }

    return {
        "top5_S_final": sorted(top5_s_fin),
        "harappa_16A": {
            "descriptive": h_desc,
            "within_class_tests": h_tests,
            "open_lead_early_tablet_tests": open_lead_tests,
            "early_tablet_counts": {
                "P3B_3BC_TAB_I": len(early_tab_i),
                "P3B_3BC_TAB_B": len(early_tab_b),
                "P3B_3BC_SEAL_S": len(early_seal_s),
                "P3C_SEAL_S": len(late_seal_s),
                "P3C_SEAL_R": len(late_seal_r),
            },
        },
        "mohenjo_daro_16B": {
            "descriptive": md_desc,
            "tests": md_tests,
        },
    }


def run_16c_origins_and_yv_morphology(sl: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    dom_raw = cc.load_icit_clean(sl, "Raw_ICIT", exclude_nonlinear=True)["faces_domestic_linear"]
    u_map: dict[str, str] = sl["icit_to_m77_unambiguous"]

    # 1. Early origin signs (328/700, 342/740, 343/741, 347/752/760) in ICIT & Raw_M77
    p12_raw = [r for r in dom_raw if r["time"].startswith("Period 1") or r["time"].startswith("Period 2")]
    reg_sets = {
        "Period_1_2_raw": p12_raw,
        "POT_T_g_dedup_L1": cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "POT" and r["raw_type"] == "POT:T:g"]),
        "POT_T_s_dedup_L1": cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "POT" and r["raw_type"] == "POT:T:s"]),
        "SEAL_S_dedup_L2": [r for r in cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "SEAL:S"]) if len(r["seq"]) >= 2],
        "SEAL_R_dedup_L2": [r for r in cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "SEAL:R"]) if len(r["seq"]) >= 2],
        "TAB_I_dedup_L2": [r for r in cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "TAB:I"]) if len(r["seq"]) >= 2],
        "TAB_B_dedup_L2": [r for r in cc.dedup_records_global([r for r in dom_raw if r["artifact_class"] == "TAB:B"]) if len(r["seq"]) >= 2],
    }

    origin_counts = {}
    for rname, recs in reg_sets.items():
        n = len(recs)
        c700 = sum(1 for r in recs if "ICIT:700" in r["seq"])
        c740 = sum(1 for r in recs if "ICIT:740" in r["seq"])
        c741 = sum(1 for r in recs if "ICIT:741" in r["seq"])
        c752 = sum(1 for r in recs if "ICIT:752" in r["seq"])
        c760 = sum(1 for r in recs if "ICIT:760" in r["seq"])
        bg_740_347 = sum(1 for r in recs if any(a == "ICIT:740" and b in {"ICIT:752", "ICIT:760"} for a, b in zip(r["seq"], r["seq"][1:])))
        bg_347_740 = sum(1 for r in recs if any(a in {"ICIT:752", "ICIT:760"} and b == "ICIT:740" for a, b in zip(r["seq"], r["seq"][1:])))
        origin_counts[rname] = {
            "n": n,
            "ICIT:700_M77:328": c700,
            "ICIT:740_M77:342": c740,
            "ICIT:741_M77:343": c741,
            "ICIT:752_M77:347cand": c752,
            "ICIT:760_M77:347cand": c760,
            "bigram_740_to_752_760": bg_740_347,
            "bigram_752_760_to_740": bg_347_740,
        }

    # Exact Raw_M77 check for M77:342 and M77:347
    m77 = cc.load_m77_clean()
    m77_all_faces = list(m77["single_face_0"])
    for grp in ["multiline_1side", "tablets_2face", "prisms_3side", "multi_4plus"]:
        for obj in m77[grp]:
            m77_all_faces.extend(obj["faces"])
    m77_ded = cc.dedup_records_global(m77_all_faces)

    def m77_pair_stats(recs: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "n": len(recs),
            "M77:342": sum(1 for r in recs if "M77:342" in r["seq"]),
            "M77:347": sum(1 for r in recs if "M77:347" in r["seq"]),
            "M77:342>347": sum(1 for r in recs if any(a == "M77:342" and b == "M77:347" for a, b in zip(r["seq"], r["seq"][1:]))),
            "M77:347>342": sum(1 for r in recs if any(a == "M77:347" and b == "M77:342" for a, b in zip(r["seq"], r["seq"][1:]))),
        }

    m77_origin = {"raw_intact": m77_pair_stats(m77_all_faces), "dedup": m77_pair_stats(m77_ded)}

    # 2. Yadav & Vahia (2011) morphology across registers (unambiguous ICIT -> M77 mapping)
    def mapped_m77_list(seq: tuple[str, ...]) -> list[str]:
        return [u_map[t] for t in seq if t in u_map]

    yv_coverage = {}
    yv_register_rates = {}
    for rname, recs in reg_sets.items():
        if rname == "Period_1_2_raw":
            continue
        tot_toks = sum(len(r["seq"]) for r in recs)
        mapped_toks = sum(len(mapped_m77_list(r["seq"])) for r in recs)
        uniq_types = {t for r in recs for t in r["seq"]}
        mapped_types = {t for t in uniq_types if t in u_map}
        yv_coverage[rname] = {
            "n_seqs": len(recs),
            "total_tokens": tot_toks,
            "unambiguous_m77_tokens": mapped_toks,
            "token_coverage": float(mapped_toks / tot_toks) if tot_toks else 0.0,
            "unique_icit_types": len(uniq_types),
            "mapped_icit_types": len(mapped_types),
            "type_coverage": float(len(mapped_types) / len(uniq_types)) if uniq_types else 0.0,
        }
        mod_tok_share = [sum(1 for m in mapped_m77_list(r["seq"]) if m in YV_ALL_MODIFIED_M77) / max(1, len(mapped_m77_list(r["seq"]))) for r in recs if mapped_m77_list(r["seq"])]
        comp_tok_share = [sum(1 for m in mapped_m77_list(r["seq"]) if m in YV_COMPOUND_M77) / max(1, len(mapped_m77_list(r["seq"]))) for r in recs if mapped_m77_list(r["seq"])]
        yv_register_rates[rname] = {
            "has_any_YV_mod": float(np.mean([any(m in YV_ALL_MODIFIED_M77 for m in mapped_m77_list(r["seq"])) for r in recs])),
            "has_YV_Mod905": float(np.mean([any(m in YV_MOD905_M77 for m in mapped_m77_list(r["seq"])) for r in recs])),
            "has_YV_Mod906": float(np.mean([any(m in YV_MOD906_M77 for m in mapped_m77_list(r["seq"])) for r in recs])),
            "has_YV_Table6_compound": float(np.mean([any(m in YV_COMPOUND_M77 for m in mapped_m77_list(r["seq"])) for r in recs])),
            "has_YV_highfreq_compound": float(np.mean([any(m in YV_HIGHFREQ_COMPOUNDS_M77 for m in mapped_m77_list(r["seq"])) for r in recs])),
            "mean_mod_token_share_mapped": float(np.mean(mod_tok_share)) if mod_tok_share else 0.0,
            "mean_compound_token_share_mapped": float(np.mean(comp_tok_share)) if comp_tok_share else 0.0,
        }

    yv_feats = [
        ("has_any_YV_mod", lambda r: any(m in YV_ALL_MODIFIED_M77 for m in mapped_m77_list(r["seq"]))),
        ("has_YV_Mod905", lambda r: any(m in YV_MOD905_M77 for m in mapped_m77_list(r["seq"]))),
        ("has_YV_Mod906", lambda r: any(m in YV_MOD906_M77 for m in mapped_m77_list(r["seq"]))),
        ("has_YV_Table6_compound", lambda r: any(m in YV_COMPOUND_M77 for m in mapped_m77_list(r["seq"]))),
        ("has_YV_highfreq_compound", lambda r: any(m in YV_HIGHFREQ_COMPOUNDS_M77 for m in mapped_m77_list(r["seq"]))),
        ("mod_token_share_mapped", lambda r: (sum(1 for m in mapped_m77_list(r["seq"]) if m in YV_ALL_MODIFIED_M77) / len(mapped_m77_list(r["seq"]))) if mapped_m77_list(r["seq"]) else 0.0),
        ("compound_token_share_mapped", lambda r: (sum(1 for m in mapped_m77_list(r["seq"]) if m in YV_COMPOUND_M77) / len(mapped_m77_list(r["seq"]))) if mapped_m77_list(r["seq"]) else 0.0),
    ]
    yv_tests = {
        "SEAL_R_vs_SEAL_S_len_strat": run_family(reg_sets["SEAL_R_dedup_L2"], reg_sets["SEAL_S_dedup_L2"], yv_feats, rng, True),
        "TAB_I_vs_SEAL_S_len_strat": run_family(reg_sets["TAB_I_dedup_L2"], reg_sets["SEAL_S_dedup_L2"], yv_feats, rng, True),
        "TAB_B_vs_SEAL_S_len_strat": run_family(reg_sets["TAB_B_dedup_L2"], reg_sets["SEAL_S_dedup_L2"], yv_feats, rng, True),
        "POT_T_g_vs_POT_T_s_len_strat": run_family(
            [r for r in reg_sets["POT_T_g_dedup_L1"] if len(r["seq"]) >= 2],
            [r for r in reg_sets["POT_T_s_dedup_L1"] if len(r["seq"]) >= 2],
            yv_feats, rng, True
        ),
    }

    # Explicit morphological breakdown for key SEAL:R surging vs depleted signs
    key_signs_morph = [
        {"icit": "ICIT:013", "status_in_SEAL_R": "SURGING (6.5x)", "m77": u_map.get("ICIT:013"), "yv_class": "Modified (Mod902: vertical stroke at bottom on M77:013? Wait: M77:103 is stroke-numeral; M77:013 in Mod902 is person+stroke)"},
    ]
    # Build accurate programmatic lookup from primary tables (strictly M77 IDs!)
    key_list = [
        ("ICIT:013", "SURGING in SEAL:R (0.83%->5.42%, 6.5x)"),
        ("ICIT:806", "SURGING in SEAL:R (1.84%->14.17%, 7.7x)"),
        ("ICIT:407", "SURGING in SEAL:R (0.64%->10.00%, 15.6x)"),
        ("ICIT:154", "SURGING in SEAL:R (0.64%->6.67%, 10.4x)"),
        ("ICIT:001", "SURGING in SEAL:R (5.79%->12.50%, 2.2x)"),
        ("ICIT:741", "EXTINCT in SEAL:R (10.19%->0.00%)"),
        ("ICIT:151", "EXTINCT in SEAL:R (3.95%->0.00%)"),
        ("ICIT:390", "DEPLETED in SEAL:R (11.29%->2.50%)"),
        ("ICIT:520", "DEPLETED closer in SEAL:R (10.38%->4.58%)"),
        ("ICIT:002", "DEPLETED in SEAL:R (33.06%->22.92%)"),
        ("ICIT:740", "SHIFTS MEDIAL in SEAL:R"),
        ("ICIT:700", "EARLY ORIGIN (M77:328)"),
    ]
    cands_map = sl["icit_to_m77_candidates"]
    morph_rows = []
    for ic, role in key_list:
        m_unamb = u_map.get(ic)
        m_cands = cands_map.get(ic, [])
        mods = sorted([mod for mod, mset in YV_TABLE2_MODIFIERS.items() if m_unamb in mset]) if m_unamb else []
        is_comp = bool(m_unamb in YV_COMPOUND_M77) if m_unamb else False
        is_prov = bool(m_unamb in YV_PROVISIONAL_HOST_M77) if m_unamb else False
        # Special explicit notes for M77-verified candidates (verified against PDF PNGs)
        cand_mods = {}
        for mc in m_cands:
            cmods = sorted([mod for mod, mset in YV_TABLE2_MODIFIERS.items() if mc in mset])
            cand_mods[mc] = {"mods": cmods, "compound": mc in YV_COMPOUND_M77}
        morph_rows.append({
            "icit": ic,
            "role": role,
            "m77_unambiguous": m_unamb,
            "m77_candidates": m_cands,
            "yv_modifiers_on_unamb": mods,
            "yv_is_compound_on_unamb": is_comp,
            "yv_is_provisional_host": is_prov,
            "candidate_details": cand_mods,
        })

    return {
        "early_origin_counts_icit": origin_counts,
        "early_origin_counts_m77": m77_origin,
        "yv_unambiguous_mapping_coverage": yv_coverage,
        "yv_register_rates": yv_register_rates,
        "yv_register_tests": yv_tests,
        "key_sign_morphology_table": morph_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    sl = cc.load_signlist()

    res_raw = run_16ab_for_inventory("Raw_ICIT", sl, rng)
    res_hyb = run_16ab_for_inventory("HYB", sl, rng)
    res_16c = run_16c_origins_and_yv_morphology(sl, rng)

    runtime = time.perf_counter() - t0
    report = {
        "metadata": {
            "experiment": "exp16_diachronic_stratigraphy_and_origins",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "tie_tolerance": TOL,
            "power_min_n": POWER_MIN_N,
            "runtime_seconds": runtime,
        },
        "Raw_ICIT": res_raw,
        "HYB_sensitivity": res_hyb,
        "exp16C_origins_and_yv_morphology": res_16c,
    }
    clean = cc.sanitize_json(report)
    OUT_JSON.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(render_md(clean), encoding="utf-8")
    print(f"Exp 16 completed in {runtime:.2f}s -> {OUT_MD}", flush=True)


def render_md(rep: dict[str, Any]) -> str:
    m = rep["metadata"]
    r16 = rep["Raw_ICIT"]
    lines = [
        "# Experiment 16: Diachronic Stratigraphy & Early Origins (`Harappa HARP`, `Mohenjo-daro`, `Yadav & Vahia 2011`)",
        "",
        f"- **Generated (UTC):** `{m['timestamp_utc']}` | **Seed:** `{m['seed']}` | **Permutations:** `n = {m['n_perm']}` | **BH-FDR:** `q_BH <= {m['q_fdr']}` | **Runtime:** `{m['runtime_seconds']:.2f} s`",
        "- **Chronological Isolation:** Harappa (`time`: `P3B -> P3B/C -> P3C -> P4+`) and Mohenjo-daro (`period`: `Early -> Intermediate -> Late`) are kept 100% isolated.",
        "",
        "## 1. Harappa HARP `time` Trajectory (`16A`, `Raw_ICIT` Dedup `L >= 2`)",
        "",
    ]

    key_feats = ["sign_741", "sign_151", "sign_002", "sign_013", "sign_001", "sign_806_or_HYB803", "sign_407", "sign_154", "top5_S_final", "has_fish", "has_nonfish13", "has_806_154_bigram", "has_sealr_complex_013_806_407_154"]
    for cls in ["SEAL:S", "SEAL:R", "TAB:I", "TAB:B"]:
        desc = r16["harappa_16A"]["descriptive"][cls]
        lines.append(f"### Harappa `{cls}`")
        lines.append("| Stratum | `n` (`Power`) | `741` | `151` | `002` | `013` | `001` | `806` | `407` | `154` | `top5_S` | `Fish` | `NF13` | `806>154` | `R-cpx` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in ["Period 3B", "Period 3B/C", "Period 3C", "Period 4+", "Unrecorded"]:
            d = desc[b]
            rt = d["rates"]
            pw = "PWR" if d["n"] >= POWER_MIN_N else "LOW"
            lines.append(
                f"| `{b}` | {d['n']} (`{pw}`) | " + " | ".join(f"{100*rt[f]:.1f}%" for f in key_feats) + " |"
            )
        lines.append("")

    def add_sig_table(title: str, rows: list[dict[str, Any]], is_trend: bool = False) -> None:
        lines.append(f"### {title}")
        if is_trend:
            lines.append("| Feature | `n` | `r_trend` | `z` | `p_perm` | `q_BH` | Flag |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for row in rows:
                sig = " **SIG**" if row["sig"] else ""
                lines.append(f"| `{row['feature']}` | {row['n']} | {row['r_trend']:+.4f} | {row['z_score']:+.2f} | {row['p_perm']:.4f} | {row['q_BH']:.4f}{sig} | `{row['flag']}` |")
        else:
            lines.append("| Feature | `n_tgt` vs `n_ctrl` | `Tgt %` | `Ctrl %` | `Diff` | `z` | `p_perm` | `q_BH` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for row in rows:
                sig = " **SIG**" if row["sig"] else ""
                lines.append(
                    f"| `{row['feature']}` | {row['n_target']} vs {row['n_control']} | {100*row['obs_target_mean']:.1f}% | {100*row['obs_control_mean']:.1f}% | {100*row['obs_diff']:+.1f}pp | {row['z_score']:+.2f} | {row['p_perm']:.4f} | {row['q_BH']:.4f}{sig} |"
                )
        lines.append("")

    for tname, rows in r16["harappa_16A"]["within_class_tests"].items():
        add_sig_table(f"Harappa Within-Class Test: `{tname}`", rows, is_trend=("trend" in tname))

    lines.extend(["## 2. Phase 7 Open Lead: Early Harappa `P3B+3B/C` Tablets (`TAB:I`, `TAB:B`) vs. Seals", ""])
    for tname, rows in r16["harappa_16A"]["open_lead_early_tablet_tests"].items():
        add_sig_table(f"`{tname}`", rows, is_trend=False)

    lines.extend(["## 3. Mohenjo-daro Marshall/Mackay `period` Track (`16B`, `Raw_ICIT` Dedup `L >= 2`)", ""])
    for cls in ["SEAL:S", "SEAL:R"]:
        desc = r16["mohenjo_daro_16B"]["descriptive"][cls]
        lines.append(f"### Mohenjo-daro `{cls}`")
        lines.append("| Period | `n` (`Power`) | `741` | `151` | `002` | `013` | `001` | `806` | `407` | `154` | `top5_S` | `Fish` | `NF13` | `806>154` | `R-cpx` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in ["Early", "Intermediate", "Late", "Unrecorded"]:
            d = desc[b]
            rt = d["rates"]
            pw = "PWR" if d["n"] >= POWER_MIN_N else "LOW"
            lines.append(f"| `{b}` | {d['n']} (`{pw}`) | " + " | ".join(f"{100*rt[f]:.1f}%" for f in key_feats) + " |")
        lines.append("")

    for tname, rows in r16["mohenjo_daro_16B"]["tests"].items():
        add_sig_table(f"Mohenjo-daro Test: `{tname}`", rows, is_trend=("trend" in tname))

    c16 = rep["exp16C_origins_and_yv_morphology"]
    lines.extend(["## 4. Early Origins & Yadav & Vahia (2011) Morphology (`16C`)", ""])
    lines.append("| Register | `n` | `700 (M77:328)` | `740 (M77:342)` | `741 (M77:343)` | `752` | `760` | `740>347` | `347>740` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rname, d in c16["early_origin_counts_icit"].items():
        lines.append(f"| `{rname}` | {d['n']} | {d['ICIT:700_M77:328']} | {d['ICIT:740_M77:342']} | {d['ICIT:741_M77:343']} | {d['ICIT:752_M77:347cand']} | {d['ICIT:760_M77:347cand']} | {d['bigram_740_to_752_760']} | {d['bigram_752_760_to_740']} |")

    lines.extend(["", "### Yadav & Vahia (2011) Register Morphology Rates (Unambiguous `ICIT -> M77`)", ""])
    lines.append("| Register | Tok Cov % | `Any YV Mod %` | `Mod 905 %` | `Mod 906 %` | `Table 6 Cmpd %` | `HF Cmpd %` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for rname, rt in c16["yv_register_rates"].items():
        cov = c16["yv_unambiguous_mapping_coverage"][rname]["token_coverage"]
        lines.append(
            f"| `{rname}` | {100*cov:.1f}% | {100*rt['has_any_YV_mod']:.1f}% | {100*rt['has_YV_Mod905']:.1f}% | "
            f"{100*rt['has_YV_Mod906']:.1f}% | {100*rt['has_YV_Table6_compound']:.1f}% | {100*rt['has_YV_highfreq_compound']:.1f}% |"
        )
    lines.append("")
    for tname, rows in c16["yv_register_tests"].items():
        add_sig_table(f"YV Morphology Test: `{tname}`", rows, is_trend=False)

    lines.extend(["### Key `SEAL:R` Surging vs. Extinct/Depleted Sign Morphology", ""])
    lines.append("| `ICIT` | Role | `M77 Unamb` | `M77 Cands` | `YV Mods (Unamb)` | `YV Cmpd` | Candidate Details |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in c16["key_sign_morphology_table"]:
        lines.append(
            f"| `{row['icit']}` | {row['role']} | `{row['m77_unambiguous']}` | `{row['m77_candidates']}` | `{row['yv_modifiers_on_unamb']}` | `{row['yv_is_compound_on_unamb']}` | `{row['candidate_details']}` |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
