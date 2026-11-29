#!/usr/bin/env python3
"""
Experiment 20: Gulf Primary v4 Triangulation Update (Exp 12B v3)

Uses data/parsed/seals_gulf_primary_v4.json (incorporating direct visual inspection
of Gadd 1932 Plates I-III + pp. 5-15: promoting Laursen No. 16 / Gadd No. 2 = ICIT:3897.1
to Tier 1, bringing ICIT Tier-1 SEAL:C to n=7 and SEAL:C+CY to n=8, and proving
ICIT:6000.1 = ICIT:3898.1 duplicate for Gadd No. 16).

Runs across Raw_ICIT, HYB, HYB2 (n_perm = 2,000, seed = 20262020, q_BH <= 0.01),
plus Plate-Order sensitivity (ICIT:3863.1) and Duplicate-Reading sensitivity
(swapping ICIT:6000.1 <-> ICIT:3898.1 for Gadd No. 16).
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
import exp12b_v2_gulf_sealr_triangulation as e12b  # noqa: E402

SEED = 20262020
N_PERM = 2000
Q_FDR = 0.01

V4_JSON = ROOT / "data" / "parsed" / "seals_gulf_primary_v4.json"
OUT_JSON = ROOT / "reports" / "exp20_gulf_v4_update.json"
OUT_MD = ROOT / "reports" / "exp20_gulf_v4_update.md"
INVENTORIES = ["Raw_ICIT", "HYB", "HYB2"]


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    signlist = cc.load_signlist()
    v4 = json.loads(V4_JSON.read_text(encoding="utf-8"))

    v4_by_icit: dict[str, dict[str, Any]] = {}
    for rec in v4["records"]:
        if rec.get("corpus_icit_id"):
            v4_by_icit[rec["corpus_icit_id"]] = rec

    tier1_icit_c_ids = set(v4["tier1_summary"]["icit_verified_intact_external_seal_c"])
    tier1_icit_cy_ids = set(v4["tier1_summary"]["icit_verified_intact_external_seal_cy"])

    by_inv: dict[str, Any] = {}
    for inv in INVENTORIES:
        ds = cc.load_icit_clean(signlist, inventory=inv, exclude_nonlinear=True)
        dom_s_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:S" and len(f["seq"]) >= 2]
        )
        dom_r_recs = cc.dedup_records_global(
            [f for f in ds["faces_domestic_linear"] if f["artifact_class"] == "SEAL:R" and len(f["seq"]) >= 2]
        )
        dom_s_seqs = [r["seq"] for r in dom_s_recs]
        dom_r_seqs = [r["seq"] for r in dom_r_recs]
        train_s_set = set(dom_s_seqs)
        train_r_set = set(dom_r_seqs)

        lm_s = cc.build_lm_counts(dom_s_seqs)
        lm_r = cc.build_lm_counts(dom_r_seqs)
        top5_s = {k for k, _ in collections.Counter(s[-1] for s in dom_s_seqs).most_common(5)}
        top5_r = {k for k, _ in collections.Counter(s[-1] for s in dom_r_seqs).most_common(5)}

        t1_c_recs: list[dict[str, Any]] = []
        t1_c_plate_recs: list[dict[str, Any]] = []
        t1_c_dup3898_recs: list[dict[str, Any]] = []
        t1_cy_recs: list[dict[str, Any]] = []

        rec_3898: dict[str, Any] | None = None
        for f in ds["faces_external_linear"]:
            if f"ICIT:{f['id']}" == "ICIT:3898.1":
                rec_3898 = f
                break
        assert rec_3898 is not None, "Missing ICIT:3898.1 in faces_external_linear"

        for f in ds["faces_external_linear"]:
            if len(f["seq"]) < 2:
                continue
            icid = f"ICIT:{f['id']}"
            vrec = v4_by_icit.get(icid)
            if vrec and vrec.get("is_pseudo_script"):
                continue

            if icid in tier1_icit_c_ids:
                t1_c_recs.append(f)
                if vrec and "icit_dir_override_rl_plate" in vrec:
                    f_ov = dict(f)
                    f_ov["seq"] = cc.map_icit_seq(tuple(vrec["icit_dir_override_rl_plate"]), inv, signlist)
                    t1_c_plate_recs.append(f_ov)
                else:
                    t1_c_plate_recs.append(f)

                if icid == "ICIT:6000.1":
                    t1_c_dup3898_recs.append(rec_3898)
                else:
                    t1_c_dup3898_recs.append(f)

            if icid in tier1_icit_cy_ids:
                t1_cy_recs.append(f)

        t1_c_dedup = cc.dedup_records_global(t1_c_recs)
        t1_c_plate_dedup = cc.dedup_records_global(t1_c_plate_recs)
        t1_c_dup3898_dedup = cc.dedup_records_global(t1_c_dup3898_recs)
        t1_c_cy_dedup = cc.dedup_records_global(t1_c_recs + t1_cy_recs)
        t1_c_cy_dup3898_dedup = cc.dedup_records_global(t1_c_dup3898_recs + t1_cy_recs)

        comps = {
            "1a_tier1_v4_C_vs_dom_R": e12b._run_comparison(
                f"{inv}: (1a) Tier-1 v4 Gulf SEAL:C (n=7) vs Late SEAL:R",
                [r["seq"] for r in t1_c_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "1b_tier1_v4_C_vs_dom_S": e12b._run_comparison(
                f"{inv}: (1b) Tier-1 v4 Gulf SEAL:C (n=7) vs Mature SEAL:S",
                [r["seq"] for r in t1_c_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "2a_tier1_v4_C_plus_CY_vs_dom_R": e12b._run_comparison(
                f"{inv}: (2a) Tier-1 v4 Gulf SEAL:C+CY (n=8) vs Late SEAL:R",
                [r["seq"] for r in t1_c_cy_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "2b_tier1_v4_C_plus_CY_vs_dom_S": e12b._run_comparison(
                f"{inv}: (2b) Tier-1 v4 Gulf SEAL:C+CY (n=8) vs Mature SEAL:S",
                [r["seq"] for r in t1_c_cy_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "3a_sens_plate3863_C_vs_dom_R": e12b._run_comparison(
                f"{inv}: (3a) Sensitivity 3863.1 R->L Plate Order SEAL:C (n=7) vs Late SEAL:R",
                [r["seq"] for r in t1_c_plate_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "3b_sens_plate3863_C_vs_dom_S": e12b._run_comparison(
                f"{inv}: (3b) Sensitivity 3863.1 R->L Plate Order SEAL:C (n=7) vs Mature SEAL:S",
                [r["seq"] for r in t1_c_plate_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "4a_sens_dup3898_C_vs_dom_R": e12b._run_comparison(
                f"{inv}: (4a) Sensitivity Gadd 16 = ICIT:3898.1 SEAL:C (n=7) vs Late SEAL:R",
                [r["seq"] for r in t1_c_dup3898_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
            "4b_sens_dup3898_C_vs_dom_S": e12b._run_comparison(
                f"{inv}: (4b) Sensitivity Gadd 16 = ICIT:3898.1 SEAL:C (n=7) vs Mature SEAL:S",
                [r["seq"] for r in t1_c_dup3898_dedup], dom_s_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:S", rng,
            ),
            "4c_sens_dup3898_C_plus_CY_vs_dom_R": e12b._run_comparison(
                f"{inv}: (4c) Sensitivity Gadd 16 = ICIT:3898.1 SEAL:C+CY (n=8) vs Late SEAL:R",
                [r["seq"] for r in t1_c_cy_dup3898_dedup], dom_r_seqs, lm_s, lm_r, train_s_set, train_r_set, top5_s, top5_r,
                "Domestic SEAL:R", rng,
            ),
        }

        by_inv[inv] = {
            "counts": {
                "dom_seal_s_L2_plus": len(dom_s_seqs),
                "dom_seal_r_L2_plus": len(dom_r_seqs),
                "tier1_v4_c_n": len(t1_c_dedup),
                "tier1_v4_c_plus_cy_n": len(t1_c_cy_dedup),
            },
            "tier1_v4_ids": [f"ICIT:{r['id']}" for r in t1_c_dedup],
            "tier1_v4_plus_cy_ids": [f"ICIT:{r['id']}" for r in t1_c_cy_dedup],
            "comparisons": comps,
        }

    # Build Gadd (1932) plate-by-plate audit summary from v4
    gadd_audit_rows = []
    for r in v4["records"]:
        txt = str(r.get("Catalog_Ref", "")) + " " + str(r.get("alt_refs", ""))
        if "Gadd" in txt or "gadd_1932_plate_ref" in r:
            gadd_audit_rows.append({
                "catalog_ref": r.get("Catalog_Ref"),
                "alt_refs": r.get("alt_refs"),
                "gadd_plate_ref": r.get("gadd_1932_plate_ref"),
                "site": r.get("Site"),
                "icit_id": r.get("corpus_icit_id"),
                "m77_id": r.get("corpus_m77_id"),
                "tier1_icit": r.get("tier1_icit_eligible"),
                "tier1_m77": r.get("tier1_m77_eligible"),
                "note": r.get("plate_notes") or r.get("gadd_1932_audit_note") or "",
            })

    payload = cc.sanitize_json({
        "metadata": {
            "experiment": "Exp 20: Gulf Primary v4 (Gadd 1932 Plate Verification) Triangulation Update",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": SEED,
            "n_perm": N_PERM,
            "q_fdr": Q_FDR,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "v4_tier1_summary": v4["tier1_summary"],
        "v4_audit_status_counts": v4["audit_status_counts"],
        "gadd_1932_plate_audit": gadd_audit_rows,
        "by_inventory": by_inv,
    })

    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    raw = by_inv["Raw_ICIT"]
    lines = [
        "# Experiment 20: Gadd (1932) Ur Seal Plates & Gulf `v4` Triangulation Update (`Exp 12B v3`)",
        "",
        f"- **Generated (UTC):** `{payload['metadata']['generated_utc']}` | **Seed:** `{SEED}` | **Permutations:** `n = {N_PERM}` | **BH-FDR:** `q_BH <= {Q_FDR}`",
        f"- **Gadd (1932) `v4` Promotion:** Visual inspection of Gadd (1932) Plate I/2 & p. 7 confirms `Laursen No. 16` (`Gadd No. 2`, `BM 122187`, `M77:9832.0`) matches `ICIT:3897.1` (`+093-340-924-220-528+`), expanding Tier-1 `ICIT` external `SEAL:C` from `n = 6` -> **`n = {raw['counts']['tier1_v4_c_n']}`** (`{', '.join(raw['tier1_v4_ids'])}`) and `SEAL:C + SEAL:CY` from `n = 7` -> **`n = {raw['counts']['tier1_v4_c_plus_cy_n']}`**.",
        "- **Duplicate Guard (`Gadd No. 16`):** Plate III/16 & pp. 13–14 prove `ICIT:6000.1` (`BM 123208`, mislabeled `site=Dilmun` in ICIT) and `ICIT:3898.1` (`U.17649`, `site=Ur`) are the **exact same seal**, preventing double-counting while verifying reading-variant sensitivity.",
        f"- **Rule 2 Preservation:** `{v4['audit_status_counts']}` (`20` `not_confirmed` and `1` `needs_primary_check` non-Gadd rows remain untouched).",
        "",
        "## 1. Gadd (1932) Plate-by-Plate Verification Table",
        "",
        "| Catalog / Gadd Ref | Plate Ref | Site | `ICIT` | `M77` | Tier-1 (`ICIT`/`M77`) | Visual Audit Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in gadd_audit_rows:
        lines.append(
            f"| `{g['catalog_ref']}` ({', '.join(g['alt_refs'])}) | {g['gadd_plate_ref']} | {g['site']} | `{g['icit_id']}` | `{g['m77_id']}` | `{g['tier1_icit']}`/`{g['tier1_m77']}` | {g['note']} |"
        )

    lines.extend([
        "",
        "## 2. Gulf `v4` Triangulation Matrix (`Raw_ICIT`, `HYB`, `HYB2`)",
        "",
        "| Inventory & Comparison (`n_t` vs `n_c`) | `bg_int_S` (`q_BH`) | `bg_bnd_S` (`q_BH`) | `bg_int_R` (`q_BH`) | `bg_bnd_R` (`q_BH`) | `top5_S` (`q_BH`) | `P1 H_fin` (`q_BH`) | `P3 D_KL(init)` (`q_BH`) | `P3 D_KL(fin)` (`q_BH`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _fs(d: dict[str, Any]) -> str:
        return f"{d['obs_target_mean']:.3f} vs {d['obs_control_mean']:.3f} (`{d['q_bh']:.4f}`)"

    def _fd(d: dict[str, Any]) -> str:
        return f"{d['obs_bits']:.3f} vs {d['null_mean_bits']:.3f} (`{d['q_bh']:.4f}`)"

    for inv in INVENTORIES:
        for ckey, c in by_inv[inv]["comparisons"].items():
            st = c["stratified_tests"]
            lines.append(
                f"| `{inv}` `{ckey}` ({c['n_target']} vs {c['n_control']}) | "
                f"{_fs(st['bg_int_S'])} | {_fs(st['bg_bnd_S'])} | "
                f"{_fs(st['bg_int_R'])} | {_fs(st['bg_bnd_R'])} | "
                f"{_fs(st['top5_ret_S'])} | "
                f"{_fd(c['p1_h_final'])} | {_fd(c['p3_d_kl_init'])} | {_fd(c['p3_d_kl_final'])} |"
            )

    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exp 20 completed in {time.time() - t0:.2f}s -> {OUT_MD}")


if __name__ == "__main__":
    main()
