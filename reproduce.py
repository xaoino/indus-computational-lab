"""Unified reproduction CLI for Indus Computational Lab (Path A Release v1)."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent


def _reject_const(c: str) -> None:
    raise ValueError(f"Invalid JSON constant detected: {c}")


def _scan_nan_inf(obj, ctx: str) -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {ctx}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _scan_nan_inf(v, f"{ctx}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_nan_inf(v, f"{ctx}[{i}]")


def scan_all_jsons() -> int:
    jsons = sorted((ROOT / "data").rglob("*.json")) + sorted((ROOT / "results").rglob("*.json"))
    for p in jsons:
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)
        _scan_nan_inf(data, p.relative_to(ROOT).as_posix())
    print(f"[JSON AUDIT] Verified {len(jsons)} JSON files: 0 NaN/Inf values.")
    return len(jsons)


def run_cmd(cmd: list[str], label: str) -> float:
    print(f"\n=== {label} ===", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise SystemExit(f"FAILED ({res.returncode}) after {dt:.2f}s: {' '.join(cmd)}")
    print(f"[STEP TIMING] {label}: {dt:.2f}s", flush=True)
    return dt


def mode_smoke() -> int:
    t0 = time.time()
    scan_all_jsons()
    run_cmd([sys.executable, str(ROOT / "scripts" / "validate_parsed_data.py"), "--check-only"],
            "1/4 Schema & Prefix Isolation Validation")
    raw_icit = ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv"
    raw_m77 = ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv"
    if raw_icit.exists() and raw_m77.exists():
        run_cmd(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, 'scripts'); import corpus_clean as cc; cc.run_unit_tests(); print('corpus_clean unit tests PASSED')",
            ],
            "2/4 Raw Corpus Clean Assertions",
        )
    else:
        print("\n=== 2/4 Raw Corpus Clean Assertions ===")
        print("[INFO] Raw upstream CSVs not staged under external_corpora/raw_corpora/; skipping raw-CSV assertions (run scripts/fetch_open_data.py to stage).")
    run_cmd([sys.executable, str(ROOT / "scripts" / "audit_manuscript_numbers.py")],
            "3/4 Manuscript Number, Prefix & LaTeX/BibTeX Audit")
    run_cmd([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests" / "test_release_integrity.py")],
            "4/4 Release Integrity Test Suite")
    print(f"\nSMOKE GATE PASSED in {time.time() - t0:.2f}s (exit 0).")
    return 0


def mode_tables() -> int:
    run_cmd([sys.executable, str(ROOT / "scripts" / "generate_manuscript_tables.py")],
            "Generating Deterministic Markdown & LaTeX Tables from results/json/")
    return 0


def mode_full(dry_run: bool = False) -> int:
    pipeline = [
        ("scripts/experiments/parse_bronze_age_comparanda.py", "Parse Ur III (CDLI) & Linear B comparanda"),
        ("scripts/experiments/parse_proto_elamite_cdli.py", "Parse Proto-Elamite (CDLI PE_FULL & PE_NONNUM)"),
        ("scripts/experiments/build_hybrid_signlist.py", "Build canonical_hybrid_signlist.json"),
        ("scripts/experiments/build_gulf_primary_v4.py", "Build seals_gulf_primary_v4.json"),
        ("scripts/experiments/phase6_preflight_audit.py", "Phase 6 clean corpus preflight audit"),
        ("scripts/experiments/phase8_stratigraphy_audit.py", "Phase 8 stratigraphy audit"),
        ("scripts/experiments/exp01_motif_sign_mi.py", "Exp 01: Motif vs Sign MI"),
        ("scripts/experiments/exp02_allograph_clustering.py", "Exp 02: Allograph & stroke height"),
        ("scripts/experiments/exp03_gulf_foreign_syntax.py", "Exp 03: Gulf LM & Meluhhan names"),
        ("scripts/experiments/exp04_openers_and_dropped_finals.py", "Exp 04: Openers & terminal 740"),
        ("scripts/experiments/exp05_ventris_site_paradigms_and_strokes.py", "Exp 05: Site paradigms & strokes"),
        ("scripts/experiments/exp05c_dedup_audit.py", "Exp 05c: Dedup audit & staircase"),
        ("scripts/experiments/exp06_powered_onomastics_and_contact_fit.py", "Exp 06: Onomastic cohort & Gulf checks"),
        ("scripts/experiments/exp07_internal_rosetta_bipartite_graph.py", "Exp 07: Tablet-seal bridge"),
        ("scripts/experiments/exp08_compositional_grammar_and_emblem_null.py", "Exp 08: Block segmentation & emblem null"),
        ("scripts/experiments/exp09_visual_ligatures_mirrors_and_091_portability.py", "Exp 09: Visual ligatures & mirrors"),
        ("scripts/experiments/exp10_nonlocal_agreement_and_generative_ceiling.py", "Exp 10: ExactCellPerm ceiling"),
        ("scripts/experiments/exp11_tablet_prism_combinatorics.py", "Exp 11: 2-face tablets & 3-sided prisms"),
        ("scripts/experiments/exp12_commutation_graph_and_round_seal_control.py", "Exp 12: Commutation graph & SEAL:R"),
        ("scripts/experiments/exp12b_v2_gulf_sealr_triangulation.py", "Exp 12B v2: Laursen Tier-1 Gulf triangulation"),
        ("scripts/experiments/exp13_everyday_objects_and_tools_cross_register.py", "Exp 13: Everyday objects & tools"),
        ("scripts/experiments/exp14_bronze_age_comparanda_benchmark.py", "Exp 14: Ur III & Linear B benchmark"),
        ("scripts/experiments/exp15_pathC_detective_deep_dive.py", "Exp 15: BNGL/POT, SEAL:R & Fish vs NF13"),
        ("scripts/experiments/exp16_diachronic_stratigraphy_and_origins.py", "Exp 16: HARP/MD stratigraphy & Table 6"),
        ("scripts/experiments/exp17_bngl_bare_name_projection.py", "Exp 17: BNGL bare-name projection"),
        ("scripts/experiments/exp18_relational_bridge_and_slot_anatomy.py", "Exp 18: Blind bridges & slot entropy"),
        ("scripts/experiments/exp19_proto_elamite_4way_triangle.py", "Exp 19: Proto-Elamite 4-way triangle"),
        ("scripts/experiments/exp20_gulf_v4_update.py", "Exp 20: Gadd (1932) Gulf v4 update"),
        ("scripts/experiments/exp21_autonomous_bridge_anatomy.py", "Exp 21: 3-cycle bridge anatomy"),
        ("scripts/experiments/exp22_contact_orphans_and_biscript_audit.py", "Exp 22: Contact orphans & biscript ledger"),
        ("scripts/experiments/exp23_late_harappan_megalithic_anti_pareidolia.py", "Exp 23: Zhang-Suen anti-pareidolia"),
        ("scripts/experiments/exp24_typological_constraint_falsifier.py", "Exp 24: 3-axis polarity & 6-family falsifier"),
        ("scripts/experiments/exp24a_m77_sensitivity.py", "Exp 24A-M77: Raw_M77 (~417-sign) sensitivity check"),
        ("scripts/generate_manuscript_tables.py", "Regenerate manuscript tables"),
        ("scripts/audit_manuscript_numbers.py", "Audit manuscript numbers & LaTeX"),
    ]
    raw_req = [
        ROOT / "external_corpora" / "raw_corpora" / "icit_lipi" / "inscriptions.csv",
        ROOT / "external_corpora" / "raw_corpora" / "m77" / "m77_indusscript_real_corpus.csv",
        ROOT / "external_corpora" / "bronze_age_comparanda" / "cdli_ur3" / "cdli_cat.csv",
        ROOT / "external_corpora" / "bronze_age_comparanda" / "cdli_ur3" / "cdliatf_unblocked.atf",
        ROOT / "external_corpora" / "bronze_age_comparanda" / "linear_b" / "Linear-B-Dataset-master" / "tablet-sets" / "tablets.csv",
        ROOT / "external_corpora" / "indus-valley-script-corpus" / "features",
        ROOT / "external_corpora" / "indus-valley-script-corpus" / "corpus",
        ROOT / "external_corpora" / "indus-valley-script" / "data_open" / "comparanda_short",
        ROOT / "external_corpora" / "indus-valley-script" / "outputs" / "anchors" / "m77_unicorn_vs_other_animals_fisher.csv",
        ROOT / "external_corpora" / "indus-valley-script" / "positive_control" / "data_open",
        ROOT / "external_corpora" / "m77_pngs" / "1.png",
    ]
    if dry_run:
        print("=== FULL REPRODUCTION PIPELINE (DRY RUN, n=2,000 fixed-seed) ===")
        for sp, desc in pipeline:
            print(f"  python {sp}  # {desc}")
        return 0
    missing = [str(p.relative_to(ROOT)) for p in raw_req if not p.exists()]
    if missing:
        print("Missing staged raw inputs required for --full rerun:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("Run `python scripts/fetch_open_data.py` first (and stage m77_pngs/ for exp09/exp23), or use `--smoke` / `--tables`.", file=sys.stderr)
        return 1

    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "visuals").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "json").mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    synced = False
    for sp, desc in pipeline:
        if not synced and sp in ("scripts/generate_manuscript_tables.py", "scripts/audit_manuscript_numbers.py"):
            reports_dir = ROOT / "reports"
            results_json_dir = ROOT / "results" / "json"
            copied: list[str] = []
            for jp in sorted(reports_dir.glob("*.json")):
                if jp.name.startswith("exp") or jp.name in {"phase6_preflight_audit.json", "phase8_stratigraphy_audit.json"}:
                    shutil.copy2(jp, results_json_dir / jp.name)
                    copied.append(jp.name)
            print(f"\n[SYNC JSON] Copied {len(copied)} freshly computed JSONs from reports/ to results/json/.", flush=True)
            synced = True
        if sp.endswith("exp21_autonomous_bridge_anatomy.py"):
            for cyc in ("1", "2", "3"):
                run_cmd([sys.executable, str(ROOT / sp), "--cycle", cyc], f"{desc} (Cycle {cyc})")
        else:
            run_cmd([sys.executable, str(ROOT / sp)], desc)
    total_dt = time.perf_counter() - t_all
    print(f"\n[FULL PIPELINE COMPLETE] Total elapsed runtime: {total_dt:.2f}s ({total_dt / 60.0:.2f} min).", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Indus Computational Lab release reproduction CLI.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true", help="Fast (<30s) integrity, JSON, schema & number audit.")
    group.add_argument("--tables", action="store_true", help="Deterministically regenerate Markdown & LaTeX tables.")
    group.add_argument("--full", action="store_true", help="Execute full fixed-seed (n=2,000) Phase 1-10 pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Show --full pipeline commands without executing.")
    args = parser.parse_args()

    if args.smoke:
        return mode_smoke()
    if args.tables:
        return mode_tables()
    return mode_full(dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
