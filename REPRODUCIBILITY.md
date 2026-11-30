# Reproducibility Guide

This repository supports three deterministic verification tiers via [`reproduce.py`](reproduce.py).

## Environment Requirements

- **Python:** `3.12+` (required by `numpy==2.5.5` and `scipy==1.18.1`; developed and verified on Python `3.14`)
- **Dependencies:** Pinned in [`requirements.txt`](requirements.txt) (`numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.1`, `matplotlib==3.11.2`, `Pillow==13.0.0`, `pytest==9.2.0`).
- **LaTeX Note:** [`manuscript/manuscript.tex`](manuscript/manuscript.tex) compiles cleanly with `Tectonic` (`0` errors, `0` `Overfull \hbox` warnings) as well as any standard TeX Live / MiKTeX installation with `natbib`, `booktabs`, and `graphicx`; [`scripts/audit_manuscript_numbers.py`](scripts/audit_manuscript_numbers.py) additionally enforces structural LaTeX/BibTeX linting inside `--smoke`.

```bash
pip install -r requirements.txt
```

---

## Tier 1: Fast Smoke & Integrity Verification (`< 10s`, Committed Outputs Only — Zero Upstream Downloads Required)

```bash
python reproduce.py --smoke
```

Executes four automated gates on the **committed** release artifacts (without recomputing the Monte Carlo experiments from raw corpora; use `--full` for end-to-end recomputation):
1. **Strict JSON Integrity Scan:** Parses all `46` JSON files in `data/`, `results/json/`, and `results/master_experiment_registry.json` with constant rejection (`NaN`/`Infinity`), confirming `0` invalid floats.
2. **Schema & Prefix Isolation Check:** Runs `python scripts/validate_parsed_data.py --check-only` confirming `0` unprefixed sign tokens and strict `GEMINI.md` Rule 2 quarantine.
3. **Manuscript, Table & LaTeX/BibTeX Audit:** Runs `python scripts/audit_manuscript_numbers.py` verifying authoritative post-Carbon anchors, forbidden stale-number guards, balanced LaTeX braces/environments, clean underscore escaping, `100%` figure/table target resolution, and `100%` 1:1 BibTeX key resolution.
4. **Pytest Suite:** Runs `pytest -q tests/test_release_integrity.py`, asserting `0` absolute paths, `0` bundled PDFs, `0` files `> 25 MB`, `100%` relative Markdown links, and `py_compile` across every `.py` file.

---

## Tier 2: Deterministic Table Regeneration

```bash
python reproduce.py --tables
```

Runs [`scripts/generate_manuscript_tables.py`](scripts/generate_manuscript_tables.py) to overwrite [`manuscript/tables/tab01_corpus_and_registers.md`](manuscript/tables/tab01_corpus_and_registers.md) through `tab06_six_family_constraint_matrix.{md,tex}` deterministically from `results/json/*.json`.

---

## Tier 3: Full Fixed-Seed (`n = 2,000`) Pipeline Rerun

1. Inspect and fetch excluded upstream inputs:
   ```bash
   python scripts/fetch_open_data.py --list
   python scripts/fetch_open_data.py --only all
   python scripts/fetch_open_data.py --verify-sha256
   ```
   (Stage `external_corpora/m77_pngs/1.png..417.png` from the open Kaggle `IM-417-150` dataset before running `Exp 09`, `Exp 23`, or `render_*.py`.)
2. Preview or execute the full ordered Phase 1–10 pipeline:
   ```bash
   python reproduce.py --full --dry-run
   python reproduce.py --full
   ```
   All Monte Carlo permutation tests (`n = 2,000`) use fixed experiment-specific seeds recorded in [`results/master_experiment_registry.json`](results/master_experiment_registry.json). `reproduce.py --full` executes all `35` ordered pipeline entries (`37` command runs including `Exp 21` Cycles `1`–`3`), logs per-step and total elapsed runtime, and automatically syncs freshly computed `reports/*.json` into `results/json/` prior to [`scripts/generate_manuscript_tables.py`](scripts/generate_manuscript_tables.py) and [`scripts/audit_manuscript_numbers.py`](scripts/audit_manuscript_numbers.py).

---

## Clean-Room `--full` Verification Log (`v1.0.2`)

- **Environment & Isolation:** Executed inside an isolated clean-room copy (`Python 3.14.0`, 64-bit Windows) after deleting all `33` files under `results/json/` (`0` remaining prior to run).
- **Upstream Staging & SHA-256 Digests:** Fetched fresh via `scripts/fetch_open_data.py --only corpora` and `--only comparanda` (`inscriptions.csv` `b8dcb325a2e2...`, `m77_indusscript_real_corpus.csv` `c87b82a6d0ce...`, `cdli_cat.csv` `2e3232f75325...`, `cdliatf_unblocked.atf` `2896ec253767...`, `linear_b_master.zip` `e42d2563a7e0...`, `indus_valley_script_main.zip` `dd0e40c49242...`, `mayig_indus_valley_script_corpus_main.zip` `81a37bd80e56...`), plus `417` staged Kaggle `IM-417-150` PNGs (`combined_sha256=f40ebe9c44ad...`); `0` mismatches against Part 2 of [`SHA256SUMS.txt`](SHA256SUMS.txt).
- **Runtime:** `python reproduce.py --full` completed in **`5684.33s` (`94.74 min`)** (`Exp 08`: `1223.38s`, `Exp 10`: `758.38s`, `Exp 19`: `758.14s`, `Exp 14`: `756.82s`, `Exp 05`: `672.11s`, `Exp 12`: `289.54s`, `Exp 07`: `282.65s`).
- **Numeric Match & Bugs Caught:** `31/31` pipeline JSONs (`exp01`–`exp24a`, `phase6_preflight_audit.json`, `phase8_stratigraphy_audit.json`) + `canonical_hybrid_signlist.json` + `seals_gulf_primary_v4.json` matched committed outputs within `<= 1e-9` float tolerance (noting `phase2_baseline_verification.json` and `phase10_preflight_audit.json` are historical preflight logs outside `--full`). Clean-room execution caught and resolved two genuine defects: (1) `PYTHONHASHSEED`-dependent `set[str]` iteration in [`scripts/experiments/exp17_bngl_bare_name_projection.py`](scripts/experiments/exp17_bngl_bare_name_projection.py#L419) (patched with `sorted(...)` and verified `0` diffs across `PYTHONHASHSEED=1` vs. `999`), and (2) missing `corpus_clean.run_unit_tests()` during staged `--smoke` (added to [`scripts/corpus_clean.py`](scripts/corpus_clean.py) and verified `--smoke` exit `0` in `15.17s`).
- **ICIT `R->L` Orientation Audit (`43/43` Scripts):** Programmatic inspection of [`scripts/corpus_clean.py`](scripts/corpus_clean.py#L294) and all `43` scripts in `scripts/experiments/` confirmed `0` raw-order leaks and `0` double-reversals.
