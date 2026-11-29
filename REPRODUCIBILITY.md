# Reproducibility Guide

This repository supports three deterministic verification tiers via [`reproduce.py`](reproduce.py).

## Environment Requirements

- **Python:** `3.11+` (developed and verified on Python `3.14`)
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
   All Monte Carlo permutation tests (`n = 2,000`) use fixed experiment-specific seeds recorded in [`results/master_experiment_registry.json`](results/master_experiment_registry.json). Note that because scripts in `scripts/experiments/` were originally written for the workspace `reports/` layout, running `--full` after staging upstream inputs reproduces the exact JSONs under `results/` or `reports/` as documented in each script header.
