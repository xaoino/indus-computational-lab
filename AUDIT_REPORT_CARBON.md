# Pre-Submission Referee & Reproducibility Audit Report (`Carbon`)

**Target:** `release_v1/` (Indus Computational Lab — Path A Release v1.0)  
**Audit Date:** `2026-11-28`  
**Scope:** Fresh-context, read-only adversarial verification of reproducibility gates, `>= 25` live JSON-to-manuscript statistics, stale-number guards, copyright/SHA-256/path/prefix hygiene, BibTeX/primary-PDF fidelity, and LaTeX/visual plate integrity (`GEMINI.md` Rules 1–6), including post-fix re-verification of all mandatory and non-blocking items.

---

## 1. Executive Summary & Gate Results

| Audit Pillar | Outcome | Verified Evidence |
| :--- | :--- | :--- |
| **1. Smoke & Reproducibility Gate** | **PASS** | `python release_v1/reproduce.py --smoke` exited `0` in `8.43s` (`0` warnings; `45` JSON files verified with `0` `NaN`/`Inf`; `validate_parsed_data.py --check-only` PASSED; `audit_manuscript_numbers.py` PASSED; `8 passed in 5.66s` on `pytest`). `fetch_open_data.py --list` and `reproduce.py --full --dry-run` (`34` steps) exited `0`. Deterministic table generation matches all `12` files in `manuscript/tables/` byte-for-byte (`0` diffs). |
| **2. Live JSON Cross-Check (47 stats)** | **PASS** | All `47` checked sample sizes, metrics, `q_BH` values, and parsed counts across `manuscript.md`, `manuscript.tex`, `EXECUTIVE_BRIEF.md`, `FUTURE_ROADMAP.md`, and `tab01`–`tab06` match `results/json/*.json` and `data/parsed/*.json`. Zero active stale pre-fix numbers. |
| **3. Copyright, Path, SHA-256 & Prefix Hygiene** | **PASS** | `0` bundled `.pdf` files; `0` files `> 25 MB`; `0` absolute/Windows/user paths; `0` unresolved author-name placeholders; `fetch_open_data.py --verify-sha256` verified `133/133` present non-manifest files (`0` mismatches; `17` excluded upstream entries); `0` unprefixed sign tokens; zero invented phonetics (`GEMINI.md` Rule 1). `README.md:47` and `REPRODUCIBILITY.md:24` accurately document all `45` JSONs. |
| **4. BibTeX & Primary Citation Integrity** | **PASS** | `28/28` exact 1:1 key match between `manuscript.tex` and `references.bib` (`0` missing, `0` unused, `0` duplicate keys). Verified DOIs, arXiv IDs, years, volumes, and page ranges against local primary PDFs and `hypotheses_2024_2026.json`, including `kenoyer2020` (`217--236`) and `rao2018` (`517--525`). |
| **5. LaTeX & Visual Plate Integrity** | **PASS** | Balanced `{}` braces and `\begin/\end` environments across `manuscript.tex` and `tab01`–`tab06.tex`; `0` raw Markdown leaks; `0` unescaped `_`; `0` unescaped `<`/`>` across `tab01`–`tab06.tex`; `tex_esc()` emits `$\leftrightarrow$` for `<->` in `tab05_falsified_hypotheses_and_confounds.tex:14`; `100%` valid `\includegraphics`/`\input` targets; `fig04` and `fig05` visually match `FIGURES_MANIFEST.md` and live JSONs. |

---

## 2. Detailed Verification Evidence

### 2.1 Smoke, Table Determinism & Dry-Run Checks
- `python release_v1/reproduce.py --smoke` -> `exit 0` (`SMOKE GATE PASSED in 8.43s`):
  - `[JSON AUDIT] Verified 45 JSON files: 0 NaN/Inf values.`
  - `1/4`: `validate_parsed_data.py --check-only` -> `Schema Validation PASSED (0 unprefixed sign IDs)`.
  - `3/4`: `audit_manuscript_numbers.py` -> `MANUSCRIPT AUDIT PASSED: All live JSON numbers, prefixes, stale-number guards, and LaTeX/BibTeX checks clean (exit 0).`
  - `4/4`: `pytest -q tests/test_release_integrity.py` -> `8 passed in 5.66s`.
- `python release_v1/scripts/fetch_open_data.py --list` -> `exit 0` (`18` configured upstream sources + `IM-417-150` staging note).
- `python release_v1/reproduce.py --full --dry-run` -> `exit 0` (`34` ordered Phase 1–10 pipeline steps).
- **Deterministic Table Check:** Running `build_tab01`–`build_tab06` from `scripts/generate_manuscript_tables.py` into an isolated temporary directory confirms all `12` `.md`/`.tex` files under `manuscript/tables/` are byte-identical (`0` diffs).

### 2.2 Programmatic Cross-Check of 47 Live Statistics & Stale-Number Guard
All `47` checked statistics match `results/json/*.json` and `data/parsed/*.json` across `manuscript.md`, `manuscript.tex`, `EXECUTIVE_BRIEF.md`, `FUTURE_ROADMAP.md`, and `tab01`–`tab06`:
- **Register Deduplicated Counts (`exp13`, `tab01`, `manuscript`):** `SEAL:S` `1,132`, `SEAL:R` `247`, `TAB:I/B` `501`, `POT` `146`, `BNGL` `31`, `TAB:C` `68`, `TAG` `41`.
- **4-Way Bronze Age Triangle (`exp14`, `exp19`, `tab02`, `manuscript`, `EXECUTIVE_BRIEF`):** `SEAL:S` (`L=3..8`) `n=887`, `>=3`-gram collapse `38.1%`, `ExactCellPerm` collapsed `z=-1.70` (`exp14`, `q_BH=1.0000`; `exp19` seed gives `z=-1.61` and `exp10b` `L=3..13` gives `z=-1.62` in `tab05`, all `NULL` `q_BH=1.0000`); `UR3S:` `n=969`, `75.6%`, `z=-2.37`; `LB_SYLL:` `n=307`, `34.2%`; `PE_FULL:` `n=1,385`, `L=6` `final_cliff_delta=+0.233`; `PE_NONNUM:` `n=389`, `L=6` `final_cliff_delta=+0.053`.
- **3-Axis Polarity (`exp24A`, `tab02`, `manuscript`, `EXECUTIVE_BRIEF`):** `SEAL:S` `Affix_Conc_Asym=+0.324`, `Branch_H_Asym=+0.407`, `Delta_bridge=+0.376` (`q_BH=0.0008`); `UR3S:` `Affix_Conc_Asym=-0.359`; `LB_SYLL:` `Branch_H_Asym=-0.176`.
- **Compositional Bridge Grammar & Medial `740` (`exp21`, `exp24B`, `tab03`):** `MI_L_imm=0.771` vs. `MI_R_imm=0.388` (`q_BH=0.0008`); `H2b` `q_BH=0.0874` (`NULL`); `H3b` motif `q_BH=0.0935`; `Exp 24B` `(L,i)`-matched `P_090=46.4%` (`q_BH=0.0008`), `P_sec740=6.2%` (`q_BH=0.0008`).
- **Registers, `BNGL`, Gulf `v4`, Late Harappan & Parsed Dossiers (`exp16`, `exp20`, `exp22`, `exp23`, `exp24C`, `tab04`, `tab05`, `data/parsed/`):** `SEAL:R` vs. `SEAL:S` Table-6 `26.25%` vs. `15.24%`; `BNGL` closer entropy `H=1.482` bits; 4-region domestic `top5` invariance `q_BH=0.4798`; Gulf `v4` `SEAL:C` `n=7`, `C+CY` `n=8`, `init_surprisal_S=9.20`, `final_surprisal_S=5.43`, `has_001_medial=50.0%`; `Harappa P4-5 TAB` `Tier 1=73.5%` (`q_BH=0.0024`); `Sulur` Dish `4!` `p=0.2500`; `contact_orphans_v1.json` `n=38` (`33` `needs_primary_check`); `seals_gulf_primary_v4.json` `n=58` (`37` `verified`).
- **Stale Pre-Fix Guard:** Zero active stale numbers (`34.6% vs 25.7%`, `3-5 closers/core`, `4.04% ICIT:151`, `SEAL:R` round seals, `FI` `q=0.0020`, `q=0.0962`, `Gadd No. 7 without Indus script`). The single `68.0%` token occurs in `tab05_falsified_hypotheses_and_confounds.md:13` inside the explicit historical fix ledger (`Leave-one-out self-match fix (68.0% -> 26.8% NS)`).

### 2.3 Remediation & Post-Fix Re-Verification Log
Initial Carbon review (`CONDITIONAL PASS`) identified two mandatory fixes and three non-blocking minor notes, all resolved and re-verified:
1. **`scripts/generate_manuscript_tables.py:29-32` & regenerated `manuscript/tables/*.tex`:** Updated `tex_esc()` to convert `<->` to `$\leftrightarrow$` prior to `->`, and escaped standalone `<`/`>` to `$<$`/`$>$`; `manuscript/tables/tab05_falsified_hypotheses_and_confounds.tex:14` cleanly renders `Deterministic Obv $\leftrightarrow$ Icon $\leftrightarrow$ Rev mapping`, with `0` unescaped angle brackets across `tab01`–`tab06.tex`.
2. **`manuscript/references.bib:103,123`:** Corrected `kenoyer2020` to `pages = {217--236}` and `rao2018` to `pages = {517--525}` against primary PDFs.
3. **`README.md:47` & `REPRODUCIBILITY.md:24`:** Updated JSON scan count wording to `45` (`12` under `data/`, `32` under `results/json/`, plus `results/master_experiment_registry.json`).
4. **Checksum & Plate Re-Check:** `python release_v1/scripts/fetch_open_data.py --verify-sha256` -> `Verified 133 present files against SHA256SUMS.txt (0 mismatches).` (`exit 0`). Visual inspection of `figures/main/fig04_proto_elamite_and_bridge_anatomy.png` and `figures/main/fig05_cross_silo_bridges_and_typology.png` confirms clear `R->L` orientation, accurate `MULTI*` badges, and exact agreement with `FIGURES_MANIFEST.md` and live JSON values.

---

## 3. Mandatory Fixes & Non-Blocking Notes

- **Mandatory Fixes:** None (`0` remaining).
- **Non-Blocking Notes:**
  1. Multi-seed `ExactCellPerm` collapsed `z`-score for `SEAL:S` is `-1.70` in `Exp 14` (`L=3..8`, cited in `manuscript` and `EXECUTIVE_BRIEF.md`), `-1.61` in `Exp 19` (`L=3..8`, separate seed), and `-1.62` in `Exp 10B` (`L=3..13`, cited in `tab05`); all yield `q_BH=1.0000` (`NULL`).
  2. LaTeX PDF compilation (`pdflatex`/`xelatex`) was not executed locally because no TeX binary is installed in this environment; all structural LaTeX, BibTeX, math-escaping, brace/environment balance, and target checks passed programmatically.

---

**VERDICT: PASS**

---

## 4. `v1.0.1` Verification Addendum (Peer-Review Hardening Pass)

**Audit Date:** `2026-11-29`  
**Scope:** Fresh-context, read-only adversarial diff audit of `v1.0.1` hardening additions (`exp24a_m77_sensitivity.py`/`.json`, `REVIEWER_GUIDE.md`, conditional falsification wording, preprint/internal-QA disclosure, `"pre-registered"` removal, and `release_artifacts/manuscript.pdf`).

### 4.1 Verified `v1.0.1` Gates & Checks
1. **Reproducibility & SHA-256 Gates:**
   - `python release_v1/scripts/fetch_open_data.py --verify-sha256` -> `Verified 137 present files against SHA256SUMS.txt (0 mismatches).` (`exit 0`).
   - `python release_v1/reproduce.py --smoke` -> `SMOKE GATE PASSED in 7.17s (exit 0)` (`46` JSONs verified with `0` `NaN`/`Inf`; `Schema Validation PASSED`; `MANUSCRIPT AUDIT PASSED`; `8 passed in 5.24s`).
   - `python release_v1/reproduce.py --full --dry-run` -> `exit 0` (`35` ordered pipeline steps).
   - In-memory execution of `scripts/generate_manuscript_tables.py` matches all `12` committed `.md`/`.tex` files in `manuscript/tables/` byte-for-byte after LF normalization (`0` diffs).
2. **`Exp 24A-M77` Granularity Sensitivity Audit (`exp24a_m77_sensitivity.py` -> `exp24a_m77_sensitivity.json`):**
   - `seed = 20262425`, `n_perm = 2000`, `q_fdr = 0.01`, `tol = 1e-12`, `0` `NaN`/`Inf`, strict `M77:NNN` token prefixing verified, `Null 3` `fallback_block_steps = 0` and `unique_fallback_sequences_filled = 0` (`755,519` block steps; `0` fallbacks across all `exp10`/`exp18`/`exp19`/`exp24`/`exp24a` JSONs).
   - `Raw_M77_SingleFace` (`n = 873`, `V = 302`): `Affix_Conc_Asym = +0.276` (`q_BH = 0.0007`), `Branch_H_Asym = +0.376` (`q_BH = 0.0007`), blind Top-3 `Delta_bridge = +0.235` (`q_BH = 0.0090`, `q_BH_all3 = 0.0096`).
   - `M77_Projected_SEAL_S_Canonical` (`n = 525`, `V = 209`, `75.9%` retention): `Affix_Conc_Asym = +0.284` (`q_BH = 0.0007`), `Branch_H_Asym = +0.380` (`q_BH = 0.0007`), blind Top-3 `Delta_bridge = +0.082` (`q_BH = 0.4873` NS, honestly reported alongside named-bridge `M77:343/099/097` `+0.385`, `p = 0.0005`).
   - All `Exp 24A-M77` values match `tab02`, `README.md`, `EXECUTIVE_BRIEF.md`, `manuscript.md`, `manuscript.tex`, `REVIEWER_GUIDE.md`, and `results/master_experiment_registry.json`. `results/json/exp24_typological_constraint_falsifier.json` is unmodified (`0` git diff).
3. **Wording, Links & Epistemic Hygiene:**
   - `0` remaining `"pre-registered"` / `"preregistered"` claims across `.md`, `.tex`, `.py`, and `.cff` in `release_v1/` (outside the regex guard in `scripts/audit_manuscript_numbers.py:145`).
   - Conditional spoken-morphology falsification wording for `Para-Munda` and `Proto-Indo-Aryan` and explicit un-peer-reviewed preprint / internal-QA disclosures verified across `README.md`, `EXECUTIVE_BRIEF.md`, `METHODOLOGY_AND_AI_DISCLOSURE.md`, `REVIEWER_GUIDE.md`, `manuscript.md`, `manuscript.tex`, and `tab06`.
   - `REVIEWER_GUIDE.md`: `18/18` links resolve (`0` broken); all counts (`46` JSONs, `43` scripts in `scripts/experiments/`, `35` `--full` steps, `8` integrity tests, `33` quarantined orphans, `21` non-verified Gulf `v4` rows) and statistics verified against live JSONs.
4. **Compiled Release PDF (`release_artifacts/manuscript.pdf`):**
   - `0` `.pdf` files inside `release_v1/`.
   - `release_artifacts/manuscript.pdf` (`2,338,403` bytes, `20` pages): `author = "Indus Computational Lab"`, `0` `Administrator` or `@mtcc` bytes, clean extraction of Page 1 (Status/Abstract), Page 6 (`Table 2`), and Page 17 (`Table 6`).

**`v1.0.1` VERDICT: PASS**
