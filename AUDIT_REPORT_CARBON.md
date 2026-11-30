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

---

## 5. v1.0.2 Verification Addendum (Errata, Orientation Audit & Clean-Room --full Pass)

**Audit Date:** `2026-11-30`  
**Scope:** Fresh-context adversarial `Carbon` verification of Track A `v1.0.2` errata, live provenance URLs, Python `3.12+` pin, epistemic calibration, ICIT `R->L` orientation audit, isolated clean-room `reproduce.py --full` parity, `release_artifacts/manuscript.pdf`, and Track B isolation.

### 5.1 Verified `v1.0.2` Gates & Checks
1. **Provenance & Live URL Verification (`anshumanpandey` -> `yajnadevam/lipi`):**
   - Recursive scan of `release_v1/` (excluding `.git/` and `__pycache__/`) confirmed `0` hits for `anshumanpandey`.
   - `DATA_AND_LICENSING.md`, `REVIEWER_GUIDE.md`, `manuscript/manuscript.md`, `manuscript/manuscript.tex`, `manuscript/references.bib` (`wells_fuls_icit`), and `scripts/fetch_open_data.py` consistently attribute `yajnadevam/lipi` (`src/assets/data/inscriptions.csv`, commit `fc8813a52e183d19c441631dc26c33a4dccbea39`) with the explicit caveat that it is an unofficial community mirror, not an authenticated Wells & Fuls ICIT release.
   - Live HTTP checks verified: (a) raw `yajnadevam/lipi` CSV (`HTTP 200`, `1,204,921` bytes, valid CSV header, SHA-256 `b8dcb325a2e2cd3cde12ac12e7a418b0348e45713c9ee28aad81b645d2ac5ee4` matching `SHA256SUMS.txt`); (b) `https://tngraffiti.in` (`HTTP 200`); and (c) `https://doi.org/10.5281/zenodo.21223519` (`HTTP 200` via CSL-JSON content negotiation, matching `Raghavendra & Kriger 2026`, `raghavendra_kriger2026` in `references.bib`).
2. **Python Version Pin (`3.12+`):**
   - Recursive scan for `3\.11` returned `26` hits, strictly limited to pinned package versions (`pandas==3.1.1` in `REPRODUCIBILITY.md`, `matplotlib==3.11.2` in `requirements.txt`) and `24` numeric statistics inside JSON outputs. `REPRODUCIBILITY.md` specifies `Python: 3.12+` (`numpy==2.5.5`, `scipy==1.18.1`).
3. **Rhetoric, Epistemic Calibration & Live JSON Sync:**
   - Verified `Bucket 1` renamed to `Internal Audit Passed (Un-Peer-Reviewed Preprint)` / `Audited (Preprint)`, `0` hits for `"Definitively Established"`, `"Settled"`, or `"structurally falsified"`, small-`n` contact cohorts (`Gulf v4 n=7/8`, `External SEAL:S n=5`) and `Exp 23` placed in `Preliminary / Small-n`, `Exp 23` downgraded to `Preliminary n = 13 Complexity Screen (Full-Scale Test Pending)` (citing `tngraffiti.in` March 2026 `15,184` sherds / `42` base signs and `Raghavendra & Kriger 2026`), and conditional spoken-morphology framing on `Para-Munda` / `Proto-Indo-Aryan`.
   - Verified `Exp 17B` deterministic metrics against `results/json/exp17_bngl_bare_name_projection.json`: `Raw_ICIT` `has_right_wrapper` `92.6% vs. 82.7%` (`0.9263` vs. `0.8266`, `q_BH = 0.0010`), `right_ends_740` `44.7% vs. 37.7%` (`0.4474` vs. `0.3768`, `q_BH = 0.0045`), synced across `EXECUTIVE_BRIEF.md`, `README.md`, `manuscript.md`, `manuscript.tex`, and `results/master_experiment_registry.json`.
4. **ICIT `R->L` Orientation & Clean-Room `--full` Verification:**
   - Audited `scripts/corpus_clean.py` (`parse_icit_face_row` single reversal at `L294` + `run_unit_tests()` at `L880-909`) and all `43/43` scripts in `scripts/experiments/` (`cc=False` Phase 1–5 loaders `build_hybrid_signlist.py`, `exp01`–`exp09` reverse once on load; `cc=True` scripts use `corpus_clean` with intentional orientation-sensitivity, order-sensitivity, or plotting reversals only), plus the `sorted(...)` determinism fix at `exp17_bngl_bare_name_projection.py:419`.
   - Verified clean-room `full_run.log` (`37` step timings, `5684.33s` / `94.74 min` total), independently confirmed `exp17` `PYTHONHASHSEED=1` vs. `999` exact equality (`0` diffs), and independently diffed all `31/31` pipeline JSONs in clean-room `results/json/` plus `canonical_hybrid_signlist.json` and `seals_gulf_primary_v4.json` against committed `release_v1/` outputs (`0` numerical/string/key diffs within `1e-9` float tolerance; only `6` `elapsed_sec` runtime fields differ). Verified `REPRODUCIBILITY.md` and `REVIEWER_GUIDE.md` logs match observed clean-room results.
5. **PDF, Checksums, Smoke Gate & Track Isolation:**
   - Verified `release_artifacts/manuscript.pdf` (`2,343,470` bytes, `20` pages, `author == "Indus Computational Lab"`, `0` `Administrator`/`@mtcc`/`anshumanpandey` raw bytes, updated `v1.0.2` content) and `0` `.pdf` files inside `release_v1/`.
   - `python scripts/fetch_open_data.py --verify-sha256` -> `Verified 137 present files against SHA256SUMS.txt (0 mismatches).` (`exit 0`, prior to appending this addendum).
   - `python reproduce.py --smoke` -> `SMOKE GATE PASSED` (`exit 0`, `46` JSONs, `8 passed`) in `release_v1/`, and `SMOKE GATE PASSED in 15.01s (exit 0)` (`44` JSONs, `2/4 Raw Corpus Clean Assertions` `corpus_clean unit tests PASSED`, `8 passed`) in the staged clean-room copy.
   - `git status --short` and filesystem scan confirmed `0` Track B files (`probe_frontier2_modifier_power*`, `frontier2_power_probe*`), `0` `.pdf` files, and `0` `reports/`/`external_corpora/` files inside `release_v1/`, with `CITATION.cff` remaining at `"1.0.1"`.

**v1.0.2 VERDICT: PASS**
