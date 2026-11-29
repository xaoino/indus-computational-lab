# Methodology, AI-Collaboration Transparency & Adversarial Referee Audit Trail

## 1. Three-Tier Orchestrator & Independent Referee Protocol

To prevent confirmation bias, silent parser bugs, and post-hoc p-hacking in AI-assisted computational epigraphy, all analyses across Phases 1–10 followed a strict three-role separation mandated by the project governance rules (`GEMINI.md` Rules 1–6):

| Role | Name | Responsibilities |
| :--- | :--- | :--- |
| **Computational Lead** | `Neon` | Hypothesis formulation grounded in primary archaeological PDFs, statistical experiment design, direct visual inspection of rendered glyph contact sheets (`Sheets 01–12`), and qualitative synthesis separating `[Primary Evidence]`, `[Structural Inference]`, and `[Testable Hypothesis]`. |
| **Execution Workers** | `Hydrogen` | Deterministic corpus parsing, schema validation, plate rendering, fixed-seed `n = 2,000` Monte Carlo permutation execution, and automated table/release packaging. |
| **Independent Referee** | `Carbon` | **Fresh-context automated adversarial AI auditor (internal QA, not external human peer review)** with zero shared conversation state from experiment construction. Re-reads raw CSVs/ATF dumps/plates, executes independent verification scripts, audits null-model exchangeability, and issues `CONDITIONAL PASS` / `FAIL` / `PASS` gates. No phase result was accepted into synthesis until all Carbon mandatory fixes were patched, re-run, and verified (`0` `NaN`/`Inf`). |

---

## 2. Complete Ledger of Defects Caught and Fixed by `Carbon` Across Phases 5–10

Rather than hiding pre-fix errors, we publish every material defect exposed by fresh-context Carbon internal QA audits:

| Phase & Audit | Defect Exposed by Carbon | Impact on Pre-Fix Claim | Permanent Fix Applied |
| :--- | :--- | :--- | :--- |
| **Phases 3–5 (`05b`)** | `Exp 5C` token-level permutation pseudoreplication + `ICIT:002` (`69.2%` of partial tokens) confound | Inflated within-`SEAL:S` partial vs. full stroke split (`Pos G = 53.1`) | Exact sign-type perm (`p = 0.357` NULL); without `002`, `SEAL:S` `Pos G = 0.822` (`p = 0.878` NULL); retained as `SEAL` vs. `TAB` split |
| **Phases 3–5 (`05b`)** | `Exp 8B` raw plug-in `MI` Miller–Madow support bias; `Exp 8D` with-replacement resampling & Markov-1 transitivity; `Exp 8A` `0.0` unseen-bigram imputation | `8B` `z = -13.1`; `8D` `cross_slot_stem_frac` inflated; `MI(i;i+2)` treated as long-range syntax | `8B` downgraded to `NULL` (`q = 0.024`); `8D` switched to exact without-replacement column perm (`cross_slot` `NULL` `q = 0.0213`) + Markov-1 decomposition (`75%` bigram chaining, `25%` local `3`-grams) |
| **Phases 3–5 (`05b`)** | `Exp 6.1` Rule-2 violation (`9/10` Gulf records unverified/pseudo-script); `Exp 07` pre-grouping face filter (`110` truncated multi-face `ICIT` objects; `108` `.1/.2` `M77` multiline seals) | False `P1`/`P3` significance on unverified Gulf seals; conflated 1-sided seals with 2-face tablets | Built `corpus_clean.py` enforcing object-level integrity before filtering, global exact-sequence dedup, non-linear exclusions (`22` `BUS/SYM/T/B`), and `>=3`-sided prism isolation |
| **Phase 6 (`06b`)** | `Exp 10B/10C` parametric `Null 2/3` support-shrinkage artifact; `Exp 12B` mislabeled `SEAL:R` as round seals and misnamed Tier-2 `"ConfirmedOnly"` | Manufactured false `q = 0.0009` post-collapse `CMI_markov1` signal; misattributed rectangular bar-seal layout to round seals | Replaced with unbiased `ExactCellPerm_CMI_markov1` (proving `z = -1.62` to `-3.40` `NULL` after `>=3`-gram collapse); corrected `SEAL:R` taxonomy (`Kenoyer 2009`) in `Exp 12B v2` |
| **Phase 7 (`07b`)** | `parse_bronze_age_comparanda.py` `{d}x`, inline `($ blank space $)`, `\|...\|` compound pipe leaks (`UR3`), and Latin `deest` (`LB_FULL`); `FI_Finnish_Syllable` 2-ULP float tie | Polluted `9` `UR3S`, `16` `UR3W`, and `5` `LB_FULL` entries; `FI` tie flipped `z = +0.00` to `q = 0.0020` | Fixed all 3 regex/parser filters (`0` leaks verified) + `1e-12` tie guard (`DEGENERATE_ZERO_VAR`, `FI` `q = 1.0000`); synced `POT` `dedup = 146` and `ICIT:390` unigram vs. closer rates |
| **Phase 8 (`08b`)** | `Exp 16` `YV_COMPOUND_M77` included basic signs `M77:149/150` and omitted `10/28` Table-6 signs; hardcoded `4.04%` for `ICIT:151`; `Exp 18` asymmetric `top_k_cmi_only=3` vs `None` | Misstated Table-6 `SEAL:R` vs. `SEAL:S` as `34.6% vs 25.7%`; `ICIT:151` `4.04%` | Replaced with exact `28`-sign Table 6 (`26.25% vs 15.24%`, `q = 0.0035`), exact `ICIT:151` `3.95%`, symmetric `top_k_cmi_only=10` in `Null 3`, and `Sheet 10` `R->L` caption clarity |
| **Phase 9 (`09b`)** | `Gadd No. 7` misdescribed as `"without Indus script"`; `Exp 21 H2b` `medial_740` self-matched `suffix_740_stems`; `Sheet 11` labeled `M388/M288` `"PE Header"` and `q=0.0962` stale sync | Inflated `medial_740` `suffix_740` to `68.0%`; contradicted Gadd p. 8 and Dahl fn 16/17 | Updated `Gadd No. 7` note (`1` certain `'fish'` `+ 2` uncertain marks); implemented leave-one-out `(id, i)` exclusion (`68.0% -> 26.8%` NS); renamed `Sheet 11` KPI (`Person/Commodity Dividers`); synced dynamic Master Table |
| **Phase 10 (`10b`)** | `render_phase10_visual_sheet.py` (`Sheet 12`) hardcoded `"3-5 closers/core"` for `BNGL` cores | Actual `Exp 24` values were `1-3` top-5 closers / `1-9` total closers (`H = 1.482` bits) | Replaced with dynamic min/max computation from `exp24` JSON (`(1-3 top-5 / 1-9 total closers/core vs 0.00 lock)`) and exact `47.7` rounding |

---

## 3. Proper Use of AI in Computational Epigraphy (Summary of Manuscript Section 9.4)

A central lesson of this project is that **computational and AI-assisted decipherment is scientifically achievable when the right physical and comparative constraints exist**—as demonstrated on Ugaritic and Linear B in Snyder et al. (2010) and Luo et al. (2019)—and that the Indus decipherment deadlock stems from **information-theoretic data ceilings** (short `L = 4..8` inscriptions, absence of bilinguals, and lack of known cognate lexicons relative to Shannon's unicity distance and Coe's Five Pillars) rather than inherent futility of statistical or neural methods.

Unconstrained AI approaches fail in computational epigraphy when they hallucinate phonetic values on small corpora (`n` too small, `L` too short) without negative controls. Our 4-Rule Proper-AI Epigraphy Standard corrects these failure modes:
1. **Structural Role Separation:** Separate hypothesis synthesis (`Neon`), deterministic verification (`Hydrogen`), and fresh-context adversarial auditing (`Carbon`).
2. **Mandatory Negative & Null Controls:** Pair every positive pattern with exact-cell, length-stratified, and wrong-language/shuffled controls at `q_BH <= 0.01`.
3. **Primary-Plate & Parser Hygiene First:** Audit physical plates (`Gadd 1932`, `Laursen 2010`, `Kenoyer 2009/2020`, `Desset 2022`) and parser edge cases before running downstream statistics.
4. **Transparent Negative Results:** Publish every falsified hypothesis and referee catch (`manuscript/tables/tab05_falsified_hypotheses_and_confounds.md`) rather than tuning parameters post-hoc.

Properly constrained, AI acts as a **bridge-builder prior to a bilingual**: reconciling cross-archive catalog silos (`Exp 20`, `Exp 22`), enforcing morphological anti-pareidolia baselines (`Exp 23`), and tightening typological constraints (`Exp 18`–`24`) so that newly digitized museum bullae, palimpsest 3D scans, or longer excavations can immediately push the problem past unicity distance.
