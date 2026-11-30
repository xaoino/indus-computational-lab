# Reviewer Guide: Things Easy to Miss & 5-Minute Skeptical Audit

**Status:** Un-peer-reviewed open-science preprint. Automated adversarial AI auditing ([`AUDIT_REPORT_CARBON.md`](AUDIT_REPORT_CARBON.md)) serves as internal QA, not external human peer review.

This guide gives an external skeptic six fast, concrete checkpoints to audit the claims, code, and boundary conditions of this release without reading all 43 scripts.

---

## 1. `--smoke` vs. Full Recomputation (`--full`)

- **What `python reproduce.py --smoke` does (`< 10s`):** Audits the **committed** release outputs—zero `NaN`/`Inf` across all `46` JSONs (`12` under `data/`, `33` under `results/json/`, plus `results/master_experiment_registry.json`), strict catalog prefix isolation ([`scripts/validate_parsed_data.py`](scripts/validate_parsed_data.py)), live manuscript/table number consistency ([`scripts/audit_manuscript_numbers.py`](scripts/audit_manuscript_numbers.py)), and `8` integrity tests ([`tests/test_release_integrity.py`](tests/test_release_integrity.py)). It does **not** re-run the `n = 2,000` Monte Carlo permutations from scratch.
- **Where the computation lives (`43` portable scripts):** All experiment logic resides in [`scripts/experiments/`](scripts/experiments/exp24_typological_constraint_falsifier.py) (e.g., [`exp24_typological_constraint_falsifier.py`](scripts/experiments/exp24_typological_constraint_falsifier.py) and [`exp24a_m77_sensitivity.py`](scripts/experiments/exp24a_m77_sensitivity.py)), orchestrated by [`reproduce.py`](reproduce.py).
- **How to run end-to-end recomputation (`--full`):**
  1. Stage excluded third-party corpora (`ICIT`, `M77`, `CDLI` Ur III / Proto-Elamite, `Linear B`) and verify against [`SHA256SUMS.txt`](SHA256SUMS.txt) via [`scripts/fetch_open_data.py`](scripts/fetch_open_data.py) (`--only all`, then `--verify-sha256`).
  2. Run `python reproduce.py --full` (`35` ordered steps with fixed experiment seeds and `n_perm = 2,000`), or inspect the exact command sequence with `python reproduce.py --full --dry-run`.

---

## 2. Sign-List Granularity (`ICIT` ~700 vs. `HYB` / `HYB2` vs. `Raw_M77` ~417)

- A natural objection is that `ICIT` (~700 sign codes) might manufacture artificial bridge or affix-polarity signals relative to Mahadevan's ~417-sign `M77` concordance.
- **Direct empirical test ([`exp24a_m77_sensitivity.py`](scripts/experiments/exp24a_m77_sensitivity.py) -> [`exp24a_m77_sensitivity.json`](results/json/exp24a_m77_sensitivity.json)):**
  - **`Raw_M77_SingleFace` (`n = 873`, `V = 302`, `L = 4..8`):** Native Mahadevan `.0` single-face inscriptions (note: the `M77` CSV sets `object_type = 'unknown'`, pooling `SEAL:S` and `SEAL:R`) preserve **all three polarity axes** at `q_BH <= 0.0090`: `Affix_Conc_Asym = +0.276` (`q_BH = 0.0007`), `Branch_H_Asym = +0.376` (`q_BH = 0.0007`), and blind Top-3 `Delta_bridge = +0.235` bits (`M77:343, 097, 086`, `q_BH = 0.0090`; named `M77:343/099/100/097/098` yields `+0.398`, `p = 0.0005`).
  - **`M77_Projected_SEAL_S_Canonical` (`n = 525`, `V = 209`, `75.9%` pre-dedup sequence retention):** Isolating pure `Raw_ICIT SEAL:S` projected into `M77:` preserves `Affix_Conc_Asym = +0.284` and `Branch_H_Asym = +0.380` (`q_BH = 0.0007`), while **blind Top-3 `Delta_bridge` weakens to `+0.082` (`q_BH = 0.4873` NS)** because low-frequency `M77:086` (`mf = 26`) displaces `M77:099` (`ICIT:002`, `mf = 219`) from rank `#3` to `#4`. Evaluated directly on the canonical `M77` equivalents of the three Indus bridges (`M77:343, 099, 097`), `Delta_bridge = +0.385` bits (`p = 0.0005`).
  - **Strict 1:1 `unambiguous`-only projection (`n = 174`, `24.6%` retention):** Drops `ICIT:002` (`307` tokens), `ICIT:390` (`96`), and `ICIT:001` (`52`), making blind Top-3 `Delta_bridge` non-significant (`-0.138`, `p = 0.3943`).
- Earlier `Raw_M77` cross-checks also hold across `Exp 10B` (`ExactCellPerm` collapsed `z = -3.40`, `q_BH = 1.0000`), `Exp 11`–`14`, `Exp 16`, `Exp 20`, and `Exp 23`.

---

## 3. Cross-Script Genre Confounds vs. Within-Corpus Ablations

- **Why `UR3S:` is a clean genre match (`Exp 14`, `Exp 18`):** Ur III administrative stamp/cylinder seal legends (`UR3S:`, `L = 5..8`, `n = 351` matched support, `V = 285.0` vs. `SEAL:S` `V = 295.8`) are directly comparable administrative seal texts—which makes the opposite slot-entropy cliff (`UR3S:` `-0.110` vs. `SEAL:S` `+0.258`) a genuine seal-to-seal structural contrast rather than a genre mismatch.
- **Why Proto-Elamite's cliff is a *within-corpus* ablation (`Exp 19`):** `PE_FULL:` (`c. 3100–2900 BCE` accounting entries) matches `TAB:I/B` (`r = +0.935`), not `SEAL:S`. The decisive test is internal to Proto-Elamite itself: stripping `N`-numerals (`PE_FULL:` -> `PE_NONNUM:`) collapses its `L = 4..6` terminal cliff from `+0.236` to `+0.101` (`q_BH = 0.0092`, `L = 6` `+0.053`), proving Proto-Elamite closes with terminal quantities whereas `SEAL:S` closes with non-numerical institutional signs (`ICIT:740, 520, 390`) while keeping strokes (`002, 001`) medially.

---

## 4. How `Null 3` (Modular Block Baseline) Is Built

- **Exact code:** `_sample_unique_modular_block()` in [`scripts/experiments/exp10_nonlocal_agreement_and_generative_ceiling.py`](scripts/experiments/exp10_nonlocal_agreement_and_generative_ceiling.py#L845-L950).
- **Mechanism:** Segments `SEAL:S` into CV-validated multi-sign blocks plus singletons, then samples **globally unique** synthetic sequences matched exactly to the empirical length distribution `N(L)` via exact `(remaining_length, prev_block)` transitions (`0` fallback steps and `0` fallback sequences across all runs).
- **Why it matters for falsification logic:** Because `Null 3` matches `SEAL:S` on `L = 4..8` `ExactCellPerm` collapse, `I_bnd`, and 3-axis polarity (`Affix_Conc_Asym`, `Branch_H_Asym`), **a non-linguistic administrative slot code remains tied with head-final agglutinative `SOV` models**. Accordingly, our falsifications of `Para-Munda` and `Proto-Indo-Aryan` apply specifically to **directly encoded spoken-morphology models of Mature seals** (`Proto-Indo-Aryan` also faces external archaeological chronology constraints); structural statistics alone cannot falsify the spoken language of users operating a non-linguistic code.

---

## 5. Data Provenance & Small-`n` Boundaries

- **`icit_lipi` provenance:** Our `ICIT` CSV derives from the `yajnadevam/lipi` community mirror (commit `fc8813a`, `src/assets/data/inscriptions.csv`, [`DATA_AND_LICENSING.md`](DATA_AND_LICENSING.md)). **Caveat:** `yajnadevam/lipi` is an **unofficial community mirror** (intermixing metadata with community annotations), NOT an authenticated Wells & Fuls ICIT release. Mirror transcription fidelity is cross-checked against independent `Raw_M77` (`Exp 10`, `Exp 24A-M77`) and direct visual inspection of excavation plates (`Laursen 2010`, `Gadd 1932`, `Susa Sb 2425`, `Kish Langdon 1931`).
- **Explicit small-`n` & quarantined cohorts:**
  - Verified Tier-1 Gulf `v4` circular seals: `SEAL:C` (`n = 7`), `SEAL:C+CY` (`n = 8`) — statistically significant inside the verified sample (`q_BH = 0.0054`) but small-`n` fragile pending museum-locked Gulf additions (`Kjærum 1983`).
  - Descriptive-only / underpowered cohorts: `External Square SEAL:S` (`n = 5`), `BMAC` (`n = 3`), `Iran` (`n = 4`), linear `IMPL` (`n = 7`), `Sulur` Dish (`n_seq = 1`), `ROD [Stroke]+700` (`n = 2/15`).
  - Strictly quarantined under `GEMINI.md` Rule 2 (`0` entry into primary tests): `33` `needs_primary_check` rows in [`data/parsed/contact_orphans_v1.json`](data/parsed/contact_orphans_v1.json) and `21` non-verified rows in [`data/parsed/seals_gulf_primary_v4.json`](data/parsed/seals_gulf_primary_v4.json).

---

## 6. What `Carbon` Caught vs. What Still Needs Human Peer Review

Automated fresh-context `Carbon` auditing caught and forced fixes for material bugs across Phases 5–10 (full ledger in [`METHODOLOGY_AND_AI_DISCLOSURE.md`](METHODOLOGY_AND_AI_DISCLOSURE.md) and [`AUDIT_REPORT_CARBON.md`](AUDIT_REPORT_CARBON.md)), including:
1. `Exp 10B` parametric `Null 2/3` birthday-collision support shrinkage (`0.23–0.40` bit bias -> replaced with `ExactCellPerm_CMI_markov1`).
2. `FI_Finnish_Syllable` `2`-ULP floating-point tie producing a spurious `q = 0.0020` (`TOL = 1e-12` tie guard).
3. `Exp 16` `Yadav & Vahia` Table-6 list omission (`10/28` signs omitted and basic signs `M77:149/150` misincluded -> fixed to exact `28`-sign `26.25% vs 15.24%`).
4. `Gadd No. 7` (`U.11958`) plate misdescription (`1` certain `'fish'` sign `+ 2` uncertain marks on a cylinder seal).
5. `Exp 21 H2b` leave-one-out `(id, i)` self-match inflation (`68.0% -> 26.8%` NS).

**Boundary:** `Carbon` is **internal automated AI QA**, not external human peer review. Epigraphic sign readings on print-locked museum corpora, 3D/RTI carving stratigraphy, and specialist Indus/Elamite/Mesopotamian philological evaluation still require independent human review.

---

## 7. Clean-Room `--full` & ICIT `R->L` Orientation Verification Log (`v1.0.2`)

- **Programmatic ICIT `R->L` Audit (`43/43` scripts in `scripts/experiments/`):** Confirmed `0` raw-order leaks and `0` double-reversals. [`scripts/corpus_clean.py`](scripts/corpus_clean.py#L294) (`parse_icit_face_row`) and all standalone Phase 1–5 loaders (`build_hybrid_signlist.py`, `exp01`–`exp09`) reverse raw ICIT CSV sign digits once on load (`pos 0` = initial, `pos -1` = terminal `ICIT:740`); all reversals in downstream `corpus_clean` scripts (`exp10`, `exp22`, `exp23`, `exp24`, renderers) are intentional `R->L`/`L->R` or plotting checks.
- **Isolated Clean-Room `reproduce.py --full`:** Executed on `Python 3.14.0` after deleting all `33` files under `results/json/` and fetching open corpora fresh via `scripts/fetch_open_data.py` (`5684.33s` / `94.74 min` total runtime). `31/31` pipeline JSONs (`exp01`–`exp24a`, `phase6_preflight_audit.json`, `phase8_stratigraphy_audit.json`) matched committed outputs (`<= 1e-9` float tolerance; `phase2_baseline_verification.json` and `phase10_preflight_audit.json` are historical preflight logs outside `--full`), after fixing a `PYTHONHASHSEED` `set[str]` sorting bug caught in `exp17` (`L419`) and adding `corpus_clean.run_unit_tests()` for staged `--smoke` (`15.17s`, `exit 0`). Full digests and step timings are logged in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).
