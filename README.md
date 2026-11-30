# Indus Computational Lab — Open-Science Release (v1.0.1)

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24650854-blue.svg)](https://doi.org/10.5281/zenodo.24650854)

**Title:** *Compositional Formula Grammar of the Indus Script: Cross-Script Benchmarking Against Proto-Elamite, Ur III, and Linear B*  
**Author:** Indus Computational Lab (Independent Research — pseudonymous)  
**Repository:** [https://github.com/xaoino/indus-computational-lab](https://github.com/xaoino/indus-computational-lab) | **Contact:** [GitHub Issues](https://github.com/xaoino/indus-computational-lab/issues)  
**Licensing:** Code `MIT`; Original Manuscript, Derived JSONs & Figures `CC-BY-4.0` (see [`LICENSE`](LICENSE) and [`DATA_AND_LICENSING.md`](DATA_AND_LICENSING.md))  
**Status:** Un-peer-reviewed open-science preprint; automated adversarial AI auditing ([`AUDIT_REPORT_CARBON.md`](AUDIT_REPORT_CARBON.md)) serves as internal QA, not external human peer review.

> **What this project is:** An open-science computational investigation of the Bronze Age Indus script across 24 sequential, hypothesis-driven experiments (with full reporting of all null and falsified tests), 11 Harappan artifact registers, and four real comparative scripts (Ur III cuneiform seals, Proto-Elamite accounting tablets, and Mycenaean Linear B).
>
> **What it is not:** This is not a phonetic decipherment and makes zero speculative sound or translation claims. Instead, it maps the script's internal 4-slot compositional grammar, exposes widely repeated statistical confounds, and narrows six competing linguistic/non-linguistic hypotheses down to two surviving models. Everything—including all falsified hypotheses and our adversarial AI-referee audit trail—is verifiable locally in under 10 seconds (`--smoke`) or fully recomputable (`--full`).

---

## Key Reader Entry Points

- **Preprint Manuscript:** [manuscript.pdf (Latest Release PDF)](https://github.com/xaoino/indus-computational-lab/releases/latest/download/manuscript.pdf) | [`manuscript/manuscript.md`](manuscript/manuscript.md) | [`manuscript/manuscript.tex`](manuscript/manuscript.tex) | [`manuscript/references.bib`](manuscript/references.bib)
- **Skeptical Audit & Reviewer Guide (5-Minute Verification):** [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md)
- **Executive Field Brief (2025–2026 Context & Epistemic Boundaries):** [`EXECUTIVE_BRIEF.md`](EXECUTIVE_BRIEF.md)
- **Future Research Roadmap (Open & Museum-Locked Targets):** [`FUTURE_ROADMAP.md`](FUTURE_ROADMAP.md)
- **AI Collaboration & Adversarial Referee Protocol:** [`METHODOLOGY_AND_AI_DISCLOSURE.md`](METHODOLOGY_AND_AI_DISCLOSURE.md) | [`AUDIT_REPORT_CARBON.md`](AUDIT_REPORT_CARBON.md)
- **Reproduction & Upstream Data Fetching:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | [`DATA_AND_LICENSING.md`](DATA_AND_LICENSING.md) | [`figures/FIGURES_MANIFEST.md`](figures/FIGURES_MANIFEST.md)

---

## Core Scientific Takeaways (Phases 1–10, `Exp 01`–`Exp 24`)

1. **Unique 3-Axis Bronze Age Typological Position (`Exp 14`, `18`, `19`, `24A`, `24A-M77`):** Across `8` attested Bronze Age corpora/registers (`L = 4..8`) and the synthetic `Null 3` modular-block baseline, Mature Harappan square seals (`SEAL:S`, `n = 1,132` globally deduplicated) uniquely combine a strong right-edge concentration cliff (`Affix_Conc_Asym = +0.324`, `q_BH = 0.0008`), high left-branching openness into right closers (`Branch_H_Asym = +0.407`, `q_BH = 0.0008`), and asymmetric left-to-bridge mutual information (`Delta_bridge = +0.376` bits, `q_BH = 0.0008`). This cleanly separates Indus from numeral-terminal Proto-Elamite (`PE_FULL:` `Branch_H_Asym = 0.000`, cliff collapses on numeral removal `PE_NONNUM:` `q_BH = 0.0092`), patronymic-final Ur III seal legends (`UR3S:` `Affix_Conc_Asym = -0.359`), and Linear B (`LB_SYLL:` `Branch_H_Asym = -0.176`). Collapsing ~700 `ICIT` graphemes to Mahadevan's ~417-sign `Raw_M77` (`Exp 24A-M77`) preserves all three axes on native `Raw_M77_SingleFace` (`n = 873`, `+0.276`, `+0.376`, `+0.235`, `q_BH <= 0.0090`), and preserves `Affix_Conc_Asym` (`+0.284`) and `Branch_H_Asym` (`+0.380`, `q_BH = 0.0007`) on `M77`-projected `SEAL:S` (`n = 525`), while blind Top-3 `Delta_bridge` weakens (`+0.082`, `q_BH = 0.4873` NS) because low-frequency `M77:086` displaces `M77:099` (`ICIT:002`) from rank `#3` to `#4` (named `M77:343/099/097` retains `+0.385`, `p = 0.0005`).
2. **Compositional Product Grammar & Medial `ICIT:740 -> 090` Enclitic Tail (`Exp 4B`, `8A/C`, `12A`, `15C`, `17B`, `21`, `24B`):** Inside `SEAL:S`, short unmodified left headers (`ICIT:920>060`, `861/817/820`, `BNGL` `L = 1` monograms) select specific medial bridges (`ICIT:741, 002, 001`; `MI_L_imm = 0.771` vs. `MI_R_imm = 0.388` bits, `q_BH = 0.0008`), which recombine freely across sites, animal motifs, and a shared right core (`Fish` vs. `NonFish-13` sub-communities, `q_BH >= 0.0935` for grounding dependence). Unmodified medial `ICIT:740` (`n = 97`) takes a closed 1-sign enclitic tail (`46.4%` `ICIT:090` vs. `0.3%` position-matched controls, `q_BH = 0.0008`) while suppressing a second `740` (`6.2%` vs. `55.2%`, `q_BH = 0.0008`).
3. **Register Decoupling, Diachronic Evolution & Contact-Zone Divergence (`Exp 11`, `13`, `15`–`17`, `20`, `22`, `23`):**
   - Two-face miniature tablets (`TAB:I/B`) segregate `SEAL:S`-like issuer stems from `[Stroke 1–4]+700` measure formulas (`n_both_measure = 0`, `XOR` `q_BH = 0.0011`), clay `TAG`s mirror `SEAL:S`, `BNGL` `L = 1` bare cores project into `SEAL:S` with `92.6%` right wrappers (`q_BH = 0.0010`), and Late Harappan rectangular bar seals (`SEAL:R`, `n = 247`) eliminate `ICIT:741` (`0.0%`), swap `002 -> 013/001`, and elevate exact 28-sign `Yadav & Vahia (2011)` Table-6 compound ligatures (`26.25%` vs. `15.24%`, `q_BH = 0.0035`).
   - External square `SEAL:S` seals (`n = 5`: `Gonur`, `Kish`, `Salūt`, `Shortughai`, `Altyn-Depe`; small-sample boundary noted) preserve domestic grammar (`60.0%` top-5 closers), whereas Tier-1 Gulf `v4` circular seals (`n = 7` `SEAL:C`, `n = 8` `+CY`, small-sample boundary noted) drop **both** institutional edges (`init_surprisal_S = 9.20 vs 6.26`, `final_surprisal_S = 5.43 vs 1.62`, `q_BH = 0.0054`) and surge in `ICIT:001` (`50.0%` in `C+CY`, `q_BH = 0.0054`).
   - **Preliminary `n = 13` Complexity Screen (`Exp 23`, Full-Scale Test Pending):** Post-1900 BCE Late Harappan strata and the `n = 13` Tamil Nadu Megalithic screen deplete Tier-3 compounds (`Harappa P4-5 TAB` `73.5%` Tier 1, `q_BH = 0.0024`), and `Sulur` Dish (`n_seq = 1`) fails order permutations (`4!` `p = 0.2500`). Full-scale testing on [`https://tngraffiti.in`](https://tngraffiti.in) (launched March 2026; `15,184` sherds, `42` base signs) and geometric-convergence benchmarking against Raghavendra & Kriger (2026, `doi:10.5281/zenodo.21223519`) remain open.
4. **Honest Two-Model Frontier (`Exp 10B`, `14`, `24D`):** `Para-Munda` and `Proto-Indo-Aryan` are falsified **as directly encoded spoken-morphology models of Mature seals** (with `Proto-Indo-Aryan` additionally facing external archaeological/historical-linguistic chronology constraints). Because a **Non-Linguistic Institutional / Administrative Slot Code** (`Null 3`) remains tied with **Head-Final Agglutinative (`Proto-Dravidian` / `SOV Suffixing Isolate`)** on `L = 4..8` open sequences, structural statistics alone cannot falsify the spoken language of users operating a non-linguistic code; zero phonetic readings are claimed (`GEMINI.md` Rule 1).

---

## Visual Overview

![4-Way Bronze Age Typological Triangle and Bridge Anatomy](figures/main/fig04_proto_elamite_and_bridge_anatomy.png)

![Two-Tier Contact-Zone Behavior, Anti-Pareidolia Complexity Controls, and 3-Axis Polarity](figures/main/fig05_cross_silo_bridges_and_typology.png)

---

## Quickstart (`< 10s` Integrity Check vs. Full Recomputation)

```bash
pip install -r requirements.txt
python reproduce.py --smoke
```

- `python reproduce.py --smoke` (`< 10s`, no upstream downloads required) runs a fast integrity audit on **committed outputs**—validating all `46` JSONs (`12` under `data/`, `33` under `results/json/`, plus `results/master_experiment_registry.json`; `0` `NaN`/`Inf`), checking strict catalog prefix isolation (`validate_parsed_data.py --check-only`), auditing every manuscript statistic and LaTeX/BibTeX target (`scripts/audit_manuscript_numbers.py`), and running `pytest tests/test_release_integrity.py`. It does **not** re-run the Monte Carlo permutation experiments from scratch.
- `python reproduce.py --tables` deterministically regenerates all `12` table files under [`manuscript/tables/`](manuscript/tables/tab01_corpus_and_registers.md) directly from `results/json/`.
- `python scripts/fetch_open_data.py --list` (then `--only all` and `--verify-sha256`) stages excluded upstream raw corpora and open-access PDFs so `python reproduce.py --full` can recompute all `35` pipeline steps end-to-end from raw corpora.
