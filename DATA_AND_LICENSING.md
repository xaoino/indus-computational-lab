# Data Provenance, Excluded Third-Party Assets & Licensing

This release adheres to strict copyright, open-science, and provenance hygiene:

1. **Bundled Original & Derived Artifacts (`MIT` / `CC-BY-4.0`):**
   - **Code (`MIT`):** [`reproduce.py`](reproduce.py), [`scripts/`](scripts/corpus_clean.py), [`scripts/experiments/`](scripts/experiments/exp24_typological_constraint_falsifier.py), and [`tests/test_release_integrity.py`](tests/test_release_integrity.py).
   - **Manuscript & Tables (`CC-BY-4.0`):** [`manuscript/manuscript.md`](manuscript/manuscript.md), [`manuscript/manuscript.tex`](manuscript/manuscript.tex), [`manuscript/references.bib`](manuscript/references.bib), and [`manuscript/tables/`](manuscript/tables/tab01_corpus_and_registers.md).
   - **Structured Parsed Dossiers, Derived Signlist & Final Result JSONs (`CC-BY-4.0`):** [`data/parsed/`](data/parsed/seals_gulf_primary_v4.json) (`11` JSON files), [`data/derived/canonical_hybrid_signlist.json`](data/derived/canonical_hybrid_signlist.json), [`results/master_experiment_registry.json`](results/master_experiment_registry.json), and [`results/json/`](results/json/exp24_typological_constraint_falsifier.json) (`33` JSON files).
   - **Curated Visual Plates (`CC-BY-4.0` with upstream glyph attribution):** [`figures/main/`](figures/main/fig01_commutation_and_prisms.png) (`fig01`–`fig05`) and [`figures/supplementary/`](figures/supplementary/figS00_png_landmark_check.png) (`figS00`–`figS07`), embedding Mahadevan (1977) M77 sign drawings digitized in the open **IM-417-150** dataset (`Apache 2.0`). See [`figures/FIGURES_MANIFEST.md`](figures/FIGURES_MANIFEST.md).

2. **Excluded Third-Party Raw Corpora & Primary PDFs (Reconstructible via [`scripts/fetch_open_data.py`](scripts/fetch_open_data.py)):**
   To avoid redistributing third-party copyrighted PDFs, large CDLI dumps (`>80 MB` each), or cloned third-party Git repositories inside `release_v1/`, the following upstream inputs are excluded (`.gitignore`) and fetched on demand:

| Upstream Asset | Local Target Path (When Staged) | Upstream Source / Identifier | License / Attribution |
| :--- | :--- | :--- | :--- |
| **ICIT (`lipi`) Corpus CSV** | `external_corpora/raw_corpora/icit_lipi/inscriptions.csv` | Interactive Corpus of Indus Texts (Wells & Fuls; **unofficial community mirror** `yajnadevam/lipi`, commit `fc8813a`, `src/assets/data/inscriptions.csv`) | Unofficial community mirror (intermixes metadata with community annotations, NOT an authenticated Wells & Fuls ICIT release); cross-verified against independent `Raw_M77` & primary excavation plates (`Laursen 2010`, `Gadd 1932`) |
| **M77 Corpus CSV** | `external_corpora/raw_corpora/m77/m77_indusscript_real_corpus.csv` | Mahadevan (1977) digitization (`joyboseroy/indus_decipher`, commit `cd600349`) | Upstream repository terms; cite Mahadevan (1977) |
| **Mayig Indus Corpus & Sign Features** | `external_corpora/indus-valley-script-corpus/` | `mayig/indus-valley-script-corpus` (`main`, `features/P*.json` & `corpus/`) | Open GitHub repository (`mayig/indus-valley-script-corpus`) |
| **IM-417-150 Glyph PNGs** | `external_corpora/m77_pngs/1.png..417.png` | Kaggle `storesource/im-417-150` (derived from Mahadevan 1977, pp. 32–34) | `Apache 2.0` |
| **Short Comparanda (`SA:`, `TA:`, `FI:`)** | `external_corpora/indus-valley-script/data_open/comparanda_short/` | `thewisecrab/indus-valley-script` (`main`) | `MIT` / `CC-BY-4.0` / open Wikipedia title lists |
| **Linear B Dataset** | `external_corpora/bronze_age_comparanda/linear_b/` | `InsiderPhD/Linear-B-Dataset` (`master`) | Open GitHub dataset |
| **CDLI Catalog & ATF** | `external_corpora/bronze_age_comparanda/cdli_ur3/` | `cdli-gh/data` (`cdli_cat.csv`, `cdliatf_unblocked.atf` via Git LFS media) | CDLI Open Data (`CC-BY` / Open) |
| **Primary PDFs (12 papers)** | `knowledge_base/primary_pdfs/` | `harappa.com`, `archive.org`, `cdli.earth`, `orbi.uliege.be` (exact URLs in `fetch_open_data.py`) | Publisher / Open-Access terms of each original article |

3. **Checksum Verification:**
   [`SHA256SUMS.txt`](SHA256SUMS.txt) records SHA-256 digests for every tracked release file AND for staged upstream raw inputs (`inscriptions.csv`, `m77_indusscript_real_corpus.csv`, `cdli_cat.csv`, `cdliatf_unblocked.atf`, and open-access PDFs) so reviewers can verify bit-exact reconstruction after running `python scripts/fetch_open_data.py --verify-sha256`.
