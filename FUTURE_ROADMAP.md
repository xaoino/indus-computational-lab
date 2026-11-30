# Future Research Roadmap: Open-Data Extensions & Museum-Locked Targets

While Phases 1–10 (`Exp 01`–`Exp 24`) have pushed globally deduplicated open Indus corpora (`ICIT`, `M77`) to their quantitative ceiling (`Exp 10B`, `Exp 14`, `Exp 24D`), breaking the remaining tie between a **Head-Final Agglutinative SOV language (`Proto-Dravidian` / `SOV Isolate`)** and a **Non-Linguistic Institutional Slot Code**—and resolving external contact-zone hypotheses—requires targeted methodological extensions and newly digitized primary evidence.

---

## 1. Methodological Improvements Achievable on Open Data

1. **Deepening `Exp 24B` (`740 -> 090` vs. Late `SEAL:R` `740 -> 001`):** Test whether the `97` medial `ICIT:740 -> 090` sequences (`SEAL:S`) represent merged two-clause seal impressions (analogous to double-register seals) or a single specialized terminal compound by running cross-register `TAB:I/B` and `TAG` alignments on `[Stem + 740]` vs. `[Stem + 740 + 090]` pairs.
2. **Fine-Grained `M77` / `ICIT` / `Parpola` Concordance Reconciliation:** Resolve remaining one-to-many `ICIT -> M77` mappings (explicitly flagged `MULTI*` on `fig01`–`fig05`, e.g., `ICIT:407`, `390`, `001`, `002`) using high-resolution `CISI` plate cross-checks so sign-design decomposition (`Yadav & Vahia 2011`) achieves `>95%` unambiguous `M77` coverage across `SEAL:S` and `SEAL:R`.
3. **Two High-Value Real-World Comparanda Benchmarks (Once Digitized):**
   - **(a) Elamite / Susa Administrative Seals & Egyptian Middle Kingdom Title Scarabs:** Real **head-final / title-dense linguistic seal systems** (comparable in length `L = 3..8` to `SEAL:S` and `UR3S:`). Benchmarking these against `Exp 24A`'s 3-axis polarity (`Affix_Conc_Asym`, `Branch_H_Asym`, `Delta_bridge`) will test whether genuine linguistic title-seal corpora can reproduce `+0.324 / +0.407 / +0.376` simultaneously, or whether `SEAL:S`'s signature remains uniquely institutional.
   - **(b) Shang Dynasty Bronze Clan Emblems (*Zuhui*):** A real **high-complexity non-linguistic emblem system** (`V ~ 300–1,000+`, `L = 1..5`), testing whether non-linguistic lineage/clan compounds replicate `SEAL:S`'s `>=3`-gram collapse (`38.1%`) and `Exp 12A` weighted sub-community modularity without spoken syntax.

---

## 2. High-Leverage Non-Public / Museum-Locked Data Targets

The single largest bottleneck in Indus computational epigraphy is no longer algorithmic—it is **digitization and physical provenance access** across four museum-locked collections:

### Target 1: Print-Only Contact Orphans & Unpublished Multi-Seal Bullae
- **Specific Gap:** `33` of `38` records in [`data/parsed/contact_orphans_v1.json`](data/parsed/contact_orphans_v1.json) (`audit_status == "needs_primary_check"`), `20` `not_confirmed` Gulf seals from `Kjærum (1983)` and `Al-Sindi (1999)`, and print-locked entries in `CISI 3.1–3.3`.
- **Priority Artifacts:** **Multi-seal clay bullae** impressed simultaneously by an Indus seal and a Mesopotamian Cuneiform or Linear Elamite seal (`Susa Sb 5614`, `Qal'at al-Bahrain` / `Saar` / `Failaka` double-stamped bullae, `Mohenjo-daro` bifacial Indus/BMAC clay passes `M-1427` / `M-1437`, and `Salūt ST1` jar stamps), plus resolving `BMAC` (`n = 3`) and `Iran` (`n = 4`) above the `n >= 15` power threshold.
- **Exact Testable Protocol:** Once high-resolution photographs and exact sign readings are verified (`audit_status == "verified"`), re-run `Exp 20` and `Exp 22B` length-matched fingerprinting to test whether external `SEAL:S` vs. Gulf `SEAL:C` dual-edge collapse extends across all `20+` Gulf seals and whether `BMAC`/`Iran` seals preserve the 4-slot domestic grammar.

### Target 2: High-Resolution 3D / RTI Macro Photography of Physical Seals
- **Specific Gap:** Static line drawings in `M77` and `ICIT` erase micro-stratigraphic carving sequences and physical re-carving traces.
- **Exact Testable Protocol:**
  1. **Palimpsest Seals (Erased & Re-Carved Fields):** Measure across physical museum collections (`Harappa`, `Mohenjo-daro`, `Dholavira`, `BM`, `Louvre`) which of our 4 compositional slots (`Left Header`, `Bridge`, `R_core`, or `Closer ICIT:740/520`) was selectively erased and re-engraved when seal authority transferred—directly testing whether `Left Header` + `BNGL` core encodes mutable personal/house identity while `Closer` encodes fixed institutional office.
  2. **`Mod 905` Carving-Order Micro-Stratigraphy:** Inspect groove intersections on `M77:343` (`ICIT:741 = 342 + Mod 905`) and `M77:344/345` to test whether `Mod 905` vertical strokes were carved as integral single matrices or post-hoc field modifications.

### Target 3: Full Digitized Tamil Nadu Graffiti Database (`tngraffiti.in`) & Convergence Benchmark
- **Specific Gap:** Our `Exp 23C` preliminary complexity screen covered `13` curated dossier entries (`7` `verified`, `2` `sequence_verified`). In March 2026, the Tamil Nadu State Department of Archaeology (TNSDA) and RMRL launched the open online portal [`https://tngraffiti.in`](https://tngraffiti.in) (`15,184` graffiti-bearing potsherds across `140` sites; `42` base signs, `544` variants, `1,521` composites), alongside probabilistic geometric-convergence bounds in Raghavendra & Kriger (2026, `doi:10.5281/zenodo.21223519`).
- **Exact Testable Protocol:** Apply `Exp 23A`'s **Zhang–Suen morphological complexity scorer**, `Exp 23C`'s **directional bigram-order permutation null**, and Raghavendra & Kriger's (2026) **description-length / collision-index convergence framework** across the full `15,184`-sherd `tngraffiti.in` corpus—controlling rigorously against `Exp 23B` Late Harappan `Tier 1` simple geometric baselines (`Harappa P4–5 TAB`, `Peripheral LH`) and `POT:T:g` domestic potter marks (`q_BH <= 0.01`).

### Target 4: Room- and Floor-Level Excavation Provenance Across Major Harappan Cities
- **Specific Gap:** Current `ICIT` metadata aggregates Harappa to mound/trench level (`Mound_E`, `Mound_F`, `Mound_ET`, `Exp 11A`, `Exp 16`) and assigns broad Marshall/Mackay `Intermediate`/`Late` labels at Mohenjo-daro, while `M77` strips site and stratum entirely.
- **Exact Testable Protocol:** Link room- and floor-level excavation logs from **HARP Harappa, Dholavira, Rakhigarhi, Farmana, and Binjor** directly to `SEAL:S`, `SEAL:R`, and `TAB:I/B` inscriptions to test (a) whether `SEAL:S` and `SEAL:R` co-occur on contemporary Period `3C` household floors (indicating functional/social differentiation) or separate into tight micro-chronological sub-phases, and (b) whether `Exp 11A`'s `8` cross-mound multi-quantity tablet series track active intra-urban voucher circulation between residential workshops and gateway checkpoints.
