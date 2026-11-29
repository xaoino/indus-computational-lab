"""Strict schema and provenance validator for data/parsed/*.json and data/derived/*.json.

Asserts:
- Required top-level and per-record keys & strict types (including bool flags).
- Valid audit_status enum ('verified', 'needs_primary_check', 'not_confirmed').
- Zero unprefixed sign IDs: every sign token matches ^(M77|Parpola|ICIT|HYB):\\d{1,4}$.
- Zero records with unresolved NOT_CONFIRMED_IN_SEARCH or [NEEDS_PRIMARY_CHECK] labeled 'verified'.
- Clean cohort labels, protected splits in canonical_hybrid_signlist.json, and exact counts.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARSED_DIR = ROOT / "data" / "parsed"
DERIVED_DIR = ROOT / "data" / "derived"

VALID_AUDIT = {"verified", "needs_primary_check", "not_confirmed"}
VALID_MORPH = {"classic_square", "round_gulf", "cylinder", "sealing", "hybrid_round", "other"}
VALID_SYNTAX = {
    "indus_internal",
    "foreign",
    "biscript",
    "iconographic_uninscribed",
    "indeterminate",
    "diaspora",
}
VALID_SYNTAX_EXP = {
    "indus_internal",
    "foreign",
    "biscript",
    "iconographic_uninscribed",
    "indeterminate",
    "diaspora",
    "pseudo_script",
    "hybrid_anomalous",
}
VALID_MANGER = {"present", "omitted", "altered", "presumed_present", "unknown"}
VALID_COHORTS = {
    "Meluhhan", "Early_Dilmunite", "Dilmun_Trade", "Amorite",
    "Elamite", "Magan", "Hurrian_Outgroup",
}
VALID_TEMPLATES = {
    "Single_Root", "Reduplicated", "Theophoric_Compound",
    "Patronymic_X_son_of_Y", "Title_Plus_Name", "Genitive_Construct", "Unclear",
}
SIGN_PREFIX_RE = re.compile(r"^(M77|Parpola|ICIT|HYB|HYB2):\d{1,4}$")
VALID_CONTACT_REGIONS = {"BMAC_Central_Asia", "Iran_Elam_Jiroft", "Mesopotamia", "Oman_Magan", "Gulf"}
VALID_SURVIVAL = {"attested", "vanished", "absent", "unverified"}


def assert_prefixed_tokens(tokens: list[str], ctx: str) -> None:
    assert isinstance(tokens, list), f"{ctx}: expected list, got {type(tokens)}"
    for tok in tokens:
        assert isinstance(tok, str) and SIGN_PREFIX_RE.match(tok), (
            f"{ctx}: unprefixed or malformed sign token '{tok}'"
        )


def validate_seals() -> tuple[collections.Counter, collections.Counter]:
    data = json.loads((PARSED_DIR / "seals_external.json").read_text(encoding="utf-8"))
    assert data["record_count"] == len(data["records"]) == 33, f"Unexpected seal count: {data['record_count']}"
    req_keys = {
        "seal_id", "catalog_refs", "m77_text_id", "site_region", "date_stratum",
        "seal_type", "seal_morphology", "iconography", "museum_ids", "museum_id_raw",
        "sign_sequence_raw", "sign_sequence", "mentioned_signs", "syntax_status_raw",
        "syntax_status", "primary_source", "museum_id_audit_status",
        "sign_sequence_audit_status", "audit_status",
    }
    counts = collections.Counter()
    seq_counts = collections.Counter()
    for i, r in enumerate(data["records"]):
        ctx = f"seals_external[{i}:{r.get('seal_id')}]"
        assert req_keys.issubset(r.keys()), f"{ctx} missing keys: {req_keys - set(r.keys())}"
        assert r["audit_status"] in VALID_AUDIT, f"{ctx} invalid audit_status"
        assert r["museum_id_audit_status"] in VALID_AUDIT, f"{ctx} invalid museum_id_audit_status"
        assert r["sign_sequence_audit_status"] in VALID_AUDIT, f"{ctx} invalid sign_sequence_audit_status"
        assert r["seal_morphology"] in VALID_MORPH, f"{ctx} invalid seal_morphology"
        assert r["syntax_status"] in VALID_SYNTAX, f"{ctx} invalid syntax_status"
        assert isinstance(r["museum_ids"], list)
        assert_prefixed_tokens(r["sign_sequence"], f"{ctx}.sign_sequence")
        assert_prefixed_tokens(r["mentioned_signs"], f"{ctx}.mentioned_signs")
        if r["sign_sequence"]:
            assert r["sign_sequence_audit_status"] == "verified", f"{ctx} non-verified sign_sequence populated"
        counts[r["audit_status"]] += 1
        if r["sign_sequence"]:
            seq_counts[r["sign_sequence_audit_status"]] += 1
    return counts, seq_counts


def validate_meluhha() -> tuple[collections.Counter, collections.Counter, collections.Counter, dict]:
    data = json.loads((PARSED_DIR / "meluhha_names.json").read_text(encoding="utf-8"))
    assert len(data["personal_names"]) == 11, f"Expected 11 personal names, got {len(data['personal_names'])}"
    assert len(data["commodities_and_terms"]) == 12, f"Expected 12 terms, got {len(data['commodities_and_terms'])}"
    assert len(data["context_texts"]) == 6, f"Expected 6 context texts, got {len(data['context_texts'])}"

    pn_counts = collections.Counter()
    foreign_stats = {"total_likely_foreign": 0, "verified_likely_foreign": 0, "unverified_likely_foreign": 0, "assimilated_or_other": 0}
    req_pn = {
        "name_transliteration", "canonical_forms", "role_epithet", "period_site",
        "cdli_ids", "bdtns_ids", "museum_ids", "cdli_museum_raw", "linguistic_classification",
        "is_likely_non_sumerian_meluhhan", "is_semantic_calque", "is_damaged",
        "cuneiform_sign_count", "syllable_count_min", "syllable_count_max",
        "has_syllable_reduplication", "primary_source", "audit_status",
    }
    for i, r in enumerate(data["personal_names"]):
        ctx = f"personal_names[{i}:{r.get('name_transliteration')}]"
        assert req_pn.issubset(r.keys()), f"{ctx} missing keys"
        assert r["audit_status"] in VALID_AUDIT, f"{ctx} invalid audit_status"
        for bkey in ("is_likely_non_sumerian_meluhhan", "is_semantic_calque", "is_damaged", "has_syllable_reduplication"):
            assert type(r[bkey]) is bool, f"{ctx}.{bkey} must be strict bool"
        if r["is_likely_non_sumerian_meluhhan"]:
            assert "Sumerian-Akkadian" not in r["linguistic_classification"], (
                f"{ctx}: assimilated Sumerian/Akkadian name marked foreign!"
            )
            foreign_stats["total_likely_foreign"] += 1
            if r["audit_status"] == "verified":
                foreign_stats["verified_likely_foreign"] += 1
            else:
                foreign_stats["unverified_likely_foreign"] += 1
        else:
            foreign_stats["assimilated_or_other"] += 1
        pn_counts[r["audit_status"]] += 1

    term_counts = collections.Counter()
    for i, r in enumerate(data["commodities_and_terms"]):
        assert r["audit_status"] in VALID_AUDIT, f"terms[{i}] invalid audit_status"
        term_counts[r["audit_status"]] += 1

    ctx_counts = collections.Counter()
    for i, r in enumerate(data["context_texts"]):
        assert r["audit_status"] in VALID_AUDIT, f"context_texts[{i}] invalid audit_status"
        ctx_counts[r["audit_status"]] += 1

    return pn_counts, term_counts, ctx_counts, foreign_stats


def validate_hypotheses() -> collections.Counter:
    data = json.loads((PARSED_DIR / "hypotheses_2024_2026.json").read_text(encoding="utf-8"))
    assert data["record_count"] == len(data["records"]) == 16, f"Expected 16 hypotheses, got {data['record_count']}"
    req = {
        "study", "peer_review_status_raw", "peer_review_tier", "core_claim",
        "corpus_used", "null_model_result", "main_critique_or_withdrawal",
        "concrete_python_test", "sign_tokens", "audit_status",
    }
    counts = collections.Counter()
    for i, r in enumerate(data["records"]):
        ctx = f"hypotheses[{i}:{r.get('study', '')[:30]}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys"
        assert r["audit_status"] in VALID_AUDIT, f"{ctx} invalid audit_status"
        assert_prefixed_tokens(r["sign_tokens"], f"{ctx}.sign_tokens")
        counts[r["audit_status"]] += 1
    return counts


def validate_seals_gulf_expanded() -> tuple[collections.Counter, int]:
    data = json.loads((PARSED_DIR / "seals_gulf_expanded.json").read_text(encoding="utf-8"))
    assert data["record_count"] == len(data["records"]) >= 56, f"Unexpected expanded seal count: {data['record_count']}"
    req = {
        "Catalog_Ref", "alt_refs", "Site", "Date_Period", "Seal_Type", "seal_morphology",
        "pca_group", "Iconography", "Manger_Status", "Museum_ID", "Sign_Sequence",
        "Sign_Sequence_Raw", "mentioned_signs", "Syntax_Class", "syntax_norm",
        "Primary_Source", "corpus_m77_id", "corpus_m77_sequence", "corpus_icit_id",
        "corpus_icit_sequence", "corpus_sequence_verified", "audit_status",
    }
    counts = collections.Counter()
    corpus_linked = 0
    seen_refs: set[str] = set()
    for i, r in enumerate(data["records"]):
        ctx = f"seals_gulf_expanded[{i}:{r.get('Catalog_Ref')}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys: {req - set(r.keys())}"
        assert r["Catalog_Ref"] not in seen_refs, f"{ctx} duplicate Catalog_Ref"
        seen_refs.add(r["Catalog_Ref"])
        assert r["audit_status"] in VALID_AUDIT, f"{ctx} invalid audit_status"
        assert r["seal_morphology"] in VALID_MORPH, f"{ctx} invalid seal_morphology"
        assert r["Manger_Status"] in VALID_MANGER, f"{ctx} invalid Manger_Status"
        assert r["syntax_norm"] in VALID_SYNTAX_EXP, f"{ctx} invalid syntax_norm: {r['syntax_norm']}"
        assert type(r["corpus_sequence_verified"]) is bool, f"{ctx} corpus_sequence_verified not bool"
        assert_prefixed_tokens(r["Sign_Sequence"], f"{ctx}.Sign_Sequence")
        assert_prefixed_tokens(r["mentioned_signs"], f"{ctx}.mentioned_signs")
        if r["corpus_m77_sequence"] is not None:
            assert_prefixed_tokens(r["corpus_m77_sequence"], f"{ctx}.corpus_m77_sequence")
        if r["corpus_icit_sequence"] is not None:
            assert_prefixed_tokens(r["corpus_icit_sequence"], f"{ctx}.corpus_icit_sequence")
        if r["audit_status"] == "verified":
            assert "[NEEDS_PRIMARY_CHECK]" not in r["Museum_ID"] + r["Sign_Sequence_Raw"], f"{ctx} unresolved flag in verified row"
            assert "NOT_CONFIRMED_IN_SEARCH" not in r["Museum_ID"] + r["Sign_Sequence_Raw"], f"{ctx} NOT_CONFIRMED in verified row"
        if r["corpus_sequence_verified"]:
            corpus_linked += 1
        counts[r["audit_status"]] += 1
    return counts, corpus_linked


def validate_anomalous_signs() -> collections.Counter:
    data = json.loads((PARSED_DIR / "anomalous_signs_contact.json").read_text(encoding="utf-8"))
    assert data["record_count"] == len(data["records"]) == 11, f"Expected 11 anomalous records, got {data['record_count']}"
    req = {
        "Seal_Ref", "Anomalous_or_Rare_Sign", "Description_of_Deviation",
        "deviation_category", "mentioned_signs", "Scholarly_Interpretation",
        "Primary_Source", "audit_status",
    }
    counts = collections.Counter()
    for i, r in enumerate(data["records"]):
        ctx = f"anomalous_signs[{i}:{r.get('Seal_Ref')}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys"
        assert r["audit_status"] in VALID_AUDIT
        assert_prefixed_tokens(r["mentioned_signs"], f"{ctx}.mentioned_signs")
        counts[r["audit_status"]] += 1
    return counts


def validate_onomastics() -> tuple[collections.Counter, collections.Counter]:
    data = json.loads((PARSED_DIR / "onomastics_bronze_age.json").read_text(encoding="utf-8"))
    assert data["record_count"] == len(data["records"]) == 61, f"Expected 61 onomastic rows, got {data['record_count']}"
    req = {
        "row_num", "Name_Transliteration", "Community_Cohort", "Community_Cohort_Raw",
        "analysis_cohort", "Linguistic_Origin", "Syllable_Count", "syllable_count_raw",
        "is_damaged", "cuneiform_sign_count", "Reduplicated", "Morphological_Template",
        "Period", "Site", "Period_Site_Raw", "CDLI_or_BDTNS_ID", "cdli_ids",
        "bdtns_ids", "museum_catalog_verified", "Primary_Source", "audit_status",
    }
    counts = collections.Counter()
    cohorts = collections.Counter()
    for i, r in enumerate(data["records"]):
        ctx = f"onomastics[{i}:{r.get('Name_Transliteration')}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys: {req - set(r.keys())}"
        assert r["audit_status"] in VALID_AUDIT
        assert r["Community_Cohort"] in VALID_COHORTS, f"{ctx} invalid Community_Cohort: {r['Community_Cohort']}"
        assert r["Morphological_Template"] in VALID_TEMPLATES, f"{ctx} invalid template: {r['Morphological_Template']}"
        assert type(r["Reduplicated"]) is bool
        assert type(r["is_damaged"]) is bool
        assert type(r["museum_catalog_verified"]) is bool
        if r["audit_status"] == "verified":
            assert "NOT_CONFIRMED_IN_SEARCH" not in r["CDLI_or_BDTNS_ID"]
            assert "[NEEDS_PRIMARY_CHECK]" not in r["CDLI_or_BDTNS_ID"]
        counts[r["audit_status"]] += 1
        cohorts[r["Community_Cohort"]] += 1
    return counts, cohorts


def validate_hybrid_signlist() -> dict:
    path = DERIVED_DIR / "canonical_hybrid_signlist.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["merge_count"] == 6, f"Expected 6 merges, got {data['merge_count']}"
    for icit_id, hyb_id in data["icit_to_hyb"].items():
        assert SIGN_PREFIX_RE.match(icit_id), f"Invalid ICIT key: {icit_id}"
        assert SIGN_PREFIX_RE.match(hyb_id), f"Invalid HYB value: {hyb_id}"
    for k, lst in data["parpola_to_m77"].items():
        assert SIGN_PREFIX_RE.match(k)
        assert_prefixed_tokens(lst, f"parpola_to_m77[{k}]")
    for k, lst in data["parpola_to_icit"].items():
        assert SIGN_PREFIX_RE.match(k)
        assert_prefixed_tokens(lst, f"parpola_to_icit[{k}]")
    ps = data["protected_splits"]
    assert not (set(ps["stroke_numerals_partial"]["hyb"]) & set(ps["stroke_numerals_full"]["hyb"]))
    assert ps["under_split_comb_u_bar"]["hyb_preserved_split"] == ["HYB:350", "HYB:353"]
    return data["corpus_entropy_impact_undamaged_icit"]


def _check_no_nan_inf(obj: Any, ctx: str) -> None:
    if isinstance(obj, float):
        import math
        assert not (math.isnan(obj) or math.isinf(obj)), f"{ctx}: NaN or Inf detected"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{ctx}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_no_nan_inf(v, f"{ctx}[{idx}]")


def validate_contact_orphans() -> dict[str, Any]:
    path = PARSED_DIR / "contact_orphans_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    _check_no_nan_inf(data, "contact_orphans_v1")
    assert data["record_count"] == len(data["records"]) == 38, f"Expected 38 contact_orphans rows, got {data['record_count']}"
    req = {
        "artifact_id", "artifact_name", "corridor", "site", "region", "date",
        "object_type", "iconography", "cross_script_flag", "cross_script_class",
        "museum_id", "sign_sequence_raw", "sign_sequence", "mentioned_signs",
        "sequence_verified", "m77_icit_status", "primary_source",
        "in_gulf_v4", "gulf_v4_refs", "audit_status",
    }
    counts = collections.Counter()
    seq_ver = 0
    in_v4 = 0
    reg_counts = collections.Counter()
    for i, r in enumerate(data["records"]):
        ctx = f"contact_orphans[{i}:{r.get('artifact_id')}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys: {req - set(r.keys())}"
        assert r["audit_status"] in VALID_AUDIT, f"{ctx} invalid audit_status"
        assert r["region"] in VALID_CONTACT_REGIONS, f"{ctx} invalid region: {r['region']}"
        assert type(r["cross_script_flag"]) is bool, f"{ctx}.cross_script_flag not bool"
        assert type(r["sequence_verified"]) is bool, f"{ctx}.sequence_verified not bool"
        assert type(r["in_gulf_v4"]) is bool, f"{ctx}.in_gulf_v4 not bool"
        assert_prefixed_tokens(r["sign_sequence"], f"{ctx}.sign_sequence")
        assert_prefixed_tokens(r["mentioned_signs"], f"{ctx}.mentioned_signs")
        for var in r.get("candidate_reading_variants", []):
            assert_prefixed_tokens(var.get("icit_signs", []), f"{ctx}.variant.icit_signs")
            assert_prefixed_tokens(var.get("parpola_signs", []), f"{ctx}.variant.parpola_signs")
        if r["audit_status"] != "verified":
            assert r["sign_sequence"] == [], f"{ctx} non-verified row has populated sign_sequence"
            assert not r["sequence_verified"], f"{ctx} non-verified row marked sequence_verified"
        if r["sequence_verified"]:
            seq_ver += 1
        if r["in_gulf_v4"]:
            in_v4 += 1
            assert len(r["gulf_v4_refs"]) >= 1
        counts[r["audit_status"]] += 1
        reg_counts[r["region"]] += 1
    assert counts["verified"] == 5 and counts["needs_primary_check"] == 33 and counts["not_confirmed"] == 0, counts
    return {
        "n": len(data["records"]),
        "audit_counts": dict(counts),
        "sequence_verified_count": seq_ver,
        "in_gulf_v4_count": in_v4,
        "region_counts": dict(reg_counts),
    }


def validate_late_harappan() -> dict[str, Any]:
    path = PARSED_DIR / "late_harappan_intermediaries_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    _check_no_nan_inf(data, "late_harappan_intermediaries_v1")
    assert data["record_count"] == len(data["records"]) == 10, f"Expected 10 LH rows, got {data['record_count']}"
    req = {
        "site_id", "site", "site_region", "culture_date", "artifact_type",
        "attested_indus_signs_raw", "attested_indus_signs", "ordered_sequence_m77",
        "sequence_verified", "complex_vs_geometric", "survival_of_740_or_741_raw",
        "survival_of_740", "survival_of_741", "primary_source", "audit_status",
    }
    counts = collections.Counter()
    seq_ver = 0
    s740_counts = collections.Counter()
    for i, r in enumerate(data["records"]):
        ctx = f"late_harappan[{i}:{r.get('site_id')}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys: {req - set(r.keys())}"
        assert r["audit_status"] in VALID_AUDIT
        assert r["survival_of_740"] in VALID_SURVIVAL, f"{ctx} invalid survival_of_740"
        assert r["survival_of_741"] in VALID_SURVIVAL, f"{ctx} invalid survival_of_741"
        assert type(r["sequence_verified"]) is bool
        assert_prefixed_tokens(r["attested_indus_signs"], f"{ctx}.attested_indus_signs")
        assert_prefixed_tokens(r["ordered_sequence_m77"], f"{ctx}.ordered_sequence_m77")
        if r["sequence_verified"]:
            assert r["audit_status"] == "verified"
            assert "NOT_CONFIRMED_IN_SEARCH" not in r["attested_indus_signs_raw"]
            seq_ver += 1
        counts[r["audit_status"]] += 1
        s740_counts[r["survival_of_740"]] += 1
    assert counts["verified"] == 4 and counts["needs_primary_check"] == 6 and counts["not_confirmed"] == 0, counts
    return {
        "n": len(data["records"]),
        "audit_counts": dict(counts),
        "sequence_verified_count": seq_ver,
        "survival_of_740_counts": dict(s740_counts),
    }


def validate_megalithic() -> dict[str, Any]:
    path = PARSED_DIR / "megalithic_graffiti_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    _check_no_nan_inf(data, "megalithic_graffiti_v1")
    assert data["record_count"] == len(data["records"]) == 13, f"Expected 13 Megalithic rows, got {data['record_count']}"
    assert data["part3_record_count"] == len(data["typological_matrix_part3"]) == 6, "Expected 6 Part III rows"
    req = {
        "entry_id", "site", "site_date", "object_id", "graffiti_raw",
        "candidate_indus_raw", "candidate_indus_signs", "ordered_sequences_m77",
        "sequence_verified", "co_occurring_tamil_brahmi", "tamil_brahmi_text",
        "complexity_tier", "scholarly_status", "primary_source", "audit_status",
    }
    counts = collections.Counter()
    seq_ver = 0
    co_tb = 0
    for i, r in enumerate(data["records"]):
        ctx = f"megalithic[{i}:{r.get('entry_id')}]"
        assert req.issubset(r.keys()), f"{ctx} missing keys: {req - set(r.keys())}"
        assert r["audit_status"] in VALID_AUDIT
        assert type(r["sequence_verified"]) is bool
        assert type(r["co_occurring_tamil_brahmi"]) is bool
        assert_prefixed_tokens(r["candidate_indus_signs"], f"{ctx}.candidate_indus_signs")
        for seq_obj in r["ordered_sequences_m77"]:
            assert_prefixed_tokens(seq_obj["signs"], f"{ctx}.ordered_sequences_m77")
            if seq_obj.get("central_field_mark"):
                assert SIGN_PREFIX_RE.match(seq_obj["central_field_mark"])
        if r["sequence_verified"]:
            assert r["audit_status"] == "verified"
            assert "NOT_CONFIRMED_IN_SEARCH" not in r["candidate_indus_raw"]
            seq_ver += 1
        if r["co_occurring_tamil_brahmi"]:
            co_tb += 1
        counts[r["audit_status"]] += 1

    p3_counts = collections.Counter()
    for i, r in enumerate(data["typological_matrix_part3"]):
        assert r["audit_status"] in VALID_AUDIT
        assert_prefixed_tokens(r["mentioned_signs"], f"part3[{i}].mentioned_signs")
        p3_counts[r["audit_status"]] += 1

    assert counts["verified"] == 7 and counts["needs_primary_check"] == 6 and counts["not_confirmed"] == 0, counts
    assert p3_counts["verified"] == 6, p3_counts
    return {
        "n": len(data["records"]),
        "audit_counts": dict(counts),
        "sequence_verified_count": seq_ver,
        "co_occurring_tamil_brahmi_count": co_tb,
        "part3_n": len(data["typological_matrix_part3"]),
        "part3_audit_counts": dict(p3_counts),
    }


def main(check_only: bool = False) -> int:
    seal_counts, seal_seq_counts = validate_seals()
    pn_counts, term_counts, ctx_counts, foreign_stats = validate_meluhha()
    hyp_counts = validate_hypotheses()
    exp_seal_counts, exp_corpus_linked = validate_seals_gulf_expanded()
    anom_counts = validate_anomalous_signs()
    ono_counts, ono_cohorts = validate_onomastics()
    hyb_impact = validate_hybrid_signlist()
    c04_summary = validate_contact_orphans()
    lh05_summary = validate_late_harappan()
    meg05_summary = validate_megalithic()

    def fmt(c: collections.Counter) -> str:
        return f"verified={c['verified']}, needs_primary_check={c['needs_primary_check']}, not_confirmed={c['not_confirmed']}"

    print("=== Schema Validation PASSED (0 unprefixed sign IDs) ===")
    print(f"seals_external.json (row-level, n=33):        {fmt(seal_counts)}")
    print(f"seals_external.json (full sign_sequence):     verified={seal_seq_counts['verified']}")
    print(f"meluhha_names.json -> personal_names (n=11):  {fmt(pn_counts)}")
    print(f"  is_likely_non_sumerian_meluhhan == True:    total={foreign_stats['total_likely_foreign']} (verified={foreign_stats['verified_likely_foreign']}, unverified={foreign_stats['unverified_likely_foreign']}); non-foreign={foreign_stats['assimilated_or_other']}")
    print(f"meluhha_names.json -> terms (n=12):           {fmt(term_counts)}")
    print(f"meluhha_names.json -> context_texts (n=6):    {fmt(ctx_counts)}")
    print(f"hypotheses_2024_2026.json (n=16):             {fmt(hyp_counts)}")
    print(f"seals_gulf_expanded.json (n={sum(exp_seal_counts.values())}):           {fmt(exp_seal_counts)} | corpus_linked={exp_corpus_linked}")
    print(f"anomalous_signs_contact.json (n=11):          {fmt(anom_counts)}")
    print(f"onomastics_bronze_age.json (n=61):            {fmt(ono_counts)}")
    print(f"  cohorts: {dict(ono_cohorts)}")
    print(
        f"canonical_hybrid_signlist.json:               "
        f"types {hyb_impact['raw_icit']['n_types']} -> {hyb_impact['canonical_hybrid_hyb']['n_types']} "
        f"| H_uni {hyb_impact['raw_icit']['h_uni_bits']:.4f} -> {hyb_impact['canonical_hybrid_hyb']['h_uni_bits']:.4f} "
        f"| H_cond {hyb_impact['raw_icit']['h_cond_bigram_bits']:.4f} -> {hyb_impact['canonical_hybrid_hyb']['h_cond_bigram_bits']:.4f}"
    )
    print(f"contact_orphans_v1.json (n={c04_summary['n']}):               {c04_summary['audit_counts']} | seq_verified={c04_summary['sequence_verified_count']} | in_gulf_v4={c04_summary['in_gulf_v4_count']}")
    print(f"late_harappan_intermediaries_v1.json (n={lh05_summary['n']}): {lh05_summary['audit_counts']} | seq_verified={lh05_summary['sequence_verified_count']} | s740={lh05_summary['survival_of_740_counts']}")
    print(f"megalithic_graffiti_v1.json (n={meg05_summary['n']}):          {meg05_summary['audit_counts']} | seq_verified={meg05_summary['sequence_verified_count']} | co_tb={meg05_summary['co_occurring_tamil_brahmi_count']} | part3={meg05_summary['part3_audit_counts']}")

    if check_only:
        return 0
    preflight = {
        "schema_validation": "PASSED",
        "zero_unprefixed_sign_ids": True,
        "zero_nan_inf": True,
        "contact_orphans_v1": c04_summary,
        "late_harappan_intermediaries_v1": lh05_summary,
        "megalithic_graffiti_v1": meg05_summary,
    }
    (ROOT / "results" / "json" / "phase10_preflight_audit.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    md_lines = [
        "# Phase 10 Preflight Dossier Schema & Provenance Audit",
        "",
        "- **Schema Validation:** `PASSED` (`0` unprefixed sign IDs, `0` `NaN`/`Inf`, strict `GEMINI.md` Rule 2 quarantine).",
        f"- **[contact_orphans_v1.json](./data/parsed/contact_orphans_v1.json)** (`n = {c04_summary['n']}`): `verified = {c04_summary['audit_counts'].get('verified', 0)}`, `needs_primary_check = {c04_summary['audit_counts'].get('needs_primary_check', 0)}`, `not_confirmed = {c04_summary['audit_counts'].get('not_confirmed', 0)}` | `sequence_verified = {c04_summary['sequence_verified_count']}` | `in_gulf_v4 = {c04_summary['in_gulf_v4_count']}` | regions = `{c04_summary['region_counts']}`.",
        f"- **[late_harappan_intermediaries_v1.json](./data/parsed/late_harappan_intermediaries_v1.json)** (`n = {lh05_summary['n']}`): `verified = {lh05_summary['audit_counts'].get('verified', 0)}`, `needs_primary_check = {lh05_summary['audit_counts'].get('needs_primary_check', 0)}`, `not_confirmed = {lh05_summary['audit_counts'].get('not_confirmed', 0)}` | `sequence_verified = {lh05_summary['sequence_verified_count']}` | `survival_of_740 = {lh05_summary['survival_of_740_counts']}`.",
        f"- **[megalithic_graffiti_v1.json](./data/parsed/megalithic_graffiti_v1.json)** (`n = {meg05_summary['n']}` + Part III `n = {meg05_summary['part3_n']}`): Part II `verified = {meg05_summary['audit_counts'].get('verified', 0)}`, `needs_primary_check = {meg05_summary['audit_counts'].get('needs_primary_check', 0)}`, `not_confirmed = {meg05_summary['audit_counts'].get('not_confirmed', 0)}` | `sequence_verified = {meg05_summary['sequence_verified_count']}` | `co_occurring_tamil_brahmi = {meg05_summary['co_occurring_tamil_brahmi_count']}` | Part III `verified = {meg05_summary['part3_audit_counts'].get('verified', 0)}`.",
    ]
    (ROOT / "results" / "json" / "phase10_preflight_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(check_only="--check-only" in sys.argv))
