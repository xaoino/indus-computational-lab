"""Download and verify open upstream corpora and primary PDFs for Indus Computational Lab.

Strict copyright & provenance hygiene:
- Third-party PDFs, raw CDLI dumps, and external corpora are NOT bundled in the Git release.
- Uses standard-library urllib.request with strict default TLS certificate verification.
- Logs HTTP status, magic bytes, and SHA-256 verification into external_corpora/ and knowledge_base/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import urllib.error
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

SOURCES = [
    # Open Indus & Bronze Age Corpora
    {
        "key": "thewisecrab_indus_valley_script",
        "group": "comparanda",
        "url": "https://github.com/thewisecrab/indus-valley-script/archive/refs/heads/main.zip",
        "dest": "external_corpora/indus_valley_script_main.zip",
        "extract_dir": "external_corpora/indus-valley-script",
        "strip_top_dir": True,
        "license": "MIT / CC-BY-4.0 (code/text); open comparanda_short",
        "notes": "Provides data_open/comparanda_short/ (SA:, TA:, FI: short Wikipedia titles) and benchmark suite.",
    },
    {
        "key": "mayig_indus_valley_script_corpus",
        "group": "corpora",
        "url": "https://github.com/mayig/indus-valley-script-corpus/archive/refs/heads/main.zip",
        "dest": "external_corpora/mayig_indus_valley_script_corpus_main.zip",
        "extract_dir": "external_corpora/indus-valley-script-corpus",
        "strip_top_dir": True,
        "license": "Open GitHub repository (mayig/indus-valley-script-corpus)",
        "notes": "Provides features/P*.json and corpus/ expected by build_hybrid_signlist.py and exp02_allograph_clustering.py.",
    },
    {
        "key": "linear_b_dataset",
        "group": "comparanda",
        "url": "https://github.com/InsiderPhD/Linear-B-Dataset/archive/refs/heads/master.zip",
        "dest": "external_corpora/bronze_age_comparanda/linear_b_master.zip",
        "extract_dir": "external_corpora/bronze_age_comparanda/linear_b",
        "strip_top_dir": False,
        "license": "Open GitHub dataset (InsiderPhD/Linear-B-Dataset)",
        "notes": "Mycenaean Linear B corpus parsed into LB_SYLL: and LB_FULL:.",
    },
    {
        "key": "cdli_cat_csv",
        "group": "comparanda",
        "url": "https://media.githubusercontent.com/media/cdli-gh/data/master/cdli_cat.csv",
        "dest": "external_corpora/bronze_age_comparanda/cdli_ur3/cdli_cat.csv",
        "license": "CDLI Open Data (CC-BY / Open)",
        "notes": "CDLI catalog (~155 MB) for Ur III and Proto-Elamite period filtering.",
    },
    {
        "key": "cdliatf_unblocked_atf",
        "group": "comparanda",
        "url": "https://media.githubusercontent.com/media/cdli-gh/data/master/cdliatf_unblocked.atf",
        "dest": "external_corpora/bronze_age_comparanda/cdli_ur3/cdliatf_unblocked.atf",
        "license": "CDLI Open Data (CC-BY / Open)",
        "notes": "CDLI ATF transliterations (~87 MB) for Ur III seals and Proto-Elamite tablets.",
    },
    {
        "key": "icit_lipi_repo",
        "group": "corpora",
        "url": "https://raw.githubusercontent.com/yajnadevam/lipi/fc8813a52e183d19c441631dc26c33a4dccbea39/src/assets/data/inscriptions.csv",
        "dest": "external_corpora/raw_corpora/icit_lipi/inscriptions.csv",
        "license": "Unofficial community mirror (yajnadevam/lipi; see DATA_AND_LICENSING.md)",
        "notes": "Commit-pinned CSV (fc8813a52e183d19c441631dc26c33a4dccbea39) from yajnadevam/lipi unofficial community mirror of ICIT (intermixes metadata with community annotations; NOT an authenticated Wells & Fuls ICIT release).",
    },
    {
        "key": "m77_corpus_repo",
        "group": "corpora",
        "url": "https://raw.githubusercontent.com/joyboseroy/indus_decipher/cd600349f6d3193a241c3eb87ff80a2a65377efc/data/m77_indusscript_real_corpus.csv",
        "dest": "external_corpora/raw_corpora/m77/m77_indusscript_real_corpus.csv",
        "license": "Upstream repository license (joyboseroy/indus_decipher; Mahadevan 1977 corpus digitization)",
        "notes": "Commit-pinned raw CSV (cd600349f6d3193a241c3eb87ff80a2a65377efc) containing m77_indusscript_real_corpus.csv.",
    },
    # Primary Open-Access Archaeological & Epigraphic PDFs
    {
        "key": "laursen_2010_gulf_seals",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/The_westward_transmission_of_Indus_Valle.pdf",
        "dest": "knowledge_base/primary_pdfs/laursen_2010_gulf_seals.pdf",
        "license": "Open access via harappa.com / Arabian Archaeology and Epigraphy (2010)",
    },
    {
        "key": "kenoyer_2009_indus_seals",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Kenoyer2009%20Indus%20Seals_0.pdf",
        "dest": "knowledge_base/primary_pdfs/kenoyer_2009_indus_seals.pdf",
        "license": "Open access via harappa.com / Ancient Sindh 9",
    },
    {
        "key": "meadow_kenoyer_2000_harappa_tablets",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Kenoyer2000_The%20Tiny%20Steatite%20Seals%20of%20Harappa.pdf",
        "dest": "knowledge_base/primary_pdfs/meadow_kenoyer_2000_harappa_tablets.pdf",
        "license": "Open access via harappa.com",
    },
    {
        "key": "kenoyer_1998_craft_traditions",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Kenoyer1998_Craft%20Traditions%20of%20the%20Indus%20Civilization%20and%20t.pdf",
        "dest": "knowledge_base/primary_pdfs/kenoyer_1998_craft_traditions.pdf",
        "license": "Open access via harappa.com",
    },
    {
        "key": "wright_1991_harappa_production",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Harappa1986-90_06_Wright-Production_0.pdf",
        "dest": "knowledge_base/primary_pdfs/wright_1991_harappa_production.pdf",
        "license": "Open access via harappa.com",
    },
    {
        "key": "ameri_regional_variation_seals",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Ameri-%20Regional%20Variation%20in%20the%20Indus%20with%20front%20matter.pdf",
        "dest": "knowledge_base/primary_pdfs/ameri_regional_variation_seals.pdf",
        "license": "Open access via harappa.com",
    },
    {
        "key": "kenoyer_2020_origin_indus_script",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Kenoyer2020%20Origin%20of%20Indus%20Script.pdf",
        "dest": "knowledge_base/primary_pdfs/kenoyer_2020_origin_indus_script.pdf",
        "license": "Open access via harappa.com",
    },
    {
        "key": "rao_2017_indus_proto_elamite_economics",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/The-Indus-Script.pdf",
        "dest": "knowledge_base/primary_pdfs/rao_2017_indus_proto_elamite_economics.pdf",
        "license": "Archaeopress Open Access / harappa.com",
    },
    {
        "key": "yadav_vahia_indus_sign_design",
        "group": "pdfs",
        "url": "https://www.harappa.com/sites/default/files/pdf/Indus-sign-design.pdf",
        "dest": "knowledge_base/primary_pdfs/yadav_vahia_indus_sign_design.pdf",
        "license": "Scripta Open Access / harappa.com",
    },
    {
        "key": "gadd_1932_ur_seals",
        "group": "pdfs",
        "url": "https://ia600401.us.archive.org/22/items/in.ernet.dli.2015.56520/2015.56520.Seals-Of-Ancient-Indian-Style-Found-At-Ur.pdf",
        "dest": "knowledge_base/primary_pdfs/gadd_1932_ur_seals.pdf",
        "license": "Public domain (Proceedings of the British Academy 1932; Internet Archive)",
    },
    {
        "key": "dahl_2002_proto_elamite",
        "group": "pdfs",
        "url": "https://cdli.earth/articles/cdlb/2002-1",
        "dest": "knowledge_base/primary_pdfs/dahl_2002_proto_elamite_sign_frequencies.pdf",
        "license": "CDLI Open Access (CDLB 2002:1)",
    },
    {
        "key": "desset_2022_se_iran_cisi33",
        "group": "pdfs",
        "url": "https://hdl.handle.net/2268/333796",
        "dest": "knowledge_base/primary_pdfs/phase10/desset_2022_se_iran_cisi33.pdf",
        "license": "ORBi ULiège Open Access (CISI 3.3)",
    },
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_manifest() -> int:
    manifest = ROOT / "SHA256SUMS.txt"
    if not manifest.exists():
        print("SHA256SUMS.txt not found.", file=sys.stderr)
        return 1
    checked = 0
    failed = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel_path = parts[0], parts[1].lstrip("*").strip()
        p = ROOT / rel_path
        if not p.exists():
            continue
        actual = sha256_file(p)
        checked += 1
        if actual.lower() != expected.lower():
            print(f"MISMATCH: {rel_path} expected={expected} actual={actual}", file=sys.stderr)
            failed += 1
    print(f"Verified {checked} present files against SHA256SUMS.txt ({failed} mismatches).")
    return 1 if failed else 0


def download_source(src: dict, dry_run: bool = False) -> bool:
    dest = ROOT / src["dest"]
    print(f"[{src['group']}] {src['key']} -> {src['dest']}")
    if dry_run:
        print(f"  DRY-RUN URL: {src['url']}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        src["url"],
        headers={"User-Agent": "IndusComputationalLab-OpenFetch/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        dest.write_bytes(data)
        if src["dest"].endswith(".pdf") and not data.startswith(b"%PDF-"):
            print(f"  WARN: {src['key']} did not start with %PDF- magic bytes.", file=sys.stderr)
            return False
        if src["dest"].endswith(".zip") and src.get("extract_dir"):
            ext_dir = (ROOT / src["extract_dir"]).resolve()
            ext_dir.mkdir(parents=True, exist_ok=True)
            strip_top = bool(src.get("strip_top_dir", False))
            with zipfile.ZipFile(dest, "r") as zf:
                if not strip_top:
                    zf.extractall(ext_dir)
                else:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        parts = pathlib.PurePosixPath(info.filename).parts
                        rel_parts = parts[1:] if len(parts) > 1 else parts
                        if not rel_parts:
                            continue
                        target = (ext_dir.joinpath(*rel_parts)).resolve()
                        if not target.is_relative_to(ext_dir):
                            raise OSError(f"Unsafe zip entry path: {info.filename}")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                            dst_f.write(src_f.read())
        print(f"  OK ({len(data):,} bytes, sha256={sha256_file(dest)[:12]}...)")
        return True
    except (urllib.error.URLError, zipfile.BadZipFile, OSError) as exc:
        print(f"  FAILED: {exc}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch open upstream corpora and primary PDFs.")
    parser.add_argument("--list", action="store_true", help="List all configured upstream sources.")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without downloading.")
    parser.add_argument(
        "--only",
        choices=["corpora", "comparanda", "pdfs", "all"],
        default="all",
        help="Subset of upstream sources to fetch.",
    )
    parser.add_argument("--verify-sha256", action="store_true", help="Verify present files against SHA256SUMS.txt.")
    args = parser.parse_args()

    if args.list:
        for s in SOURCES:
            print(f"{s['group']:10s} | {s['key']:32s} | {s['url']}")
        print("\nNote: Mahadevan M77 glyph PNGs (IM-417-150, Apache 2.0) can be staged from Kaggle")
        print("      (`storesource/im-417-150`) into external_corpora/m77_pngs/ for visual sheet re-rendering.")
        return 0

    if args.verify_sha256:
        return verify_sha256_manifest()

    selected = [s for s in SOURCES if args.only == "all" or s["group"] == args.only]
    ok_all = True
    for s in selected:
        if not download_source(s, dry_run=args.dry_run):
            ok_all = False
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
