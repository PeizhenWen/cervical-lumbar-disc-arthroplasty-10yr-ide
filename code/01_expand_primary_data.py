#!/usr/bin/env python3
"""
Step 1: Expand and freeze 100% real public primary & validation datasets for Article 28 (O07).
- Downloads remaining 6 original FDA PMA SSED PDFs (completing 15/15 FDA-approved MJO discs)
  plus 4 Panel-Track indication-expansion SSED PDFs and available PAS 7-10 yr FDA Labeling PDFs.
- Downloads 100% full census of all openFDA MAUDE MJO reports (year-windowed to avoid skip caps).
- Downloads expanded ClinicalTrials.gov v2 records (with full results modules) for all 15+ MJO IDE trials.
- Updates SHA-256 manifests cleanly.
"""
import gzip
import hashlib
import json
import pathlib
import time
import requests
import pandas as pd

ARTICLE_ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_ROOT / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
SSED_DIR = PRI_DIR / "ssed_pdfs"
PAS_DIR = PRI_DIR / "pas_labeling_pdfs"
CTGOV_DIR = PRI_DIR / "ctgov_ide_full"
RES_DIR = ARTICLE_ROOT / "_WORK" / "03_results"

for d in [SSED_DIR, PAS_DIR, CTGOV_DIR, VAL_DIR, RES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) SpineTDA-Audit/2.0"})


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_pdf(url: str, dest: pathlib.Path, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        with open(dest, "rb") as f:
            if f.read(4) == b"%PDF":
                print(f"  [CACHED] {dest.name} ({dest.stat().st_size:,} B)")
                return True
    for attempt in range(3):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                dest.write_bytes(r.content)
                print(f"  [OK] {dest.name} ({len(r.content):,} B)")
                return True
            elif r.status_code == 404:
                return False
        except Exception as e:
            print(f"  [RETRY {attempt+1}] {dest.name}: {e}")
        time.sleep(1.5 * (attempt + 1))
    return False


def download_all_sseds():
    print("\n=== 1. DOWNLOADING ALL 15 ORIGINAL + 4 PANEL-TRACK FDA MJO SSED PDFs ===")
    targets = [
        # Remaining 6 original SSEDs (9 already cached in ssed_pdfs/)
        ("P090029b.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf9/P090029b.pdf"),
        ("P100003b.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf10/P100003b.pdf"),
        ("P100012b.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf10/P100012b.pdf"),
        ("P110002b.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf11/P110002b.pdf"),
        ("P250028b.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf25/P250028b.pdf"),
        ("P250042b.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf25/P250042b.pdf"),
        # 4 Panel-Track Indication-Expansion SSEDs
        ("P050010S020B.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf5/P050010S020B.pdf"),
        ("P070001S025B.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf7/P070001S025B.pdf"),
        ("P090029S003B.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf9/P090029S003B.pdf"),
        ("P200022S003B.pdf", "https://www.accessdata.fda.gov/cdrh_docs/pdf20/P200022S003B.pdf"),
    ]
    for fname, url in targets:
        ok = download_pdf(url, SSED_DIR / fname)
        if not ok and fname.endswith("B.pdf"):
            alt = url[:-5] + "b.pdf"
            ok = download_pdf(alt, SSED_DIR / fname)
        if not ok:
            print(f"  [MISS] {fname}")
        time.sleep(0.2)

    # Probe PAS 7-10 year Labeling PDFs (C.pdf / c.pdf) for long-term official FDA data
    print("\n=== 2. PROBING OFFICIAL FDA PAS LONG-TERM LABELING PDFs ===")
    pas_supps = [
        ("P050010", "S013", "pdf5"),   # ProDisc-L PAS
        ("P060018", "S004", "pdf6"),   # Prestige ST 7-yr PAS
        ("P060023", "S008", "pdf6"),   # Bryan 10-yr PAS
        ("P070001", "S017", "pdf7"),   # ProDisc-C 7-yr labeling
        ("P090029", "S011", "pdf9"),   # Prestige LP 1-lvl 7-yr PAS
        ("P090029", "S013", "pdf9"),   # Prestige LP 2-lvl 7-yr PAS
        ("P090029", "S018", "pdf9"),   # Prestige LP 10-yr PAS
        ("P100003", "S008", "pdf10"),  # SECURE-C 7-yr PAS
        ("P100012", "S008", "pdf10"),  # PCM 7-yr PAS
        ("P110002", "S010", "pdf11"),  # Mobi-C 1-lvl 5-yr PAS
        ("P110002", "S020", "pdf11"),  # Mobi-C 1-lvl 7-yr labeling
        ("P110009", "S010", "pdf11"),  # Mobi-C 2-lvl 5-yr PAS
        ("P110009", "S020", "pdf11"),  # Mobi-C 2-lvl 7-yr labeling
        ("P120024", "S009", "pdf12"),  # activL 7-yr PAS
        ("P200022", "S013", "pdf20"),  # Simplify PAS
        ("P200022", "S014", "pdf20"),  # Simplify PAS
    ]
    for pma, sn, folder in pas_supps:
        got = False
        for suf in ["C.pdf", "c.pdf", "D.pdf", "d.pdf"]:
            u = f"https://www.accessdata.fda.gov/cdrh_docs/{folder}/{pma}{sn}{suf}"
            if download_pdf(u, PAS_DIR / f"{pma}{sn}{suf}", timeout=30):
                got = True
                break
        if not got:
            print(f"  [NO LABEL PDF] {pma}{sn}")
        time.sleep(0.15)


def fetch_json_retry(url: str, timeout: int = 35, retries: int = 4):
    for i in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.5 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(2.0 * (i + 1))
    return None


def download_full_maude_mjo():
    print("\n=== 3. DOWNLOADING 100% FULL CENSUS OF OPENFDA MAUDE MJO REPORTS ===")
    out_gz = VAL_DIR / "maude_mjo_full_census.json.gz"
    if out_gz.exists() and out_gz.stat().st_size > 1_000_000:
        print(f"  [CACHED] {out_gz.name} ({out_gz.stat().st_size:,} B)")
        return

    ep = "https://api.fda.gov/device/event.json"
    # Check total live count first
    meta = fetch_json_retry(f"{ep}?search=device.device_report_product_code:MJO&limit=1")
    live_total = meta["meta"]["results"]["total"]
    last_updated = meta["meta"]["last_updated"]
    print(f"  Live openFDA MAUDE MJO total = {live_total:,} (last_updated={last_updated})")

    all_recs = []
    seen_keys = set()

    # Slice by year of date_received from 1995 to 2027 (plus missing date_received if any)
    for yr in range(1995, 2028):
        q = f"device.device_report_product_code:MJO+AND+date_received:[{yr}0101+TO+{yr}1231]"
        first = fetch_json_retry(f"{ep}?search={q}&limit=1")
        if not first:
            continue
        yr_tot = first["meta"]["results"]["total"]
        if yr_tot == 0:
            continue
        yr_recs = []
        skip = 0
        while skip < yr_tot:
            lim = min(1000, yr_tot - skip)
            d = fetch_json_retry(f"{ep}?search={q}&limit={lim}&skip={skip}")
            if not d or not d.get("results"):
                break
            batch = d["results"]
            yr_recs.extend(batch)
            skip += len(batch)
            if len(batch) < lim:
                break
            time.sleep(0.25)
        added = 0
        for rec in yr_recs:
            rk = rec.get("mdr_report_key") or rec.get("report_number")
            if rk not in seen_keys:
                seen_keys.add(rk)
                all_recs.append(rec)
                added += 1
        print(f"  Year {yr}: api_total={yr_tot:4d}, downloaded={len(yr_recs):4d}, unique_added={added:4d}")
        time.sleep(0.15)

    print(f"  TOTAL UNIQUE MJO MAUDE DOWNLOADED = {len(all_recs):,} / live_total = {live_total:,}")
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump({"meta": {"live_total": live_total, "last_updated": last_updated, "downloaded_unique": len(all_recs)}, "results": all_recs}, f, ensure_ascii=False)

    # Save updated summary counts
    counts = {
        "MAUDE_MJO_total": live_total,
        "MAUDE_MJO_downloaded_unique": len(all_recs),
        "MAUDE_MJO_last_updated": last_updated,
        "MAUDE_MJO_injury": fetch_json_retry(f"{ep}?search=device.device_report_product_code:MJO+AND+event_type:Injury&limit=1")["meta"]["results"]["total"],
        "MAUDE_MJO_malfunction": fetch_json_retry(f"{ep}?search=device.device_report_product_code:MJO+AND+event_type:Malfunction&limit=1")["meta"]["results"]["total"],
        "MAUDE_MJO_death": fetch_json_retry(f"{ep}?search=device.device_report_product_code:MJO+AND+event_type:Death&limit=1")["meta"]["results"]["total"],
    }
    (VAL_DIR / "maude_mjo_full_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")


def download_ctgov_expanded():
    print("\n=== 4. DOWNLOADING FULL CT.GOV V2 JSON FOR ALL PIVOTAL MJO IDE TRIALS ===")
    # Use the adjudicated trial IDs for future downloads. The archived screening export is immutable.
    # The remaining records (including CHARITÉ) are collected by 02c. NORCAT used published results.
    known_ncts = [
        # Concurrent randomized TDA vs Fusion (Cervical 1-lvl, 2-lvl, Lumbar)
        ("NCT00389597", "Mobi-C_1L_and_2L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00642876", "Prestige_ST_1L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00432159", "DISCOVER_1L_and_2L", "Sensitivity_Unapproved_or_Blinded_RCT"),
        ("NCT00578812", "PCM_1L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00437190", "Bryan_1L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00637156", "Prestige_LP_2L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00882661", "SECURE-C_1L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00291018", "ProDisc-C_1L", "Concurrent_RCT_TDA_vs_Fusion"),
        ("NCT00295009", "ProDisc-L_1L_and_2L", "Concurrent_RCT_TDA_vs_Fusion"),
        # Head-to-head TDA vs TDA
        ("NCT00589797", "activL_vs_ProDiscL_Charite", "HeadToHead_RCT_TDA_vs_TDA"),
        ("NCT04012996", "ProDisc-C_Vivo_SK_2L_vs_MobiC", "HeadToHead_RCT_TDA_vs_TDA"),
        ("NCT04520776", "BAGUERA-C_1L", "HeadToHead_RCT_TDA_vs_TDA"),
        ("NCT04564885", "BAGUERA-C_2L", "HeadToHead_RCT_TDA_vs_TDA"),
        # Non-randomized historical-control IDE PMAs
        ("NCT00667459", "Prestige_LP_1L", "NonRandomized_HistoricalControl_Audit"),
        ("NCT01609374", "M6-C_1L", "NonRandomized_HistoricalControl_Audit"),
        ("NCT02667067", "Simplify_1L", "NonRandomized_HistoricalControl_Audit"),
        ("NCT03123549", "Simplify_2L", "NonRandomized_HistoricalControl_Audit"),
        ("NCT04469231", "Synergy_Disc_1L", "NonRandomized_HistoricalControl_Audit"),
    ]
    rows = []
    for nct, label, role in known_ncts:
        d = fetch_json_retry(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=25)
        if not d:
            print(f"  [MISS] {nct} ({label})")
            continue
        (CTGOV_DIR / f"{nct}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        ps = d.get("protocolSection", {})
        di = ps.get("designModule", {}).get("designInfo", {})
        enr = ps.get("designModule", {}).get("enrollmentInfo", {})
        rows.append({
            "nct_id": nct,
            "label": label,
            "pre_assigned_stratum": role,
            "allocation": di.get("allocation"),
            "intervention_model": di.get("interventionModel"),
            "enrollment": enr.get("count"),
            "status": ps.get("statusModule", {}).get("overallStatus"),
            "start_date": ps.get("statusModule", {}).get("startDateStruct", {}).get("date"),
            "completion_date": ps.get("statusModule", {}).get("completionDateStruct", {}).get("date"),
            "has_results": bool(d.get("hasResults")),
            "sponsor": ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name"),
            "brief_title": ps.get("identificationModule", {}).get("briefTitle"),
        })
        print(f"  [OK] {nct} ({label:28s}) | {str(di.get('allocation')):16s} | N={str(enr.get('count')):5s} | results={bool(d.get('hasResults'))}")
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    df.to_csv(PRI_DIR / "ctgov_all_pivotal_ide_trials_expanded.csv", index=False)


def rebuild_sha256_manifest():
    print("\n=== 5. REBUILDING COMPLETE RAW DATA SHA-256 MANIFEST ===")
    files = []
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt", ".DS_Store"):
            rel = str(p.relative_to(RAW_DIR))
            files.append({
                "file": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    out = {
        "article": ARTICLE_ROOT.name,
        "total_files": len(files),
        "total_bytes": sum(x["bytes"] for x in files),
        "total_mb": round(sum(x["bytes"] for x in files) / (1024 * 1024), 3),
        "files": files,
    }
    (RES_DIR / "raw_data_sha256.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(RAW_DIR / "SHA256SUMS.txt", "w", encoding="utf-8") as f:
        for x in files:
            f.write(f"{x['sha256']}  {x['file']}\n")
    print(f"  Manifest frozen: {len(files)} files, {out['total_mb']:.2f} MB")


if __name__ == "__main__":
    download_all_sseds()
    download_full_maude_mjo()
    download_ctgov_expanded()
    rebuild_sha256_manifest()
    print("\n=== ALL EXPANDED REAL DATA DOWNLOADS COMPLETE ===")
