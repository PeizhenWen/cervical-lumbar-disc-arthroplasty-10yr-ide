#!/usr/bin/env python3
"""
Step 2: Query PubMed E-utilities & PMC OA for all published 2/5/7/10-year FDA IDE pivotal trials
of FDA-approved MJO cervical and lumbar total disc arthroplasty prostheses, plus key methodology
and post-market safety references. Saves verified raw XML/JSON to _WORK/01_raw_data/primary/pubmed_ide/.
"""
import json
import pathlib
import time
import xml.etree.ElementTree as ET
import requests

ARTICLE_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ARTICLE_ROOT / "_WORK" / "01_raw_data" / "primary" / "pubmed_ide"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SpineTDA-SystematicAudit/1.0 (mailto:academic@research.org)"})

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def esearch(term: str, retmax: int = 40):
    r = SESSION.get(
        f"{EUTILS}/esearch.fcgi",
        params={"db": "pubmed", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"},
        timeout=25,
    )
    r.raise_for_status()
    return r.json().get("esearchresult", {}).get("idlist", [])


def efetch_abstracts(pmids: list[str]) -> list[dict]:
    records = []
    for i in range(0, len(pmids), 80):
        batch = pmids[i : i + 80]
        r = SESSION.get(
            f"{EUTILS}/efetch.fcgi",
            params={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
            timeout=40,
        )
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for art in root.findall(".//PubmedArticle"):
            pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
            title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
            journal = (art.findtext(".//Journal/ISOAbbreviation") or art.findtext(".//Journal/Title") or "").strip()
            yr = (art.findtext(".//JournalIssue/PubDate/Year") or art.findtext(".//JournalIssue/PubDate/MedlineDate") or "").strip()
            vol = (art.findtext(".//JournalIssue/Volume") or "").strip()
            iss = (art.findtext(".//JournalIssue/Issue") or "").strip()
            pg = (art.findtext(".//Pagination/MedlinePgn") or "").strip()
            doi = ""
            pmc = ""
            for aid in art.findall(".//ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "doi":
                    doi = (aid.text or "").strip()
                elif aid.attrib.get("IdType") == "pmc":
                    pmc = (aid.text or "").strip()
            authors = []
            for au in art.findall(".//AuthorList/Author"):
                ln = au.findtext("LastName")
                ini = au.findtext("Initials")
                cn = au.findtext("CollectiveName")
                if ln and ini:
                    authors.append(f"{ln} {ini}")
                elif ln:
                    authors.append(ln)
                elif cn:
                    authors.append(cn)
            abs_parts = []
            for ab in art.findall(".//Abstract/AbstractText"):
                lbl = ab.attrib.get("Label")
                txt = "".join(ab.itertext()).strip()
                abs_parts.append(f"{lbl}: {txt}" if lbl else txt)
            records.append({
                "pmid": pmid,
                "pmc": pmc,
                "doi": doi,
                "year": yr,
                "journal": journal,
                "volume": vol,
                "issue": iss,
                "pages": pg,
                "authors": authors,
                "title": title,
                "abstract": "\n".join(abs_parts),
            })
        time.sleep(0.4)
    return records


QUERIES = {
    # Pivotal FDA IDE 2/5/7/10-year trials
    "prestige_st": '(("Prestige"[Title/Abstract] AND "cervical"[Title/Abstract]) AND ("7-year"[Title/Abstract] OR "seven-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract]) AND ("arthroplasty"[Title/Abstract] OR "disc"[Title/Abstract]) AND ("ACDF"[Title/Abstract] OR "fusion"[Title/Abstract]))',
    "bryan": '(("Bryan"[Title/Abstract] AND "cervical"[Title/Abstract]) AND ("10-year"[Title/Abstract] OR "ten-year"[Title/Abstract] OR "7-year"[Title/Abstract] OR "48-month"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract]) AND ("IDE"[Title/Abstract] OR "Sasso"[Author] OR "Lavelle"[Author] OR "Heller"[Author]))',
    "prodisc_c": '(("ProDisc-C"[Title/Abstract] OR "ProDisc C"[Title/Abstract]) AND ("7-year"[Title/Abstract] OR "10-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "2-year"[Title/Abstract] OR "24-month"[Title/Abstract]) AND ("Janssen"[Author] OR "Murrey"[Author] OR "Zigler"[Author] OR "Delamarter"[Author] OR "ACDF"[Title/Abstract]))',
    "mobi_c": '(("Mobi-C"[Title/Abstract]) AND ("7-year"[Title/Abstract] OR "10-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract]) AND ("Radcliff"[Author] OR "Davis"[Author] OR "Hisey"[Author] OR "Kim"[Author]))',
    "prestige_lp": '(("Prestige LP"[Title/Abstract]) AND ("7-year"[Title/Abstract] OR "10-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract]) AND ("Gornet"[Author] OR "Lanman"[Author] OR "Burkus"[Author]))',
    "secure_c": '(("SECURE-C"[Title/Abstract]) AND ("7-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract] OR "Vaccaro"[Author]))',
    "pcm": '(("PCM"[Title/Abstract] AND "cervical"[Title/Abstract] AND "disc"[Title/Abstract]) AND ("5-year"[Title/Abstract] OR "7-year"[Title/Abstract] OR "2-year"[Title/Abstract] OR "Phillips"[Author]))',
    "discover": '(("DISCOVER"[Title/Abstract] AND "cervical"[Title/Abstract] AND ("arthroplasty"[Title/Abstract] OR "disc"[Title/Abstract])) AND ("ACDF"[Title/Abstract] OR "fusion"[Title/Abstract]) AND ("randomized"[Title/Abstract] OR "IDE"[Title/Abstract]))',
    "m6_c": '(("M6-C"[Title/Abstract]) AND ("cervical"[Title/Abstract]) AND ("IDE"[Title/Abstract] OR "5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "2-year"[Title/Abstract] OR "osteolysis"[Title/Abstract] OR "explant"[Title/Abstract] OR "Phillips"[Author] OR "Scott-Young"[Author]))',
    "simplify": '(("Simplify"[Title/Abstract] AND "cervical"[Title/Abstract] AND "disc"[Title/Abstract]) AND ("2-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "60-month"[Title/Abstract] OR "Guyer"[Author] OR "Maislin"[Author]))',
    "prodisc_c_vivo_sk_synergy_baguera": '(("ProDisc-C Vivo"[Title/Abstract] OR "ProDisc-C SK"[Title/Abstract] OR "Synergy Disc"[Title/Abstract] OR "Baguera"[Title/Abstract]) AND "cervical"[Title/Abstract])',
    "charite": '(("CHARITE"[Title/Abstract] OR "Charité"[Title/Abstract]) AND "lumbar"[Title/Abstract] AND ("5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract] OR "Blumenthal"[Author] OR "Guyer"[Author]))',
    "prodisc_l": '(("ProDisc-L"[Title/Abstract] OR "ProDisc II"[Title/Abstract]) AND "lumbar"[Title/Abstract] AND ("5-year"[Title/Abstract] OR "24-month"[Title/Abstract] OR "two-year"[Title/Abstract] OR "two-level"[Title/Abstract] OR "Zigler"[Author] OR "Delamarter"[Author]))',
    "activl": '(("activL"[Title/Abstract] OR "activ L"[Title/Abstract]) AND "lumbar"[Title/Abstract] AND ("7-year"[Title/Abstract] OR "5-year"[Title/Abstract] OR "2-year"[Title/Abstract] OR "Garcia"[Author] OR "Yue"[Author] OR "Radcliff"[Author]))',
    # FDA SSED discrepancy, MAUDE MJO, osteolysis, methodology (RMST, tipping point, PRISMA-IPD, Guyot, E-value, NPH)
    "fda_ssed_audit_and_maude": '(("Summary of Safety and Effectiveness Data"[Title/Abstract] OR "SSED"[Title/Abstract]) AND ("FDA"[Title/Abstract] OR "PMA"[Title/Abstract]) AND ("spine"[Title/Abstract] OR "orthopaedic"[Title/Abstract] OR "orthopedic"[Title/Abstract] OR "device"[Title/Abstract] OR "trial"[Title/Abstract]))',
    "tda_maude_osteolysis": '(("artificial disc"[Title/Abstract] OR "disc arthroplasty"[Title/Abstract]) AND ("MAUDE"[Title/Abstract] OR "osteolysis"[Title/Abstract] OR "heterotopic ossification"[Title/Abstract] OR "wear"[Title/Abstract] OR "reoperation"[Title/Abstract]) AND ("cervical"[Title/Abstract] OR "lumbar"[Title/Abstract]))',
    "methods_survival_ipd": '("restricted mean survival time"[Title] AND ("Royston"[Author] OR "Uno"[Author] OR "Tian"[Author])) OR ("PRISMA-IPD"[Title/Abstract] AND "Stewart"[Author]) OR ("reconstruct"[Title] AND "Kaplan-Meier"[Title] AND "Guyot"[Author]) OR ("tipping point"[Title] AND "missing"[Title/Abstract] AND "survival"[Title/Abstract]) OR ("non-proportional hazards"[Title] AND ("Royston"[Author] OR "Parmar"[Author] OR "Uno"[Author]))',
    "methods_regulatory_bias": '("premarket approval"[Title/Abstract] AND "publication"[Title/Abstract] AND "FDA"[Title/Abstract] AND ("Dhruva"[Author] OR "Redberg"[Author] OR "Ross"[Author] OR "Kramer"[Author] OR "Kesselheim"[Author])) OR ("sensitivity analysis"[Title] AND "E-value"[Title] AND "VanderWeele"[Author])',
}

def main():
    all_ids = {}
    unique_pmids = []
    seen = set()
    for tag, q in QUERIES.items():
        ids = esearch(q, retmax=30)
        all_ids[tag] = ids
        for p in ids:
            if p not in seen:
                seen.add(p)
                unique_pmids.append(p)
        print(f"  [{tag:34s}] -> {len(ids):2d} hits")
        time.sleep(0.35)

    print(f"\nFetching metadata & abstracts for {len(unique_pmids)} unique PMIDs...")
    recs = efetch_abstracts(unique_pmids)
    by_pmid = {r["pmid"]: r for r in recs}

    (OUT_DIR / "pubmed_ide_queries.json").write_text(json.dumps(all_ids, indent=2), encoding="utf-8")
    (OUT_DIR / "pubmed_ide_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print quick index of pivotal trials
    print(f"Saved {len(recs)} PubMed records ({sum(1 for r in recs if r['pmc'])} with PMCID).")
    for tag in ["prestige_st","bryan","prodisc_c","mobi_c","prestige_lp","secure_c","pcm","discover","m6_c","simplify","charite","prodisc_l","activl","prodisc_c_vivo_sk_synergy_baguera"]:
        print(f"\n--- {tag} ---")
        for p in all_ids[tag][:8]:
            r = by_pmid.get(p)
            if r:
                au0 = r["authors"][0] if r["authors"] else ""
                print(f"  PMID {p:8s} ({r['year']}) {r['pmc']:10s} | {au0:16s} | {r['journal']:20s} | {r['title'][:95]}")

if __name__ == "__main__":
    main()
