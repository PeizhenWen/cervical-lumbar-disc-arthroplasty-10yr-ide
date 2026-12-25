#!/usr/bin/env python3
"""Fetch clean PubMed records for all pivotal 2/5/7/10-year FDA IDE trial papers + methodology + regulatory references,
plus the remaining 5 exact CT.gov IDE JSONs."""
import json, pathlib, time, xml.etree.ElementTree as ET, requests

RAW_DIR = pathlib.Path(__file__).resolve().parents[2] / "_WORK" / "01_raw_data" / "primary"
OUT_DIR = RAW_DIR / "pubmed_ide"
CTGOV_DIR = RAW_DIR / "ctgov_ide_full"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CTGOV_DIR.mkdir(parents=True, exist_ok=True)

S = requests.Session()
S.headers.update({"User-Agent": "SpineTDA-SystematicAudit/1.0 (mailto:academic@research.org)"})
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# 1. Fetch 5 additional exact CT.gov IDE JSONs
for nct in ["NCT00215306", "NCT03123549", "NCT04520776", "NCT04564885", "NCT05740176", "NCT04982835"]:
    dest = CTGOV_DIR / f"{nct}.json"
    if not dest.exists():
        r = S.get(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=25)
        if r.status_code == 200:
            dest.write_text(json.dumps(r.json(), ensure_ascii=False, indent=2), encoding="utf-8")
            d = r.json()
            ps = d.get("protocolSection", {})
            di = ps.get("designModule", {}).get("designInfo", {})
            enr = ps.get("designModule", {}).get("enrollmentInfo", {}).get("count")
            print(f"[CTGOV OK] {nct} | {di.get('allocation')} | N={enr} | res={d.get('hasResults')} | {ps.get('identificationModule',{}).get('briefTitle','')[:70]}")
        time.sleep(0.15)

# 2. Clean PubMed queries (author[au] syntax without broken quotes)
QUERIES = {
    "mobi_c": '(Mobi-C[tiab]) AND (Radcliff[au] OR Hisey[au] OR Davis[au] OR Jackson[au] OR Kim[au])',
    "prestige_lp": '("Prestige LP"[tiab]) AND (Gornet[au] OR Lanman[au] OR Burkus[au])',
    "prestige_st": '(Prestige[tiab] AND cervical[tiab]) AND (Burkus[au] OR Mummaneni[au])',
    "bryan": '(Bryan[tiab] AND cervical[tiab]) AND (Heller[au] OR Sasso[au] OR Lavelle[au])',
    "prodisc_c": '(ProDisc-C[tiab]) AND (Murrey[au] OR Zigler[au] OR Janssen[au] OR Delamarter[au])',
    "secure_c": '(SECURE-C[tiab]) AND (Vaccaro[au] OR Beutler[au])',
    "pcm": '(PCM[tiab] AND cervical[tiab]) AND (Phillips[au] OR Geisler[au])',
    "discover": '(DISCOVER[tiab] AND cervical[tiab]) AND (Skeppholm[au] OR Coric[au] OR Sundseth[au] OR Sasso[au] OR Rozankovic[au] OR Phillips[au])',
    "m6_c_ide": '(M6-C[tiab]) AND (Phillips[au] OR Lauryssen[au] OR Reyes-Sanchez[au] OR Scott-Young[au] OR Gornet[au])',
    "simplify_ide": '(Simplify[tiab] AND cervical[tiab]) AND (Guyer[au] OR Maislin[au] OR Coric[au] OR Bae[au] OR Scott-Young[au])',
    "charite": '(CHARITE[tiab] OR Charite[tiab]) AND lumbar[tiab] AND (Blumenthal[au] OR Guyer[au] OR Geisler[au])',
    "prodisc_l": '(ProDisc-L[tiab] OR ProDisc[tiab]) AND lumbar[tiab] AND (Zigler[au] OR Delamarter[au])',
    "activl": '(activL[tiab]) AND (Garcia[au] OR Yue[au] OR Radcliff[au])',
    "fda_pma_audit": '("premarket approval"[tiab] AND (Dhruva[au] OR Redberg[au] OR Ross[au] OR Rathi[au] OR Rising[au] OR Kramer[au] OR Kesselheim[au])) OR ("Summary of Safety and Effectiveness"[tiab] AND FDA[tiab])',
    "methods_survival": '(Guyot[au] AND Kaplan-Meier[tiab]) OR (Royston[au] AND "restricted mean survival"[ti]) OR (Uno[au] AND "restricted mean survival"[ti]) OR (Schemper[au] AND "follow-up"[ti]) OR (VanderWeele[au] AND "E-value"[tiab]) OR (von Elm[au] AND STROBE[ti]) OR (Butcher[au] AND CONSORT-Outcomes[tiab]) OR (Hilibrand[au] AND "radiculopathy"[ti] AND adjacent[tiab])',
    "tipping_attrition": '("tipping point"[ti] AND (missing[tiab] OR attrition[tiab] OR survival[tiab] OR randomized[tiab])) OR ("differential loss to follow-up"[tiab] AND randomized[tiab]) OR ("reverse Kaplan-Meier"[tiab])',
    "tda_longterm_reviews": '("cervical disc arthroplasty"[ti] AND ("10-year"[tiab] OR "ten-year"[tiab] OR "7-year"[tiab] OR "reoperation"[ti] OR "adjacent segment"[ti])) AND (Badhiwala[au] OR Findley[au] OR Findlay[au] OR Latka[au] OR Gao[au] OR Hu[au] OR Nunley[au] OR Radcliff[au] OR Zou[au] OR Wang[au])',
}

def esearch(term, retmax=25):
    r = S.get(f"{EUTILS}/esearch.fcgi", params={"db": "pubmed", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"}, timeout=25)
    r.raise_for_status()
    return r.json().get("esearchresult", {}).get("idlist", [])

def efetch(pmids):
    out = []
    for i in range(0, len(pmids), 80):
        b = pmids[i:i+80]
        r = S.get(f"{EUTILS}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(b), "retmode": "xml"}, timeout=40)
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
            doi, pmc = "", ""
            for aid in art.findall(".//ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "doi": doi = (aid.text or "").strip()
                elif aid.attrib.get("IdType") == "pmc": pmc = (aid.text or "").strip()
            authors = []
            for au in art.findall(".//AuthorList/Author"):
                ln, ini, cn = au.findtext("LastName"), au.findtext("Initials"), au.findtext("CollectiveName")
                if ln and ini: authors.append(f"{ln} {ini}")
                elif ln: authors.append(ln)
                elif cn: authors.append(cn)
            abs_parts = []
            for ab in art.findall(".//Abstract/AbstractText"):
                lbl = ab.attrib.get("Label")
                txt = "".join(ab.itertext()).strip()
                abs_parts.append(f"{lbl}: {txt}" if lbl else txt)
            out.append({"pmid": pmid, "pmc": pmc, "doi": doi, "year": yr, "journal": journal, "volume": vol, "issue": iss, "pages": pg, "authors": authors, "title": title, "abstract": "\n".join(abs_parts)})
        time.sleep(0.35)
    return out

all_ids, uniq, seen = {}, [], set()
for tag, q in QUERIES.items():
    ids = esearch(q, retmax=25)
    all_ids[tag] = ids
    for p in ids:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    print(f"[{tag:22s}] -> {len(ids):2d}")
    time.sleep(0.35)

recs = efetch(uniq)
by_p = {r["pmid"]: r for r in recs}
(OUT_DIR / "pubmed_fixed_queries.json").write_text(json.dumps(all_ids, indent=2), encoding="utf-8")
(OUT_DIR / "pubmed_fixed_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved {len(recs)} verified PubMed records.")
for tag in QUERIES:
    print(f"\n=== {tag} ===")
    for p in all_ids[tag][:8]:
        r = by_p.get(p)
        if r:
            au0 = r["authors"][0] if r["authors"] else ""
            print(f"  {p:8s} ({r['year']}) {r['pmc']:10s} | {au0:15s} | {r['journal']:22s} | {r['title'][:92]}")
