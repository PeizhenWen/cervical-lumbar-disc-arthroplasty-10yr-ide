#!/usr/bin/env python3
"""
Targeted PubMed fetch for every pivotal 2/5/7/10-year FDA IDE trial publication across
all 15 MJO artificial discs + regulatory/SSED/MAUDE + survival/RMST/IPD/tipping-point methodology.
"""
import json, pathlib, time, xml.etree.ElementTree as ET, requests

OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "_WORK" / "01_raw_data" / "primary" / "pubmed_ide"
OUT_DIR.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.headers.update({"User-Agent": "SpineTDA-SystematicAudit/1.0 (mailto:academic@research.org)"})
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

QUERIES = {
    "mobi_c_all": '("Mobi-C"[Title/Abstract]) AND ("Radcliff"[Author] OR "Hisey"[Author] OR "Davis"[Author] OR "Jackson"[Author] OR "Kim"[Author])',
    "prestige_lp_all": '("Prestige LP"[Title/Abstract]) AND ("Gornet"[Author] OR "Lanman"[Author] OR "Burkus"[Author])',
    "prestige_st_7yr": '("Burkus"[Author] AND "Prestige"[Title/Abstract] AND ("seven-year"[Title/Abstract] OR "7-year"[Title/Abstract] OR "five-year"[Title/Abstract] OR "5-year"[Title/Abstract])) OR ("Mummaneni"[Author] AND "Prestige"[Title/Abstract] AND "cervical"[Title/Abstract])',
    "bryan_all": '("Heller"[Author] AND "Bryan"[Title/Abstract]) OR ("Sasso"[Author] AND "Bryan"[Title/Abstract] AND "48-month"[Title/Abstract]) OR ("Lavelle"[Author] AND "Bryan"[Title/Abstract] AND "10-year"[Title/Abstract])',
    "prodisc_c_all": '("Murrey"[Author] AND "ProDisc-C"[Title/Abstract]) OR ("Zigler"[Author] AND "ProDisc-C"[Title/Abstract]) OR ("Janssen"[Author] AND "ProDisc-C"[Title/Abstract]) OR ("Delamarter"[Author] AND "ProDisc-C"[Title/Abstract])',
    "secure_c_all": '("Vaccaro"[Author] AND "SECURE-C"[Title/Abstract]) OR ("SECURE-C"[Title/Abstract] AND ("7-year"[Title/Abstract] OR "seven-year"[Title/Abstract] OR "five-year"[Title/Abstract] OR "24-month"[Title/Abstract]))',
    "pcm_all": '("Phillips"[Author] AND "PCM"[Title/Abstract] AND "cervical"[Title/Abstract])',
    "discover_all": '("DISCOVER"[Title/Abstract] AND "cervical"[Title/Abstract] AND ("Skeppholm"[Author] OR "Coric"[Author] OR "Sasso"[Author] OR "Sundseth"[Author] OR "Rožanković"[Author] OR "Rozankovic"[Author] OR "IDE"[Title/Abstract]))',
    "m6_c_all": '("M6-C"[Title/Abstract]) AND ("Phillips"[Author] OR "Gornet"[Author] OR "osteolysis"[Title/Abstract] OR "periprosthetic"[Title/Abstract] OR "failure"[Title/Abstract] OR "explant"[Title/Abstract] OR "FDA"[Title/Abstract])',
    "simplify_all": '("Simplify"[Title/Abstract] AND "cervical"[Title/Abstract] AND ("Guyer"[Author] OR "Maislin"[Author] OR "Coric"[Author] OR "arthroplasty"[Title/Abstract]))',
    "charite_all": '("Blumenthal"[Author] AND "CHARITE"[Title/Abstract]) OR ("Guyer"[Author] AND "CHARITE"[Title/Abstract] AND ("five-year"[Title/Abstract] OR "5-year"[Title/Abstract]))',
    "prodisc_l_all": '("Zigler"[Author] AND "ProDisc"[Title/Abstract] AND "lumbar"[Title/Abstract]) OR ("Delamarter"[Author] AND "ProDisc"[Title/Abstract] AND "lumbar"[Title/Abstract])',
    "activl_all": '("Garcia"[Author] AND "activL"[Title/Abstract]) OR ("Yue"[Author] AND "activL"[Title/Abstract]) OR ("Radcliff"[Author] AND "activL"[Title/Abstract]) OR ("Radcliff"[Author] AND "7-year"[Title/Abstract] AND "lumbar"[Title/Abstract])',
    "synergy_baguera_prodisc_sk": '("Synergy"[Title/Abstract] AND "cervical"[Title/Abstract] AND "disc"[Title/Abstract]) OR ("Baguera"[Title/Abstract] AND "cervical"[Title/Abstract]) OR ("ProDisc-C Vivo"[Title/Abstract] OR "ProDisc-C SK"[Title/Abstract])',
    "fda_pma_ssed_discrepancy": '("premarket approval"[Title/Abstract] AND ("Dhruva"[Author] OR "Redberg"[Author] OR "Ross"[Author] OR "Rathi"[Author] OR "Rising"[Author] OR "Kramer"[Author] OR "Kesselheim"[Author])) OR ("Summary of Safety and Effectiveness"[Title/Abstract] AND ("publication"[Title/Abstract] OR "discrepancy"[Title/Abstract] OR "FDA"[Title/Abstract]))',
    "maude_disc_arthroplasty": '("MAUDE"[Title/Abstract] AND ("disc arthroplasty"[Title/Abstract] OR "disc replacement"[Title/Abstract] OR "artificial disc"[Title/Abstract] OR "cervical disc"[Title/Abstract]))',
    "adjacent_segment_meta": '("cervical disc arthroplasty"[Title] AND ("adjacent segment"[Title] OR "reoperation"[Title] OR "long-term"[Title] OR "10-year"[Title] OR "7-year"[Title])) AND ("meta-analysis"[Publication Type] OR "systematic review"[Title])',
    "methods_stats": '("Guyot"[Author] AND "Kaplan-Meier"[Title/Abstract]) OR ("Royston"[Author] AND "restricted mean survival time"[Title]) OR ("Uno"[Author] AND "restricted mean survival"[Title]) OR ("Stewart"[Author] AND "PRISMA-IPD"[Title/Abstract]) OR ("VanderWeele"[Author] AND "E-value"[Title/Abstract]) OR ("Schemper"[Author] AND "follow-up"[Title/Abstract]) OR ("tipping point"[Title] AND ("survival"[Title/Abstract] OR "attrition"[Title/Abstract] OR "missing"[Title/Abstract]) AND ("Yan"[Author] OR "Ouyang"[Author] OR "Atkinson"[Author] OR "Lipkovich"[Author] OR "Zhao"[Author]))',
    "reporting_guidelines": '("PRISMA-IPD"[Title]) OR ("STROBE"[Title] AND "von Elm"[Author]) OR ("CONSORT"[Title] AND "Outcomes"[Title] AND "Butcher"[Author]) OR ("Hilibrand"[Author] AND "radiculopathy"[Title] AND "adjacent"[Title/Abstract]) OR ("Shifflett"[Author] OR "Ghobrial"[Author] OR "Badhiwala"[Author] AND "cervical disc arthroplasty"[Title/Abstract])',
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

def main():
    all_ids, uniq, seen = {}, [], set()
    for tag, q in QUERIES.items():
        ids = esearch(q, retmax=25)
        all_ids[tag] = ids
        for p in ids:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        print(f"[{tag:28s}] -> {len(ids):2d}")
        time.sleep(0.35)
    recs = efetch(uniq)
    by_p = {r["pmid"]: r for r in recs}
    (OUT_DIR / "pubmed_targeted_queries.json").write_text(json.dumps(all_ids, indent=2), encoding="utf-8")
    (OUT_DIR / "pubmed_targeted_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(recs)} targeted PubMed records.")
    for tag in QUERIES:
        print(f"\n=== {tag} ===")
        for p in all_ids[tag][:8]:
            r = by_p.get(p)
            if r:
                au0 = r["authors"][0] if r["authors"] else ""
                print(f"  {p:8s} ({r['year']}) {r['pmc']:10s} | {au0:16s} | {r['journal']:22s} | {r['title'][:90]}")

if __name__ == "__main__":
    main()
