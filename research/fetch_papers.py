"""
Build the research knowledge base from open-access literature (Europe PMC REST API).

For each topic query: take the most-cited open-access papers, save metadata to
research/index.json, full text (from JATS XML) to research/papers/<PMCID>.txt and
the PDF to research/papers/<PMCID>.pdf when Europe PMC can render one.
Downloaded files are data only; nothing in research/papers is ever executed.

Usage: python -I research/fetch_papers.py [--per-topic 5]
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"
API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
UA = {"User-Agent": "research-kb-builder/1.0"}

# Terms are matched in title or abstract only (full-text matching pulls in unrelated famous papers).
TOPICS = {
    "phq9_item9": '"PHQ-9" AND suicid* AND ("item 9" OR "ninth item")',
    "cssrs_validity": '"Columbia Suicide Severity Rating Scale"',
    "asq_screening": '"Ask Suicide-Screening Questions"',
    "adaptive_testing": '("computerized adaptive" OR "item response theory") AND suicid*',
    "phq_gad_accuracy": '("PHQ-2" OR "GAD-2" OR "PHQ-9" OR "GAD-7") AND ("diagnostic accuracy" OR "individual participant data")',
    "safety_planning": '"safety planning" AND suicid*',
    "interpersonal_theory": '"interpersonal theory of suicide"',
    "three_step_theory": '"three-step theory" AND suicid*',
    "ml_prediction": '"machine learning" AND suicid* AND prediction',
    "risk_factor_meta": 'suicid* AND "risk factors" AND "meta-analysis"',
    "asking_iatrogenic": 'suicid* AND (iatrogenic OR "asking about suicide")',
    "nlp_language": '("natural language processing" OR "language model" OR "deep learning") AND suicid*',
    "brief_contact": '("caring contacts" OR "brief contact") AND suicid*',
    "digital_intervention": '(smartphone OR app OR "internet-based" OR digital) AND "suicidal ideation" AND (randomized OR randomised)',
    "protective_factors": '("reasons for living" OR "protective factors") AND "suicidal ideation"',
    "ema_fluctuation": '"ecological momentary assessment" AND "suicidal ideation"',
    "hopelessness": '"hopelessness" AND suicid* AND ("meta-analysis" OR prospective)',
    "safe_messaging": '("safe messaging" OR "Papageno") AND suicid*',
    "india_context": 'suicid* AND India AND (prevalence OR "risk factors" OR screening)',
}


def fielded(terms: str) -> str:
    return f"(TITLE:({terms}) OR ABSTRACT:({terms}))"


def get(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https host
        return r.read()


def search(query: str, n: int) -> list[dict]:
    q = f"{fielded(query)} AND OPEN_ACCESS:y AND HAS_FT:y AND PUB_YEAR:[2005 TO 2026]"
    params = urllib.parse.urlencode({"query": q, "format": "json", "resultType": "core",
                                     "pageSize": n, "sort": "CITED desc"})
    data = json.loads(get(f"{API}/search?{params}"))
    return data.get("resultList", {}).get("result", [])


def xml_to_text(raw: bytes) -> str:
    root = ET.fromstring(raw)
    parts = []
    for node in root.iter():
        tag = node.tag.split("}")[-1]
        if tag in ("title", "p", "td", "th", "caption", "disp-formula", "label") and node is not None:
            text = " ".join("".join(node.itertext()).split())
            if text:
                parts.append(("\n## " + text) if tag == "title" else text)
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-topic", type=int, default=5)
    args = ap.parse_args()
    PAPERS.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    log = ROOT / "fetch-run.log"
    for topic, query in TOPICS.items():
        try:
            hits = search(query, args.per_topic)
        except Exception as exc:
            print(f"[{topic}] search failed: {exc}")
            continue
        for h in hits:
            pmcid = h.get("pmcid")
            if not pmcid or not re.fullmatch(r"PMC\d+", pmcid):
                continue
            entry = index.setdefault(pmcid, {
                "pmcid": pmcid, "title": h.get("title", ""), "year": h.get("pubYear", ""),
                "journal": h.get("journalInfo", {}).get("journal", {}).get("title", ""),
                "doi": h.get("doi", ""), "cited_by": h.get("citedByCount", 0),
                "authors": h.get("authorString", "")[:200], "abstract": h.get("abstractText", ""),
                "topics": [], "text": False,
            })
            entry["topics"].append(topic)
            txt = PAPERS / f"{pmcid}.txt"
            if not txt.exists():
                try:
                    txt.write_text(xml_to_text(get(f"{API}/{pmcid}/fullTextXML")), encoding="utf-8")
                except Exception as exc:
                    print(f"[{topic}] {pmcid} text failed: {type(exc).__name__}")
            # ponytail: no PDF download (Europe PMC render returns HTML to scripts); the page link is enough to read it
            entry["text"], entry["url"] = txt.exists(), f"https://europepmc.org/article/PMC/{pmcid}"
            time.sleep(0.4)  # polite rate
        print(f"[{topic}] {len(hits)} hits")
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"{topic}: {len(hits)} hits\n")
    (ROOT / "index.json").write_text(json.dumps(list(index.values()), indent=1, ensure_ascii=False), encoding="utf-8")
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"done: {len(index)} papers\nNEXT-STEP: write research/INSIGHTS.md from index.json\n")
    print(f"{len(index)} papers, {sum(e['text'] for e in index.values())} full texts")


if __name__ == "__main__":
    main()
