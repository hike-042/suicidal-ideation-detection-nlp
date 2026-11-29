"""
Add landmark papers (OpenAlex) and registered trials (ClinicalTrials.gov) to the knowledge base.

OpenAlex: top-cited works per topic, matched in title/abstract. Saves the abstract for every
work (including paywalled landmarks) and the open-access PDF's text when a free copy exists.
ClinicalTrials.gov: registered studies per topic with interventions and outcome measures.
Downloaded files are parsed as data only, never executed.

Usage: python -I research/fetch_openalex.py
"""

from __future__ import annotations

import io
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"
UA = {"User-Agent": "research-kb-builder/1.0"}

WORK_TOPICS = {
    "screening_accuracy": "suicide risk screening sensitivity specificity",
    "phq9_item9": "PHQ-9 item 9 suicide attempt",
    "cssrs": "Columbia Suicide Severity Rating Scale",
    "asq": "Ask Suicide-Screening Questions",
    "cat_suicide": "computerized adaptive test suicide",
    "prediction_meta": "suicide prediction machine learning",
    "risk_factors_50y": "risk factors suicidal thoughts behaviors meta-analysis",
    "ipts": "interpersonal theory of suicide",
    "safety_planning": "safety planning intervention suicide",
    "ideation_to_action": "ideation-to-action framework suicide",
    "nlp_suicide": "natural language processing suicide risk",
}
TRIAL_TOPICS = ["suicide screening", "suicide safety planning", "suicidal ideation digital intervention",
                "caring contacts suicide", "suicide prevention app"]


def get(url: str, timeout: int = 40) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:  # noqa: S310
        return r.read()


def abstract_from(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


def pdf_text(blob: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(blob))
    return "\n".join((p.extract_text() or "") for p in reader.pages[:40])  # cap pages: data only


def works() -> list[dict]:
    out: dict[str, dict] = {}
    for topic, terms in WORK_TOPICS.items():
        params = urllib.parse.urlencode({"filter": f"title_and_abstract.search:{terms}",
                                         "sort": "cited_by_count:desc", "per-page": 5})
        try:
            data = json.loads(get(f"https://api.openalex.org/works?{params}"))
        except Exception as exc:
            print(f"[openalex {topic}] failed: {type(exc).__name__}")
            continue
        for w in data.get("results", []):
            wid = w["id"].rsplit("/", 1)[-1]
            e = out.setdefault(wid, {
                "openalex": wid, "title": w.get("title") or "", "year": w.get("publication_year"),
                "doi": w.get("doi") or "", "cited_by": w.get("cited_by_count", 0),
                "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name", ""),
                "abstract": abstract_from(w.get("abstract_inverted_index")), "topics": [], "text": False,
                "oa_pdf": ((w.get("best_oa_location") or {}).get("pdf_url")) or "",
            })
            e["topics"].append(topic)
            txt = PAPERS / f"OA_{wid}.txt"
            if e["oa_pdf"].startswith("https://") and not txt.exists():
                try:
                    blob = get(e["oa_pdf"], timeout=45)
                    if blob[:4] == b"%PDF":
                        txt.write_text(pdf_text(blob), encoding="utf-8")
                except Exception:
                    pass
            e["text"] = txt.exists()
            time.sleep(0.2)
        print(f"[openalex {topic}] {len(data.get('results', []))}")
    return list(out.values())


def trials() -> list[dict]:
    out: dict[str, dict] = {}
    for topic in TRIAL_TOPICS:
        params = urllib.parse.urlencode({"query.term": topic, "pageSize": 8, "sort": "@relevance"})
        try:
            data = json.loads(get(f"https://clinicaltrials.gov/api/v2/studies?{params}"))
        except Exception as exc:
            print(f"[trials {topic}] failed: {type(exc).__name__}")
            continue
        for s in data.get("studies", []):
            p = s.get("protocolSection", {})
            nct = p.get("identificationModule", {}).get("nctId", "")
            if not re.fullmatch(r"NCT\d{8}", nct):
                continue
            out.setdefault(nct, {
                "nct": nct, "title": p.get("identificationModule", {}).get("briefTitle", ""),
                "status": p.get("statusModule", {}).get("overallStatus", ""),
                "interventions": [i.get("name", "") for i in p.get("armsInterventionsModule", {}).get("interventions", [])],
                "primary_outcomes": [o.get("measure", "") for o in p.get("outcomesModule", {}).get("primaryOutcomes", [])],
                "enrollment": p.get("designModule", {}).get("enrollmentInfo", {}).get("count"),
                "has_results": s.get("hasResults", False), "topic": topic,
            })
        print(f"[trials {topic}] {len(data.get('studies', []))}")
    return list(out.values())


def main() -> None:
    PAPERS.mkdir(parents=True, exist_ok=True)
    w = works()
    (ROOT / "openalex_index.json").write_text(json.dumps(w, indent=1, ensure_ascii=False), encoding="utf-8")
    t = trials()
    (ROOT / "trials.json").write_text(json.dumps(t, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"openalex: {len(w)} works, {sum(e['text'] for e in w)} OA texts | trials: {len(t)}")


if __name__ == "__main__":
    main()
