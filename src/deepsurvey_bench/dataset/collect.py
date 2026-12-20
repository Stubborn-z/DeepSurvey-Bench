"""Fetch metadata only. User-provided full texts are processed separately."""
import os
import re
import time
from xml.etree import ElementTree as ET

import httpx

S2 = "https://api.semanticscholar.org/graph/v1/paper"
FIELDS = ("paperId,title,abstract,authors,authors.hIndex,authors.paperCount,authors.citationCount,"
          "publicationDate,citationCount,influentialCitationCount,venue,externalIds,fieldsOfStudy,"
          "references.title")


def metadata(p):
    ids = p.get("externalIds") or {}
    authors = p.get("authors") or []
    first = authors[0] if authors else {}
    title = p["title"]
    return dict(literature_review_id=p["paperId"], literature_review_title=title,
                authors=[a["name"] for a in authors], date=p.get("publicationDate"),
                year=p.get("year"), cite_counts=p.get("citationCount"), abstract=p.get("abstract"),
                category=p.get("fieldsOfStudy"), Conference_journal_name=p.get("venue"),
                influential_citation_count=p.get("influentialCitationCount"),
                publication=first.get("paperCount"), h_index=first.get("hIndex"),
                citations=first.get("citationCount"), arxiv_id=ids.get("ArXiv"), doi=ids.get("DOI"),
                all_cites_title=[r["title"] for r in p.get("references") or [] if r.get("title")])


def arxiv_entries(xml):
    ns = "{http://www.w3.org/2005/Atom}"
    for entry in ET.fromstring(xml).findall(ns + "entry"):
        yield {"arxiv_id": re.sub(r"v\d+$", "", entry.findtext(ns+"id").split("/abs/")[-1]),
               "title": " ".join(entry.findtext(ns+"title").split()),
               "abstract": entry.findtext(ns+"summary").strip(),
               "date": entry.findtext(ns+"published")[:10],
               "authors": [a.text for a in entry.findall(ns+"author/"+ns+"name")]}


def collect(query, limit):
    """Run two searches per topic and enrich both sets through S2 batch lookup."""
    if not 1 <= limit <= 1000:
        raise ValueError("Use 1 to 1000 results per source and topic")
    key = os.getenv("S2_API_KEY")
    headers = {"x-api-key": key} if key else {}
    with httpx.Client(timeout=90) as client:
        terms = ' OR '.join(f'ti:"{term}"' for term in ("survey", "review", "overview"))
        topic = query.replace('"', " ")
        params = {"search_query": f'all:"{topic}" AND ({terms}) AND submittedDate:[202201010000 TO 202606302359]',
                  "max_results": limit}
        xml = client.get("https://export.arxiv.org/api/query", params=params).raise_for_status().content
        entries = list(arxiv_entries(xml))
        yield from entries
        ids = ["ARXIV:" + r["arxiv_id"] for r in entries]
        offset = 0
        while offset < limit:
            params = {"query": query, "year": "2022-2026", "fields": "title", "offset": offset,
                      "limit": min(100, limit-offset)}
            time.sleep(1.1)
            page = client.get(S2+"/search", params=params, headers=headers).raise_for_status().json()
            ids.extend(p["paperId"] for p in page.get("data", []) if p.get("paperId"))
            if "next" not in page or page["next"] <= offset:
                break
            offset = page["next"]
        for start in range(0, len(ids), 20):
            time.sleep(1.1)
            group = ids[start:start+20]
            response = client.post(S2+"/batch", params={"fields": FIELDS+",year"},
                                   headers=headers, json={"ids": group})
            for key, paper in zip(group, response.raise_for_status().json(), strict=True):
                if paper and paper.get("title"):
                    row = metadata(paper)
                    if key.startswith("ARXIV:"):
                        row["arxiv_id"] = key[6:]
                        if not row["date"]:
                            row["date"] = next(e["date"] for e in entries if e["arxiv_id"] == row["arxiv_id"])
                    yield row
