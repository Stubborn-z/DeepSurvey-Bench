"""Rebuild a candidate set from exported records, with optional abstract screening."""
import re
import unicodedata
from datetime import date
from pathlib import Path
from statistics import fmean

from ..analysis import human_panel
from ..io import dump, strings, validate

TITLE = re.compile(r"\b(surveys?|literature reviews?|reviews?|overviews?)\b", re.I)


def normalize(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def candidates(rows):
    """Merge title/DOI/arXiv matches transitively, retaining richest fields."""
    groups = {}
    by_key = {}
    for r in rows:
        title = r.get("literature_review_title") or r.get("title") or ""
        if not TITLE.search(title) or not r.get("date"):
            continue
        day = date.fromisoformat(r["date"][:10])
        if not date(2022, 1, 1) <= day <= date(2026, 6, 30):
            continue
        key = ("title", normalize(title))
        keys = {key}
        if r.get("doi"):
            keys.add(("doi", re.sub(r"^https?://(dx\.)?doi.org/", "", r["doi"].lower().strip())))
        if r.get("arxiv_id"):
            keys.add(("arxiv", re.sub(r"v\d+$", "", r["arxiv_id"].lower())))
        merged = [dict(r, title=title, date=day.isoformat(), year=day.year)]
        for old in {by_key[k] for k in keys if k in by_key}:
            more, items = groups.pop(old)
            keys.update(more)
            merged.extend(items)
        groups[key] = (keys, merged)
        by_key.update(dict.fromkeys(keys, key))
    for _, group in groups.values():
        ordered = sorted(group, key=lambda r: (r["date"], r["title"], dump(r)))
        item = {k: v for r in reversed(ordered) for k, v in r.items() if v or v == 0}
        count = max(int(r.get("cite_counts") or r.get("citationCount") or 0) for r in group)
        if count < (40 if item["year"] <= 2024 else 20):
            continue
        item["cite_counts"] = count
        item["year"] = int(item["date"][:4])
        item["survey_id"] = str(item.get("survey_id") or item.get("literature_review_id")
                                or item.get("arxiv_id") or item.get("doi") or normalize(item["title"]))
        item.setdefault("topic", item["title"])
        yield item


def parse(row, root):
    """Extract local, text-based PDFs. Preserve curated headings and references."""
    item = dict(row)
    if not item.get("content") and item.get("pdf"):
        from pypdf import PdfReader
        path = (Path(root) / item["pdf"]).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("PDF must be inside --pdf_root")
        from pypdf.errors import PyPdfError
        try:
            item["content"] = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        except PyPdfError as exc:
            raise ValueError(f"PDF parsing failed for {path.name}") from exc
    if not (item.get("content") or "").strip():
        raise ValueError("No extractable text")
    if not item.get("outline"):
        item["outline"] = re.findall(r"^(?:#{1,6}\s+|\d+(?:\.\d+)*\.?\s+)([^\n]{2,120})$",
                                     item["content"], re.M)
    if "references" not in item:
        item["references"] = [{"id": str(i), "title": t}
                              for i, t in enumerate(item.get("all_cites_title", []), 1)]
    return validate(item)


async def screen(client, cfg, item):
    if not strings([item.get("abstract")]):
        raise ValueError("Missing abstract")
    prompt = cfg["prompts"]["filtering/abstract.txt"] + "\n" + dump(
        {"title": item["title"], "abstract": item["abstract"]})

    def check(answer):
        if type(answer["survey"]) != bool or not strings([answer["reason"]]):
            raise ValueError("Invalid classification")
    answer = await client.ask(cfg["judges"][0], prompt, check)
    return {"survey": answer["survey"], "reason": answer["reason"]}


def adjudicate(rows, annotations):
    if rows.keys() != annotations.keys():
        raise ValueError("Survey and annotation IDs must match")
    for key, survey in rows.items():
        a = annotations[key]
        scores = human_panel(a)
        means = {person: fmean(r.values()) for person, r in scores.items()}
        votes = sum(score >= 4 for score in means.values())
        decision = "select" if votes == 3 else "discard"
        if votes == 2:
            decision = a.get("expert_decision", "review")
            if decision not in ("review", "select", "discard"):
                raise ValueError("Invalid expert decision")
        yield dict(survey, annotator_means=means, annotators=scores, decision=decision,
                   academic_value=fmean(means.values()))
