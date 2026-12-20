"""Read existing EVAL topic folders without executing any legacy scripts."""
import json
import re

from ..io import records, save, validate

VARIANTS = tuple(method + suffix for method in "afx" for suffix in ("", "1", "2"))
BIB = re.compile(r"^#{1,6}\s*(?:\d+\.?\s+)?(?:References|Bibliography)\s*$", re.I | re.M)


def headings(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    result = [line.strip() for line in lines if re.match(r"^#+\s+\S", line.strip())]
    if not result:
        raise ValueError(f"No Markdown headings in {path}")
    return result


def references(folder, variant, mapping):
    """Keep the generated citation IDs. Unverified abstracts are not evidence."""
    refs = {str(k): {"id": str(k), "arxiv": v} for k, v in mapping.items()}
    metadata = folder / f"{variant}REF.jsonl"
    if metadata.exists():
        for row in records(metadata):
            key = str(row["id"])
            if key not in refs or row.get("arxiv") != refs[key]["arxiv"]:
                raise ValueError(f"Reference {key} disagrees with {variant}.json in {folder}")
            if row.get("title"):
                refs[key]["title"] = row["title"]
    return list(refs.values())


def pair(folder, variant):
    if variant not in VARIANTS or not re.fullmatch(r"t\d+", folder.name):
        raise ValueError("Expected a topic directory t<number> and a known variant")

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8-sig"))

    paper = read("Paper.json")
    topic = paper["literature_review_title"]
    parts = []
    for section in paper["structure"]:
        title = section["section_title"].strip()
        if title.casefold() in {"references", "bibliography"}:
            break
        if title.casefold() != "introduction/pre-section" and section.get("content"):
            parts.append(title + "\n" + section["content"].strip())
    gold = validate(dict(survey_id=folder.name, topic=topic, references=[],
                         outline=headings(folder / "Outline.txt"), content="\n\n".join(parts)))
    article = read(variant + ".json")
    outline = folder / f"{variant[0]}O{variant[1:]}.txt"
    pred = validate(dict(survey_id=f"{folder.name}-{variant}", reference_id=folder.name,
                         topic=topic, outline=headings(outline),
                         content=BIB.split(article["survey"], maxsplit=1)[0].strip(),
                         references=references(folder, variant, article["reference"])))
    return pred, gold


def convert(source, variant, output):
    folders = [source] if re.fullmatch(r"t\d+", source.name) else sorted(
        (p for p in source.iterdir() if p.is_dir() and re.fullmatch(r"t\d+", p.name)),
        key=lambda p: int(p.name[1:]))
    if not folders:
        raise ValueError(f"No topic directories under {source}")
    predictions, gold = zip(*(pair(folder, variant) for folder in folders))
    save(output / "predictions.jsonl", predictions, lines=True)
    save(output / "gold.jsonl", gold, lines=True)
    print(f"Converted {len(predictions)} survey pairs for {variant} in {output}")
