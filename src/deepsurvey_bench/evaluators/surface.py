"""Surface evaluation. All automatic scores are percentages, rubrics use 1–5."""
import asyncio
import math
import re
from collections import Counter
from statistics import fmean

import numpy as np

from .base import panel

CONTENT = ("Coverage", "Structure", "Relevance", "LF")
OUTLINE = ("Guidance", "Hierarchy", "Logic")
CITE = re.compile(r"\[([^\[\]\n]+)\]")


def tokens(text):
    return re.findall(r"[\u3400-\u9fff]|[^\W_]+", re.sub(r"([\u3400-\u9fff])", r" \1 ", text.lower()))


def lexical(prediction, reference):
    """Exact bit-parallel LCS F1 and unsmoothed sentence BLEU-4 (effective order)."""
    p, r = tokens(prediction), tokens(reference)
    if not p or not r:
        return {"ROUGE-L": 0.0, "BLEU": 0.0}
    masks = {}
    for i, word in enumerate(r):
        masks[word] = masks.get(word, 0) | (1 << i)
    bits = 0
    for word in p:
        x = bits | masks.get(word, 0)
        bits = x & ~(x - ((bits << 1) | 1))
    precisions = []
    for n in range(1, min(4, len(p)) + 1):
        def counts(seq):
            return Counter(zip(*(seq[i:] for i in range(n))))
        matches = sum((counts(p) & counts(r)).values())
        precisions.append(matches / (len(p) - n + 1))
    bp = math.exp(min(0.0, 1 - len(r) / len(p)))
    return {"ROUGE-L": 200 * bits.bit_count() / (len(p) + len(r)),
            "BLEU": 100 * bp * math.prod(precisions) ** (1 / len(precisions))}


def heading_recall(pred, gold, encode):
    """Soft set intersection via inclusion–exclusion (Appendix B.1)."""
    if not gold:
        raise ValueError("HSR requires a non-empty reference outline")
    if not pred:
        return 0.0
    headings = list(dict.fromkeys(pred + gold))
    vectors = np.asarray(encode(headings), dtype=float)
    if vectors.ndim != 2 or len(vectors) != len(headings) or not np.isfinite(vectors).all():
        raise ValueError("Invalid heading vectors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero heading vector")
    vectors = vectors / norms
    sim = np.clip(vectors @ vectors.T, 0, 1)
    pos = {s: i for i, s in enumerate(headings)}

    def soft(items):
        ids = [pos[h] for h in dict.fromkeys(items)]
        return np.sum(1 / sim[np.ix_(ids, ids)].sum(axis=1))
    denom = soft(gold)
    return float(100 * np.clip((soft(pred) + denom - soft(headings)) / denom, 0, 1))


def citation_ids(text):
    ids = []
    for group in CITE.findall(text):
        for item in group.split(","):
            span = re.fullmatch(r"(\d+)[–-](\d+)", item.strip())
            if span:
                a, b = map(int, span.groups())
                if not 0 <= b - a <= 1000:
                    raise ValueError("Invalid citation range")
                ids.extend(str(n) for n in range(a, b+1))
            elif item.strip():
                ids.append(item.strip())
    return list(dict.fromkeys(ids))


def claims(s):
    if "claims" in s:
        return s["claims"]
    # Sentence segmentation is a fallback. Explicit claims are preferable for papers.
    result = []
    for line in s["content"].splitlines():
        if line.lstrip().startswith("#"):
            continue
        for part in re.split(r"(?<=[.!?])\s+(?!\[)|(?<=[。！？])", line.strip()):
            text = CITE.sub("", part).strip()
            if re.search(r"\w", text):
                result.append({"text": text, "citations": citation_ids(part)})
    return result


def citations(s, entails, missing="error"):
    """Joint entailment for recall, standalone or necessary support for precision."""
    passages = {str(r["id"]): r.get("evidence") for r in s["references"]}
    units = claims(s)
    if not units:
        raise ValueError("No claims to evaluate")
    absent = sorted({k for c in units for k in c["citations"] if k in passages and
                     (not isinstance(passages[k], str) or not passages[k].strip())})
    if absent:
        if missing == "skip":
            return {"CR": None, "CP": None, "F1": None, "missing_evidence": absent}
        raise ValueError(f"Missing evidence for {absent}. Provide reference passages.")
    supported = useful = total = 0
    details = []
    for c in units:
        ids = list(dict.fromkeys(c["citations"]))
        total += len(ids)
        # A nonexistent citation cannot earn credit. Count it in the denominator.
        valid = [k for k in ids if k in passages]
        cache = {}

        def h(keys):
            key = tuple(keys)
            if key not in cache:
                cache[key] = bool(key) and bool(entails("\n".join(passages[i] for i in keys), c["text"]))
            return cache[key]

        ok = h(valid)
        supported += int(ok)
        credited = [k for k in valid if ok and (h([k]) or not h([j for j in valid if j != k]))]
        useful += len(credited)
        details.append({"supported": ok, "cited": ids, "credited": credited})
    cr = 100 * supported / len(units)
    cp = 100 * useful / total if total else 0.0
    return {"CR": cr, "CP": cp, "F1": 2*cr*cp/(cr+cp) if cr+cp else 0.0,
            "claim_checks": details}


class LocalModels:
    """Lazy initialization. Compute all local metrics serially to share model memory."""
    def __init__(self, settings):
        self.cfg = settings
        self.encoder = self.nli = None
        self.lock = asyncio.Lock()

    def encode(self, headings):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.cfg["embedding"], device=self.cfg["device"])
        return self.encoder.encode(headings, show_progress_bar=False)

    def entails(self, evidence, claim):
        import torch
        if self.nli is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            model = self.cfg["nli"]
            self.tokenizer = AutoTokenizer.from_pretrained(model)
            self.nli = AutoModelForSeq2SeqLM.from_pretrained(model, torch_dtype="auto")
            self.nli.to(self.cfg["device"]).eval()
        prompt = f"premise: {evidence} hypothesis: {claim}"
        x = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        if x["input_ids"].shape[-1] > self.cfg["max_nli_tokens"]:
            raise ValueError("NLI input too long. Supply focused evidence passages.")
        with torch.inference_mode():
            out = self.nli.generate(**x.to(self.cfg["device"]), max_new_tokens=4, do_sample=False)
        label = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        if label not in {"0", "1"}:
            raise ValueError(f"Expected binary TRUE NLI label, got {label!r}")
        return label == "1"

    def automatic(self, pred, gold):
        scores = lexical(pred["content"], gold["content"])
        scores.update(citations(pred, self.entails, self.cfg.get("missing_evidence", "error")))
        scores["HSR"] = heading_recall(pred["outline"], gold["outline"], self.encode)
        return scores


async def evaluate(client, cfg, models, pair):
    pred, gold = pair
    async with models.lock:
        automatic = await asyncio.to_thread(models.automatic, pred, gold)
    result = await panel(client, cfg, pred, "surface_quality", CONTENT + OUTLINE)
    scores = result["ensemble_scores"]
    result["automatic"] = automatic
    result["protocol"]["surface"] = cfg["surface"]
    result["quality"] = {
        "content": fmean(scores[k] for k in CONTENT),
        "outline": fmean(scores[k] for k in OUTLINE),
        "reference": automatic["F1"],
    }
    return result
