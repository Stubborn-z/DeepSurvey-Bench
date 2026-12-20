"""Compute agreement on matched IDs. Undefined statistics are JSON null."""
import math
import random
from collections import Counter
from itertools import combinations, product
from statistics import fmean

from scipy.stats import kendalltau, pearsonr, spearmanr

from ..evaluators.academic import METRICS
from ..evaluators.base import check_scores, input_hash


def kappa(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Need equal nonempty vectors")
    n = len(a)
    obs = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k]*cb[k] for k in ca) / n**2
    return (obs - expected) / (1 - expected) if expected != 1 else None


def alpha(rows, level="ordinal"):
    """Krippendorff's alpha using ordered coincidences. Rows are units."""
    rows = [[v for v in row if v is not None] for row in rows]
    rows = [row for row in rows if len(row) > 1]
    counts = Counter(v for row in rows for v in row)
    n = sum(counts.values())
    if len(counts) < 2:
        return None
    ranks = {}
    start = 0
    for key in sorted(counts):
        ranks[key] = start + counts[key] / 2
        start += counts[key]

    def distance(x, y):
        if level == "ordinal":
            return (ranks[x] - ranks[y])**2
        if level == "interval":
            return (x - y)**2
        if level == "nominal":
            return int(x != y)
        raise ValueError(level)

    observed = sum(sum(distance(x, y) for x, y in product(row, repeat=2))/(len(row)-1)
                   for row in rows)
    expected = sum(counts[x]*counts[y]*distance(x, y)
                   for x, y in product(counts, repeat=2))/(n-1)
    return 1 - observed/expected


def correlations(left, right):
    keys = sorted(k for k in left.keys() & right.keys() if left[k] is not None and right[k] is not None)
    x, y = [left[k] for k in keys], [right[k] for k in keys]
    if any(not math.isfinite(v) for v in x+y):
        raise ValueError("Non-finite rating")
    valid = len(set(x)) > 1 and len(set(y)) > 1
    return {"n": len(keys), **{label: float(fn(x, y)[0]) if valid else None
                              for label, fn in (("pearson_r", pearsonr), ("spearman_rho", spearmanr),
                                                ("kendall_tau_b", kendalltau))}}


def human_panel(row):
    ratings = row["annotators"]
    if len(ratings) != 3 or not isinstance(ratings, dict):
        raise ValueError("Each survey requires three named annotators")
    for scores in ratings.values():
        check_scores(scores, METRICS)
    return ratings


def reliability(annotations, level="ordinal"):
    panels = [human_panel(r) for r in annotations.values()]
    result = {"n": len(panels), "level": level}
    units = {m: [[r[m] for r in p.values()] for p in panels] for m in METRICS}
    result["metrics"] = {m: alpha(rows, level) for m, rows in units.items()}
    result["pooled"] = alpha([row for rows in units.values() for row in rows], level)
    return result


def sample(llm, inputs, group, n, threshold, seed):
    """Draw from a documented score stratum, independent of input order."""
    if n < 1 or not 1 <= threshold <= 5:
        raise ValueError("Invalid sample size or threshold")
    eligible = []
    for k, row in llm.items():
        if k not in inputs or input_hash(inputs[k]) != row["input_hash"]:
            raise ValueError(f"Missing or changed source survey {k}")
        high = row["academic_value"] >= threshold
        if group == "all" or (group == "high") == high:
            eligible.append(k)
    if n > len(eligible):
        raise ValueError(f"Only {len(eligible)} eligible for {group}, requested {n}")
    ids = random.Random(seed).sample(sorted(eligible), n)
    return [inputs[k] for k in ids]


def agreement(llm, humans, level):
    ids = sorted(llm.keys() & humans.keys())
    if not ids or humans.keys() - llm.keys():
        raise ValueError("Human annotations require matching LLM scores")
    models = {k: {key: v["scores"] for key, v in llm[k]["judges"].items()} for k in ids}
    people = {k: human_panel(humans[k]) for k in ids}
    for k in ids:
        for panel in (models, people):
            if panel[k].keys() != panel[ids[0]].keys():
                raise ValueError("Panel changed across surveys")
        for scores in models[k].values():
            check_scores(scores, METRICS)
    result = {"n": len(ids), "alpha_level": level,
              "human_alpha_pooled": alpha([[r[m] for r in people[k].values()]
                                           for k in ids for m in METRICS], level)}
    for tag, a, b in [("human_human", people, people), ("llm_llm", models, models),
                      ("human_llm", people, models)]:
        pairs = (combinations(a[ids[0]], 2) if a is b else product(a[ids[0]], b[ids[0]]))
        pairs = list(pairs)
        result[tag] = {}
        for m in METRICS:
            values = [{"pair": [p, q], "kappa": kappa([a[k][p][m] for k in ids],
                                                        [b[k][q][m] for k in ids])}
                      for p, q in pairs]
            valid = [r["kappa"] for r in values if r["kappa"] is not None]
            report = {"pairs": values, "mean_kappa": fmean(valid) if valid else None}
            if a is b:
                report["alpha"] = alpha([[r[m] for r in a[k].values()] for k in ids], level)
            result[tag][m] = report
    result["pair_averages"] = {}
    for tag in ("human_human", "llm_llm", "human_llm"):
        means = []
        for cols in zip(*(result[tag][m]["pairs"] for m in METRICS)):
            values = [x["kappa"] for x in cols if x["kappa"] is not None]
            means.append({"pair": cols[0]["pair"], "n_metrics": len(values),
                          "kappa": fmean(values) if values else None})
        result["pair_averages"][tag] = means
    return result


def analyze(llm, humans=None, surface=None, benchmarks=None, level="ordinal"):
    scores = {k: r["academic_value"] for k, r in llm.items()}
    report = {"n": len(llm), "mean_academic_value": fmean(scores.values())}
    if humans:
        report["agreement"] = agreement(llm, humans, level)
    if surface:
        common = llm.keys() & surface.keys()
        if not common or any(llm[k]["input_hash"] != surface[k]["input_hash"] for k in common):
            raise ValueError("Academic and surface surveys do not match")
        report["surface"] = {m: correlations(scores, {k: v["quality"][m] for k, v in surface.items()})
                             for m in ("content", "outline", "reference")}
    if benchmarks:
        if not benchmarks.keys() <= llm.keys():
            raise ValueError("Unknown external survey ID")
        names = sorted(set().union(*(r["scores"] for r in benchmarks.values())))
        report["benchmarks"] = {m: correlations(scores, {k: v["scores"].get(m) for k, v in benchmarks.items()})
                                for m in names}
    return report


def summarize(runs):
    """Each file is one run of a fixed method/backbone over the same topics."""
    keys = runs[0].keys()
    if any(r.keys() != keys for r in runs):
        raise ValueError("Repeated runs require identical survey IDs")
    panels = [(set(row["judges"]), row.get("protocol")) for run in runs for row in run.values()]
    if any(p != panels[0] for p in panels):
        raise ValueError("Repeated runs must use the same judges and scoring protocol")

    def flatten(r):
        values = dict(r["ensemble_scores"])
        if "academic_value" in r:
            values.update(r["dimension_avg"], academic_value=r["academic_value"])
        else:
            values.update({k: r["automatic"][k] for k in ("BLEU", "ROUGE-L", "HSR", "CR", "CP", "F1")})
        return values
    rows = [flatten(r[k]) for r in runs for k in keys]
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Cannot mix result types")
    def stats(m):
        values = [row[m] for row in rows if row[m] is not None]
        return {"mean": fmean(values) if values else None, "n": len(values)}
    return {"runs": len(runs), "surveys_per_run": len(keys), "scores": {m: stats(m) for m in rows[0]}}


def audit(rows):
    """Micro-average human pass counts across surveys for each integrity property."""
    out = {}
    for field in ("factual_correctness", "claim_evidence_alignment", "citation_reliability"):
        counts = [r[field] for r in rows.values()]
        if any(type(a) != int or type(b) != int or not 0 <= a <= b or b <= 0 for a, b in counts):
            raise ValueError("Use [passed, total] integer counts with total > 0")
        passed, total = map(sum, zip(*counts))
        out[field] = {"passed": passed, "total": total, "percent": 100*passed/total}
    return {"n": len(rows), "metrics": out}
