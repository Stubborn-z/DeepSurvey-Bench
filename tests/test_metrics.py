import random
import unittest

import numpy as np
from scipy.stats import rankdata

from deepsurvey_bench.analysis import alpha, correlations, kappa, summarize, audit
from deepsurvey_bench.dataset import adjudicate, candidates
from deepsurvey_bench.dataset.collect import arxiv_entries, metadata
from deepsurvey_bench.evaluators.academic import METRICS
from deepsurvey_bench.evaluators.base import check_scores
from deepsurvey_bench.evaluators.surface import citations, claims, heading_recall, lexical
from deepsurvey_bench.io import index, validate


def entails(context, claim):
    return set(claim.split()) <= set(context.split())


class Metrics(unittest.TestCase):
    def test_rouge_against_dynamic_program(self):
        rand = random.Random(703)
        for _ in range(100):
            a, b = (rand.choices("abcf", k=rand.randrange(1, 25)) for j in range(2))
            prev = [0] * (len(b) + 1)
            for x in a:
                row = [0]
                for j, y in enumerate(b):
                    row.append(prev[j]+1 if x == y else max(prev[j+1], row[-1]))
                prev = row
            self.assertAlmostEqual(lexical(" ".join(a), " ".join(b))["ROUGE-L"],
                                   200 * prev[-1] / (len(a)+len(b)))

    def test_bleu(self):
        for x in ("a", "A survey of deep learning", "人工智能"):
            self.assertEqual(lexical(x, x)["BLEU"], 100)
        self.assertEqual(lexical("a a a a", "a a a b")["BLEU"], 0)
        self.assertEqual(lexical("", "x")["BLEU"], 0)

    def test_hsr(self):
        vectors = {"a": [1, 0], "b": [0, 1], "c": [1, 0]}
        def encode(names):
            return [vectors[s] for s in names]
        self.assertAlmostEqual(heading_recall(["a", "a"], ["a", "b"], encode), 50)
        self.assertAlmostEqual(heading_recall(["c"], ["a"], encode), 100)
        self.assertEqual(heading_recall(["a"], ["b"], encode), 0)
        self.assertEqual(heading_recall([], ["a"], encode), 0)
        with self.assertRaises(ValueError):
            heading_recall(["a"], [], encode)

    def test_joint_support_unnecessary_and_missing(self):
        survey = {"references": [{"id": i, "evidence": c} for i, c in enumerate("abc", 1)],
                  "claims": [{"text": "a b", "citations": ["1","2","3"]},
                             {"text": "c", "citations": []},
                             {"text": "z", "citations": ["bad"]}]}
        got = citations(survey, entails)
        self.assertAlmostEqual(got["CR"], 100/3)
        self.assertEqual(got["CP"], 50)
        self.assertAlmostEqual(got["F1"], 40)
        self.assertEqual(got["claim_checks"][0]["credited"], ["1", "2"])

    def test_no_evidence_does_not_reward_titles(self):
        s = {"content": "Something [1].", "references": [{"id": 1, "title": "Something"}]}
        with self.assertRaises(ValueError):
            citations(s, entails)
        self.assertIsNone(citations(s, entails, "skip")["CP"])
        self.assertEqual(citations(dict(s, content="No source."), entails)["F1"], 0)

    def test_split_claims(self):
        got = claims({"content": "# Heading\nA [1,2][3]. B [2-4]. C."})
        self.assertEqual([x["citations"] for x in got], [["1","2","3"],["2","3","4"],[]])

    def test_bad_scores(self):
        for value in (True, 3.5, 0, 6, "4"):
            with self.assertRaises(ValueError):
                check_scores({"OC": value}, ["OC"])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            index([{"survey_id": "s"}]*2)
        with self.assertRaises(ValueError):
            validate({"survey_id": "s", "topic":"t", "content":"a", "outline":[],
                      "references":[{"id":1}, {"id":"1"}]})

    def test_kappa_and_alpha(self):
        self.assertAlmostEqual(kappa([1,1,2,2], [1,2,2,2]), .5)
        self.assertEqual(alpha([[1,1,1], [2,2,2]]), 1)
        self.assertAlmostEqual(alpha([[1,2], [1,2]], "nominal"), -.5)
        self.assertIsNone(kappa([1], [1]))
        self.assertIsNone(alpha([[3,3]]))
        rows = [[1,1,2], [2,3,3], [3,3,3]]
        ranks = rankdata(rows).reshape(3,3)
        self.assertAlmostEqual(alpha(rows), alpha(ranks.tolist(), "interval"))

    def test_alignment(self):
        r = correlations({"a":2, "b":1, "c":0}, {"b":2, "a":1, "z":9})
        self.assertAlmostEqual(r["spearman_rho"], -1)
        self.assertEqual(r["n"], 2)
        self.assertIsNone(correlations({"a":1}, {"a":2})["pearson_r"])
        with self.assertRaises(ValueError):
            summarize([{"a":1}, {"b":1}])

    def test_audit_invalid(self):
        with self.assertRaises(ValueError):
            audit({"s": {"factual_correctness":[4,3]}})

    def test_filters(self):
        r = dict(title="A survey", date="2024-12-31", cite_counts=39)
        self.assertEqual(list(candidates([r])), [])
        rows = [dict(r, date=d, title="Overview "+d, cite_counts=c) for d,c in
                [("2021-12-31",60), ("2022-01-01",40), ("2025-01-01",20),
                 ("2026-06-30",20), ("2026-07-01",25)]]
        self.assertEqual(len(list(candidates(rows))), 3)
        merged = list(candidates([dict(r, doi="AB"), dict(r, title="Other review", doi="ab",
                                cite_counts=55), dict(r, title="Other REVIEW!", abstract="text")]))
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["abstract"], "text")

    def test_two_votes_require_adjudication(self):
        scores = {str(i):dict.fromkeys(METRICS, x) for i,x in enumerate((4,4,2))}
        for label in ["review", "select", "discard"]:
            a = {"annotators": scores}
            if label != "review":
                a["expert_decision"] = label
            self.assertEqual(next(adjudicate({"s":{}},{"s":a}))["decision"], label)

    def test_source_adapters(self):
        atom = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Survey</title><id>https://arxiv.org/abs/1234.5678v2</id><summary>Text</summary><published>2024-01-01</published></entry></feed>'
        self.assertEqual(next(arxiv_entries(atom))["arxiv_id"], "1234.5678")
        row = metadata({"paperId":"p", "title":"Survey", "authors":[{"name":"A","hIndex":5}]})
        self.assertEqual(row["h_index"],5)
