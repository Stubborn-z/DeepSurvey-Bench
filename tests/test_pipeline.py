"""Offline integration checks. All ratings and model responses here are synthetic."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from deepsurvey_bench.cli import main
from deepsurvey_bench.evaluators.academic import METRICS
from deepsurvey_bench.evaluators.surface import CONTENT, OUTLINE, LocalModels
from deepsurvey_bench.io import records, save
from deepsurvey_bench.llm import Client, parse
from deepsurvey_bench.refinement import refine
from deepsurvey_bench.evaluators.base import batch, input_hash
from deepsurvey_bench.analysis import sample

DATA = Path("data/examples")
PRED = DATA / "generated_surveys"
GOLD = DATA / "ground_truth"


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.out = Path(self.sandbox.name)
        self.calls = 0
        env = {p+"_"+k:"fixture" for p in ("OPENAI","ANTHROPIC","GEMINI") for k in ("MODEL","API_KEY")}
        for p in (patch.dict(os.environ, env),
                  patch("deepsurvey_bench.cli.Client", lambda r: Client(dict(r, max_retries=0),
                                                                       httpx.MockTransport(self.reply))),
                  patch.object(LocalModels, "encode", lambda _, headings: np.eye(len(headings))),
                  patch.object(LocalModels, "entails", lambda _, premise, hypothesis: True)):
            p.start()
            self.addCleanup(p.stop)

    def reply(self, request):
        self.calls += 1
        body = json.loads(request.content)
        provider = request.url.host
        if provider == "generativelanguage.googleapis.com":
            prompt = body["contents"][0]["parts"][0]["text"]
            self.assertEqual(body["generationConfig"]["temperature"], 0)
            grade = 3
        else:
            prompt = body["messages"][0]["content"]
            self.assertEqual(body["temperature"], 0)
            grade = {"api.openai.com":2, "api.anthropic.com":4}[provider]
        if "Improve the supplied" in prompt:
            data = {"outline":["1. Revised"], "content":"Revised text [1,2]."}
        elif "Classify the title" in prompt:
            data = {"survey":True, "reason":"Test double"}
        else:
            metrics = METRICS if "Objective clarity" in prompt else CONTENT + OUTLINE
            data = {"scores":dict.fromkeys(metrics, grade + int("Revised text" in prompt)),
                    "feedback":dict.fromkeys(metrics, "Test diagnosis")}
        text = json.dumps(data)
        payload = {"api.openai.com": {"choices":[{"message":{"content":text}}]},
                   "api.anthropic.com": {"content":[{"type":"text","text":text}]},
                   "generativelanguage.googleapis.com": {"candidates":[{"content":{"parts":[{"text":text}]}}]}}
        return httpx.Response(200, json=payload[provider])

    def test_complete_pipeline(self):
        a, s, report = [self.out / x for x in ("academic.jsonl","surface.jsonl","agreement.json")]
        args = ["academic","--config","configs/eval_config.yaml","--input_dir",str(PRED),"--output_path",str(a)]
        main(args)
        main(args)
        self.assertEqual(self.calls, 9)
        row = next(records(a))
        self.assertEqual(row["academic_value"], 3)
        self.assertEqual(set(row["ensemble_scores"]), set(METRICS))
        self.assertEqual(len(row["judges"]), 3)
        main(["surface","--config","configs/eval_config.yaml","--pred_dir",str(PRED),
              "--ref_dir",str(GOLD),"--output_path",str(s)])
        self.assertEqual(self.calls, 18)
        self.assertEqual(next(records(s))["automatic"]["F1"], 100)
        main(["agreement","--llm_scores",str(a),"--surface_scores",str(s),
              "--human_scores",str(DATA/"human_annotations.jsonl"),"--output_path",str(report)])
        self.assertEqual(json.loads(report.read_text())["agreement"]["n"], 3)
        main(["refine","--config","configs/refine_config.yaml","--input_dir",str(PRED),
              "--eval_results",str(a),"--output_dir",str(self.out/"refined")])
        self.assertEqual(self.calls,30)
        for r in records(self.out/"refined/history.jsonl"):
            self.assertEqual(r["after"],4)
        main(["summarize","--runs",str(a),str(a),"--output_path",str(report)])
        self.assertEqual(json.loads(report.read_text())["scores"]["OC"]["n"],6)
        main(["audit","--input",str(DATA/"audit.jsonl"),"--output_path",str(report)])
        self.assertEqual(json.loads(report.read_text())["metrics"]["citation_reliability"]["total"],6)
        changed = list(records(PRED))
        changed[1]["content"] += " changed"
        save(self.out/"new.json",changed)
        args[4] = str(self.out/"new.json")
        with self.assertRaisesRegex(ValueError,"Stale checkpoint"):
            main(args)

    def test_construction(self):
        out = self.out
        main(["filter","--input",str(DATA/"candidates.jsonl"),"--output_path",str(out/"filtered.jsonl")])
        main(["screen","--input",str(out/"filtered.jsonl"),"--config","configs/eval_config.yaml",
              "--output_path",str(out/"screened.jsonl")])
        main(["parse","--input",str(out/"filtered.jsonl"),"--screening",str(out/"screened.jsonl"),
              "--pdf_root",str(out),"--output_path",str(out/"parsed.jsonl")])
        main(["select","--input",str(out/"parsed.jsonl"),"--annotations",str(DATA/"human_annotations.jsonl"),
              "--output_dir",str(out)])
        self.assertEqual(len(list(records(out/"select.jsonl"))),1)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            parse("openai", {"choices":[{"finish_reason":"length"}]})


class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_retry(self):
        calls = []
        def respond(req):
            calls.append(req)
            if len(calls) == 1:
                return httpx.Response(429)
            return httpx.Response(200,json={"choices":[{"message":{"content":"{}"}}]})
        with patch.dict(os.environ,OPENAI_API_KEY="fixture"), patch("asyncio.sleep"):
            async with Client({"max_retries":1},httpx.MockTransport(respond)) as client:
                await client.ask({"provider":"openai","model":"test"},"json",lambda obj: None)
        self.assertEqual(len(calls),2)

    async def test_resume_after_loss(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "check.jsonl"
            jobs = {"a": 1, "b": 2}
            cfg = {"runtime": {"max_concurrency": 1}}
            called = []
            async def evaluate(item):
                called.append(item)
                if item == 2 and len(called) == 2:
                    raise RuntimeError("transient interruption")
                return {"value": item}
            with self.assertRaises(RuntimeError):
                await batch(jobs, cfg, out, evaluate)
            self.assertEqual(len(list(records(out))), 1)
            await batch(jobs, cfg, out, evaluate)
            self.assertEqual(called, [1, 2, 2])
            self.assertEqual(len(list(records(out))), 2)

    async def test_refinement_rollback(self):
        survey = next(records(PRED))
        current = {"survey_id": survey["survey_id"], "academic_value": 3,
                   "input_hash": input_hash(survey), "ensemble_scores": {}, "diagnostic_feedback": {}}
        cfg = {"writer": {}, "max_rounds": 2, "target": 4, "max_output_tokens": 500,
               "evaluation": {"prompts": {"refinement/revise.txt": "test"}}}
        class Writer:
            async def ask(self, spec, prompt, check, limit):
                response = {"content": "Changed [1,2].", "outline": ["Test"]}
                check(response)
                return response
        with patch("deepsurvey_bench.refinement.evaluate", return_value={"academic_value": 2}):
            result = await refine(Writer(), cfg, (survey, current))
        self.assertFalse(result["history"][0]["accepted"])
        self.assertEqual(result["survey"], survey)
        self.assertEqual(result["after"], 3)

    async def test_sample(self):
        inputs = {x["survey_id"]: x for x in records(PRED)}
        scores = {k: {"academic_value": i+2, "input_hash": input_hash(row)}
                  for i, (k, row) in enumerate(inputs.items())}
        chosen = sample(scores, inputs, "high", 1, 4, 42)
        self.assertEqual(chosen[0]["survey_id"], "toy-evaluation")
        with self.assertRaises(ValueError):
            sample(scores, inputs, "low", 3, 4, 42)

    async def test_http_error_is_not_retried(self):
        calls = []
        def respond(req):
            calls.append(req)
            return httpx.Response(401)
        with patch.dict(os.environ, OPENAI_API_KEY="fixture"):
            async with Client({"max_retries":3}, httpx.MockTransport(respond)) as client:
                with self.assertRaisesRegex(RuntimeError, "401"):
                    await client.ask({"provider":"openai","model":"test"}, "json", lambda obj: None)
        self.assertEqual(len(calls), 1)
