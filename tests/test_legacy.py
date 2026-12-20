import tempfile
import unittest
from pathlib import Path

from deepsurvey_bench.cli import main
from deepsurvey_bench.io import save, surveys


class LegacyImport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "EVAL" / "t2"
        self.output = self.root / "converted"
        save(self.source / "Paper.json", {
            "literature_review_title": "Toy",
            "structure": [{"section_title": "Introduction/Pre-section", "content": "preamble"},
                          {"section_title": "Intro", "content": "Words about retrieval."}]})
        save(self.source / "f2.json", {
            "survey": "Words about retrieval [1].\n## References\n[1] Toy",
            "reference": {"1": "1234.56789"}})
        for name in ("Outline.txt", "fO2.txt"):
            (self.source / name).write_text("# Intro\nDescription: details\n", encoding="utf-8")
        self.command = ["import-eval", "--variant", "f2", "--output_dir", str(self.output),
                        "--input", str(self.source.parent)]

    def test_convert_and_score(self):
        save(self.source / "f2REF.jsonl", [{"id": 1, "title": "Toy", "arxiv": "1234.56789",
                                            "abstract": "Not verified."}], lines=True)
        main(self.command)
        pred = self.output / "predictions.jsonl"
        gold = self.output / "gold.jsonl"
        p = surveys(pred)["t2-f2"]
        self.assertEqual(p["outline"], ["# Intro"])
        self.assertEqual(p["content"], "Words about retrieval [1].")
        self.assertEqual(p["references"], [{"id": "1", "title": "Toy", "arxiv": "1234.56789"}])
        self.assertNotIn("preamble", surveys(gold)[p["reference_id"]]["content"])
        main(["lexical", "--pred_dir", str(pred), "--ref_dir", str(gold),
              "--output_path", str(self.output / "scores.jsonl")])
        self.assertTrue((self.output / "scores.jsonl").is_file())

    def test_reject_unmatched_citations(self):
        save(self.source / "f2REF.jsonl", [{"id": 1, "arxiv": "other"}], lines=True)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            main(self.command[:-1] + [str(self.source)])
        self.assertFalse(self.output.exists())
