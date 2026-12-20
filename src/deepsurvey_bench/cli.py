"""CLI shared by the console entry point and repository scripts."""
import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from . import analysis, dataset, refinement
from .dataset.collect import collect
from .dataset.legacy import VARIANTS, convert
from .evaluators import academic, surface
from .evaluators.base import batch
from .io import config, index, records, save, surveys
from .llm import Client, name, request


def parser():
    root = argparse.ArgumentParser(prog="deepsurvey")
    sub = root.add_subparsers(dest="task", required=True)

    def cmd(name, *required, optional=()):
        p = sub.add_parser(name)
        for arg in required:
            p.add_argument("--" + arg, required=True, type=Path)
        for arg in optional:
            p.add_argument("--" + arg, type=Path)
        return p

    cmd("academic", "config", "input_dir", "output_path")
    cmd("surface", "config", "pred_dir", "ref_dir", "output_path")
    cmd("lexical", "pred_dir", "ref_dir", "output_path")
    cmd("import-eval", "input", "output_dir").add_argument("--variant", choices=VARIANTS, required=True)
    cmd("refine", "config", "eval_results", "input_dir", "output_dir")
    a = cmd("agreement", "llm_scores", "output_path",
            optional=("human_scores", "surface_scores", "benchmark_scores"))
    a.add_argument("--level", choices=("ordinal", "nominal", "interval"), default="ordinal")
    cmd("summarize", "output_path").add_argument("--runs", type=Path, nargs="+", required=True)
    cmd("audit", "input", "output_path")
    cmd("reliability", "annotations", "output_path").add_argument(
        "--level", choices=("ordinal", "nominal", "interval"), default="ordinal")
    p = cmd("sample", "input_dir", "llm_scores", "output_path")
    p.add_argument("--group", choices=("all", "high", "low"), required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--threshold", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p = cmd("collect", "output_path")
    p.add_argument("--topic", required=True)
    p.add_argument("--limit", type=int, default=50)
    cmd("filter", "input", "output_path")
    cmd("screen", "config", "input", "output_path")
    cmd("parse", "input", "output_path", "pdf_root", optional=("screening",))
    cmd("select", "input", "annotations", "output_dir")
    return root


def pairs(args):
    pred, gold = surveys(args.pred_dir), surveys(args.ref_dir)
    jobs = {}
    for k, s in pred.items():
        ref = s.get("reference_id", k)
        if ref not in gold:
            raise ValueError(f"Missing reference {ref!r}")
        jobs[k] = (s, gold[ref])
    return jobs


def read(path):
    return index(records(path)) if path else None


async def run(args):
    task = args.task
    if task == "agreement":
        result = analysis.analyze(read(args.llm_scores), read(args.human_scores),
                                  read(args.surface_scores), read(args.benchmark_scores), args.level)
        save(args.output_path, result)
    elif task == "sample":
        selected = analysis.sample(read(args.llm_scores), surveys(args.input_dir), args.group,
                                   args.n, args.threshold, args.seed)
        save(args.output_path, selected, lines=True)
    elif task == "reliability":
        save(args.output_path, analysis.reliability(read(args.annotations), args.level))
    elif task == "audit":
        save(args.output_path, analysis.audit(read(args.input)))
    elif task == "summarize":
        save(args.output_path, analysis.summarize([read(path) for path in args.runs]))
    elif task == "collect":
        load_dotenv(Path.cwd() / ".env", interpolate=False)
        save(args.output_path, collect(args.topic, args.limit), lines=True)
    elif task == "filter":
        save(args.output_path, dataset.candidates(records(args.input)), lines=True)
    elif task == "parse":
        screening = read(args.screening)
        rows = read(args.input)
        if screening and rows.keys() != screening.keys():
            raise ValueError("Missing or extra screening decisions")
        good, errors = [], []
        for key, r in rows.items():
            if screening and not screening[key]["survey"]:
                continue
            try:
                good.append(dataset.parse(r, args.pdf_root))
            except (OSError, ValueError) as exc:
                errors.append({"survey_id": key, "error": str(exc)})
        save(args.output_path, good, lines=True)
        save(str(args.output_path)+".rejected.jsonl", errors, lines=True)
        print(f"Parsed {len(good)}, failed {len(errors)}")
    elif task == "select":
        decisions = list(dataset.adjudicate(surveys(args.input), read(args.annotations)))
        for label in ("select", "discard", "review"):
            save(args.output_dir / (label+".jsonl"), (r for r in decisions if r["decision"] == label), lines=True)
    elif task == "import-eval":
        convert(args.input, args.variant, args.output_dir)
    elif task == "lexical":
        save(args.output_path, ({"survey_id": k, **surface.lexical(s["content"], g["content"])}
                                for k, (s, g) in pairs(args).items()), lines=True)
    else:
        cfg = config(args.config)
        runtime = cfg.get("evaluation", cfg)["runtime"]
        # Fail before starting any paid requests if one credential is missing.
        judges = cfg.get("evaluation", cfg)["judges"]
        if task == "screen":
            judges = judges[:1]
        for spec in judges + ([cfg["writer"]] if task == "refine" else []):
            request(spec, "", 1)
        async with Client(runtime) as client:
            settings = dict(cfg, task=task, runtime=runtime)
            if task == "academic":
                await batch(surveys(args.input_dir), settings, args.output_path,
                            lambda s: academic.evaluate(client, cfg, s))
            elif task == "surface":
                models = surface.LocalModels(cfg["surface"])
                await batch(pairs(args), settings, args.output_path,
                            lambda pair: surface.evaluate(client, cfg, models, pair))
            elif task == "screen":
                await batch(read(args.input), settings, args.output_path,
                            lambda item: dataset.screen(client, cfg, item))
            elif task == "refine":
                scores = read(args.eval_results)
                inputs = surveys(args.input_dir)
                for key in inputs:
                    if key not in scores or set(scores[key]["judges"]) != {name(j) for j in judges}:
                        raise ValueError(f"Missing scores or different panel for {key}")
                jobs = {k: (s, scores[k]) for k, s in inputs.items()}
                results = await batch(jobs, settings, args.output_dir / "history.jsonl",
                                      lambda pair: refinement.refine(client, cfg, pair))
                refinement.export(args.output_dir, results)


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "output_path", None):
        paths = [v for k, v in vars(args).items() if isinstance(v, Path) and k not in ("output_path", "pdf_root")]
        for src in paths + getattr(args, "runs", []):
            if src.resolve() == args.output_path.resolve() or (src.is_dir() and src.resolve() == args.output_path.resolve().parent):
                raise ValueError("Input and output must differ")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
