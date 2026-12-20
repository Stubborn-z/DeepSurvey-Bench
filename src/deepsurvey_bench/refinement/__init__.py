"""One or more revision rounds with independent rescoring and rollback."""
from pathlib import Path

from ..evaluators.academic import evaluate
from ..evaluators.base import input_hash, review_input
from ..evaluators.surface import citation_ids
from ..io import digest, dump, save, strings


async def refine(client, cfg, job):
    survey, current = job
    if input_hash(survey) != current["input_hash"] or survey["survey_id"] != current["survey_id"]:
        raise ValueError("Feedback does not match survey")
    evaluation = cfg["evaluation"]
    if cfg["max_rounds"] < 1 or not 1 <= cfg["target"] <= 5:
        raise ValueError("Invalid refinement settings")
    template = evaluation["prompts"]["refinement/revise.txt"]
    ids = {str(r["id"]) for r in survey["references"]}
    before = current["academic_value"]
    history = []

    def validate(response):
        if not response["outline"] or not strings(response["outline"]) or not strings([response["content"]]):
            raise ValueError("Expected a complete survey")
        cites = set(citation_ids(response["content"]))
        if cites - ids or (citation_ids(survey["content"]) and not cites):
            raise ValueError("Unknown or lost citations")

    for _ in range(cfg["max_rounds"]):
        if current["academic_value"] >= cfg["target"]:
            break
        prompt = template + "\n" + dump({"survey": review_input(survey), "scores": current["ensemble_scores"],
                                         "feedback": current["diagnostic_feedback"]})
        response = await client.ask(cfg["writer"], prompt, validate, cfg["max_output_tokens"])
        candidate = dict(survey, content=response["content"], outline=response["outline"])
        candidate.pop("claims", None)  # claims refer to the previous text
        new = await evaluate(client, evaluation, candidate)
        improved = new["academic_value"] > current["academic_value"]
        history.append({"candidate": candidate, "evaluation": new, "accepted": improved})
        if not improved:
            break
        survey, current = candidate, new
    return {"before": before, "after": current["academic_value"], "history": history,
            "survey": survey, "evaluation": current}


def export(out, results):
    for key, r in results.items():
        save(Path(out) / "surveys" / (digest(key) + ".json"), r["survey"])
    save(Path(out) / "scores.jsonl", [r["evaluation"] for r in results.values()], lines=True)
