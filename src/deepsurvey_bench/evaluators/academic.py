from statistics import fmean

from .base import panel

GROUPS = {
    "informational_value": ("OC", "CEC", "DMC"),
    "scholarly_communication_value": ("IC", "CA"),
    "research_guidance_value": ("RG", "FW"),
}
METRICS = tuple(m for group in GROUPS.values() for m in group)


async def evaluate(client, cfg, survey):
    result = await panel(client, cfg, survey, "academic_value", METRICS)
    scores = result["ensemble_scores"]
    result["dimension_avg"] = {k: fmean(scores[m] for m in group) for k, group in GROUPS.items()}
    result["academic_value"] = fmean(scores.values())
    return result
