<h1 align="center">DeepSurvey-Bench</h1>

<p align="center"><strong>Evaluating Academic Value of Automatically Generated Scientific Surveys</strong></p>

<p align="center">
Guo-Biao Zhang, Xian-Ling Mao, Ding-Yuan Liu, Da-Yi Wu,<br>
Tian Lan, Yi-Fan Lu, Huihui Li, and Heyan Huang<br>
Beijing Institute of Technology · Guangdong Polytechnic Normal University
</p>

<p align="center">
<a href="https://arxiv.org/abs/2601.15307v2">arXiv preprint</a> ·
<a href="#benchmark-dataset">Dataset overview</a> ·
<a href="#evaluation-rubric">Rubric</a> ·
<a href="#repository-guide">Repository guide</a> ·
<a href="#citation">Citation</a>
</p>

## Overview

DeepSurvey-Bench evaluates the academic value of automatically generated scientific surveys. It combines human-annotated reference surveys with a multi-LLM judging protocol that assesses how clearly a survey organizes knowledge, how deeply it compares methods, and how well it identifies directions for future research.

<p align="center"><img src="benchmark-overview.png" width="760" alt="Comparison of benchmark construction and evaluation workflows, highlighting human annotation and multiple LLM judges in DeepSurvey-Bench"></p>

*Figure 1 from the camera-ready manuscript. DeepSurvey-Bench incorporates academic-value criteria into both dataset construction and evaluation.*

## Benchmark dataset

| Measure | Count |
| --- | ---: |
| Annotated human-written surveys | 178 |
| Research topics | 17 |
| Outline sections | 4,342 |
| Reference-list entries | 8,436 |

The reference surveys span computer science, physics, medicine, and electronic systems. Three annotators assessed academic value during dataset construction, with Krippendorff’s α of **0.84**.

## Evaluation rubric

| Dimension | Metric | What it assesses |
| --- | --- | --- |
| Informational value | Objective Clarity (OC) | How clearly the survey states its research objectives |
| Informational value | Classification–Evolution Coherence (CEC) | How clearly it classifies methods and explains technological evolution |
| Informational value | Dataset & Metric Coverage (DMC) | How well it covers datasets and explains the choice of evaluation metrics |
| Scholarly communication value | In-depth Comparison (IC) | How systematically it compares methods and their trade-offs |
| Scholarly communication value | Critical Analysis (CA) | How well it explains the reasons behind differences between methods |
| Research guidance value | Research Gap (RG) | How well it identifies and analyzes unresolved problems |
| Research guidance value | Future Work (FW) | How well it proposes directions rooted in research gaps and practical needs |

## Main results

The manuscript compares AutoSurvey, SurveyX, and SurveyForge across three generation backbones. The table shows the GPT-4o runs and the human-written reference from Table 3. Each column reports the mean score for that dimension on a 1–5 scale.

| Method | Informational | Scholarly communication | Research guidance |
| --- | ---: | ---: | ---: |
| AutoSurvey | 3.65 | 3.31 | 3.83 |
| SurveyX | 3.88 | 3.60 | 3.99 |
| SurveyForge | 3.59 | 3.51 | 3.90 |
| Human-written reference | 4.67 | 4.63 | 4.71 |

- **Evaluator agreement.** The three LLM judges averaged 0.85–0.86 Cohen’s κ against human ratings across the seven metrics.
- **Surface quality and academic value.** Pearson correlations between academic value and outline, content, or reference quality ranged from 0.20 to 0.36 in the paper’s correlation analysis.
- **Evidence integrity.** In a manual audit of 40 generated surveys with high academic-value scores, factual correctness was 94%, claim–evidence alignment was 91%, and citation reliability was 93%.
- **Benchmark-guided refinement.** In a separate experiment on 40 low-scoring surveys, revisions guided by diagnostic feedback improved scores across all seven metrics under the LLM ensemble.

## Repository guide

| Path | Contents |
| --- | --- |
| [`EVAL/`](EVAL/) | Evaluation files |
| [`AutoSurvey-main/`](AutoSurvey-main/) | AutoSurvey baseline |
| [`SurveyForge-main/`](SurveyForge-main/) | SurveyForge baseline and usage documentation |
| [`SurveyX-main/`](SurveyX-main/) | SurveyX baseline and usage documentation |
| [`install-tl-20251123/`](install-tl-20251123/) | TeX Live installer files |

Start with the baseline’s own documentation for setup and generation. The manuscript describes the dataset format in Appendix A.3 and the experiments in Section 6 and Appendix C.

## Citation

This README follows the camera-ready manuscript. The [arXiv preprint](https://arxiv.org/abs/2601.15307v2) has its own author list.

```bibtex
@misc{zhang2026deepsurveybench,
  title         = {{DeepSurvey-Bench}: Evaluating Academic Value of Automatically Generated Scientific Surveys},
  author        = {Zhang, Guo-Biao and Mao, Xian-Ling and Liu, Ding-Yuan and Wu, Da-Yi and Lan, Tian and Li, Huihui and Huang, Heyan},
  year          = {2026},
  eprint        = {2601.15307v2},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2601.15307v2}
}
```

## Contact

For questions about the paper, contact the corresponding author, [Xian-Ling Mao](mailto:maoxl@bit.edu.cn).
