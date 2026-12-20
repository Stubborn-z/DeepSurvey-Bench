<div align="center">

# DeepSurvey-Bench: Evaluating Academic Value of Automatically Generated Scientific Surveys

[![Paper](https://img.shields.io/badge/AAAI%202027-Paper-b31b1b.svg)](#citation)
[![Data format](https://img.shields.io/badge/Data-Schema%20%26%20examples-16856b.svg)](data/README.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

**Guo-Biao Zhang¹**, **Xian-Ling Mao¹\***, **Ding-Yuan Liu¹**, **Da-Yi Wu¹**, **Tian Lan¹**, **Yi-Fan Lu¹**, **Huihui Li²**, **Heyan Huang¹**

¹ School of Computer Science and Technology, Beijing Institute of Technology<br>
² School of Computer Science, Guangdong Polytechnic Normal University

[Overview](#overview) • [Dataset](#dataset) • [Evaluation Criteria](#evaluation-criteria) • [Benchmark Results](#benchmark-results) • [Repository Structure](#repository-structure) • [Quick Start](#quick-start) • [Citation](#citation)

</div>

---

## 🔥 News

- **[2026.12]** 🎉 *DeepSurvey-Bench* has been accepted to **AAAI 2027**!
- **[2026.12]** 🚀 Added the reference implementation, scoring rubrics and synthetic examples. The 178-survey corpus and original human ratings are not bundled.

---

## Overview

Existing benchmarks for automated scientific survey generation primarily rely on limited selection heuristics (e.g., citation count or structural coherence) and surface-level evaluation metrics (e.g., ROUGE, BLEU, coverage, and reference relevance). As a result, they fail to reliably measure the deeper **academic value** of generated surveys.

**DeepSurvey-Bench** addresses these limitations through two core pillars:
1. **Academic-Value Annotated Benchmark Dataset**: 178 high-quality human-written surveys spanning 4 primary disciplines and 17 research topics, curated via automated filtering and expert human annotation (**Krippendorff's $\alpha = 0.84$**).
2. **Multi-Dimensional Academic Value Evaluation Framework**: A unified **3-dimension, 7-metric** rubric evaluated via a **Multi-LLM-as-a-Judge** ensemble (`GPT-5.2`, `Gemini-3-Pro-Preview`, and `Claude-4-Sonnet` with `temperature=0`), achieving strong alignment with human experts (**Cohen's $\kappa > 0.80$**) and enabling fine-grained diagnostic survey refinement.

<div align="center">
  <img src="assets/2.png" width="90%" alt="Comparison between existing benchmarks and DeepSurvey-Bench"/>
  <p><em>Figure 1: Comparison between existing survey generation benchmarks and DeepSurvey-Bench.</em></p>
</div>

---

## Dataset

DeepSurvey-Bench is constructed via a three-stage pipeline: **Initial Survey Collection** (1,125 candidates from arXiv & Semantic Scholar, Jan 2022 – Jun 2026) → **LLM Verification & Full-Text Parsing** (446 surveys with enriched metadata) → **Expert Human Annotation** (178 retained surveys after voting and expert adjudication).

<div align="center">
  <img src="assets/3.png" width="92%" alt="Dataset construction pipeline"/>
  <p><em>Figure 2: Three-stage dataset construction pipeline of DeepSurvey-Bench.</em></p>
</div>

### Comparison with Existing Benchmarks

| Benchmark | Domains | # Surveys | Avg. Citations | # Metadata Types | Academic Value Annotation | Surface-Level Evaluation | Academic Value Evaluation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SurveyScope | CS | 46 | 195.87 | 10 | ❌ | ✅ | ❌ |
| SurveyBench | CS | 100 | 220.17 | 7 | ❌ | ✅ | ❌ |
| SurGE | CS | 205 | 275.80 | 9 | ❌ | ✅ | ❌ |
| **DeepSurvey-Bench (Ours)** | **Mixed** | **178** | **235.69** | **14** | **✅** | **✅** | **✅** |

- **Scale**: **178** annotated surveys, **4,342** outline sections, and **8,436** reference-list entries.
- **Interdisciplinary Coverage**: Computer Science, Physics, Medicine, and Electronic Systems across **17** topics (e.g., *LLMs Evaluation/Safety*, *Medical Imaging & Healthcare*, *Retrieval & RAG*, *Autonomous Driving*, *Graph Neural Networks*, *6G/Edge AI*).

---

## Evaluation Criteria

DeepSurvey-Bench evaluates both **Surface-Level Quality** and **Academic Value**:

### 1. Academic Value Metrics (Core, 1–5 Scale)

| Dimension | Metric | Abbr. | Description |
| :--- | :--- | :---: | :--- |
| **Informational Value** | Objective Clarity | `OC` | Clarity of the survey's core research objectives and scope. |
| | Classification–Evolution Coherence | `CEC` | Clarity of methodological taxonomy and technological evolution. |
| | Dataset & Metric Coverage | `DMC` | Coverage of benchmark datasets and rationality of evaluation metrics. |
| **Scholarly Communication Value** | In-depth Comparison | `IC` | Systematic comparison of methods, detailing respective strengths and weaknesses. |
| | Critical Analysis | `CA` | Critical interpretation explaining the underlying reasons for performance/design differences. |
| **Research Guidance Value** | Research Gap | `RG` | Identification and analysis of unresolved challenges and current limitations. |
| | Future Work | `FW` | Forward-looking, actionable future research directions grounded in existing gaps. |

### 2. Surface-Level Quality Metrics

- **Content Quality**: `ROUGE-L`, `BLEU`, and LLM-as-a-judge (1–5) on *Coverage*, *Structure*, *Relevance*, and *Language Fluency*.
- **Outline Quality**: `Heading Soft Recall (HSR)` and LLM-as-a-judge (1–5) on *Guidance for Content Generation*, *Hierarchical Clarity*, and *Logical Coherence*.
- **Reference Quality**: `Citation Precision (CP)`, `Citation Recall (CR)`, and `F1` following ALCE.

---

## Benchmark Results

These are the results reported in the AAAI paper. The bundled examples are for testing the software only.

### Academic Value Evaluation (Dimension Averages, 1–5 Scale)

Evaluated via the **Multi-LLM-as-a-Judge** ensemble (`GPT-5.2`, `Gemini-3-Pro-Preview`, `Claude-4-Sonnet`, `temperature=0`).

| Backbone | Method | Informational Value (Avg) | Scholarly Comm. Value (Avg) | Research Guidance Value (Avg) |
| :--- | :--- | :---: | :---: | :---: |
| **GPT-4o** | AutoSurvey | 3.65 | 3.31 | 3.83 |
| | **SurveyX** | **3.88** | **3.60** | **3.99** |
| | SurveyForge | 3.59 | 3.51 | 3.90 |
| **Claude-3.5-Haiku** | AutoSurvey | 3.29 | 3.17 | 3.68 |
| | **SurveyX** | **3.49** | 3.34 | **3.90** |
| | SurveyForge | 3.38 | **3.40** | 3.75 |
| **DeepSeek-v3** | AutoSurvey | 3.41 | 3.38 | 3.84 |
| | **SurveyX** | **3.58** | **3.51** | **3.92** |
| | SurveyForge | 3.47 | 3.33 | 3.90 |
| *Reference* | **Human-Written Upper Bound** | **4.67** | **4.63** | **4.71** |

### Key Validation Findings

- **Strong Human–LLM Alignment**: Mean Cohen’s $\kappa$ across the seven academic metrics exceeds **0.80** in each evaluator group.
- **Beyond Surface-Level Metrics**: Surface-level quality exhibits only weak correlation with academic value ($r < 0.40, \rho < 0.40$), confirming that existing metrics miss substantive scholarly depth.
- **High Evidence Integrity**: Manual auditing of 40 high-scoring surveys confirms **94%** factual correctness, **91%** claim–evidence alignment, and **93%** citation reliability.
- **Actionable Refinement**: Diagnostic feedback from DeepSurvey-Bench consistently improves low-scoring surveys across all 7 academic value metrics (e.g., `OC`: 3.00 → 3.65, `IC`: 3.10 → 3.80, `CA`: 3.10 → 3.70).

---

## Repository Structure

| Resource | Purpose |
| --- | --- |
| [AutoSurvey](https://github.com/Stubborn-z/DeepSurvey-Bench/tree/main/AutoSurvey-main) · [SurveyX](https://github.com/Stubborn-z/DeepSurvey-Bench/tree/main/SurveyX-main) · [SurveyForge](https://github.com/Stubborn-z/DeepSurvey-Bench/tree/main/SurveyForge-main) | Existing baseline implementations with their own environments |
| [EVAL](https://github.com/Stubborn-z/DeepSurvey-Bench/tree/main/EVAL) · [Import guide](data/README.md#import-existing-experiments) | Archived outputs for 20 topic folders and a converter for paired evaluation |
| [Data guide](data/README.md) · [Examples](data/examples/) | Input schema, candidate collection, parsing, filtering and annotation |
| [Evaluation settings](configs/eval_config.yaml) · [Refinement settings](configs/refine_config.yaml) | Model selection, concurrency, retries and iteration policy |
| [Prompts](prompts/) | Five-point anchors, abstract screening and revision instructions |
| [Evaluators](src/deepsurvey_bench/evaluators/) · [Model adapters](src/deepsurvey_bench/llm/) | Academic grades, surface metrics and JSONL checkpoints |
| [Analysis](src/deepsurvey_bench/analysis/) · [Refinement](src/deepsurvey_bench/refinement/) | Agreement, correlations, audits, sampling and feedback-based revision |
| [Protocol](docs/protocol.md) · [Tests](tests/) | Formulae, implementation choices, example commands and offline integration tests |

## Quick Start

### 1. Install and run locally

Use Python 3.10 or newer in a fresh virtual environment. Run commands from the repository root. The first example computes actual ROUGE-L and BLEU on three small synthetic survey pairs. It needs no API keys or model downloads.

```bash
git clone https://github.com/Stubborn-z/DeepSurvey-Bench.git
cd DeepSurvey-Bench
python -m pip install -e .
deepsurvey lexical --pred_dir data/examples/generated_surveys --ref_dir data/examples/ground_truth --output_path outputs/lexical.jsonl
python -m unittest discover -s tests -v
```

The offline integration tests simulate provider responses and local neural models. They check the pipeline without producing research results. Run `deepsurvey --help` for the command list.

**Try an archived survey.** Run these commands to evaluate AutoSurvey on the first topic in this repository. See the [import guide](data/README.md#import-existing-experiments) for the nine variants and preprocessing limits.

```bash
deepsurvey import-eval --input EVAL/t1 --variant a --output_dir outputs/t1-a
deepsurvey lexical --pred_dir outputs/t1-a/predictions.jsonl --ref_dir outputs/t1-a/gold.jsonl --output_path outputs/t1-a/scores.jsonl
```

### 2. Configure judges

Copy [.env.example](.env.example) to `.env` and set each provider key and model ID. Select models available to your accounts. The original [Gemini preview](https://ai.google.dev/gemini-api/docs/deprecations) and [Claude Sonnet 4](https://platform.claude.com/docs/en/about-claude/model-deprecations) have been retired on their respective public APIs. No replacement is selected automatically. The [evaluation config](configs/eval_config.yaml) allows a smaller panel for development. Report any changes when comparing scores.

**Cost and data sharing.** Live commands send survey text to the configured providers and may incur charges. Never commit your local environment file. Check your account limits before running a large collection.

### 3. Evaluate generated surveys

Use the [input schema](data/README.md#survey-format). Each generated survey needs an ID, topic, outline, body and reference list. Supply source passages for citation evaluation. For the historical baseline comparisons, generate articles with the original baseline systems and evaluate one method, backbone and run at a time.

```bash
python scripts/run_academic_eval.py --config configs/eval_config.yaml --input_dir data/examples/generated_surveys --output_path outputs/academic.jsonl
deepsurvey summarize --runs outputs/academic.jsonl --output_path outputs/academic_summary.json
```

Each line contains individual judges' grades and feedback, seven ensemble scores, three dimension means, the overall academic value and a configuration fingerprint. Rerunning the same command skips completed surveys. Use a fresh output path after changing the inputs or settings.

For full surface evaluation install the optional local models. Check the device and available memory before running the default XXL entailment model. First use downloads the models from Hugging Face. The lighter `lexical` command above remains available independently.

```bash
python -m pip install -e ".[models]"
python scripts/run_surface_eval.py --config configs/eval_config.yaml --pred_dir data/examples/generated_surveys --ref_dir data/examples/ground_truth --output_path outputs/surface.jsonl
```

### 4. Analyze and improve

```bash
python scripts/compute_agreement.py --llm_scores outputs/academic.jsonl --human_scores data/examples/human_annotations.jsonl --surface_scores outputs/surface.jsonl --output_path outputs/agreement.json
python scripts/run_refinement.py --config configs/refine_config.yaml --eval_results outputs/academic.jsonl --input_dir data/examples/generated_surveys --output_dir outputs/refined
```

The sample annotation file contains simulated ratings. Replace it with your independent evaluations for an actual study. Inspect `outputs/refined/history.jsonl` for revision attempts and `outputs/refined/surveys/` for the retained drafts. See the [protocol and reproduction guide](docs/protocol.md) for sampling, evidence audits, repeated runs and the limits of this implementation.

---

## Citation

If you find **DeepSurvey-Bench** useful for your research, please consider citing our paper:

```bibtex
@inproceedings{zhang2027deepsurveybench,
  title     = {DeepSurvey-Bench: Evaluating Academic Value of Automatically Generated Scientific Surveys},
  author    = {Zhang, Guo-Biao and Mao, Xian-Ling and Liu, Ding-Yuan and Wu, Da-Yi and Lan, Tian and Lu, Yi-Fan and Li, Huihui and Huang, Heyan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## 🙏 Acknowledgments

This work was supported by the National Key Research and Development Program of China (No. 2024YFF0908200). We thank the authors of AutoSurvey, SurveyX, SurveyForge, and ALCE for making their code and evaluation tools publicly available.
