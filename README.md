<div align="center">

# DeepSurvey-Bench: Evaluating Academic Value of Automatically Generated Scientific Surveys

[![Paper](https://img.shields.io/badge/AAAI%202027-Paper-b31b1b.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg)](#)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-DeepSurvey--Bench-yellow.svg)](#dataset)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

**Guo-Biao Zhang¹**, **Xian-Ling Mao¹\***, **Ding-Yuan Liu¹**, **Da-Yi Wu¹**, **Tian Lan¹**, **Yi-Fan Lu¹**, **Huihui Li²**, **Heyan Huang¹**

¹ School of Computer Science and Technology, Beijing Institute of Technology  
² School of Computer Science, Guangdong Polytechnic Normal University  

[Overview](#overview) • [Dataset](#dataset) • [Evaluation Criteria](#evaluation-criteria) • [Benchmark Results](#benchmark-results) • [Repository Structure](#repository-structure) • [Quick Start](#quick-start) • [Citation](#citation)

</div>

---

## 🔥 News

- **[2026.12]** 🎉 *DeepSurvey-Bench* has been accepted to **AAAI 2027**!
- **[2026.12]** 🚀 Released the benchmark dataset, evaluation rubrics, and Multi-LLM-as-a-Judge codebase.

---

## 📖 Overview

Existing benchmarks for automated scientific survey generation primarily rely on limited selection heuristics (e.g., citation count or structural coherence) and surface-level evaluation metrics (e.g., ROUGE, BLEU, coverage, and reference relevance). As a result, they fail to reliably measure the deeper **academic value** of generated surveys.

**DeepSurvey-Bench** addresses these limitations through two core pillars:
1. **Academic-Value Annotated Benchmark Dataset**: 178 high-quality human-written surveys spanning 4 primary disciplines and 17 research topics, curated via automated filtering and expert human annotation (**Krippendorff's $\alpha = 0.84$**).
2. **Multi-Dimensional Academic Value Evaluation Framework**: A unified **3-dimension, 7-metric** rubric evaluated via a reproducible **Multi-LLM-as-a-Judge** ensemble (`GPT-5.2`, `Gemini-3-Pro-Preview`, and `Claude-4-Sonnet` with `temperature=0`), achieving strong alignment with human experts (**Cohen's $\kappa > 0.80$**) and enabling fine-grained diagnostic survey refinement.

<div align="center">
  <img src="assets/fig1_comparison.png" width="90%" alt="Comparison between existing benchmarks and DeepSurvey-Bench"/>
  <p><em>Figure 1: Comparison between existing survey generation benchmarks and DeepSurvey-Bench.</em></p>
</div>

---

## 📊 Dataset

DeepSurvey-Bench is constructed via a three-stage pipeline: **Initial Survey Collection** (1,125 candidates from arXiv & Semantic Scholar, Jan 2022 – Jun 2026) → **LLM Verification & Full-Text Parsing** (446 surveys with enriched metadata) → **Expert Human Annotation** (178 retained surveys with average academic value score $\ge 4.0$).

<div align="center">
  <img src="assets/fig2_pipeline.png" width="92%" alt="Dataset construction pipeline"/>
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

<div align="center">
  <img src="assets/fig3_topic_distribution.png" width="75%" alt="Topic distribution across science domains"/>
  <p><em>Figure 3: Topic distribution of DeepSurvey-Bench across scientific domains.</em></p>
</div>

---

## 🧭 Evaluation Criteria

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

## 🏆 Benchmark Results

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

- **Strong Human–LLM Alignment**: Average Cohen's $\kappa$ exceeds **0.80** across LLM–LLM, Human–Human, and Human–LLM evaluator pairs over all 7 academic value metrics.
- **Beyond Surface-Level Metrics**: Surface-level quality exhibits only weak correlation with academic value ($r < 0.40, \rho < 0.40$), confirming that existing metrics miss substantive scholarly depth.
- **High Evidence Integrity**: Manual auditing of 40 high-scoring surveys confirms **94%** factual correctness, **91%** claim–evidence alignment, and **93%** citation reliability.
- **Actionable Refinement**: Diagnostic feedback from DeepSurvey-Bench consistently improves low-scoring surveys across all 7 academic value metrics (e.g., `OC`: 3.00 → 3.65, `IC`: 3.10 → 3.80, `CA`: 2.95 → 3.70).

---

## 📂 Repository Structure

```text
DeepSurvey-Bench/
├── assets/                       # Paper figures for README documentation
├── configs/                      # YAML configs for judges, metrics, and refinement
│   ├── eval_config.yaml          # Multi-LLM judge models, temperature=0, concurrency
│   └── refine_config.yaml        # Benchmark-guided refinement settings
├── data/                         # Dataset schema, toy samples, and download scripts
│   ├── examples/                 # Minimal runnable samples (ground_truth + generated)
│   └── README.md                 # Schema specification for the 14 metadata fields
├── prompts/                      # Versioned prompt templates & 1–5 scoring rubrics
│   ├── filtering/                # Abstract survey-verification prompt
│   ├── surface_quality/          # Content & outline quality judge prompts
│   ├── academic_value/           # 7 academic value metric prompts & rubrics
│   └── refinement/               # Benchmark-guided diagnostic refinement prompts
├── src/
│   └── deepsurvey_bench/
│       ├── llm/                  # Unified async LLM client (OpenAI, Gemini, Anthropic)
│       ├── dataset/              # Collection, parsing, deduplication & data loader
│       ├── evaluators/
│       │   ├── base.py           # Abstract BaseEvaluator with JSONL checkpointing
│       │   ├── surface/          # ROUGE/BLEU, HSR, ALCE citation F1, LLM surface judges
│       │   └── academic/         # Multi-LLM-as-a-judge ensemble for 7 academic metrics
│       ├── refinement/           # Diagnostic feedback extraction & iterative refiner
│       └── analysis/             # Krippendorff's alpha, Cohen's kappa, Kendall/Spearman
├── scripts/                      # One-click CLI entrypoints
│   ├── run_surface_eval.py
│   ├── run_academic_eval.py
│   ├── run_refinement.py
│   └── compute_agreement.py
├── .env.example                  # Template for API keys
├── pyproject.toml                # Package metadata & dependencies
└── README.md
```

---

## ⚡ Quick Start

### 1. Environment & Installation

```bash
git clone [https://github.com/Stubborn-z/DeepSurvey-Bench.git](https://github.com/Stubborn-z/DeepSurvey-Bench.git)
cd DeepSurvey-Bench

conda create -n deepsurvey python=3.10 -y
conda activate deepsurvey
pip install -e .
```

### 2. Configure API Keys & Judge Settings

Copy the environment template and set the API keys for the Multi-LLM judge ensemble:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_openai_api_key
GEMINI_API_KEY=your_gemini_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

Adjust judge models, concurrency, and deterministic decoding (`temperature: 0.0`) in `configs/eval_config.yaml`:

```yaml
judges:
  - provider: openai
    model: gpt-5.2
    temperature: 0.0
  - provider: google
    model: gemini-3-pro-preview
    temperature: 0.0
  - provider: anthropic
    model: claude-4-sonnet
    temperature: 0.0

runtime:
  max_concurrency: 5
  max_retries: 3
  resume_from_checkpoint: true
```

### 3. Prepare Dataset & Input Format

You can test the pipeline immediately using the bundled toy samples in `data/examples/`, or download the full 178-survey dataset once hosted:

```bash
# Option A: Verify bundled toy examples
ls data/examples/

# Option B: Download full DeepSurvey-Bench dataset (update repo ID once released)
# huggingface-cli download Stubborn-z/DeepSurvey-Bench --local-dir data/full
```

Each generated survey JSON file in `--input_dir` should follow this schema:

```json
{
  "survey_id": "rag_llm_2025_001",
  "topic": "Retrieval-Augmented Generation for Large Language Models",
  "outline": ["1. Introduction", "2. Taxonomy of RAG", "3. Benchmarks and Metrics", "4. Open Challenges"],
  "content": "Full markdown or plain-text survey body with in-text citations [1]...",
  "references": [
    {"id": "1", "title": "...", "authors": ["..."], "year": 2024}
  ]
}
```

### 4. Run Evaluation

#### A. Academic Value Evaluation (Multi-LLM-as-a-Judge)

Evaluates all 7 academic value metrics (`OC`, `CEC`, `DMC`, `IC`, `CA`, `RG`, `FW`) across the configured judge ensemble and saves per-survey checkpoints to JSONL:

```bash
python scripts/run_academic_eval.py \
  --config configs/eval_config.yaml \
  --input_dir data/examples/generated_surveys \
  --output_path outputs/academic_scores.jsonl
```

#### B. Surface-Level Quality Evaluation

Computes Content Quality (`ROUGE-L`, `BLEU`, LLM 4-dim), Outline Quality (`HSR`, LLM 3-dim), and Reference Quality (`CP`, `CR`, `F1`):

```bash
python scripts/run_surface_eval.py \
  --config configs/eval_config.yaml \
  --pred_dir data/examples/generated_surveys \
  --ref_dir data/examples/ground_truth \
  --output_path outputs/surface_scores.jsonl
```

#### C. Inter-Evaluator Agreement & Correlation Analysis

Computes Cohen's $\kappa$, Krippendorff's $\alpha$, and Kendall's $\tau$ / Spearman's $\rho$ between LLM judges, human annotations, or surface-level vs. academic-value scores:

```bash
python scripts/compute_agreement.py \
  --llm_scores outputs/academic_scores.jsonl \
  --human_scores data/examples/human_annotations.jsonl \
  --surface_scores outputs/surface_scores.jsonl \
  --output_path outputs/agreement_report.json
```

#### D. Benchmark-Guided Survey Refinement

Uses diagnostic feedback from academic value evaluation to iteratively refine low-scoring surveys:

```bash
python scripts/run_refinement.py \
  --config configs/refine_config.yaml \
  --eval_results outputs/academic_scores.jsonl \
  --input_dir data/examples/generated_surveys \
  --output_dir outputs/refined_surveys
```

### 5. Example Evaluation Output

Each line in `outputs/academic_scores.jsonl` stores the per-judge breakdown, ensemble averages, and diagnostic rationales:

```json
{
  "survey_id": "rag_llm_2025_001",
  "ensemble_scores": {
    "OC": 3.67, "CEC": 3.83, "DMC": 3.50,
    "IC": 3.67, "CA": 3.33,
    "RG": 3.83, "FW": 4.00
  },
  "dimension_avg": {
    "informational_value": 3.67,
    "scholarly_communication_value": 3.50,
    "research_guidance_value": 3.92
  },
  "diagnostic_feedback": {
    "CA": "Lacks root-cause analysis explaining why modular RAG outperforms naive RAG on multi-hop benchmarks."
  }
}
```

---

## 📝 Citation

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
