# Evaluation protocol and reproducibility

The [AAAI paper](../README.md#citation) defines the study design. Its [longer manuscript](https://openreview.net/pdf?id=xcSLYeQbz6) supplies the soft-cardinality formula, citation support rules, metadata fields and additional rubric context. Where editions differ, the AAAI paper takes precedence. The code is a new implementation. It does not include the original execution logs, historical API access or baseline generators.

## Scoring

- **Academic value.** Each model receives a full survey and seven independent rubric criteria in one request. Each criterion requires an integer 1–5 and a concrete diagnostic comment. Average within each criterion over judges. Informational value averages OC, CEC and DMC. Scholarly communication averages IC and CA. Research guidance averages RG and FW. Overall academic value is the unweighted mean of **seven** metrics. This avoids overweighting dimensions with fewer metrics.
- **Surface rubrics.** The same panel grades Coverage, Structure, Relevance and LF plus Guidance, Hierarchy and Logic. The four content grades and three outline grades are averaged separately. Reference quality is citation F1. These three summaries are used for the surface correlations. All underlying scores are retained.
- **Overlap.** ROUGE-L is the F1 of the token-level longest common subsequence. BLEU uses up to four modified n-gram precisions, effective order for short predictions, a brevity penalty and no smoothing. Scores are percentages calculated per survey and then macro-averaged. Lowercase word tokens and individual CJK ideographs are used. These tokenization and aggregation choices affect the values.
- **HSR.** With a unique heading set A, compute S(A) as the sum over headings i of the reciprocal of the sum of cosine similarities between i and all headings j, including i. Use 100 × (S(pred) + S(gold) − S(union)) / S(gold). Clamp negative similarities to zero and bound recall to [0, 100]. Exact duplicates count once. A missing gold outline is an error. The encoder is configurable.
- **Citations.** For a claim, h is binary textual entailment by the concatenated cited passages, false for empty evidence. CR is the fraction of claims jointly supported. CP counts a citation only when the whole set supports the claim and either the single passage suffices or removing it breaks support. Divide by the number of cited IDs across claims, counting repeated IDs once per claim. F1 is the harmonic mean. See [ALCE](https://github.com/princeton-nlp/ALCE). The default TRUE model requires substantial memory. Use a compatible binary seq2seq checkpoint producing 0 or 1 if changing it. Never truncate evidence silently.
- **Experimental settings.** The historical ensemble used GPT-5.2, Gemini-3-Pro-Preview and Claude-4-Sonnet at temperature 0. Provider availability changes. The supplied adapter uses Chat Completions, Gemini generateContent and Anthropic Messages. Configure a literal `model` in place of `model_env` to pin a snapshot. For a trusted OpenAI-compatible service, set `base_url` (including the API version) and a separate `key_env` on that judge. A model without temperature support may require `omit_temperature: true`, which changes the protocol. Use a separate evaluation directory and report substitutions.
- **Versioning.** The prompts here are newly written five-level anchors based on the paper. Joint requests, exact prompts, title normalization, claim splitting, encoder and NLI selection, thresholds for sampling generated articles and the refinement acceptance rule are explicit implementation choices. Report these settings, API versions, raw outputs and data snapshot alongside comparisons. A temperature of zero does not guarantee identical results.

## Analysis and improvement

Run the following from the repository root after academic and surface scoring. Substitute your study files for the synthetic inputs.

```bash
python scripts/compute_agreement.py --llm_scores outputs/academic.jsonl --human_scores data/examples/human_annotations.jsonl --surface_scores outputs/surface.jsonl --output_path outputs/agreement.json
deepsurvey summarize --runs outputs/academic.jsonl --output_path outputs/table3.json
deepsurvey summarize --runs outputs/surface.jsonl --output_path outputs/table2.json
```

- Provide several files after `--runs` for repeated runs of one method and backbone. ID sets and judge names must match. The means weight runs and surveys equally for complete panels. Each metric reports its own number of available values.
- The agreement report contains all human–human, judge–judge and human–judge unweighted Cohen κ pairs per metric on the annotated subset. It reports averages by metric and by rater pair. Krippendorff α is computed for each metric and pooled over survey–metric units. The default distance is ordinal, with `--level interval` and `--level nominal` alternatives. Constant vectors and other undefined statistics give null. Analyses do not count missing values as zeros.
- Pass `--benchmark_scores FILE` for cross-benchmark rankings. The report includes Kendall τ-b, Spearman ρ and Pearson r with matched counts. For a 40-survey study, supply the same 40 IDs to each correlation analysis. A complete surface file uses every matched ID, even when human scores are available for fewer surveys.

```bash
deepsurvey sample --group high --threshold 4 --n 40 --seed 42 --llm_scores outputs/academic.jsonl --input_dir data/full/generated --output_path outputs/high.jsonl
deepsurvey sample --group low --threshold 4 --n 40 --seed 42 --llm_scores outputs/academic.jsonl --input_dir data/full/generated --output_path outputs/low.jsonl
deepsurvey audit --input data/full/audit.jsonl --output_path outputs/table7.json
python scripts/run_refinement.py --config configs/refine_config.yaml --eval_results outputs/academic.jsonl --input_dir outputs/low.jsonl --output_dir outputs/refined
```

Use `--group all` for an unstratified sample. High means at or above the threshold. A request exceeding the number of eligible surveys fails. The study used 40 examples per analysis. The toy files are too small for those commands.

The writer sees the prior draft, per-metric scores and judge feedback. Every revision is rescored. The best draft is retained on a regression or tie, and the loop stops on the target, a non-improvement or the round limit. History stores the before/after scores and candidates including rejected ones. The writer cannot add new reference IDs. Recheck retained citations manually because a valid ID alone does not establish support. Re-annotate claims if using explicit claim segmentation after rewriting.

## Operational notes

Start a new output file when changing inputs, models, prompts or runtime configuration. Checkpointing uses a hash of the full job and settings. Completed surveys survive interruptions and malformed responses. Unfinished panels may incur charges again. Use one process per output file. Large surveys must fit all configured context windows. Review errors or adjust output limits instead of silently dropping sections. No automatic retries occur for authorization or other non-transient HTTP errors.
