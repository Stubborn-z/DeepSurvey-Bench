# From survey records to scores

All example records in [examples](examples/) are **synthetic**. They illustrate the format and contain no human study results. The paper describes 178 selected surveys. The existing EVAL archive is a separate collection. It does not constitute the full benchmark release.

## Survey format

The loaders accept a UTF-8 JSON object, a JSON array, JSON Lines (one object per line), or a directory containing such files. IDs must be unique strings within each input. Keep logs and outputs outside input directories. Use one prediction directory per method, backbone and run.

```json
{
  "survey_id": "toy-01",
  "reference_id": "topic-01",
  "topic": "Retrieval",
  "outline": ["1. Approaches", "1.1 Lexical matching"],
  "content": "Lexical matching retrieves exact terms [1].",
  "references": [
    {"id": "1", "title": "Illustrative source", "evidence": "Lexical matching retrieves exact terms."}
  ],
  "claims": [{"text": "Lexical matching retrieves exact terms.", "citations": ["1"]}]
}
```

- Use the same format for generated and reference articles. The gold article is matched by `reference_id`, falling back to `survey_id`. Include heading numbers in the strings to convey nesting. Supply the body without the bibliography for overlap metrics.
- `claims` is optional. For precise evaluation, segment the entire text into atomic claims, including uncited claims with `citations: []`. Otherwise the evaluator uses a sentence splitter with bracket citations such as `[1,2]`, `[1–3]` and `[1][2]`. Abbreviations, author–year citations, math, links and compound claims require preprocessing.
- Each cited reference needs an `evidence` string containing the relevant source passages for NLI. Reference titles, URLs and the human survey are not substitutes. Unknown IDs count against precision. A known reference missing a passage stops evaluation by default. Set `surface.missing_evidence: skip` to report null CR, CP and F1 for that survey. Empty predictions of citations score zero when there are claims.
- The pipeline sends the topic, outline, body and references (including evidence) to the configured judges. Abstract screening sends only titles and abstracts. Use only material you are permitted to share. Do not publish credentials, private feedback or unlicensed full text.

## Metadata for collection

The paper’s extended dataset description lists these 14 fields. Collection fills fields where the source supplies them. Missing metadata stays unknown. See [the appendix, Table 8](https://openreview.net/pdf?id=xcSLYeQbz6#page=15).

| Fields | Meaning |
| --- | --- |
| `literature_review_id`, `literature_review_title` | Source identifier and title |
| `authors`, `abstract`, `category` | Ordered authors, abstract, research fields |
| `date`, `year`, `Conference_journal_name` | Publication date, year and venue |
| `cite_counts`, `influential_citation_count` | Citation counts for this survey |
| `publication`, `h_index`, `citations` | First author's publication count, h-index and citations |
| `all_cites_title` | Reference titles, without guaranteed in-text numbering |

Rebuilding a candidate pool is optional. Start from your metadata exports or query arXiv and Semantic Scholar by topic. A live search uses current citation counts and cannot reconstruct the historical snapshot. Repeat across topics, combining the raw files in a directory before filtering. Observe upstream rate limits and access terms. Set `S2_API_KEY` if required.

```bash
deepsurvey collect --topic "retrieval augmented generation" --limit 50 --output_path outputs/raw/rag.jsonl
deepsurvey filter --input outputs/raw --output_path outputs/candidates.jsonl
deepsurvey screen --config configs/eval_config.yaml --input outputs/candidates.jsonl --output_path outputs/screening.jsonl
```

1. **Filter.** Match survey, review, literature review or overview in the title. Use inclusive dates 2022-01-01 through 2026-06-30. Merge records matching a normalized title, DOI or arXiv ID. This implementation uses the earliest available date and maximum observed citation count. Minimum citations are 40 through 2024 and 20 thereafter. Undated, unverified or uncited records may require manual enrichment. Inspect duplicate matches before proceeding.
2. **Screen.** The first configured judge classifies abstracts and records reasons. Inspect the decisions. The first model is a configurable implementation choice. Keep IDs stable.
3. **Parse.** Add `content` or `pdf` (a path relative to the PDF root) to each accepted candidate record. Save the enriched records in `outputs/enriched.jsonl` retaining all IDs. Supply the curated topic, ordered headings and numbered references where possible. The PDF option extracts text and infers numbered or Markdown headings. Check multi-column reading order, equations, bibliography boundaries and reference IDs by hand. The parser cannot recover scans or guarantee bibliography order. A companion `.rejected.jsonl` lists failed extractions.

```bash
python -m pip install -e ".[pdf]"
deepsurvey parse --input outputs/enriched.jsonl --screening outputs/screening.jsonl --pdf_root data/full/pdfs --output_path outputs/parsed.jsonl
```

4. **Annotate.** Three independent raters assign seven integer grades per survey using the [rubric](../prompts/academic_value/rubric.txt). Follow [this synthetic example](examples/human_annotations.jsonl). Each rater votes to select if their mean is at least 4. Three votes select the survey, zero or one discards it. Two votes produce `review.jsonl` until a senior researcher sets the top-level field `expert_decision` to `select` or `discard` in the annotation file. Rerun selection after adjudication.

```bash
deepsurvey reliability --annotations data/full/annotations.jsonl --output_path outputs/reliability.json
deepsurvey select --input outputs/parsed.jsonl --annotations data/full/annotations.jsonl --output_dir outputs/decisions
```

For a local exercise, replace the collection and screening steps with `deepsurvey filter --input data/examples/candidates.jsonl --output_path outputs/parsed.jsonl`, and use `data/examples/human_annotations.jsonl` for the two commands above. These synthetic records already include full text.

## Import existing experiments

Use the repository's [archived naming guide](https://github.com/Stubborn-z/DeepSurvey-Bench/blob/main/EVAL/OUT/eval_structure.md) to choose one variant. The names below refer to the archive and do not establish which runs contributed to the paper.

| System | GPT-4o | Claude 3.5 Haiku | DeepSeek-V3 |
| --- | --- | --- | --- |
| AutoSurvey | a | a1 | a2 |
| SurveyForge | f | f1 | f2 |
| SurveyX | x | x1 | x2 |

```bash
deepsurvey import-eval --input EVAL/t1 --variant f2 --output_dir outputs/t1-f2
deepsurvey lexical --pred_dir outputs/t1-f2/predictions.jsonl --ref_dir outputs/t1-f2/gold.jsonl --output_path outputs/t1-f2/scores.jsonl
```

Pass the parent directory `EVAL` to process all numbered topic folders for a single variant. Use a distinct output directory per variant. Missing files, malformed records or inconsistent identifier mappings stop conversion. The importer reads only the relevant text and JSON files. It leaves the archive untouched.

- Each prediction such as `t1-f2` links to a reference such as `t1`. The converter reads Markdown headings from the outline files and skips plain-text planning notes. It trims the generated bibliography at a Markdown References or Bibliography heading.
- Reference text comes from the ordered sections of `Paper.json`, excluding the preamble and stopping at the bibliography. Residual LaTeX, headings and parsing errors can affect overlap. Inspect the converted text before comparing experiments.
- Citation IDs and arXiv identifiers come from the generation file. Matching metadata adds titles where available. Supply verified passages separately for citation NLI. Long surveys may exceed a judge's input limit.
- The archived prompts remain under `EVAL/code`. The new pipeline uses the rubric files under `prompts/` and a structured response format. Treat the resulting scores as a new evaluation.

## Analysis inputs

Human ratings for **generated** surveys must use prediction IDs and stable pseudonyms for the three reviewers. Use the same annotation format for dataset curation and for human–model agreement, with separate files for the two populations.

External benchmarks supply one record per prediction, such as `{"survey_id":"toy-01","scores":{"SurveyScope":3.4,"SurGE":4.1}}`. Use higher-is-better scores. Correlations compare each benchmark against the seven-metric academic mean on paired IDs.

For manual audits record integer `[passed, total]` pairs under `factual_correctness`, `claim_evidence_alignment` and `citation_reliability` per surveyed article. See [audit.jsonl](examples/audit.jsonl). Audits require human inspection of the original evidence. The command totals the counts for each property across surveys.
