# Cascade (qwen3.8) vs manual baseline vs multi-agent gpt-5.4 on the 2026-11-25 papers, against the adjudicated ground truth

Run: cascade v2, Arm A = simple prompt qwen3.8:27b, Arm B = production workflow in pipeline mode,
qwen3.8:27b for Tier 3 and the judge; Slurm arrays 8862755 (pk-individual, 6 papers) and 8862756
(pk-summary, 13 papers), 2026-12-03, every task exit 0, 2-9 min of A100 time per paper. Outputs:
`tabular-data-curated-data/2026-11-25/<cell>/cascade_qwen38/<pmid>_cascade-qwen38.csv` (scratch + home mirror).
Scored afterwards (GPU job 8864160, `adjudication/tools/score_three.py`) against the ground truth of
`docs/ground_truth_adjudication_2026-11-25.md`, **which is not yet finalised** - the numbers below move
if the open scope decisions (doses, IQR encoding) change. Row-level diffs of the cascade against the
truth: `adjudication/cascade_vs_truth/<cell>/<pmid>.md`.

![strict F1 per paper, three sources](figures/02_three_sources_vs_ground_truth.png)

The manual bars are an upper reference, not a competitor: the ground truth starts from the corrected
manual rows.

## Per paper

### pk-individual

| pmid | truth rows | manual F1 | MAS gpt-5.4 F1 | cascade qwen3.8 F1 | cascade rows | truth rows cascade misses | cascade rows not in truth | paired but below threshold |
|---|---|---|---|---|---|---|---|---|
| 10417489 | 78 | 0.987 | 1.000 | 0.000 | 78 | 78 | 78 | 78 |
| 17380592 | 28 | 0.964 | 0.833 | 0.000 | 31 | 28 | 31 | 28 |
| 20960017 | 60 | 1.000 | 1.000 | 0.906 | 68 | 2 | 10 | 1 |
| 24989434 | 84 | 0.988 | 1.000 | 1.000 | 84 | 0 | 0 | 0 |
| 27180885 | 234 | 0.996 | 0.866 | 0.761 | 273 | 41 | 80 | 30 |
| 9643618 | 22 | 0.927 | 0.900 | 1.000 | 22 | 0 | 0 | 0 |
| **mean / total** | 506 | 0.977 | 0.933 | 0.611 | 556 | | | |

### pk-summary

| pmid | truth rows | manual F1 | MAS gpt-5.4 F1 | cascade qwen3.8 F1 | cascade rows | truth rows cascade misses | cascade rows not in truth | paired but below threshold |
|---|---|---|---|---|---|---|---|---|
| 10417489 | 17 | 0.970 | 1.000 | 0.941 | 17 | 1 | 1 | 1 |
| 12634646 | 40 | 1.000 | 0.000 | 1.000 | 40 | 0 | 0 | 0 |
| 12709723 | 56 | 1.000 | 0.883 | 0.919 | 55 | 5 | 4 | 4 |
| 16765143 | 39 | 1.000 | 0.963 | 1.000 | 39 | 0 | 0 | 0 |
| 17380592 | 6 | 1.000 | 0.769 | 0.769 | 7 | 1 | 2 | 1 |
| 18394772 | 28 | 1.000 | 0.880 | 0.880 | 22 | 6 | 0 | 0 |
| 20118196 | 84 | 1.000 | 1.000 | 1.000 | 84 | 0 | 0 | 0 |
| 24989434 | 12 | 1.000 | 1.000 | 1.000 | 12 | 0 | 0 | 0 |
| 27180885 | 19 | 0.813 | 0.500 | 0.000 | 19 | 19 | 19 | 19 |
| 31371035 | 6 | 0.909 | 0.417 | 1.000 | 6 | 0 | 0 | 0 |
| 31532233 | 12 | 1.000 | 0.923 | 0.909 | 10 | 2 | 0 | 0 |
| 38841362 | 24 | 1.000 | 0.875 | 1.000 | 24 | 0 | 0 | 0 |
| 9643618 | 5 | 1.000 | 1.000 | 1.000 | 5 | 0 | 0 | 0 |
| **mean / total** | 348 | 0.976 | 0.785 | 0.878 | 340 | | | |

## What the cascade did (escalations)

pk-individual: 8 units, none escalated (Arm A gate error rate 0.00-0.17, threshold 0.2).
pk-summary: 18 units, 3 escalated - 10417489 unit 2 (A 0.32 vs B 0.32, judge chose B),
17380592 (A 1.00 = unusable, B 0.00, B taken), 27180885 unit 2 (A 0.33 vs B 0.57, judge kept A).
Table selection was identical to the multi-agent run on every paper (same selector).

## Where the cascade loses, and why

1. **Drug name and Analyte blank on every row - pk-individual 10417489 and 17380592 (F1 0.000, 106 rows).**
   The drug (paroxetine; dexamphetamine) is named in the paper's title and text but not in the table,
   and Arm A sees only the table markdown (caption + footnote + cells), so it left both columns empty.
   Drug name and Analyte carry weight 2 each of 13 in the pk-individual rating, so every row rates <= 6/10.
   On 10417489 the model also emitted 13 fields per row and the parser's realignment moved the specimen
   into Analyte. The gate did not notice: Tier 1 does not require Drug name, Tier 2 only checks numbers,
   Tier 3 answered "All values match". The multi-agent run gets the drug from the paper context and
   scored 1.000 / 0.833 on the same papers.
2. **IQR encoding and Subject N - pk-summary 27180885 (F1 0.000, 19 rows, every value correct).**
   The cascade wrote the IQR width as Variation type = IQR / Variation value, the manual convention
   is Interval type = IQR / Lower limit, and Subject N was left blank; three of the eight rated
   columns differ on all 19 rows. This is the convention question flagged in
   `docs/pk_summary_individual_curation_rules.md` (section 4); the Variation encoding is arguably the
   better one. Under the manual convention the cascade is scored as wrong; under the other it would be
   near 1.0 except for Subject N.
3. **Duplicates and extras - pk-individual 27180885 (0.761, 273 rows vs 234) and 20960017 (0.906, 68 vs 60).**
   The same cross-table re-curation the multi-agent run shows on 27180885 (273 rows here vs 288 there),
   plus a few extra rows on 20960017.
4. **The same misses as the multi-agent run** where both share the table selection and the table
   lacks the value: 18394772 (six prose-only concentrations, 0.880 for both), 17380592 pk-summary
   (Arm B's maternal-dose row, 0.769 for both), 31532233 (two rows missed, 0.909).

## Where the cascade wins

pk-summary 12634646 (1.000 vs 0.000: the multi-agent header-copy bug does not occur in the simple
prompt), 31371035 (1.000 vs 0.417: no dose / count rows), 38841362 (1.000 vs 0.875: Subject N and
statistics filled), 16765143 (1.000 vs 0.963: no dose rows); pk-individual 9643618 (1.000 vs 0.900:
footnote concentrations captured). Mean pk-summary strict F1 0.878 vs 0.785 for the multi-agent run,
with 4 LLM calls per non-escalated paper against the multi-agent run's full loop.

## Consequences for the TODO (added to docs/TODO_INTEGRATE_CURATION_RULES.md)

- Give Arm A the paper title (and abstract or first paragraph) so Drug name / Analyte can be filled
  when the table does not name the drug; add "Drug name blank" to the Tier 1 structural check.
- Settle the IQR-width encoding (Variation vs Interval) and make the simple prompt, the production
  workflow and the ground truth agree.
- Cross-table deduplication at the combine step (already listed).
