# TODO: integrate the pk_summary / pk_individual curation rules into the pipeline and the simple prompts

Written 2026-12-03 after the adjudication of the 2026-11-25 papers
(`docs/ground_truth_adjudication_2026-11-25.md`). The rules are in
`docs/pk_summary_individual_curation_rules.md`; this file says which of them to integrate, where, and
in what order. Status: agreed in principle, nothing implemented.

## Why

The multi-agent gpt-5.4 output lost most of its precision to **scope** and **duplication**, not to wrong
values. Against the adjudicated ground truth (19 cell-papers):

| error class | rows | papers | fix belongs in |
|---|---|---|---|
| out-of-scope rows: doses, dose ranges, patient counts, age / GA | 20 (pk_summary) | 17380592, 31371035, 16765143, 31532233, 27180885 | prompts (scope block) |
| the same measurement re-curated from a second table that restates the first | 54 (pk_individual) + 8 (pk_summary) | 27180885 | code (combine step) |
| numeric gestational age written into `Pediatric/Gestational age` | 207 cells | 27180885 | prompts |
| ratio specimen reduced to the numerator | 75 cells | 27180885, 38841362 | prompts |
| Population / Pregnancy stage / Subject N / Summary statistics left blank although stated | ~130 cells | 38841362, 12709723, 27180885, 9643618 | prompts |
| footnote letters glued to numbers (`25a`), float artifacts (`1.7000000000000002`) | 16 cells | 24989434, 27180885 | code (post-processing) |
| header text copied into Parameter type / Unit on every row | 80 cells | 12634646 | pipeline bug, not a rule - **done 2026-12-10**: `pk_sum_param_type_unit_extract_agent.py` prompt names the quantity / unit rules (time points and n are never the parameter or unit) and `post_process_validate_matched_tuple` sends back a reply whose unit is a time unit while the header states a value unit (`time_unit_conflicts`); 12634646 strict 0.000 -> 1.000 (run folder `tabular-data-curated-data/2026-12-10-12634646-type-unit-fix`) |

The manual baselines' errors (labels, typos, 11 missed rows) are fixed in the ground truth and need no
pipeline change.

## 1. Scope block -> prompts

Add the same short "what belongs in this table" block to every place that curates pk_summary or
pk_individual. Content (from the rules doc, section 1):

- pk_summary rows are **group-level statistics** of PK quantities: concentrations, Cmax / Cmin / Cav,
  tmax, AUC, half-life, clearances, volumes, ratios (milk/plasma, cord/maternal, infant/maternal,
  metabolite/parent), infant dose estimates, fraction excreted.
- pk_individual rows are **one subject's value** of the same quantities; group statistics (mean, median,
  IQR rows) are not pk_individual rows.
- **Not** in either table: administered doses, dose ranges or frequencies (pk_drug_* pipelines);
  demographics such as age, weight, gestational age (pk_population_* pipelines); patient counts and
  other non-PK outcomes.
- `ND`, `<LOD`, `<LLOQ` results are rows, value as printed.

Targets:

- [ ] `prompts/simple_prompts/pk_summary.md`, `prompts/simple_prompts/pk_individual.md` (Arm A of the cascade).
- [ ] Production agents: the pk_summary and pk_individual steps that decide which rows / columns are
      curated (`extractor/agents/pk_summary/`, `extractor/agents/pk_individual/`; map the exact step before editing).
- [ ] Cascade Tier 3 rules in `extractor/curate_agent/llm_verification.py` (completeness and applicability
      rules for pk_summary / pk_individual), so the gate stops counting out-of-scope rows as "complete"
      and does not report an in-scope-only table as "missing" the dose rows.
- [ ] Tier 4 judge rules in `extractor/curate_agent/comparison_judge.py` for the same reason.
- [ ] Skill procedures under `skills/pk-pe-curation/pipelines/pk-summary-curation/` and
      `pk-individual-curation/` (keep `ollama_skills` untouched, it is a separate tree).

**Open decision before this lands:** administered doses. 1 of 20 manual baselines (18193916) includes a
body-weight-normalised maternal dose. Confirm with the manual curators that doses are out of pk_summary
scope; if they are in scope, the rule flips and 12 rejected MAS rows become correct.

## 2. Cross-table deduplication -> code

Per-table curation cannot see that Table 2 restates Table 1. Add a deterministic rule where the
per-table outputs are concatenated:

- drop a row when another row already has the same `Patient ID` (pk_individual), `Analyte`, `Specimen`,
  `Parameter type` and an equal value; keep the row with more filled cells (time, age);
- for pk_summary, the key is `Analyte`, `Specimen`, `Population`, `Pregnancy stage`, `Parameter type`,
  `Summary statistics`, value;
- legitimate repeats (same subject at different times, or different statistics) differ in value, time or
  statistic and are untouched.

Targets:

- [ ] cascade combine step in `extractor/curate_agent/curate_orchestrator.py`.
- [ ] production combine step (where `PKIndividualTablesCurationTool` / the pk_summary tool concatenate
      per-table results).
- [ ] unit tests on the 27180885 case (Table 2 vs Table 1: 54 duplicates removed, the 9 amniotic-fluid
      concentrations and 9 AF:cord ratios kept).

## 3. Value post-processing -> code

- [ ] strip footnote markers from numeric cells (`25a` -> `25`, `338*` -> `338` with the P value
      recorded separately when the footnote defines it);
- [ ] format floats as printed (no `1.7000000000000002`); never re-round the paper's decimals;
- [ ] keep censored values as text (`ND`, `<LOD`, `<5`).

## 4. The four vocabulary rules that fix information loss -> prompts

Only these; the rest of the vocabulary is tolerated by the evaluator's semantic comparer and would just
shift historical collections:

- [ ] `Population` is always filled (`maternal` / `pediatric` / `maternal/pediatric`); infant-dose rows
      are `maternal` with specimen `breast milk`.
- [ ] `Pediatric/Gestational age` is a category (`fetal`, `infant`, `neonate`), never a number.
- [ ] a ratio's specimen names both matrices, numerator first (`umbilical cord venous plasma/maternal plasma`).
- [ ] `Subject N`, `Pregnancy stage`, `Summary statistics` are filled whenever the table, caption or
      text states them (incl. a caption like "Data are mean (range)").

## 5. Keep out of the pipeline

The adjudication procedure, the quote-the-source requirement, the baseline (16 / 12 column) schema mapping
and the lowercase vocabulary are for building gold, not for curation. Do not add them to prompts.

## 6. Order of work and how to measure

1. Simple prompts + cascade Tier 3 / Tier 4 rules (cheap to re-run). Re-run the cascade on the 19 papers
   and score against `benchmark/data/<cell>/ground-truth-2026-11-25/` **and** against the existing gold
   sets to check for regressions.
2. Combine-step deduplication + value post-processing, with unit tests; re-score.
3. Production agents (changes every future multi-agent collection, so measure once, deliberately):
   re-run the multi-agent benchmark on both cells and compare with the 2026-11-25 run
   (`tabular-data-curated-data/2026-11-25/<cell>/curated/`).
4. Port the scope block to the skill procedures.
5. Once adopted, move the rules doc from "inferred" to "adopted" and reference it from the prompts.

Success bar: on the 19 papers, MAS out-of-scope rows 20 -> 0, duplicate rows 62 -> 0, no drop in strict
recall against the ground truth, no drop in strict F1 on the older gold sets.

## 7. Added 2026-12-03 from the cascade run on the same papers (docs/cascade_vs_manual_vs_mas_2026-11-25.md)

- [ ] **Arm A has no paper context.** The simple prompt receives only the table markdown; when the table
      does not name the drug (10417489 paroxetine, 17380592 dexamphetamine) Drug name and Analyte stay
      blank on every row and the paper scores 0. Pass the paper title + abstract (or the first Methods
      paragraph) into `prompts/simple_prompts/pk_*.md` as a `{CONTEXT}` block, and add the same to the
      Tier 3 verify prompt so it can judge the drug columns.
- [ ] **Gate blind spot:** Tier 1 does not treat a blank Drug name / Analyte as a defect, Tier 2 only
      checks numbers, Tier 3 reported "All values match" on a table with two empty identity columns.
      Add "required identity columns non-blank" (Drug name, Analyte; Patient ID for pk_individual) to the
      Tier 1 rule in `scripts/simple_prompt/validity.py` / `extractor/curate_agent/validity_checker.py`.
- [ ] **Parser realignment on 13-field rows** (10417489: an extra empty field made `_realign` move the
      specimen into Analyte). Prefer dropping the extra empty next to other empties over shifting a text
      cell into an identity column.
- [x] **IQR width encoding.** Decided 2026-12-09: a single-number IQR is Variation type = IQR +
      Variation value (rules doc, Interval type rule); the 27180885 ground truth was corrected (19 rows,
      commit 05e9fe3). Production pipeline, same day: new deterministic `StatisticRowsFoldStep`
      (`extractor/agents/pk_summary/pk_sum_statistic_rows_fold_step.py`, between IndividualDataDel and
      ParametertypeAlign) folds a block of Median / IQR (Mean / SD, ...) rows under column-header
      parameters into one `Parameter type | Median (IQR)` row per parameter; the value-extraction
      prompt got the single-number rule (note 2); Row Cleanup folds a dispersion-statistic row into
      the Mean / Median row, checks "Variation value" (not "Variation type") before dropping a row, and
      reports every dropped row. Tests: `tests/test_pk_sum_statistic_rows_fold.py` on both 27180885
      tables. Still open: the cascade simple prompts and Tier 3 / 4 rules.
- [ ] **Subject N** blank in the cascade on 27180885 (same lapse as the multi-agent run on other papers):
      prompt rule "fill Subject N from the column header, caption or text whenever stated". Production
      pipeline (2026-12-09): the fold step counts the individual rows holding a plain number per
      parameter column (or reads an "n" row) and the Assembly step writes that as Subject N
      (27180885 Table 1: 18/18/21 cord, 20/20/21 maternal, as in the ground truth).

## 8. Added 2026-12-09 from the fold-step rerun of 27180885 (pk-summary, gpt-5.4 multi-agent)

Run folder: `/fs/scratch/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-12-09-stat-rows-fold/pk-summary/`
(mirrored to the same path under `/users/PCON0100/feng1426/projects/playground/`), jobs 8966035 (run 1, Table 2 not
folded because IndividualDataDel had dropped the label column) and 8966225 (run 2, labels recovered from the
original table). Scored against `benchmark/data/pk-summary/baseline-2026-11-25/27180885_baseline.csv`:

| table | strict P / R / F1 | soft F1 | hits |
|---|---|---|---|
| 2026-11-25 run (before the fix) | 0.000 / 0.000 / 0.000 | 0.408 | 0 of 19 |
| run 2, pipeline output before the verify/correct loop (log line "Curated table:") | 0.905 / 1.000 / 0.950 | 0.760 | 19 of 19 (+ Age, GA rows) |
| run 2, final table after the verify/correct loop (`curated/27180885_mas-gpt54_run2.csv`) | 0.619 / 0.684 / 0.650 | 0.695 | 13 of 19 |
| run 3 (job 8967287), final table with the fix-acceptance policy (`curated/27180885_mas-gpt54.csv`), both tables Correct in 2 rounds, 73,877 tokens | 0.857 / 0.947 / 0.900 | 0.755 | 18 of 19 |

- [x] **The per-table verifier damages correct cells** (fix-acceptance policy added 2026-12-09, below). Its fixes in run 2 (log `Verification Suggested Fix`):
      Subject N 20 -> 22 and 21 -> 22 (Table 1 maternal OHBUP / TB; the counted N excludes the <LOD rows, the
      verifier used the row count), Parameter value 424.7 -> 497.2 (the median replaced by subject A's value),
      Subject N 8 -> 9 on four Table 2 rows (same <LOD reasoning), Variation value 42.0 -> 19.0 -> 42.0
      (oscillation, table 1 ended MaxStepReached). The Analyte fixes (BUP -> OHBUP / TB on the ratio rows) were
      right. Rules to add to `extractor/agents/pk_pe_agents/pk_pe_verification_step.py` (plan step 7): a Subject N
      that equals the number of measured individual rows is correct; a summary-row value must be checked against
      the Median / Mean row, not against an individual's row; a fix list that only flips cells back and forth is
      not a defect. Until then, "Correct" / "MaxStepReached" from the verifier is not evidence.

      **Done 2026-12-09, `extractor/agents/pk_pe_agents/pk_pe_fix_policy.py`** (used by the verification
      step, the correction code step, the per-table loop and the combined-mode runner):
      1. one change per cell: the correction step diffs the table before/after and records every changed
         cell in `state["cell_fix_ledger"]`; a later fix to a recorded cell is *contested* and not applied;
      2. a fix is applied only when the expected value is printed in the source (numbers as whole tokens,
         text as a normalised substring); in numeric columns the current value must also be absent from the
         source (424.7 vs 497.2 are both printed: the pipeline value stands); in Drug name, Population,
         Pregnancy stage, Pediatric/Gestational age, Subject N and Parameter type only a blank may be filled
         (Drug name added after run 3 changed it to the metabolite "TB" on a ratio row);
      3. "Missing row" / "Extra idx" fixes are applied once after the loop, so row idx stays a stable key;
      4. a table whose remaining fixes are all declined or contested, or whose correction changed nothing,
         ends `Unverified` with the list, instead of running to MaxStepReached; `MAX_PER_TABLE_STEP_COUNT`
         5 -> 3; the verifier prompt lists the locked cells and the declined fixes; the full fix history is
         kept (was the last two rounds).
      Tests: `tests/test_pk_pe_fix_policy.py` replays the run-2 fix lists against the Table 1 source.
- [ ] **Population for cord-blood rows.** Both runs stamp the paper-level population (Adults / Trimester 3 or
      Delivery) on every row; the ground truth has `pediatric` for umbilical cord specimens and
      `maternal/pediatric` for ratios (plan step 5, not rated by the evaluator but wrong).
- [ ] **Parameter type naming**: "Maternal venous plasma BUP", "Bupropion, Amniotic fluid" instead of
      `concentration`; the semantic comparer accepted them this time (19 hits) but it is the borderline column.
- [ ] **Demographic rows** (Age, GA) still come out as parameters: the scope block of section 1.

