# Purpose of the statistic-rows fold step (pk_summary)

`extractor/agents/pk_summary/pk_sum_statistic_rows_fold_step.py`, `StatisticRowsFoldStep`,
added 2026-12-09. It runs in the pk_summary workflow between `IndividualDataDelStep` and
`ParametertypeAlignStep`. It makes no model call.

## The table shape it exists for

Many PK papers print one row per subject and close the table with a few summary rows whose
labels sit in the subject-ID column:

```
| Subject ID | Age | Umbilical cord venous plasma (ng/ml) BUP | ... |
| A          | 32  | 4.5   | ...
| B          | 23  | <LOD  | ...
| ...
| Median     | 28.5| 5.3   | ...
| IQR        | 42.0| 11.5  | ...
```

After `IndividualDataDelStep` removes the subject rows, what is left is two rows of statistic
labels with the parameters as column headers. That is the opposite orientation of the layout
the rest of the workflow expects (one row per parameter, one or more value columns), and it
carries the statistic in the row label rather than in a column header.

## What went wrong without it

PMID 27180885 (multi-agent gpt-5.4 run of 2026-11-25) scored strict F1 0.000 against its
ground truth although every number in its output was copied correctly from the paper:

- Table 1: the alignment model transposed the table into `Parameter type | Median | IQR`. The
  header categorizer called both `Median` and `IQR` "Parameter value", so each became its own
  sub-table. The value-extraction prompt had no encoding for a one-number IQR (its schema
  knows IQR only as an interval with two bounds); it wrote `Interval type = IQR` with no bounds
  and no value, Row Cleanup cleared the interval, and the non-digit filter dropped the row.
  Every variation was lost.
- Table 2: the alignment model kept `Subject ID` as the parameter column, so `Median` and `IQR`
  became Parameter type values and the IQR widths were curated as parameters named "IQR".
- Both tables: Subject N was the paper-level count (22 or 23) or borrowed from another column,
  while the ground truth counts the subjects with a measured value per analyte and specimen
  (18 of 22 cord-plasma bupropion cells are numbers, the other 4 are `<LOD`).

The decisions that failed were all made by a model on a table whose shape is fully
determined by its content. A model does not need to be asked.

## What the step does

1. Finds the one column whose cells are all statistic labels (Mean, Median, Geometric mean,
   SD, SE, CV%, IQR, Range, Min, Max, n, or combined labels such as "Mean ± SD"), each label
   once, with at least one central statistic, and with every other column numeric or empty.
   If the label column was dropped by `IndividualDataDelStep` (it happened on 27180885 Table 2
   in a rerun), the labels are recovered from the original table by matching the summary rows
   back to it.
2. Pairs each central statistic with its dispersion statistics (Mean with SD/SE/CV%, Median
   with IQR/Range, Min and Max together as a Range) and writes one value column per pair in the
   cell layout the value-extraction prompt already handles:

   ```
   | Parameter type                           | Median (IQR) |
   | Umbilical cord venous plasma (ng/ml) BUP | 5.3 (11.5)   |
   ```

   Columns with no statistic at all (race, dose frequency, time since last dose) do not become
   rows. Stacked HTML headers such as `('Umbilical cord venous plasma (ng/ml)', 'Unnamed:
   7_level_1', 'BUP')` are flattened to readable text.
3. Counts Subject N per parameter column as the number of individual rows whose cell is a plain
   number (`<LOD`, `<LLOQ`, `ND`, `NA` and blanks are not measurements). A row labelled `n` in
   the table takes precedence. `AssemblyStep` writes these counts into the Subject N column.
4. Sets `state["statistic_rows_folded"]`, which makes `ParametertypeAlignStep` skip its model
   call: the table already has a `Parameter type` column and asking again risks a second
   transpose.

When the table is not of this shape the step logs that and leaves everything unchanged, so
tables with a parameter column (`Parameter | Mean | SD`), tables with repeated statistic labels
next to a parameter column, and tables with text columns go through the alignment step exactly
as before.

## Companion changes made at the same time

- Value-extraction prompt (`pk_sum_param_value_agent.py`, note 2): a spread given as one
  number (SD, SE, CV%, single-width IQR) is Variation type and Variation value, never an
  interval; IQR is an Interval type only when both quartiles are printed.
- Row Cleanup (`pk_sum_row_cleanup_step.py`): a row whose Statistics type is a dispersion
  label is folded into the Mean/Median row of the same parameter; the non-digit filter checks
  "Variation value" (the old check read "Variation type", which never contains a digit); every
  dropped row is reported with its reason.

## Result on 27180885

Scored against `benchmark/data/pk-summary/baseline-2026-11-25/27180885_baseline.csv` (19 rows):

| output | strict P / R / F1 | soft F1 |
|---|---|---|
| 2026-11-25 run, before the step | 0.000 / 0.000 / 0.000 | 0.408 |
| rerun, pipeline output before the verify/correct loop | 0.905 / 1.000 / 0.950 | 0.760 |
| rerun, final table after the verify/correct loop | 0.619 / 0.684 / 0.650 | 0.695 |

The two extra rows in the pipeline output are the Age and GA demographics (a scope rule, see
`docs/TODO_INTEGRATE_CURATION_RULES.md` section 1). The drop from 0.950 to 0.650 is the
verify/correct loop rewriting correct Subject N and one median; that is documented in section 8
of the same file and is the next piece of work.

Tests: `tests/test_pk_sum_statistic_rows_fold.py`, with both 27180885 tables as fixtures in
`tests/data/pk_summary_tables/`. Rerun folder:
`/fs/scratch/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-12-09-stat-rows-fold/pk-summary/`
(mirrored under `/users/PCON0100/feng1426/projects/playground/`).
