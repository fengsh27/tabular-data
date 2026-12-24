# Curation rules for pk_summary and pk_individual (inferred, 2026-12-03)

**Status: inferred, not yet adopted.** The project has no written definition of what a pk_summary
or pk_individual row is, which quantities belong, or which vocabulary the manual baselines use. These
rules were written for the 2026-12-03 adjudication of the manual baselines against the multi-agent
gpt-5.4 output (see `docs/ground_truth_adjudication_2026-11-25.md`) so that every paper would be
judged the same way. They are proposed here for review; once agreed they should be copied into the
production prompts (`extractor/agents/pk_summary/`, `extractor/agents/pk_individual/`), the simple
prompts (`prompts/simple_prompts/pk_summary.md`, `pk_individual.md`) and the skill procedures.

Each rule carries its basis:

- **B** - inferred from consistent practice in the 20 manual pk-summary and 10 pk-individual baselines
  (`benchmark/data/<cell>/baseline-2026-11-25/`).
- **P** - inferred from the project's code or prompts (pipeline schemas, evaluator configs, prompt text).
- **C** - a call made for the adjudication where neither B nor P settled it. These need a decision.

The adjudication that applied these rules lives in
`/users/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-11-25/adjudication/`
(`tools/ADJUDICATION_GUIDE.md` is the operational version of this document).

## 1. Scope: which rows belong

| rule | pk_summary | pk_individual | basis |
|---|---|---|---|
| Unit of a row | one group-level statistic of one quantity (mean, median, ... with its variation or interval) | one subject's value of one quantity (one patient / mother-infant pair / case per row) | P |
| Quantities in scope | concentrations (incl. a single "concentration at delivery" mean), Cmax / Cmin / Cav, tmax, AUC, half-life, clearances, volumes, ratios (milk/plasma, cord/maternal, infant/maternal, metabolite/parent), infant dose estimates (absolute or relative), fraction excreted | the same quantities, per subject | B |
| A value for a group of n = 1 inside a summary table | in scope | - | B |
| Administered doses, dose ranges, dose frequency ("maternal dose 267 ug/kg/day", "20 mg daily") | **excluded** | **excluded** | **C**, leaning on P (the pk_drug_summary / pk_drug_individual pipelines own Dose amount, unit, frequency, schedule, route) and B (1 dose row in 20 baselines: 18193916) |
| Demographics: age, weight, gestational age, race | excluded | excluded | B, P (pk_population_* pipelines) |
| Patient counts ("number of patients below therapeutic range") and other non-PK outcomes | **excluded** | **excluded** | **C** |
| Group statistics (mean / median / IQR rows of a per-subject table) | in scope | excluded - they are pk_summary rows | B |
| Per-subject values reported only in a footnote or in prose | in scope (group statistics in prose) | in scope | B |
| `ND`, `<LOD`, `<LLOQ`, `<5` results | kept, value as printed | kept, one row per subject | B |
| The same measurement printed in two tables (e.g. 27180885 Table 2 repeats Table 1's cord and maternal concentrations) | one row | one row, taken from the table that reports it most completely (time, age) | **C** (follows manual practice) |
| A paper-supported, in-scope row that only one source extracted | added to the ground truth | added | **C** |
| A statistic neither source extracted (prose-only) | not added, listed separately | not added | **C** - keeps every truth row traceable to a source row |

## 2. Schema and vocabulary

The ground truth and the benchmark gold use the **benchmark baseline schema**, not the production
19 / 12 column schema:

- pk_summary (16): `Drug name, Analyte, Specimen, Population, Pregnancy stage, Subject N, Parameter type, Value, Unit, Summary statistics, Variation type, Variation value, Interval type, Lower limit, High limit, P value`
- pk_individual (12): `Patient ID, Drug name, Analyte, Specimen, Population, Pregnancy stage, Pediatric/Gestational age, Parameter type, Parameter unit, Parameter value, Time value, Time unit`

Production-to-baseline mapping: Parameter value -> Value; Parameter unit -> Unit; Parameter statistic ->
Summary statistics; Lower / Upper bound -> Lower / High limit; `N/A` -> blank. pk_summary has no
Pediatric/Gestational age or Time columns in the baseline schema.

| column | rule | basis |
|---|---|---|
| Drug name / Analyte | Drug = administered compound, Analyte = measured compound (parent or metabolite); for a metabolite/parent ratio the Analyte names both, metabolite first | P, C for the ratio form |
| Specimen | lower case, as the paper names it (`plasma`, `serum`, `blood`, `breast milk`, `urine`, `umbilical cord venous plasma`, `amniotic fluid`, `placental tissue`); a ratio's specimen is `numerator/denominator` (`breast milk/plasma`, `umbilical cord venous plasma/maternal plasma`) | B |
| Population | `maternal`, `pediatric` (infant, neonate, fetus, cord), `maternal/pediatric` (a ratio or pair spanning both) | B |
| Population of infant-dose rows | `maternal`, Specimen `breast milk` - the quantity is computed from the mother's milk | B (confirmed on 20960017, 9643618) |
| Pregnancy stage | `lactation`, `delivery`, `postpartum`, `pregnancy`, `1st trimester`, `2nd trimester`, `3rd trimester`; blank on pediatric rows and when not applicable | B |
| Pediatric/Gestational age (pk_individual) | a category: `fetal`, `infant`, `neonate`, or blank - never a number | B (baselines hold only `fetal` and `infant`) |
| Subject N | the n the paper states for that statistic; unresolved when the paper gives none | B |
| Parameter type | keep the baseline's name when the row is otherwise right (scorability); added rows use the baseline's style (`concentration`, `Cmax`, `AUC`, `half-life`, `clearance`, `milk/plasma ratio (M/P)`, `relative infant dose`, `umbilical cord venous plasma to maternal plasma ratio`); the sampling time is not part of the name | B, C |
| Value / Parameter value | the number exactly as printed, trailing zeros included; censored values (`ND`, `<LOD`, `<5`) kept as text; footnote letters stripped | **C** |
| Unit | as printed, ASCII (`ug/L`, `ng/mL`, `ug h/L`, `%`, `h`); blank for dimensionless ratios | B |
| Summary statistics | `mean`, `median`, `geometric mean`; blank for a single or censored value | B, C for censored |
| Variation type / value | `SD`, `SE`, `CV`, `%CV` (`s.e.mean`, `S.E.` -> `SE`); blank when none and on censored cells | B, C for censored |
| Interval type / limits | `minmax`, `IQR`, `95% CI`, `90% CI` (`50% inerqurtile range`, `25th and 75th percentiles` -> `IQR`) when the paper gives two bounds; blank when none. An IQR reported as a single width (27180885 `Median 5.3 / IQR 11.5`; Q3 - Q1 of the listed subjects is 11.5, Q1 is 2.3) is a dispersion statistic: Variation type = `IQR`, Variation value = width, Interval columns blank. The 2026-11-25 ground truth for 27180885 had it in Lower limit and was corrected 2026-12-09 (19 rows) | B |
| P value | as printed (`<.05`, `.036`); blank when the paper gives none | B |
| Time value / unit (pk_individual) | a single sampling time as a number plus `h` (or `day`, `week`); blank for AUC-type intervals, Cav, and values with no stated time | B |
| Patient ID | the paper's label (`1`, `A`, `Case 3`, `Pair 2`) | B |
| Spelling | manual typos normalised (`lacation`, `pedatric`, `2nd trimster`, `nifiedipine`, `Nst trimest`, `nom`) | **C** |

## 3. Adjudication procedure (how a ground-truth row is decided)

| rule | basis |
|---|---|
| Neither the manual baseline nor the MAS output is trusted; the paper decides | C |
| Rows are aligned with the benchmark evaluator (identity-gated optimal matching, strict hit >= 8/10) so the diff is the one the benchmark sees | P |
| Every differing cell and every unmatched row gets a verdict: `baseline_correct`, `mas_correct`, `both_wrong` (with the paper's value), `convention_only`, `baseline_only_kept` / `removed`, `mas_only_added` / `rejected`, `unresolved` | C |
| Every verdict quotes the table cell (table, row label, column header) or the sentence | C |
| Spelling, case and synonym differences for the same fact (`Milk` / `breast milk`, `Range` / `minmax`, `Mean` / `mean`, `ug l-1` / `ug/L`) are convention-only, not errors | C |
| Unresolved cells keep the baseline value and count against neither side | C |
| Three agreeing rows per paper are spot-checked against the paper, because both sources can share an error | C |
| Ground truth = corrected baseline rows + added rows - removed rows; no duplicate rows; baseline order first | C |

## 4. Decisions needed

The **C** rules that changed rows in the 2026-11-25 ground truth, and what flips if they are decided
the other way:

1. **Administered doses in pk_summary.** 12 MAS rows were rejected as out of scope (17380592 x1,
   31371035 x6, 16765143 x3, 31532233 x2). All are correctly extracted. Including them makes them
   manual misses and adds them to the truth.
2. **Patient counts in pk_summary.** 6 MAS rows (31371035). Including them does the same.
3. **One row per measurement across tables.** 54 pk_individual and 8 pk_summary MAS rows for 27180885
   were treated as duplicates. Treating a restated table as independent would add them.
4. **Prose-only statistics neither side extracted.** Listed in the report's "both sources missed"
   section (9643618, 10417489, 12634646, 20118196, 27180885); adding them would require a second
   pass that reads the papers' prose for the ground truth rather than only adjudicating the two sources.
5. **Trailing zeros and censored-cell statistics.** Counted as manual typos / wrong cells; decide
   whether `7` vs the printed `7.0`, and `mean` + `SD` on a `<LOQ` cell, are errors or conventions.
