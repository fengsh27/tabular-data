# Ground truth for the 2026-11-25 papers: manual baseline vs multi-agent gpt-5.4, adjudicated against the papers (2026-12-03)

**Purpose.** The 19 new pk-individual (6) / pk-summary (13) papers in `data/pk-*-2026-11-25/` have a
manually curated baseline (`benchmark/data/<cell>/baseline-2026-11-25/`) and a multi-agent gpt-5.4
curation (`tabular-data-curated-data/2026-11-25/<cell>/curated/<pmid>_mas-gpt54.csv`, job 8779874-8779893).
Neither is ground truth on its own. Every disagreement was decided against the source paper and a
ground-truth table written in the baseline schema.

**Method.**
1. Row alignment with the benchmark evaluator itself (`TablesF1Evaluator`, identity-gated optimal
   matching, BioLORD text comparer, strict hit >= 8/10) -> per paper `align.md` listing differing pairs
   and unmatched rows on each side.
2. One reviewer per paper (14 papers, 19 cell-papers) decided every differing cell and every unmatched
   row against `papers/<pmid>/{tables,text}.md`, quoting the table cell or sentence for each decision,
   under the rules in `adjudication/tools/ADJUDICATION_GUIDE.md` (summarised with their basis in
   `docs/pk_summary_individual_curation_rules.md`) (baseline schema and vocabulary; scope:
   PK statistics only, no doses / demographics / patient counts; `ND`/`<LOD` kept as printed; one
   decision per systematic difference).
3. Ground truth = corrected baseline rows + paper-supported in-scope MAS rows - unsupported rows.
   Structural validation (schema, duplicates, vocabulary) passed for all 19 files; the one duplicate
   (12634646 CSF 24 h and 72 h, identical once the time is dropped) is deliberate.
4. Both sources re-scored against the ground truth with the same evaluator (GPU job 8860132).

**Where.** `/fs/scratch/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-11-25/adjudication/`
(mirrored to `/users/PCON0100/feng1426/projects/playground/tabular-data-curated-data/2026-11-25/adjudication/`):
`<cell>/<pmid>/{align.md, ground_truth.csv, decisions.md, decisions.json}`, `SUMMARY.md`,
`scores_vs_ground_truth.csv`, `tools/` (guide + scripts). The ground truth is also staged in this repo as
`benchmark/data/<cell>/ground-truth-2026-11-25/<pmid>_baseline.csv` (untracked until reviewed).

**How to read the table.** The per-cell tallies (wrong cells, typos, convention-only) were counted by
hand per paper and the reviewers did not all count unrated columns (Population, Pregnancy stage,
Subject N for pk-individual) the same way, so they are indicative. The two right-hand columns, truth rows
a source fails to reproduce as a strict hit, come from the evaluator and are the comparable measure.
`typo` = spelling/casing/decimal fixes that change no fact (e.g. `nifiedipine`, `lacation`, `2nd trimster`,
`Nst trimest`, `7` -> `7.0`).

**Main findings.**
- Values are almost never wrong on either side. Manual numeric slips: 5 cells in 19 tables (17380592 73->74,
  24989434 25->35, 27180885 282.6->283.6, 38841362 two censored limits). MAS numeric slips: footnote letters
  glued to numbers (`25a`), float artifacts (`1.7000000000000002`), one invented P value.
- Manual errors are mostly labels: Specimen `plasma` on milk-derived infant-dose rows (20960017, 20 rows;
  9643618, 6 rows), `maternal` on cord-serum rows (12634646, 5 rows), wrong unit on 4 normalised-AUC rows
  (18394772), `SD`/`mean` on censored `<LOQ` cells, missing P values (12709723), plus systematic typos.
- Manual misses: 11 rows (escitalopram 31371035; six cord/maternal subgroup medians 27180885; one summary
  row 10417489; 3 `ND` infant rows 9643618).
- MAS errors are systematic per paper: Parameter type/Unit copied from the wrong header on all 40 rows of
  12634646 (strict F1 0.000); Population / Pregnancy stage / Subject N left blank (38841362, 12709723,
  27180885); numeric gestational age written into `Pediatric/Gestational age` (27180885, 207 rows); ratio
  specimen reduced to the numerator; fluoxetine/norfluoxetine drift (12709723); `n = 2.1` read from a
  duplicated header (31532233); median labels swapped (10417489).
- MAS adds out-of-scope rows (20 in pk-summary: doses, patient counts, age/GA) and duplicates (27180885:
  54 pk-individual rows re-listed from a second table, 8 IQR-only pk-summary rows).
- MAS misses: 19 rows, mostly values reported only in prose or footnotes (18394772 six 5-h concentrations;
  9643618 four footnote concentrations) and per-pair infant-dose rows (17380592).
- Both sides missed a handful of prose-only group statistics (listed under "Unresolved ... both sources
  missed" below); they were not added because the procedure builds truth only from rows one side produced.

## pk-individual (6 papers)

| pmid | manual rows | MAS rows | truth rows | manual wrong cells | manual typos | manual missed rows | MAS wrong cells | MAS missed rows | MAS out-of-scope rows | convention-only cells | unresolved | manual strict F1 vs truth | MAS strict F1 vs truth | truth rows manual misses (strict) | truth rows MAS misses (strict) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10417489 | 78 | 78 | 78 | 11 | 0 | 0 | 42 | 0 | 0 | 88 | 0 | 0.987 | 1.000 | 1 | 0 |
| 17380592 | 28 | 20 | 28 | 1 | 5 | 0 | 12 | 8 | 0 | 15 | 0 | 0.964 | 0.833 | 1 | 8 |
| 20960017 | 60 | 60 | 60 | 21 | 2 | 0 | 20 | 0 | 0 | 40 | 0 | 1.000 | 1.000 | 0 | 0 |
| 24989434 | 84 | 84 | 84 | 1 | 80 | 0 | 128 | 0 | 0 | 112 | 0 | 0.988 | 1.000 | 1 | 0 |
| 27180885 | 234 | 288 | 234 | 0 | 1 | 0 | 424 | 0 | 0 | 1026 | 0 | 0.996 | 0.866 | 1 | 8 |
| 9643618 | 19 | 18 | 22 | 13 | 0 | 3 | 21 | 4 | 0 | 18 | 0 | 0.927 | 0.900 | 3 | 4 |
| **total** | 503 | 548 | 506 | 47 | 88 | 3 | 647 | 12 | 0 | 1299 | 0 | 0.977 (mean) | 0.933 (mean) | 7 | 20 |

## pk-summary (13 papers)

| pmid | manual rows | MAS rows | truth rows | manual wrong cells | manual typos | manual missed rows | MAS wrong cells | MAS missed rows | MAS out-of-scope rows | convention-only cells | unresolved | manual strict F1 vs truth | MAS strict F1 vs truth | truth rows manual misses (strict) | truth rows MAS misses (strict) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10417489 | 16 | 17 | 17 | 2 | 0 | 1 | 6 | 0 | 0 | 2 | 0 | 0.970 | 1.000 | 1 | 0 |
| 12634646 | 40 | 40 | 40 | 21 | 1 | 0 | 114 | 0 | 0 | 191 | 10 | 1.000 | 0.000 | 0 | 40 |
| 12709723 | 56 | 55 | 56 | 9 | 0 | 0 | 68 | 1 | 0 | 253 | 12 | 1.000 | 0.883 | 0 | 7 |
| 16765143 | 39 | 42 | 39 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 0 | 1.000 | 0.963 | 0 | 0 |
| 17380592 | 6 | 7 | 6 | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 0 | 1.000 | 0.769 | 0 | 1 |
| 18394772 | 28 | 22 | 28 | 4 | 60 | 0 | 0 | 6 | 0 | 121 | 1 | 1.000 | 0.880 | 0 | 6 |
| 20118196 | 84 | 84 | 84 | 8 | 63 | 0 | 16 | 0 | 0 | 71 | 0 | 1.000 | 1.000 | 0 | 0 |
| 24989434 | 12 | 12 | 12 | 0 | 5 | 0 | 4 | 0 | 0 | 28 | 0 | 1.000 | 1.000 | 0 | 0 |
| 27180885 | 13 | 29 | 19 | 0 | 3 | 6 | 61 | 0 | 2 | 104 | 0 | 0.813 | 0.500 | 6 | 7 |
| 31371035 | 5 | 18 | 6 | 1 | 0 | 1 | 2 | 0 | 12 | 1 | 0 | 0.909 | 0.417 | 1 | 1 |
| 31532233 | 12 | 14 | 12 | 0 | 0 | 0 | 6 | 0 | 2 | 0 | 0 | 1.000 | 0.923 | 0 | 0 |
| 38841362 | 24 | 24 | 24 | 2 | 0 | 0 | 84 | 0 | 0 | 63 | 0 | 1.000 | 0.875 | 0 | 3 |
| 9643618 | 5 | 5 | 5 | 0 | 4 | 0 | 2 | 0 | 0 | 2 | 0 | 1.000 | 1.000 | 0 | 0 |
| **total** | 340 | 369 | 348 | 47 | 136 | 8 | 363 | 7 | 20 | 843 | 23 | 0.976 (mean) | 0.785 (mean) | 8 | 65 |

## Corrections after adjudication

- **2026-12-09, pk-summary 27180885, 19 rows.** The paper reports `Median` and `IQR` as two separate rows with one number per column (`Median 5.3 / IQR 11.5` for cord bupropion). The adjudicated file had encoded that number as `Interval type = IQR, Lower limit = 11.5`. Recomputing the quartiles from the 22 listed subjects gives Q1 = 2.28, Q3 = 13.78, Q3 - Q1 = 11.50, and the same holds for every column (108.4 vs printed 108.3, 93.3, 12.25, 489.5, 169.2, 0.36, 0.11, 0.11), so the printed value is the IQR width, not a bound. It now sits in `Variation type = IQR, Variation value = <width>` with the Interval columns blank, the encoding the cascade output already used. Against the corrected file the cascade qwen3.8 table scores strict F1 1.000 (was 0.000) and the multi-agent gpt-5.4 table 0.000 (was 0.500; it did not record the IQR at all, which the old encoding did not penalise). The pk-summary table above and the 2026-12-04 benchmark snapshots still show the pre-correction numbers.

## Unresolved decisions and rows both sources missed

- **pk-individual 10417489** `note:both-missed` (info_not_counted): Infant #1.2 has an identifiable per-subject plasma result ('<4 ug l-1', detected but below LOQ); the other seven sampled infants are 'not detected' but the paper does not say which infant in each study was unsampled, so they cannot be attributed. Neither baseline nor MAS has an infant row. The guide
- **pk-individual 20960017** `both-missed` (note): No per-subject PK value is missed by both sides. Table 1 is demographics/dosing (out of scope). Table 2 'Maternal dose' is a dosing regimen (out of scope); its six PK columns are all captured by both sides (60 rows = 6 x 10). Per-subject milk AUC, Cmax, Tmax, M/P ratio and hindmilk/foremilk ratio ar
- **pk-individual 24989434** `group:pk-individual-footnote-letter-values` (baseline_correct): The trailing "a" is a superscript footnote marker, not part of the number; guide: the number exactly as printed. 13 MAS cells counted as wrong_cell (minor: footnote-marker leakage). The evaluator normalised "25a" == 25 (verdict true), so this did not affect the F1. Baseline is correct on 12 of the 1
- **pk-summary 10417489** `note:unrated-columns` (info_not_counted): Differences in columns the pk-summary evaluator does not rate, recorded but not counted: (a) MAS Population and Pregnancy stage are blank on the six study-2 rows M11-M16 (paper: 'Four breast feeding women'); (b) MAS Specimen is 'Milk' for the ratio rows M2, M13, M14 and the relative-dose rows (basel
- **pk-summary 10417489** `note:both-missed` (info_not_counted): Neither side captured the pooled study-2 mean M/P (0.96, range 0.31-3.33, sd 1.0) nor the s.d./range given in prose for 1.13 (s.d. 0.5, range 0.5-1.7), 0.39 (s.d. 0.1, range 0.32-0.51) and 1.25 (sd 0.8, range 0.4-2.2). The guide's procedure builds truth from baseline + added MAS rows only, so these 
- **pk-summary 12634646** `group:population_amniotic_fluid_placenta` (unresolved): 10 rows (amniotic fluid B6, B14, B22, B30, B38; placenta B7, B15, B23, B31, B39). The paper groups placenta and amniotic fluid with the "fetal specimens", but neither is the fetus/infant/cord that the vocabulary defines as pediatric, and both are sampled from the mother intraoperatively. The vocabul
- **pk-summary 12709723** `['pair:B4-M2', 'pair:B5-M46', 'pair:B6-M21', 'pair:B7-M22']` (unresolved): Paper does not state n for maternal plasma at delivery; baseline 10 cannot be confirmed or refuted. Kept baseline value per guide; not counted against either side.
- **pk-summary 12709723** `['pair:B28-M41', 'pair:B29-M42', 'pair:B30-M12', 'pair:B31-M16', 'pair:B32-M20', 'pair:B33-M43', 'pair:B34-M13', 'pair:B35-M17']` (unresolved): Infant n on days 2 and 4 is not stated (mothers n = 11, infants at delivery n = 8, at 2 wk n = 10). Baseline 10 kept; not counted against either side.
- **pk-summary 18394772** `systematic:pregnancy-stage (B0-B27 vs M0-M21)` (unresolved): The paper never names a trimester. Mean gestational age is ~28 weeks (the 2nd/3rd-trimester boundary) with SD 3.2-4.8 weeks and an inclusion window from >19 to 35 weeks, so the cohort very likely spans the 2nd and 3rd trimesters; the strictly supported group label would be 'pregnancy'. MAS left it b
- **pk-summary 9643618** `note:both-missed` (not_added (outside procedure: neither side has the row)): Both sides missed the prose-only group statistic 'mean total infant dose (as V equivalents) 7.6% (range 4.7-9.2%)' (n=3, mean, minmax) and the time-point M/P ranges (V 2.8-4.8, ODV 2.8-3.8; ranges over sampling times, not subjects). The guide's step 5 builds truth from baseline + added MAS rows only
