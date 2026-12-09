"""pk-summary: a table of individual rows that ends with Median / IQR (or Mean / SD) rows.

PMID 27180885, multi-agent gpt-5.4 run of 2026-11-25, strict F1 0.0 against the corrected
ground truth (benchmark/data/pk-summary/baseline-2026-11-25/27180885_baseline.csv). Both
tables of the paper have one row per subject and two statistic rows at the bottom, the
labels in the "Subject ID" column. Table 1 was transposed by the model into
"Parameter type | Median | IQR", the IQR sub-table lost its numbers (Interval type "IQR",
no bounds, no value) and Row Cleanup dropped the rows; Table 2 kept "Subject ID" as the
parameter column, so "Median" and "IQR" became Parameter type values. The fixtures are the
two tables as the pipeline logged them (tests/data/pk_summary_tables/27180885_table*.md).
"""
from pathlib import Path

import pandas as pd
import pytest

from TabFuncFlow.utils.table_utils import dataframe_to_markdown, markdown_to_dataframe
from extractor.agents.pk_summary.pk_sum_assembly_step import AssemblyStep
from extractor.agents.pk_summary.pk_sum_param_type_align_step import ParametertypeAlignStep
from extractor.agents.pk_summary.pk_sum_row_cleanup_step import RowCleanupStep
from extractor.agents.pk_summary.pk_sum_statistic_rows_fold_step import (
    StatisticRowsFoldStep,
    clean_header,
    find_statistic_label_column,
    fold_statistic_rows,
    is_dispersion_label,
)

DATA = Path(__file__).parent / "data" / "pk_summary_tables"


def _load(name: str) -> str:
    return (DATA / name).read_text().strip()


def _summary_rows(md: str) -> str:
    """What IndividualDataDelStep left of the table: header + the Median and IQR rows."""
    lines = md.split("\n")
    return "\n".join(lines[:2] + [l for l in lines[2:] if l.startswith("| Median") or l.startswith("| IQR")])


TABLE1 = _load("27180885_table1.md")
TABLE2 = _load("27180885_table2.md")
SUMMARY1 = _summary_rows(TABLE1)
SUMMARY2 = _summary_rows(TABLE2)


def _folded(md_summary, md_table):
    out = fold_statistic_rows(md_summary, md_table)
    assert out is not None
    md, subject_n = out
    df = markdown_to_dataframe(md)
    return df, subject_n


# ---------------------------------------------------------------- 27180885 Table 1


def test_table1_statistic_column_is_subject_id():
    df = markdown_to_dataframe(SUMMARY1)
    assert find_statistic_label_column(df) == "('Subject ID', 'Subject ID', 'Subject ID')"


def test_table1_folds_into_one_median_iqr_cell_per_parameter():
    df, _ = _folded(SUMMARY1, TABLE1)
    assert list(df.columns) == ["Parameter type", "Median (IQR)"]
    cells = dict(zip(df["Parameter type"], df["Median (IQR)"]))
    assert cells["Umbilical cord venous plasma (ng/ml) BUP"] == "5.3 (11.5)"
    assert cells["Umbilical cord venous plasma (ng/ml) OHBUP"] == "103.6 (108.3)"
    assert cells["Maternal venous plasma (ng/ml) TB"] == "97.3 (169.2)"
    assert cells["Umbilical cord venous plasma to maternal plasmaratio BUP (n=18)"] == "0.53 (0.35)"


def test_table1_columns_without_a_statistic_are_not_rows():
    df, _ = _folded(SUMMARY1, TABLE1)
    # race, dose, dose frequency and time since last dose have empty Median and IQR cells
    assert df.shape[0] == 11
    assert not any("Race" in p or "dose" in p for p in df["Parameter type"])


def test_table1_subject_n_is_the_number_of_measured_individual_cells():
    df, subject_n = _folded(SUMMARY1, TABLE1)
    n = dict(zip(df["Parameter type"], subject_n))
    # 22 subjects; <LOD, <LLOQ and ND cells are not measurements (ground truth: 18/18/21, 20/20/21, 18/18/21)
    assert n["Umbilical cord venous plasma (ng/ml) BUP"] == "18"
    assert n["Umbilical cord venous plasma (ng/ml) OHBUP"] == "18"
    assert n["Umbilical cord venous plasma (ng/ml) TB"] == "21"
    assert n["Maternal venous plasma (ng/ml) BUP"] == "20"
    assert n["Maternal venous plasma (ng/ml) OHBUP"] == "20"
    assert n["Maternal venous plasma (ng/ml) TB"] == "21"
    assert n["Umbilical cord venous plasma to maternal plasmaratio BUP (n=18)"] == "18"
    assert n["Umbilical cord venous plasma to maternal plasmaratio TB (n=21)"] == "21"
    assert n["Age, years"] == "22"  # subject "N" is a subject, not an "n" row


# ---------------------------------------------------------------- 27180885 Table 2


def test_table2_folds_the_same_way():
    df, subject_n = _folded(SUMMARY2, TABLE2)
    assert list(df.columns) == ["Parameter type", "Median (IQR)"]
    assert df.shape[0] == 10  # 12 columns minus dose and dose frequency, which have no Median/IQR cell
    cells = dict(zip(df["Parameter type"], df["Median (IQR)"]))
    n = dict(zip(df["Parameter type"], subject_n))
    assert cells["Bupropion, ng/ml Umbilical cord venous plasma"] == "7.6 (12.6)"
    assert cells["TB, ng/ml Amniotic fluid: umbilical cord venous plasma ratio"] == "2.2 (1.6)"
    # ground truth Subject N: 8 / 8 / 9 (one <LOD or <LLOQ among the 9 subjects)
    assert n["Bupropion, ng/ml Umbilical cord venous plasma"] == "8"
    assert n["Bupropion, ng/ml Amniotic fluid"] == "8"
    assert n["Bupropion, ng/ml Maternal plasma"] == "9"
    assert n["OHBUP, ng/ml Umbilical cord venous plasma"] == "8"
    assert n["TB, ng/ml Amniotic fluid"] == "9"


def test_table2_labels_are_recovered_when_the_subject_id_column_was_dropped():
    # second run of 27180885: IndividualDataDelStep left "Subject ID" out of col_list, so the
    # summary block was two unlabelled rows of numbers; the labels are still in the table
    df_s = markdown_to_dataframe(SUMMARY2)
    unlabelled = dataframe_to_markdown(df_s.drop(columns=[df_s.columns[0]]))
    assert find_statistic_label_column(markdown_to_dataframe(unlabelled)) is None
    df, subject_n = _folded(unlabelled, TABLE2)
    assert list(df.columns) == ["Parameter type", "Median (IQR)"]
    cells = dict(zip(df["Parameter type"], df["Median (IQR)"]))
    assert cells["Bupropion, ng/ml Amniotic fluid"] == "10.9 (14.8)"
    assert dict(zip(df["Parameter type"], subject_n))["Bupropion, ng/ml Amniotic fluid"] == "8"


def test_unlabelled_rows_that_are_not_in_the_original_table_are_left_alone():
    df_s = markdown_to_dataframe(SUMMARY2)
    unlabelled = dataframe_to_markdown(df_s.drop(columns=[df_s.columns[0]]))
    assert fold_statistic_rows(unlabelled, TABLE1) is None
    assert fold_statistic_rows(unlabelled, None) is None


def test_the_whole_fold_step_updates_the_state_and_skips_alignment():
    outputs = []

    def cb(step_output=None, step_reasoning_process=None, **kw):
        if step_output:
            outputs.append(step_output)

    state = {"md_table": TABLE1, "md_table_summary": SUMMARY1, "step_callback": cb}
    StatisticRowsFoldStep().execute(state)
    assert state["statistic_rows_folded"] is True
    assert state["md_table_summary"].startswith("| Parameter type | Median (IQR) |")
    assert len(state["subject_n_counted"]) == 11
    assert any("Subject N per row" in o for o in outputs)

    # no llm in the state: the alignment step must not call the model
    res, aligned, usage = ParametertypeAlignStep().execute_directly(state)
    assert aligned == state["md_table_summary"]
    assert usage["total_tokens"] == 0


# ---------------------------------------------------------------- other shapes


def test_mean_sd_and_n_rows_fold_with_n_taken_from_the_table():
    md = dataframe_to_markdown(
        pd.DataFrame(
            [["Mean", "12.5", "120"], ["SD", "3.1", "30"], ["n", "20", "18"]],
            columns=["Statistic", "Cmax (ng/mL)", "AUC (ng·h/mL)"],
        )
    )
    df, subject_n = _folded(md, md)
    assert list(df.columns) == ["Parameter type", "Mean (SD)"]
    assert df["Mean (SD)"].tolist() == ["12.5 (3.1)", "120 (30)"]
    assert subject_n == ["20", "18"]


def test_min_and_max_rows_become_a_range():
    md = dataframe_to_markdown(
        pd.DataFrame(
            [["Median", "1.5"], ["Min", "1.0"], ["Max", "2.0"]], columns=["", "Tmax (h)"]
        )
    )
    df, _ = _folded(md, None)
    assert list(df.columns) == ["Parameter type", "Median (Range)"]
    assert df["Median (Range)"].tolist() == ["1.5 (1.0–2.0)"]


def test_mean_and_median_each_take_their_own_dispersion():
    md = dataframe_to_markdown(
        pd.DataFrame(
            [["Mean", "10"], ["SD", "2"], ["Median", "9"], ["IQR", "3"]],
            columns=["Subject", "CL (L/h)"],
        )
    )
    df, _ = _folded(md, None)
    assert list(df.columns) == ["Parameter type", "Mean (SD)", "Median (IQR)"]
    assert df.iloc[0].tolist() == ["CL (L/h)", "10 (2)", "9 (3)"]


def test_a_parameter_column_with_statistic_headers_is_left_alone():
    # the usual "Parameter | Mean | SD" layout: nothing to fold
    md = dataframe_to_markdown(
        pd.DataFrame([["Cmax", "12.5", "3.1"], ["AUC", "120", "30"]], columns=["Parameter", "Mean", "SD"])
    )
    assert fold_statistic_rows(md, md) is None


def test_repeated_statistic_labels_next_to_a_parameter_column_are_left_alone():
    md = dataframe_to_markdown(
        pd.DataFrame(
            [["Cmax", "Mean", "12.5"], ["Cmax", "SD", "3.1"], ["AUC", "Mean", "120"], ["AUC", "SD", "30"]],
            columns=["Parameter", "Statistic", "Group A"],
        )
    )
    assert fold_statistic_rows(md, md) is None


def test_a_statistic_column_next_to_text_columns_is_left_alone():
    md = dataframe_to_markdown(
        pd.DataFrame([["Mean", "12.5", "oral"], ["SD", "3.1", "oral"]], columns=["Stat", "Cmax", "Route"])
    )
    assert fold_statistic_rows(md, md) is None


def test_clean_header_flattens_stacked_headers():
    assert clean_header("('Umbilical cord venous plasma (ng/ml)', 'Unnamed: 7_level_1', 'BUP')") == (
        "Umbilical cord venous plasma (ng/ml) BUP"
    )
    assert clean_header("('Age, years', 'Age, years', 'Age, years')") == "Age, years"
    assert clean_header("Cmax (ng/mL)") == "Cmax (ng/mL)"


# ---------------------------------------------------------------- Assembly and Row Cleanup

COLS = [
    "Drug name", "Analyte", "Specimen", "Population", "Pregnancy stage", "Pediatric/Gestational age",
    "Subject N", "Parameter type", "Parameter unit", "Main value", "Statistics type",
    "Variation type", "Variation value", "Interval type", "Lower bound", "Upper bound", "P value",
]


def _row(**kw):
    base = dict.fromkeys(COLS, "N/A")
    base.update(
        {"Drug name": "Bupropion", "Analyte": "Bupropion", "Specimen": "Umbilical cord venous plasma",
         "Population": "Adult", "Pregnancy stage": "Delivery", "Subject N": "23",
         "Parameter type": "concentration", "Parameter unit": "ng/ml"}
    )
    base.update(kw)
    return base


def _cleanup(rows):
    outputs = []

    def cb(step_output=None, step_reasoning_process=None, **kw):
        if step_output:
            outputs.append(step_output)

    state = {"df_combined": pd.DataFrame(rows, columns=COLS), "step_callback": cb}
    _, df, _ = RowCleanupStep().execute_directly(state)
    return df, outputs


def test_assembly_writes_the_counted_subject_n_over_the_matched_one():
    one = lambda **kw: dataframe_to_markdown(pd.DataFrame([kw, kw]))  # two rows per sub-table
    state = {
        "drug_list": [one(**{"Drug name": "Bupropion", "Analyte": "Bupropion", "Specimen": "plasma"})],
        "patient_list": [one(**{"Population": "Adult", "Pregnancy stage": "Delivery",
                                "Pediatric/Gestational age": "N/A", "Subject N": "23"})],
        "type_unit_list": [one(**{"Parameter type": "concentration", "Parameter unit": "ng/ml"})],
        "value_list": [one(**{"Main value": "5.3", "Statistics type": "Median", "Variation type": "IQR",
                              "Variation value": "11.5", "Interval type": "N/A", "Lower bound": "N/A",
                              "Upper bound": "N/A", "P value": "N/A"})],
        "subject_n_counted": ["18", None],
        "step_callback": lambda **kw: None,
    }
    _, df, _ = AssemblyStep().execute_directly(state)
    assert df["Subject N"].tolist() == ["18", "23"]


def test_an_iqr_row_is_folded_into_the_median_row_of_the_same_parameter():
    # what the Table 2 path produced: one "Median" row and one "IQR" row per parameter
    df, _ = _cleanup([
        _row(**{"Main value": "7.6", "Statistics type": "Median"}),
        _row(**{"Main value": "12.6", "Statistics type": "IQR"}),
    ])
    assert df.shape[0] == 1
    r = df.iloc[0]
    assert (r["Main value"], r["Statistics type"], r["Variation type"], r["Variation value"]) == (
        "7.6", "Median", "IQR", "12.6")


def test_a_row_with_only_a_variation_value_is_kept():
    df, _ = _cleanup([_row(**{"Variation type": "IQR", "Variation value": "11.5"})])
    assert df.shape[0] == 1
    assert df.iloc[0]["Variation value"] == "11.5"


def test_dropped_rows_are_reported_with_the_reason():
    df, outputs = _cleanup([
        _row(**{"Main value": "5.3", "Statistics type": "Median"}),
        _row(**{"Parameter type": "Race/ethnicity", "Parameter unit": "N/A"}),  # no number anywhere
        _row(**{"Parameter type": "n", "Main value": "23", "Statistics type": "Count"}),  # equals Subject N
    ])
    assert df.shape[0] == 1
    reasons = [o for o in outputs if o.startswith("Row Cleanup dropped")]
    assert any("no numeric value" in o and "Race/ethnicity" in o for o in reasons)
    assert any("Main value equals Subject N" in o for o in reasons)


@pytest.mark.parametrize("label,expected", [("IQR", True), ("s.d.", True), ("CV%", True),
                                            ("Median", False), ("Range", True), ("Mean", False)])
def test_is_dispersion_label(label, expected):
    assert is_dispersion_label(label) is expected
