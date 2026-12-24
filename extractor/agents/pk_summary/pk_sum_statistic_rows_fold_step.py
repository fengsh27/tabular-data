"""Fold the summary-statistic rows of an individual-level table into one value per parameter.

PMID 27180885 (pk-summary, multi-agent gpt-5.4 run of 2026-11-25): both tables list one
row per subject and end with a "Median" row and an "IQR" row, the labels sitting in the
"Subject ID" column. After the individual rows are deleted the table is two rows of
statistic labels and the parameters are the column headers:

| Subject ID | Umbilical cord venous plasma (ng/ml) BUP | ... |
| Median     | 5.3  | ... |
| IQR        | 11.5 | ... |

Left to the model, Table 1 was transposed into "Parameter type | Median | IQR"; the IQR
column became its own sub-table, the value-extraction step wrote "IQR" into Interval type
with no bounds and no value, and Row Cleanup dropped the row: every variation was lost.
Table 2 kept "Subject ID" as the parameter column, so "Median" and "IQR" became Parameter
type values and the IQR widths were curated as parameters called "IQR". The paper scored
0 strict F1 either way.

This step restructures the table deterministically, before the model sees it:

| Parameter type                           | Median (IQR) |
| Umbilical cord venous plasma (ng/ml) BUP | 5.3 (11.5)   |

which is the "median (IQR)" cell layout the value-extraction prompt already handles. It
also counts, per parameter column, the individual rows holding a plain number (the N
behind the statistic: 18 of the 22 cord-plasma bupropion cells are numbers, the other 4
are <LOD) and hands the counts to the Assembly step as Subject N; a row labelled "n" in
the table takes precedence over the count.

The fold only runs when the table is unambiguously of this shape: exactly one column whose
cells are all statistic labels, each label once, at least one central statistic (mean,
median, geometric mean), and every other column numeric or empty. Anything else is left
to the ParametertypeAlignStep as before.
"""
import ast
import logging
import re

import pandas as pd

from TabFuncFlow.utils.table_utils import dataframe_to_markdown, markdown_to_dataframe
from extractor.agents.agent_utils import DEFAULT_TOKEN_USAGE
from extractor.agents.pk_summary.pk_sum_common_step import PKSumCommonStep

logger = logging.getLogger(__name__)

NO_VALUE_CELLS = frozenset({"", "N/A", "NA", "n/a", "ND", "nan", "None", "-", "—", "–"})

# statistic labels as they appear in a table, lower-cased -> canonical label
CENTRAL_LABELS = {
    "mean": "Mean",
    "arithmetic mean": "Mean",
    "median": "Median",
    "geometric mean": "Geometric mean",
    "geomean": "Geometric mean",
    "gm": "Geometric mean",
}
DISPERSION_LABELS = {
    "sd": "SD",
    "s.d.": "SD",
    "std": "SD",
    "std dev": "SD",
    "std. dev.": "SD",
    "standard deviation": "SD",
    "se": "SE",
    "s.e.": "SE",
    "standard error": "SE",
    "sem": "SEM",
    "s.e.m.": "SEM",
    "cv": "CV%",
    "cv%": "CV%",
    "cv (%)": "CV%",
    "%cv": "CV%",
    "coefficient of variation": "CV%",
    "iqr": "IQR",
    "interquartile range": "IQR",
    "range": "Range",
    "min": "Min",
    "minimum": "Min",
    "max": "Max",
    "maximum": "Max",
    "90% ci": "90% CI",
    "95% ci": "95% CI",
}
COUNT_LABELS = {"n", "no", "no.", "number", "count", "n (%)"}
# "Mean ± SD", "Median (IQR)", "Median [range]": a central statistic with its dispersion in
# the same row; the cells already have the "x (y)" layout and are kept as they are
_COMBINED = re.compile(
    r"^(mean|median|geometric mean)\s*(?:\(|\[|±)\s*"
    r"(sd|s\.d\.|se|sem|cv%?|iqr|range|min[-–]max|95% ci)\s*(?:\)|\])?$"
)
# which dispersion statistics belong to which central statistic when a table has several
AFFINITY = {
    "Mean": {"SD", "SE", "SEM", "CV%", "90% CI", "95% CI", "Range"},
    "Median": {"IQR", "Range", "Min", "Max", "90% CI", "95% CI"},
    "Geometric mean": {"CV%", "SD", "90% CI", "95% CI", "Range"},
}

# a cell that is a number, a range, "x (y)", "x ± y" or a percentage: digits and numeric
# punctuation only (same idea as the header-categorize check)
_NUMERIC_CELL = re.compile(r"^[\s<>≤≥~≈±+\-–−]*\d[\d\s.,()\[\]±/%–−\-+<>≤≥~≈:;]*$")
# a plain measured number, optionally with a footnote mark: counts as one subject with a
# value; "<LOD", "ND", "NA" and blanks do not
_PLAIN_NUMBER = re.compile(r"^[+-]?\d+(\.\d+)?\s*[a-z*†‡§¶]?$", re.IGNORECASE)
_UNNAMED = re.compile(r"^Unnamed:?\s*\d+(_level_\d+)?$")
_DISPERSION_WORDS = {k for k in DISPERSION_LABELS} | {v.lower() for v in DISPERSION_LABELS.values()}


def _norm(label: str) -> str:
    return re.sub(r"\s+", " ", str(label).strip().rstrip("*†‡§¶:").strip()).lower()


def classify_statistic_label(label: str) -> tuple[str, str] | None:
    """("central" | "dispersion" | "count" | "combined", canonical label), or None."""
    key = _norm(label)
    if key in CENTRAL_LABELS:
        return "central", CENTRAL_LABELS[key]
    if key in DISPERSION_LABELS:
        return "dispersion", DISPERSION_LABELS[key]
    if key in COUNT_LABELS:
        return "count", "N"
    m = _COMBINED.match(key)
    if m:
        central = CENTRAL_LABELS[m.group(1)]
        disp = DISPERSION_LABELS.get(m.group(2), m.group(2).upper())
        return "combined", f"{central} ({disp})"
    return None


def is_dispersion_label(label: str) -> bool:
    """SD, SE, CV%, IQR ... as a statistic name (used by Row Cleanup as well)."""
    return _norm(label) in _DISPERSION_WORDS


def clean_header(header: str) -> str:
    """Readable text for a stacked header such as
    "('Umbilical cord venous plasma (ng/ml)', 'Unnamed: 7_level_1', 'BUP')"
    -> "Umbilical cord venous plasma (ng/ml) BUP". Other headers are returned as they are.
    """
    text = str(header).strip()
    if text.startswith("(") and text.endswith(")"):
        try:
            parts = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(parts, tuple):
            kept = []
            for p in parts:
                p = str(p).strip()
                if not p or _UNNAMED.match(p) or p in kept:
                    continue
                kept.append(p)
            return " ".join(kept) if kept else text
    return text


def _cells(series: pd.Series) -> list[str]:
    return [c for c in (str(v).strip() for v in series) if c not in NO_VALUE_CELLS]


def find_statistic_label_column(df: pd.DataFrame) -> str | None:
    """The one column whose every cell is a statistic label (each once, at least one
    central or combined); None when there is no such column, more than one, or any other
    column holds text that is not a number."""
    if df.shape[0] == 0:
        return None
    candidates = []
    for col in df.columns:
        labels = [str(v).strip() for v in df[col]]
        kinds = [classify_statistic_label(c) for c in labels]
        if any(k is None for k in kinds):
            continue
        canon = [k[1] for k in kinds]
        if len(set(canon)) != len(canon):
            continue
        if not any(k[0] in ("central", "combined") for k in kinds):
            continue
        candidates.append(col)
    if len(candidates) != 1:
        return None
    label_col = candidates[0]
    for col in df.columns:
        if col == label_col:
            continue
        cells = _cells(df[col])
        if cells and not all(_NUMERIC_CELL.match(c) for c in cells):
            return None
    return label_col


def _count_subjects(
    df_original: pd.DataFrame, label_col: str, param_col: str, statistic_labels: set[str]
) -> str | None:
    """Number of individual rows of df_original whose param_col cell is a plain number.

    The individual rows are the ones not labelled with one of the statistic labels of the
    summary block (statistic_labels, normalised). Only those labels are excluded, not every
    label the module knows: subject "N" of 27180885 is a subject, not an "n" row.
    """
    if label_col not in df_original.columns or param_col not in df_original.columns:
        return None
    individual = df_original[[_norm(v) not in statistic_labels for v in df_original[label_col]]]
    n = sum(1 for v in individual[param_col] if _PLAIN_NUMBER.match(str(v).strip()))
    return str(n) if n > 0 else None


def _recover_label_column(df_summary: pd.DataFrame, df_original: pd.DataFrame) -> pd.DataFrame | None:
    """The summary block with its statistic labels put back from the original table.

    IndividualDataDelStep may drop the column that carries the labels (27180885 Table 2,
    second run: "Subject ID" was left out of col_list, leaving two unlabelled rows of
    numbers). Each summary row is looked up in the original table by its values over the
    summary columns; a column of the original that is not in the summary and whose cells on
    those rows are all statistic labels is the label column.
    """
    if df_original.empty or df_summary.empty:
        return None
    cols = [c for c in df_summary.columns if c in df_original.columns]
    if len(cols) != df_summary.shape[1]:
        return None
    orig = df_original[cols].astype(str).apply(lambda r: tuple(v.strip() for v in r), axis=1)
    matched_rows = []
    for _, row in df_summary.iterrows():
        key = tuple(str(v).strip() for v in row[cols])
        hits = [i for i, v in enumerate(orig) if v == key]
        if len(hits) != 1:
            return None
        matched_rows.append(hits[0])
    for col in df_original.columns:
        if col in cols:
            continue
        labels = [str(df_original.iloc[i][col]).strip() for i in matched_rows]
        if all(classify_statistic_label(c) is not None for c in labels):
            recovered = df_original.iloc[matched_rows][[col] + cols].reset_index(drop=True)
            if find_statistic_label_column(recovered) == col:
                return recovered
    return None


def fold_statistic_rows(
    md_table_summary: str, md_table: str | None = None
) -> tuple[str, list[str | None]] | None:
    """Return (folded markdown table, Subject N per row) or None when the table is not a
    block of statistic rows (see the module docstring)."""
    df = markdown_to_dataframe(md_table_summary)
    df_original = markdown_to_dataframe(md_table) if md_table else pd.DataFrame()
    label_col = find_statistic_label_column(df)
    if label_col is None and not df_original.empty:
        recovered = _recover_label_column(df, df_original)
        if recovered is not None:
            df = recovered
            label_col = find_statistic_label_column(df)
    if label_col is None:
        return None

    rows: dict[str, pd.Series] = {}
    kinds: dict[str, str] = {}
    order: list[str] = []
    for _, row in df.iterrows():
        kind, canon = classify_statistic_label(str(row[label_col]))
        rows[canon] = row
        kinds[canon] = kind
        order.append(canon)

    centrals = [c for c in order if kinds[c] == "central"]
    dispersions = [c for c in order if kinds[c] == "dispersion"]
    combined = [c for c in order if kinds[c] == "combined"]
    count_row = rows.get("N") if "N" in kinds else None

    param_cols = [c for c in df.columns if c != label_col]

    def cell(canon: str, col: str) -> str:
        v = str(rows[canon][col]).strip()
        return "" if v in NO_VALUE_CELLS else v

    # Min and Max rows together are a range
    if "Min" in dispersions and "Max" in dispersions and "Range" not in dispersions:
        rng = pd.Series(
            {
                col: f"{cell('Min', col)}–{cell('Max', col)}"
                if cell("Min", col) and cell("Max", col)
                else ""
                for col in df.columns
            }
        )
        rows["Range"] = rng
        kinds["Range"] = "dispersion"
        dispersions = [d for d in dispersions if d not in ("Min", "Max")] + ["Range"]

    # value columns: (header, central canon or None, dispersion canon or None)
    value_cols: list[tuple[str, str | None, str | None]] = []
    for c in combined:
        value_cols.append((c, c, None))
    claimed: set[str] = set()
    for c in centrals:
        mine = [
            d for d in dispersions
            if d not in claimed and (len(centrals) == 1 or d in AFFINITY.get(c, set()))
        ]
        if mine:
            for d in mine:
                claimed.add(d)
                value_cols.append((f"{c} ({d})", c, d))
        else:
            value_cols.append((c, c, None))
    for d in dispersions:
        if d not in claimed:
            value_cols.append((d, None, d))

    def value(col: str, central: str | None, disp: str | None) -> str:
        cv = cell(central, col) if central else ""
        dv = cell(disp, col) if disp else ""
        if central and disp:
            if cv and dv:
                return f"{cv} ({dv})"
            if dv:
                return f"N/A ({dv})"
            return cv
        return cv or dv

    statistic_labels = {_norm(v) for v in df[label_col]}
    out_rows: list[list[str]] = []
    subject_n: list[str | None] = []
    for col in param_cols:
        values = [value(col, c, d) for _, c, d in value_cols]
        if not any(values):
            continue  # a column with no statistic at all (race, dose frequency, ...)
        out_rows.append([clean_header(col)] + values)
        n = None
        if count_row is not None:
            raw = str(count_row[col]).strip()
            if re.fullmatch(r"\d+", raw):
                n = raw
        if n is None and not df_original.empty:
            n = _count_subjects(df_original, label_col, col, statistic_labels)
        subject_n.append(n)

    if not out_rows:
        return None
    df_out = pd.DataFrame(out_rows, columns=["Parameter type"] + [h for h, _, _ in value_cols])
    return dataframe_to_markdown(df_out), subject_n


class StatisticRowsFoldStep(PKSumCommonStep):
    """Deterministic step between IndividualDataDelStep and ParametertypeAlignStep."""

    def __init__(self):
        super().__init__()
        self.start_title = "Folding Statistic Rows"
        self.end_title = "Completed to Fold Statistic Rows"

    def execute_directly(self, state):
        md_table_summary = state["md_table_summary"]
        md_table = state.get("md_table")
        folded = fold_statistic_rows(md_table_summary, md_table)
        if folded is None:
            self._step_output(
                state,
                step_output="No block of statistic rows (Median/IQR, Mean/SD, ...) with "
                "parameters as column headers; table left as it is.",
            )
            return None, None, {**DEFAULT_TOKEN_USAGE}
        md_folded, subject_n = folded
        self._step_output(state, step_output="Result (md_table_summary, statistic rows folded):")
        self._step_output(state, step_output=md_folded)
        self._step_output(
            state,
            step_output=f"Subject N per row (from an 'n' row or counted from the individual rows): {subject_n}",
        )
        return None, folded, {**DEFAULT_TOKEN_USAGE}

    def leave_step(self, state, res, processed_res=None, token_usage=None):
        if processed_res is not None:
            md_folded, subject_n = processed_res
            state["md_table_summary"] = md_folded
            state["statistic_rows_folded"] = True
            state["subject_n_counted"] = subject_n
        else:
            state["statistic_rows_folded"] = False
            state["subject_n_counted"] = None
        return super().leave_step(state, res, processed_res, token_usage)
