import re
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
import logging

from TabFuncFlow.utils.table_utils import markdown_to_dataframe
from extractor.agents.agent_utils import display_md_table
from extractor.agents.common_agent.common_agent import RetryException
from extractor.agents.pk_summary.pk_sum_common_agent import PKSumCommonAgentResult

logger = logging.getLogger(__name__)

UNIT_EXTRACTION_PROMPT = ChatPromptTemplate.from_template("""
The following main table contains pharmacokinetics (PK) data:  
{processed_md_table_aligned}
Here is the table caption:  
{caption}
From the main table above, I have extracted some columns to create Subtable 1:  
Below is Subtable 1:
{processed_md_sub_table}
Please note that the column "{key_with_parameter_type}" in Subtable 1 roughly represents the parameter type.
Carefully analyze the table and follow these steps:  
(1) Refer to the "{key_with_parameter_type}" column in Subtable 1 to construct two separate lists: one for a new "Parameter type" and another for "Parameter unit". If the information in Subtable 1 is too coarse or ambiguous, you may need to refer to the main table and its caption to refine and clarify your summarized "Parameter type" and "Parameter unit".
    - "Parameter type" names the quantity the numbers in the value column measure (concentration, Cmax, Cmin, Cavg, AUC, tmax, t1/2, clearance, volume of distribution, a ratio such as milk/plasma or cord/maternal, ...). It is never a sampling or dosing time, a study period, a subject count, a specimen or a group name - those are curated by other steps (Time value, Subject N, Specimen, Population).
    - "Parameter unit" is the unit the numbers in the value column are expressed in. A unit written in the header, usually in parentheses (ng/mL, ug/L, mg, L/h, mL/min/kg, %), is that unit. A time unit (h, min, day) is the parameter unit only when the parameter itself is a time (tmax, t1/2, MRT, lag time).
    - Example: a header "Time after drug administration (ng/mL)" with sub-headers "6 h (n = 2)", "12 h (n = 7)" describes concentrations in ng/mL measured 6 h and 12 h after dosing in 2 and 7 subjects. Return Parameter type "concentration" and Parameter unit "ng/mL" for every such row; "6 h" is a Time value and "n = 2" a Subject N, not the parameter type or unit. When the header gives only the unit and the caption only says "pharmacokinetics data", values with a concentration unit are a "concentration".
(2) Return a tuple containing two lists:  
    - The first list should contain the extracted "Parameter type" values.  
    - The second list should contain the corresponding "Parameter unit" values.  
(3) **Strictly ensure that you process only rows 0 to {row_max_index} from the column "{key_with_parameter_type}".**  
    - The number of processed rows must **exactly match** the number of rows in the Subtable 1—no more, no less. 
(4) For rows in Subtable 1 that can not be extracted, enter "N/A" for the entire row. 
(5) The returned list should be like this:  
    {{"extracted_param_units": {{"parameter_types": ["Parameter type 1", "Parameter type 2", ...], "parameter_units": ["Unit 1", "Unit 2", ...]}}}}

### **Output Format**
The output **must** exactly follow the format of the following example:

{{"extracted_param_units": {{"parameter_types": ["Parameter type 1", "Parameter type 2", ...], "parameter_units": ["Unit 1", "Unit 2", ...]}}}}

""")


class ExtractedParamTypeUnits(BaseModel):
    parameter_types: List[str] = Field(default_factory=list, description="Extracted 'Parameter type' values.")
    parameter_units: List[str] = Field(
        default_factory=list, description="Corresponding 'Parameter unit' values."
    )


class ParamTypeUnitExtractionResult(PKSumCommonAgentResult):
    """Unit Extraction Result"""

    extracted_param_units: ExtractedParamTypeUnits = Field(
        description="An object with lists of extracted parameter types and their corresponding units."
    )


def get_param_type_unit_extraction_prompt(
    md_table_aligned: str, md_sub_table: str, col_mapping: dict, caption: str
) -> str | None:
    parameter_type_count = list(col_mapping.values()).count("Parameter type")
    # parameter_unit_count = list(match_dict.values()).count("Parameter unit")
    if parameter_type_count == 1:
        key_with_parameter_type = [
            key for key, value in col_mapping.items() if value == "Parameter type"
        ][0]
        return UNIT_EXTRACTION_PROMPT.format(
            processed_md_table_aligned=display_md_table(md_table_aligned),
            caption=caption,
            processed_md_sub_table=display_md_table(md_sub_table),
            key_with_parameter_type=key_with_parameter_type,
            row_max_index=markdown_to_dataframe(md_sub_table).shape[0] - 1,
        )
    return None


def pre_process_param_type_unit(md_table: str, col_mapping: dict):
    parameter_type_count = list(col_mapping.values()).count("Parameter type")
    parameter_unit_count = list(col_mapping.values()).count("Parameter unit")
    if parameter_type_count == 1 and parameter_unit_count == 0:
        return True
    return False


# A unit written in the source header, e.g. "Time after azithromycin administration (ng/mL)":
# a parenthesised group containing "/" or "%" or a mass / volume / amount unit word.
_UNIT_IN_PARENS = re.compile(
    r"\(([^()]*?(?:/|%|\b(?:[munpkµμ]?g|[munpµμ]?mol|m?L|ml|IU|U|mEq)\b)[^()]*)\)", re.IGNORECASE
)
_TIME_UNITS = {
    "s", "sec", "second", "seconds", "min", "minute", "minutes", "h", "hr", "hrs", "hour", "hours",
    "d", "day", "days", "wk", "week", "weeks", "mo", "month", "months",
}
# parameters whose unit legitimately is a time
_TIME_PARAMETER = re.compile(
    r"t\s*max|t\s*1/2|t\s*½|half[\s-]*life|mrt|mean residence|lag|t\s*lag|duration|time to|"
    r"time of|onset|interval|elimination time|absorption time|sampling time|dosing interval|tau\b",
    re.IGNORECASE,
)


def _is_time_unit(unit: str) -> bool:
    return re.sub(r"[\s.]+", "", str(unit)).lower() in _TIME_UNITS


def time_unit_conflicts(type_text: str, parameter_type: str, parameter_unit: str) -> str | None:
    """A row whose source header carries a non-time unit in parentheses, but whose extracted
    unit is a time unit while the extracted parameter is not a time parameter - the 12634646
    failure, where "('Time after azithromycin administration (ng/mL)', '6 h (n = 2)')" became
    Parameter type "Time after azithromycin administration" / unit "h" on all 40 rows.
    Returns the header unit that was ignored, or None when there is no conflict."""
    if not _is_time_unit(parameter_unit):
        return None
    if _TIME_PARAMETER.search(str(parameter_type)):
        return None
    match = _UNIT_IN_PARENS.search(str(type_text))
    if match is None:
        return None
    header_unit = match.group(1).strip()
    if _is_time_unit(header_unit):
        return None
    return header_unit


def _source_type_column(md_table: str, col_mapping: dict) -> list[str] | None:
    df = markdown_to_dataframe(md_table)
    cols = [c for c in df.columns if col_mapping.get(c) == "Parameter type"]
    if len(cols) != 1:
        cols = [c for c in df.columns if c == "Parameter type"]
    if len(cols) != 1:
        return None
    return df[cols[0]].astype(str).tolist()


def post_process_validate_matched_tuple(
    res: ParamTypeUnitExtractionResult,
    md_table: str,
    col_mapping: dict,
):
    matched_tuple = (
        res.extracted_param_units.parameter_types,
        res.extracted_param_units.parameter_units,
    )
    expected_rows = markdown_to_dataframe(md_table).shape[0]
    if len(matched_tuple[0]) != expected_rows or len(matched_tuple[1]) != expected_rows:
        error_msg = (
            f"Mismatch: Expected {expected_rows} rows, but got {len(matched_tuple[0])} (types) "
            f"and {len(matched_tuple[1])} (units)."
        )
        logger.error(error_msg)
        raise RetryException(error_msg)

    source_types = _source_type_column(md_table, col_mapping)
    if source_types is not None:
        conflicts = []
        for idx, (src, ptype, punit) in enumerate(zip(source_types, *matched_tuple)):
            header_unit = time_unit_conflicts(src, ptype, punit)
            if header_unit is not None:
                conflicts.append((idx, src, ptype, punit, header_unit))
        if conflicts:
            idx, src, ptype, punit, header_unit = conflicts[0]
            error_msg = (
                f"{len(conflicts)} row(s) have a time unit as \"Parameter unit\" although the header "
                f"states the unit of the values. Row {idx}: header \"{src}\" -> you returned Parameter type "
                f"\"{ptype}\" / unit \"{punit}\". The values in that column are expressed in \"{header_unit}\", "
                f"so the Parameter unit must be \"{header_unit}\" and the Parameter type must name the quantity "
                f"measured (e.g. \"concentration\"), not the sampling time. The time point (e.g. \"6 h\") "
                f"and the subject count (\"n = 2\") are curated by other steps; leave them out."
            )
            logger.error(error_msg)
            raise RetryException(error_msg)

    return matched_tuple
