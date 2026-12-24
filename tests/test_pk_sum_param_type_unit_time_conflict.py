"""12634646 pk-summary: the stacked header "('Time after azithromycin administration (ng/mL)',
'6 h (n = 2)')" was turned into Parameter type "Time after azithromycin administration" / unit "h"
on all 40 rows (strict F1 0.000 in the 2026-11-25 and 2026-12-09 runs). The validator now sends
such an answer back to the model with the header's unit; legitimate time parameters pass."""
import pytest

from extractor.agents.common_agent.common_agent import RetryException
from extractor.agents.pk_summary.pk_sum_param_type_unit_extract_agent import (
    ExtractedParamTypeUnits,
    ParamTypeUnitExtractionResult,
    post_process_validate_matched_tuple,
    time_unit_conflicts,
)

HEADER = "('Time after azithromycin administration (ng/mL)', '{t} h (n = {n})')"
ROWS = [("6", "2"), ("12", "7"), ("24", "5"), ("72", "5"), ("168", "1")]
MD_SUB = "| Parameter type | Maternal serum |\n| --- | --- |\n" + "\n".join(
    f"| {HEADER.format(t=t, n=n)} | 311 ± 170 |" for t, n in ROWS
)
COL_MAPPING = {"Parameter type": "Parameter type", "Maternal serum": "Parameter value"}


def _res(types, units):
    return ParamTypeUnitExtractionResult(
        reasoning_process="",
        extracted_param_units=ExtractedParamTypeUnits(parameter_types=types, parameter_units=units),
    )


def test_12634646_answer_is_sent_back_with_the_header_unit():
    res = _res(["Time after azithromycin administration"] * 5, ["h"] * 5)
    with pytest.raises(RetryException) as excinfo:
        post_process_validate_matched_tuple(res, MD_SUB, COL_MAPPING)
    msg = str(excinfo.value)
    assert "5 row(s)" in msg and '"ng/mL"' in msg and "concentration" in msg


def test_concentration_in_header_unit_passes():
    res = _res(["concentration"] * 5, ["ng/mL"] * 5)
    assert post_process_validate_matched_tuple(res, MD_SUB, COL_MAPPING) == (["concentration"] * 5, ["ng/mL"] * 5)


@pytest.mark.parametrize(
    "type_text, ptype, punit",
    [
        ("tmax (h)", "tmax", "h"),                       # a time parameter with a time unit
        ("t1/2 (h)", "half-life", "h"),
        ("Cmax", "Cmax", "h"),                           # no unit in the header: nothing to compare
        ("Sampling time (h)", "sampling time", "h"),      # header unit is itself a time
        ("AUC0-12 (ng.h/mL)", "AUC0-12", "ng.h/mL"),      # a "h" inside a compound unit is not a time unit
        ("Clearance (L/h)", "clearance", "L/h"),
    ],
)
def test_legitimate_rows_do_not_conflict(type_text, ptype, punit):
    assert time_unit_conflicts(type_text, ptype, punit) is None


def test_conflict_reports_the_header_unit():
    assert time_unit_conflicts("Plasma level (ug/L) 24 h", "plasma level", "h") == "ug/L"
    assert time_unit_conflicts("('Concentration (ng/mL)', 'day 3')", "day", "day") == "ng/mL"


def test_row_count_mismatch_still_comes_first():
    res = _res(["concentration"] * 4, ["ng/mL"] * 4)
    with pytest.raises(RetryException, match="Mismatch"):
        post_process_validate_matched_tuple(res, MD_SUB, COL_MAPPING)
