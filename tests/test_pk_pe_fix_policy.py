"""The verify/correct loop must not oscillate or rewrite correct cells.

Replays the fixes the gpt-5.4 verifier proposed on PMID 27180885 (rerun of 2026-12-09, run
folder tabular-data-curated-data/2026-12-09-stat-rows-fold/pk-summary, log lines
"Verification Suggested Fix") against the source table and the pipeline's table before the
loop (tests/data/pk_summary_tables/27180885_table1*.md). The loop turned a 0.950 strict-F1
table into 0.650 by applying them. The policy in pk_pe_fix_policy.py decides, without a
model, which of them may be applied; the loop orchestration tests check that a declined or
contested table ends Unverified instead of running to MaxStepReached.
"""
from pathlib import Path

import pandas as pd
import pytest
from TabFuncFlow.utils.table_utils import dataframe_to_markdown, markdown_to_dataframe

from extractor.agents.agent_utils import DEFAULT_TOKEN_USAGE
from extractor.agents.pk_pe_agents.pk_pe_agents_types import FinalAnswerEnum
from extractor.agents.pk_pe_agents.pk_pe_fix_policy import (
    SourceIndex,
    cell_diff,
    decide_fixes,
    describe_ledger,
    parse_fix_lines,
    update_ledger,
)
from extractor.agents.pk_pe_agents.pk_pe_per_table_verify_step import PKPEPerTableVerifyCorrectStep

DATA = Path(__file__).parent / "data" / "pk_summary_tables"
SOURCE1 = (DATA / "27180885_table1.md").read_text().strip()
CURATED1 = (DATA / "27180885_table1_curated.md").read_text().strip()

# verbatim from the rerun log (rounds 1-3 on Table 1)
ROUND1 = """idx 5, Col "Variation value": change "42.0" to "19.0"
idx 6, Col "Variation value": change "412" to "20"
idx 7, Col "Subject N": change "20" to "22"
idx 9, Col "Subject N": change "21" to "22\""""
ROUND2 = """idx 3, Col "Analyte": change "BUP" to "OHBUP"
idx 8, Col "Subject N": change "18" to "20\""""
ROUND3 = """idx 4, Col "Analyte": change "BUP" to "TB"
idx 7, Col "Parameter value": change "424.7" to "497.2\""""
ROUND4 = """idx 5, Col "Variation value": change "19.0" to "42.0"
idx 6, Col "Variation value": change "20" to "412\""""


def _accepted(text, ledger=None):
    return decide_fixes(text, SOURCE1, ledger).accepted


# ---------------------------------------------------------------- parsing / source index


def test_parse_recognises_cell_row_and_other_lines():
    fixes = parse_fix_lines(
        'idx 3, Col "Analyte": change "BUP" to "OHBUP"\n'
        'Missing row: Drug name="Metformin", Analyte="Metformin"\n'
        "Extra idx 40: should be removed\n"
        "All values match."
    )
    assert [f.kind for f in fixes] == ["cell", "missing_row", "extra_row", "other"]
    assert (fixes[0].idx, fixes[0].col, fixes[0].from_value, fixes[0].to_value) == (3, "Analyte", "BUP", "OHBUP")
    assert fixes[2].idx == 40


def test_source_index_matches_numbers_as_whole_tokens_and_text_loosely():
    src = SourceIndex("| Cmax | 0.37 (n = 16) | < LOD |\n| Pregnancy | Trimester 3 |")
    assert src.contains("0.37")
    assert not src.contains("37")  # a substring of 0.37 is not a printed value
    assert src.contains("16")
    assert src.contains("<LOD") and src.contains("< LOD")
    assert src.contains("trimester 3")
    assert not src.contains("Late Pregnancy")


# ---------------------------------------------------------------- 27180885 replay


def test_round1_rejects_every_fix_the_verifier_got_wrong():
    d = decide_fixes(ROUND1, SOURCE1, {})
    assert d.accepted == []
    reasons = dict(d.rejected)
    # the Age IQR 42.0 is printed in the source; 19.0 is not printed anywhere
    assert '"42.0" to "19.0"' in "\n".join(reasons)
    # Subject N is a convention column: 20 counts the measured subjects, 22 the group
    assert all("curation decision" in r for l, r in d.rejected if "Subject N" in l)


def test_round2_accepts_the_analyte_fix_and_declines_the_subject_n_fix():
    d = decide_fixes(ROUND2, SOURCE1, {})
    assert d.accepted == ['idx 3, Col "Analyte": change "BUP" to "OHBUP"']
    assert [l for l, _ in d.rejected] == ['idx 8, Col "Subject N": change "18" to "20"']


def test_round3_keeps_the_pipeline_median_over_a_subjects_value():
    # 424.7 (the Median row) and 497.2 (subject A) are both printed: the pipeline value stands
    d = decide_fixes(ROUND3, SOURCE1, {})
    assert d.accepted == ['idx 4, Col "Analyte": change "BUP" to "TB"']
    line, reason = d.rejected[0]
    assert "424.7" in line and "judgement" in reason


def test_a_cell_changed_once_is_contested_when_touched_again():
    # as if round 1's fix had been applied: the ledger has the cell
    ledger = update_ledger({}, [(5, "Variation value", "42.0", "19.0"), (6, "Variation value", "412", "20")])
    d = decide_fixes(ROUND4, SOURCE1, ledger)
    assert d.accepted == []
    assert d.contested == ROUND4.split("\n")
    assert 'idx 5, Col "Variation value": "42.0" -> "19.0" (final)' in describe_ledger(ledger)


def test_filling_a_blank_convention_cell_from_the_source_is_allowed():
    assert _accepted('idx 0, Col "Pregnancy stage": change "N/A" to "Lactation"') == []  # not printed in Table 1
    src = SOURCE1 + "\n| Pregnancy stage | Lactation |"
    assert decide_fixes('idx 0, Col "Pregnancy stage": change "N/A" to "Lactation"', src, {}).accepted != []
    # ... but replacing an existing convention value is not
    assert decide_fixes('idx 0, Col "Pregnancy stage": change "Trimester 3" to "Lactation"', src, {}).accepted == []


def test_drug_name_is_a_convention_column():
    # run 3 of 27180885: the verifier changed Drug name to the metabolite on a ratio row;
    # 12709723: Drug name flipped Fluoxetine <-> Norfluoxetine. Both names are printed.
    d = decide_fixes('idx 3, Col "Drug name": change "Bupropion" to "TB"', SOURCE1, {})
    assert d.accepted == [] and "curation decision" in d.rejected[0][1]
    assert decide_fixes('idx 3, Col "Drug name": change "N/A" to "BUP"', SOURCE1, {}).accepted != []


def test_a_transcription_error_is_still_fixed():
    # "37" is not printed, "0.37" is: the classic misread the loop exists for
    src = "| Cmax | 0.37 |"
    assert decide_fixes('idx 0, Col "Parameter value": change "37" to "0.37"', src, {}).accepted != []


def test_blanking_a_value_that_is_not_printed_is_allowed_but_not_a_printed_one():
    assert _accepted('idx 5, Col "Variation value": change "999.9" to "N/A"') != []
    assert _accepted('idx 5, Col "Variation value": change "42.0" to "N/A"') == []


def test_row_insertions_and_removals_are_deferred_not_applied_in_the_loop():
    d = decide_fixes(
        'Missing row: Drug name="Bupropion", Analyte="TB"\nExtra idx 40: should be removed\n'
        'idx 3, Col "Analyte": change "BUP" to "OHBUP"',
        SOURCE1,
        {},
    )
    assert d.accepted == ['idx 3, Col "Analyte": change "BUP" to "OHBUP"']
    assert d.deferred_rows == ['Missing row: Drug name="Bupropion", Analyte="TB"', "Extra idx 40: should be removed"]


# ---------------------------------------------------------------- ledger from a real diff


def test_cell_diff_records_exactly_the_changed_cells():
    df = markdown_to_dataframe(CURATED1)
    after = df.copy()
    after.at[3, "Analyte"] = "OHBUP"
    after.at[7, "Subject N"] = "22"
    changes = cell_diff(CURATED1, dataframe_to_markdown(after))
    assert changes == [(3, "Analyte", "BUP", "OHBUP"), (7, "Subject N", "20", "22")]
    assert cell_diff(CURATED1, dataframe_to_markdown(after.iloc[:-1])) is None  # row count changed


# ---------------------------------------------------------------- loop orchestration


def _state(table_md, source_md):
    return {
        "pmid": "27180885", "paper_title": "t", "paper_abstract": "a", "full_text": "N/A",
        "curated_tables": [table_md], "source_tables": [source_md], "final_answer": None,
        "step_output_callback": None,
    }


def _step(verify_fn, correct_fn, row_fix_fn=None):
    step = PKPEPerTableVerifyCorrectStep(llm=None, pmid="27180885", domain="test")
    step.verification_step._execute_directly = verify_fn
    step.correction_step._execute_directly = correct_fn
    step.correction_step.apply_row_fixes = row_fix_fn or (lambda s, fixes: (s, {**DEFAULT_TOKEN_USAGE}))
    return step


def test_a_table_whose_fixes_are_all_declined_ends_unverified_after_one_round():
    rounds = []

    def verify(s):
        rounds.append(1)
        s["final_answer"] = FinalAnswerEnum.Unverified  # what the real step sets when the policy declines all
        s["explanation"] = "Declined fixes: ..."
        return s, {**DEFAULT_TOKEN_USAGE}

    def correct(s):
        raise AssertionError("nothing to correct")

    state, _ = _step(verify, correct)._execute_directly(_state(CURATED1, SOURCE1))
    assert state["final_answer"] == FinalAnswerEnum.Unverified
    assert len(rounds) == 1
    assert state["curated_table"].strip() == CURATED1


def test_a_correction_that_changes_nothing_ends_the_loop_as_unverified():
    def verify(s):
        s["final_answer"] = FinalAnswerEnum.Incorrect
        s["suggested_fix"] = 'idx 3, Col "Analyte": change "BUP" to "OHBUP"'
        return s, {**DEFAULT_TOKEN_USAGE}

    calls = []

    def correct(s):
        calls.append(1)
        return s, {**DEFAULT_TOKEN_USAGE}  # table unchanged

    state, _ = _step(verify, correct)._execute_directly(_state(CURATED1, SOURCE1))
    assert state["final_answer"] == FinalAnswerEnum.Unverified
    assert len(calls) == 1  # not MaxStepReached after N identical rounds


def test_deferred_row_fixes_are_applied_once_after_the_loop():
    def verify(s):
        s["final_answer"] = FinalAnswerEnum.Correct
        s["deferred_row_fixes"] = ["Extra idx 10: should be removed"]
        return s, {**DEFAULT_TOKEN_USAGE}

    applied = []

    def row_fix(s, fixes):
        applied.append(list(fixes))
        df = markdown_to_dataframe(s["curated_table"]).iloc[:-1]
        s["curated_table"] = dataframe_to_markdown(df)
        s["deferred_row_fixes"] = []
        return s, {**DEFAULT_TOKEN_USAGE}

    state, _ = _step(verify, lambda s: (s, {**DEFAULT_TOKEN_USAGE}), row_fix)._execute_directly(_state(CURATED1, SOURCE1))
    assert applied == [["Extra idx 10: should be removed"]]
    assert markdown_to_dataframe(state["curated_table"]).shape[0] == markdown_to_dataframe(CURATED1).shape[0] - 1
    assert state["final_answer"] == FinalAnswerEnum.Correct
