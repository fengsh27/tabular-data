from extractor.agents.agent_utils import DEFAULT_TOKEN_USAGE
from extractor.agents.pk_summary.pk_sum_common_step import PKSumCommonAgentStep
from extractor.agents.pk_summary.pk_sum_param_type_align_agent import (
    ParameterTypeAlignResult,
    get_parameter_type_align_prompt,
    post_process_parameter_type_align,
)


class ParametertypeAlignStep(PKSumCommonAgentStep):
    def __init__(self):
        super().__init__()
        self.start_title = "Aligning Parameter Type"
        self.end_title = "Completed to Align Parameter Type"

    def execute_directly(self, state):
        # StatisticRowsFoldStep already produced "Parameter type | Median (IQR) | ..." with
        # one row per parameter. Asking the model again risks a second transpose (27180885
        # Table 1) or the statistic column being taken for the parameter column (Table 2).
        if state.get("statistic_rows_folded"):
            md_table_summary = state["md_table_summary"]
            self._step_output(
                state,
                step_output="Statistic rows were folded; the table already has a "
                "\"Parameter type\" column, no alignment needed.",
            )
            return (
                ParameterTypeAlignResult(col_name="Parameter type"),
                md_table_summary,
                {**DEFAULT_TOKEN_USAGE},
            )
        return super().execute_directly(state)

    def get_system_prompt(self, state):
        md_table_summary = state["md_table_summary"]
        system_prompt = get_parameter_type_align_prompt(md_table_summary)
        previous_errors_prompt = self._get_previous_errors_prompt(state)
        return system_prompt + previous_errors_prompt

    def get_schema(self):
        return ParameterTypeAlignResult

    def get_post_processor_and_kwargs(self, state):
        md_table_summary = state["md_table_summary"]
        return post_process_parameter_type_align, {"md_table_summary": md_table_summary}

    def leave_step(self, state, res, processed_res=None, token_usage=None):
        if processed_res is not None:
            state["md_table_aligned"] = processed_res
            self._step_output(state, step_output="Result (md_table_aligned):")
            self._step_output(state, step_output=processed_res)
        return super().leave_step(state, res, processed_res, token_usage)
