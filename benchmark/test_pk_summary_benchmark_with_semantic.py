import pytest
import os
from dotenv import load_dotenv
import logging

from benchmark.common import (
    ensure_target_result_directory_existed,
    prepare_single_pipeline_dataset_for_benchmark,
)
from benchmark.comm_semantic import (
    run_semantic_benchmark,
)
from benchmark.constant import (
    BASELINE,
    BenchmarkType,
    LLModelType,
)

logger = logging.getLogger(__name__)

load_dotenv()

"""
This benchmark is to run semantic benchmark on pk summary direcotry './benchmark/data/pk-summary/{target}',
the result will be written to './benchmark/result/pk-summary/{target}'

The files in target directory should adhere to the following naming convention:
{pmid}_{model}.csv, such as
12345678_gpt4o.csv
12345678_gemini15.csv
"""

baseline = os.environ.get("BASELINE", BASELINE)
target = os.environ.get("TARGET", "yichuan/0213_prompt_chain")
baseline_dir = os.path.join("./benchmark/data/pk-summary", baseline)
target_dir = os.path.join("./benchmark/data/pk-summary", target)
score_mode = os.environ.get("SCORE_MODE", "combined")

MODELS = [
    LLModelType.GPT4O,
    LLModelType.GPT5,
    LLModelType.GEMINI15,
    LLModelType.SONNET4,
    LLModelType.METALLAMA4,
    LLModelType.CODEX,
    LLModelType.GPT54,
    LLModelType.QWEN36,
    LLModelType.GEMMA4,
    LLModelType.QWEN36SKILL,
    LLModelType.QWEN38SKILL,
    LLModelType.MAS_GPT54,
    LLModelType.CASCADE_QWEN38,
    LLModelType.MAS_GPT4O_GPT54,
    LLModelType.MAS_QWEN36,
    LLModelType.MAS_GEMMA4,
]


@pytest.fixture(scope="module")
def prepared_dataset():
    return prepare_single_pipeline_dataset_for_benchmark(
        baseline_dir=baseline_dir,
        target_dir=target_dir,
        benchmark_type=BenchmarkType.PK_SUMMARY,
    )


@pytest.fixture(scope="module")
def result_path():
    result_dir = ensure_target_result_directory_existed(
        baseline=baseline,
        target=target,
        benchmark_type=BenchmarkType.PK_SUMMARY,
    )
    return os.path.join(result_dir, "result.log")


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.value)
def test_semantic_benchmark(prepared_dataset, result_path, model):
    run_semantic_benchmark(
        dataset=prepared_dataset,
        benchmark_type=BenchmarkType.PK_SUMMARY,
        model=model,
        result_file=result_path,
        score_mode=score_mode,
    )
