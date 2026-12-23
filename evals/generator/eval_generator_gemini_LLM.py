"""
evals/eval_generator.py
=======================
Component-level evaluation of the GENERATOR, in isolation.

Faithfulness: of the claims in the generated answer, how many are supported
by the context it was given? (Did the generator make things up?)

ISOLATION: we feed the generator the GOLDEN context (the known-good chunks
from the faithfulness dataset), NOT the retriever's output. So a low score
is purely the generator's fault --- the context was already correct.

    python -m evals.eval_generator
"""
from dotenv import load_dotenv
load_dotenv()

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate, llm as GENERATOR_MODEL

from evals.harness import load_goldens, summarize_by_metric, print_summary, deduplicate_metrics # mera wala

# from model.get_model_for_deepEval_generator import get_model

from deepeval.evaluate import AsyncConfig, ErrorConfig


# //////////////////////////
# importing mlflow stuff 
import json
import time
import mlflow

from tracking.mlflow_tracker import (
    setup_mlflow,
    log_eval_results
)

from deepeval.models import GeminiModel

# After load_dotenv()
# JUDGE_MODEL = get_model()
JUDGE_MODEL = GeminiModel(model="gemini-3.5-flash-lite")

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
THRESHOLD = 0.7

def run():
    # 1. LOAD the faithfulness golden set (query + ideal_context)

    setup_mlflow("RAG Generation Evaluation")

    goldens = load_goldens(GOLDEN_PATH)
    goldens = goldens[:10]

    # 2. RUN THE GENERATOR on the GOLDEN context (isolation), build one test case each
    test_cases = []
    generator_times = []
    
    for g in goldens:
        context = g["ideal_context"]              # known-good context (list of chunk strings)

        generation_start = time.perf_counter()
        answer = generate(g["query"], context)    # RUN the generator -> actual_output
        generator_times.append(time.perf_counter() - generation_start)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,             # the generated answer we're judging
                retrieval_context=context,        # faithfulness checks the answer against THIS
                # no expected_output --- faithfulness never reads it
            )
        )

    # 3. THE METRICS --- decompose actual_output into claims, attribute each to context
    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,   # prints WHY each score --- shows which claims were unsupported
            async_mode=True

        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=True

        ),
    ]

        # 4. Define hyperparameters
    hyperparameters = {
        "generator": "generate",
        "generator_model": GENERATOR_MODEL.model_name,
        "generator_temperature": GENERATOR_MODEL.temperature,
        "context_source": "ideal_context",
        "judge_model": JUDGE_MODEL.get_model_name(),
        "judge_output_mode": "json_mode",
        "golden_set": GOLDEN_PATH,
        "threshold": THRESHOLD,
        "dataset_size": len(goldens),
    }

    with mlflow.start_run(run_name="generator_with_gemini_LLM"):

        # Log hyperparameters
        mlflow.log_params(hyperparameters) 

        start_time = time.perf_counter()

        # Execute DeepEval
        result = evaluate(
            test_cases=test_cases,
            metrics=metrics,
            hyperparameters=hyperparameters,
            async_config=AsyncConfig(
                run_async=True,
                max_concurrent=2,
                throttle_value=2,
            ),
            error_config=ErrorConfig(ignore_errors=True)
        )

        # Remove duplicate metric entries
        result = deduplicate_metrics(result)


        # Log evaluation duration
        mlflow.log_metric(
            "evaluation_time_seconds",
            time.perf_counter() - start_time
        )

        # Log average generation latency
        if generator_times:
            mlflow.log_metric(
                "avg_generator_latency_ms",
                (sum(generator_times) / len(generator_times)) * 1000
            )

        # Log evaluation scores and artifacts
        log_eval_results(result)

    return summarize_by_metric(result)

if __name__ == "__main__":
    print_summary("generator", run())

# uv run python -m evals.generator.eval_generator_gemini_LLM
# uv add google-genai
