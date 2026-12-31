# eval_rag_pipeline.py
from dotenv import load_dotenv
load_dotenv()

from deepeval.models import GeminiModel

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.rag_pipeline import RagPipeline
from evals.harness import load_goldens, summarize_by_metric, print_summary
from deepeval.evaluate import AsyncConfig, ErrorConfig

from model.get_model_for_deepEval_generator import get_model

GOLDEN_PATH = "goldens/faithfulness_dataset.json"   # reuse the queries
# JUDGE_MODEL = "gpt-4o-mini"
# JUDGE_MODEL = GeminiModel(model="gemini-3.5-flash-lite")
JUDGE_MODEL = get_model()
THRESHOLD = 0.7


def run(rag):
    # 1. LOAD queries (we only need the queries --- context comes from the pipeline now)
    goldens = load_goldens(GOLDEN_PATH)
    goldens = goldens[:3]

    # 2. RUN THE INJECTED PIPELINE per query, build a test case from LIVE output
    test_cases = []
    for g in goldens:
        result = rag.invoke(g["query"])          # retrieve -> rerank -> generate

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],       # what the generator produced
                retrieval_context=result["context"],  # what the RETRIEVER returned
            )
        )

    # 3. THE THREE TRIAD METRICS
    metrics = [
        ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    # 4. EVALUATE
    result = evaluate(test_cases=test_cases, metrics=metrics,             
                async_config=AsyncConfig(
                run_async=True,
                max_concurrent=1,
                throttle_value=3,
            ),
            error_config=ErrorConfig(ignore_errors=True))
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())



# uv run python -m evals.eval_rag_pipeline