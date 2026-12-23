import json
import time
import mlflow

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric
)
from deepeval.evaluate import AsyncConfig

from evals.harness import summarize_by_metric, print_summary, deduplicate_metrics

# from src.retriever import build_retriever
# Get Reranker from src

from src.reranker import RerankingRetriever


from model.get_model_for_deepEval_retriever import get_model

from tracking.mlflow_tracker import (
    setup_mlflow,
    log_eval_results
)

load_dotenv()

# Constant Variable / paramater 
GOLDEN_PATH = "goldens/gen_from_llm/retriever_goldens.json"
JUDGE_MODEL = get_model()
THRESHOLD = 0.7
# DB_DIR = 'chroma_store'
DB_DIR = "chroma_store_mpnet"


def run(retriever):

    setup_mlflow("RAG Retriever Evaluation")

    # 1. Load golden dataset
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        goldens = json.load(f)

    goldens = goldens[:5]

    # 2. Build test cases
    test_cases = []
    retrieval_times = []

    for g in goldens:

        start = time.perf_counter()

        retrieved = retriever.invoke(g["query"])

        retrieval_times.append(time.perf_counter() - start)

        retrieval_context = [
            doc.page_content for doc in retrieved
        ]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)"
            )
        )

    # 3. Define evaluation metrics
    metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False
        ),
        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            async_mode=False
        ),
    ]

    # 4. Define hyperparameters
    hyperparameters = {
        "retriever": "retriever_with_reranker",
        "fetch_k": 10,
        "top_k": 5,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        # "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL.get_model_name(),
        "golden_set": GOLDEN_PATH,
        "threshold": THRESHOLD,
        "dataset_size": len(goldens)
    }

    # 5. Start MLflow experiment run
    with mlflow.start_run(run_name="retriever_with_reranker"):

        # Log hyperparameters
        mlflow.log_params(hyperparameters)

        start_time = time.perf_counter()

        # Execute DeepEval
        result = evaluate(
            test_cases=test_cases,
            metrics=metrics,
            hyperparameters=hyperparameters,
            async_config=AsyncConfig(run_async=False)
        )

        # Remove duplicate metric entries
        result = deduplicate_metrics(result)


        # Log evaluation duration
        mlflow.log_metric(
            "evaluation_time_seconds",
            time.perf_counter() - start_time
        )

        # Log average retrieval latency
        if retrieval_times:
            mlflow.log_metric(
                "avg_retrieval_latency_ms",
                (sum(retrieval_times) / len(retrieval_times)) * 1000
            )

        # Log evaluation scores and artifacts
        log_eval_results(result)

    return summarize_by_metric(result)


def run_local():
    return run(RerankingRetriever(DB_DIR=DB_DIR))


if __name__ == "__main__":
    print_summary("retriever", run_local())


# uv run python -m evals.retriever_with_reranker