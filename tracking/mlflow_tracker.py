import mlflow
from collections import defaultdict


def setup_mlflow(experiment_name="RAG Evaluation"):
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment(experiment_name)


def log_eval_results(result):
    scores = defaultdict(list)
    passes = defaultdict(list)
    detailed_results = []

    for test in result.test_results:

        for metric in test.metrics_data:

            name = metric.name.lower().replace(" ", "_")

            if metric.score is not None:
                scores[name].append(metric.score)
                passes[name].append(int(bool(metric.success)))

            detailed_results.append({
                "query": test.input,
                "expected_output": test.expected_output,
                "retrieval_context": test.retrieval_context,
                "metric": metric.name,
                "score": metric.score,
                "success": metric.success,
                "reason": metric.reason
            })

    for name, values in scores.items():

        mlflow.log_metric(
            f"{name}_avg",
            sum(values) / len(values)
        )

        mlflow.log_metric(
            f"{name}_pass_rate",
            sum(passes[name]) / len(passes[name])
        )

    mlflow.log_metric(
        "total_test_cases",
        len(result.test_results)
    )

    mlflow.log_dict(
        {"results": detailed_results},
        "evaluation_results.json"
    )