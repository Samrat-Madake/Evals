# RAG Eval

An evaluation lab for a retrieval-augmented question-answering system over **13 lecture transcripts on LLM evaluations**. It measures retrieval quality and answer generation in separate runs so you can identify which component needs work. DeepEval scores the cases, and MLflow records the settings, scores, latency, and per-case details.

## How it works

```mermaid
flowchart TD
    A[Lecture transcripts] --> B[Clean and chunk text]
    B --> C[MPNet embeddings and Chroma]
    C --> D[Similarity search]
    D --> E[Optional cross-encoder reranking]
    D --> F[Classic top five chunks]
    E --> G[Reranked top five chunks]
    F --> H[Retriever evaluation]
    G --> H
    I[Retriever goldens] --> H
    J[Generator goldens] --> K[Groq answer generation]
    K --> L[Generator evaluation]
    J --> L
    H --> M[MLflow runs]
    L --> M
```

- **Indexing.** [`src/retriever.py`](src/retriever.py) reads UTF-8 transcripts, removes blank lines, `WEBVTT` headers, and timestamp lines, and adds the lecture number from `lec N.txt` as `session` metadata. It splits documents into chunks of 1,000 characters with 150 characters of overlap, embeds them with `sentence-transformers/all-mpnet-base-v2`, and persists them in Chroma.
- **Retrieval.** The classic retriever returns the five closest chunks by vector similarity. The optional [`src/reranker.py`](src/reranker.py) path fetches ten candidates, scores each question–chunk pair with `cross-encoder/ms-marco-MiniLM-L-6-v2`, and returns the best five by cross-encoder score.
- **Generation.** [`src/generator.py`](src/generator.py) uses Groq `openai/gpt-oss-20b` at temperature `0`. Its course-assistant prompt asks for an answer grounded in the supplied context and asks the model to abstain if evidence is missing. `generate()` returns a complete answer, and `generate_stream()` yields text chunks from the same chain.

## Quick start

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root so the relative `data/` and `goldens/` paths resolve.

```powershell
uv sync --locked
```

Create a `.env` file in the repository root with your own credentials. `GROQ_API_KEY` is needed for all four evaluation commands, including the Gemini path because it still generates answers with Groq. `GOOGLE_API_KEY` is used only by the Gemini judge.

```dotenv
GROQ_API_KEY=your_groq_key
GOOGLE_API_KEY=your_google_ai_studio_key
```

Start MLflow in one terminal and leave it running. The shared tracker connects to `http://127.0.0.1:5000`.

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000
```

Then run one or more evaluations in a second terminal. The first retrieval run downloads the embedding model if needed and builds `chroma_store_mpnet/` if that directory is absent. The first reranker run may also download its cross-encoder.

```powershell
# Classic similarity search
uv run python -m evals.retriever.eval_retriever

# Similarity search followed by cross-encoder reranking
uv run python -m evals.retriever.eval_retriever_with_reranker

# Groq answer generator with a Groq judge
uv run python -m evals.generator.eval_generator

# Groq answer generator with a Gemini judge
uv run python -m evals.generator.eval_generator_gemini_LLM
```

Open the [local MLflow dashboard](http://127.0.0.1:5000) and select the experiment from the table below. For a quick check of the generator's full and streamed output, run `uv run python -m src.generator`. For a two-case Answer Relevancy example, run `uv run python -m evals.deepEvals_testing`.

## Evaluation suites

| Suite | MLflow experiment | Run name | Judge | Cases | Scheduling |
| --- | --- | --- | --- | ---: | --- |
| Classic retrieval | `RAG Retriever Evaluation` | `retriever_classic` | Groq `openai/gpt-oss-20b` | First 5 | Sequential |
| Reranked retrieval | `RAG Retriever Evaluation` | `retriever_with_reranker` | Groq `openai/gpt-oss-20b` | First 5 | Sequential |
| Generator, Groq judge | `RAG Generation Evaluation` | `generator_classic` | Groq `openai/gpt-oss-20b` | First 10 | Sequential |
| Generator, Gemini judge | `RAG Generation Evaluation` | `generator_with_gemini_LLM` | `gemini-3.5-flash-lite` | First 10 | Up to 2 concurrent test cases with a 2-second scheduling delay |

All suites use a metric threshold of **0.7** and request explanations from the judge.

| Metric | What it measures |
| --- | --- |
| Contextual Recall | Whether the retrieved chunks support the information in the reference answer |
| Contextual Precision | Whether useful chunks appear ahead of irrelevant chunks in the ranked results |
| Faithfulness | Whether claims in the generated answer are supported by the provided context |
| Answer Relevancy | Whether the generated answer addresses the question |

The **retriever suites** pass retrieved chunks and a reference answer to DeepEval. The **generator suites** feed curated `ideal_context` directly to the answer model, then judge the actual answer against the question and context. The repository currently has no combined retrieval-to-answer evaluation command. In the Gemini suite, answer generation still runs sequentially before DeepEval starts.

## Datasets

| File | Size | Fields and use |
| --- | ---: | --- |
| [`data/`](data/) | 13 files | Lecture transcripts indexed by the retriever. File names run from `lec 1.txt` to `lec 13.txt`. |
| [`goldens/gen_from_llm/retriever_goldens.json`](goldens/gen_from_llm/retriever_goldens.json) | 15 rows | `id`, `query`, `ideal_answer`, and `source`. Both retriever runners use the first five rows. |
| [`goldens/faithfulness_dataset.json`](goldens/faithfulness_dataset.json) | 15 rows | `id`, `query`, `ideal_context`, and `source_sessions`. Both generator runners use the first ten rows. |

The optional [`DeepEval Synthesizer script`](goldens/deepeval/deepeval_golden_generator.py) produces draft retriever questions and expected answers. It cleans and chunks the transcripts, randomly samples up to **three** chunks, and uses Groq `openai/gpt-oss-120b` to request one question per sampled chunk. To run it, use `uv run python -m goldens.deepeval.deepeval_golden_generator`. Review grounding and source attribution before importing drafts into the active retriever dataset. The script writes `goldens/retriever_deepeval_goldens.json`. Its final console message and the adjacent [historical diagram](goldens/deepeval/deepeval_golden_generator.png) describe older output settings.

## What MLflow records

- **Parameters.** Dataset path and case count, judge model, threshold, and the relevant retriever, reranker, or generator settings.
- **Scores.** Per-metric averages and pass rates, plus `total_test_cases`. [`evals/harness.py`](evals/harness.py) deduplicates repeated metric entries per case before logs and summaries are built.
- **Timing.** `avg_retrieval_latency_ms` measures retrieval, including reranking when enabled. `avg_generator_latency_ms` measures full-answer generation. `evaluation_time_seconds` starts after the cases are built and includes DeepEval scoring and deduplication.
- **Artifact.** `evaluation_results.json` preserves per-case questions, reference answers when supplied, context, scores, pass flags, and judge reasons. The current exporter omits generated answer text and the dedicated metric error field.

### Read scores with coverage

MLflow averages and pass rates use rows with numerical scores. `total_test_cases` includes unscored cases, and a run can be marked `FINISHED` while some judge calls failed. The terminal summary counts unscored entries in the pass-rate denominator, so its pass rate can differ from the dashboard. Before comparing runs, count scored rows per metric in `evaluation_results.json` and check DeepEval output for errors.

The local MLflow history contains these example generator runs. Coverage is reported as **scored cases / selected cases**.

| Run | Faithfulness avg. | Faithfulness coverage | Answer Relevancy avg. | Answer Relevancy coverage |
| --- | ---: | ---: | ---: | ---: |
| Groq judge (`2dd66a6d`) | 1.00 | 9 / 10 | 1.00 | 10 / 10 |
| Gemini judge (`d4655db8`) | 1.00 | 1 / 10 | 1.00 | 2 / 10 |

The Gemini averages represent only one or two scored cases per metric. The saved DeepEval output records `RESOURCE_EXHAUSTED` errors. Use the same golden rows, judge, and threshold when comparing generator or retriever changes, and compare latency only when coverage is comparable.

## Project layout

| Path | Role |
| --- | --- |
| [`src/`](src/) | Transcript ingestion, Chroma retrieval, cross-encoder reranking, and answer generation |
| [`model/`](model/) | Groq generator configuration and separate DeepEval judge adapters for retrieval and generation. The Gemini runner instantiates DeepEval's native `GeminiModel` directly. |
| [`evals/retriever/`](evals/retriever/) | Classic and reranked Contextual Recall and Contextual Precision experiments |
| [`evals/generator/`](evals/generator/) | Faithfulness and Answer Relevancy experiments with Groq and Gemini judges |
| [`evals/harness.py`](evals/harness.py) | Golden loading, deduplication, and console summaries |
| [`evals/deepEvals_testing.py`](evals/deepEvals_testing.py) | Minimal DeepEval walkthrough with two answers to the same question |
| [`tracking/`](tracking/) | Shared MLflow logger and historical setup notes |
| [`learning.md`](learning.md) | Development notes and earlier fixes |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`.python-version`](.python-version) | Dependencies, lockfile, and Python 3.11 selection |

Local runtime output includes `.deepeval/`, `mlflow.db`, `mlartifacts/`, vector stores, and optional exports such as `mlflow_results.zip`. These paths and `.env` are excluded by [`.gitignore`](.gitignore). The reranker also has an optional LangSmith tracing hook.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| MLflow connection refused | Start the local server on `127.0.0.1:5000` before starting the eval. |
| Groq `429` or Gemini `RESOURCE_EXHAUSTED` | Check the provider's active quota. For Gemini, try one concurrent case, add a longer scheduling delay, or reduce the test slice for a smoke run. Review score coverage after each run. |
| Groq structured-output error | The retriever judge uses strict JSON Schema and the generator judge uses JSON mode. Check which runner failed and read the provider error before changing the schema or prompt. |
| Empty results, old chunks, or embedding-size errors | Both retriever runners use `chroma_store_mpnet/`. The loader reopens an existing directory without rebuilding it. Use a new store path for changed source data, chunking, or embeddings. `chroma_store/` is the older 384-dimensional store. |
| Retriever standalone demo raises a missing-argument error | Use the evaluation modules above. The demo in `src/retriever.py` omits the required `DB_DIR` argument, while both retriever evals pass it explicitly. |

The project uses `uv run python -m ...` module entry points. The `rag-eval` console entry declared in `pyproject.toml` points to a module that is currently absent from the repository.

