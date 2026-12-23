# RAG Evaluation — Setup & Key Learnings

## 1. Environment Setup

Initialize the project:

```powershell
uv init --python 3.11
```

Install dependencies:

```powershell
uv add langchain-chroma langchain-groq langchain-text-splitters langchain-core chromadb sentence-transformers deepeval pytest python-dotenv
uv add langchain-huggingface
```

Run a Python file:

```powershell
uv run file_name.py
```

## 2. Error: UV Trying to Build the Project as a Package

**Error:**

```text
Failed to build rag-eval
Expected a Python module at: src\rag_eval\__init__.py
```

**Cause:** UV was trying to build the project as a Python package.

**Fix:** Add the following configuration to `pyproject.toml`:

```toml
[tool.uv]
package = false
```

## 3. Error: Incorrect Chunk Metadata Extraction

**Issue:** The metadata extraction logic was searching for `session` in filenames, but the actual filenames were `lec 1.txt`, `lec 2.txt`, etc.

**Fix:** Update the filename extraction logic to identify lecture numbers and store them as chunk metadata.

**Learning:** Metadata extraction logic must match the actual dataset naming convention.

## 4. Learning: Prevent Evaluation Crashes

**Issue:** One failed test case was crashing the entire evaluation pipeline.

**Fix:** Import `ErrorConfig`:

```python
from deepeval.evaluate import ErrorConfig
```

Add the following parameter to the `evaluate()` call in the retriever evaluation file:

```python
error_config=ErrorConfig(ignore_errors=True)
```

**Learning:** Prevent individual test failures from interrupting the entire evaluation.

## 5. Learning: Prevent Duplicate Metric Calculations

**Issue:** Retried test cases sometimes produced duplicate metric entries, affecting average scores and pass rates.

**Example:**

- Total questions: 5
- Metric measurements: 6
- Q5 contributed twice to the average recall.

**Fix:** Add a deduplication function in `evals/harness.py` and apply it before calculating summaries and logging results to MLflow.

**Learning:** Each test case should contribute exactly one valid score per metric to ensure accurate and unbiased evaluation results.




## 6 Download MlFlow entire zip 

**Command:** Compress-Archive -Path .\mlflow.db, .\mlartifacts -DestinationPath .\mlflow_results.zip -Force 