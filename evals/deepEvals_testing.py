# DeepEval uses portalocker to manage local test-run files. 
# Windows requires an additional dependency to support shared file locks.

# Since you are using uv, run:
# uv add "portalocker[win32]"


## Theory padhlo Guys ## 
'''
Before running the evaluation, the core philosophy of DeepEval is explained. 
Every DeepEval script follows a three-part pattern:

1. LLMTestCase
Represents a single row of the golden dataset, containing fields such as input (the question), expected_output (the ideal answer), retrieval_context (the list of retrieved chunk texts), and actual_output.


2. Metric(s)
Specifies which metrics to evaluate (e.g., ContextualRecallMetric, ContextualPrecisionMetric), configured with parameters including the judge model, threshold (below which a test case fails), and include_reason=True (to output explanations for why a test case passed or failed).


2. evaluate() function: Executes the specified metrics across all LLMTestCase objects and returns the scores.

'''

import json
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq

from model.get_model_for_deepEval_retriever import get_model

load_dotenv()


# --- Get model(llm) from model\get_model.py
llm = get_model()


# --- Test case 1: Relevant answer ---

case_1 = LLMTestCase(
    input="What is the capital of France?",
    actual_output="The capital of France is Paris.",
)


# --- Test case 2: Irrelevant answer ---

case_2 = LLMTestCase(
    input="What is the capital of France?",
    actual_output="France is a beautiful country famous for its food and wine.",
)


# --- Define evaluation metric ---

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=llm,
    include_reason=True,
    async_mode=False
)


# --- Run evaluation ---

evaluate(
    test_cases=[case_1, case_2],
    metrics=[metric]
)