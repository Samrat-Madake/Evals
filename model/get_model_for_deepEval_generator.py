import asyncio
import json
import time

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from groq import BadRequestError, RateLimitError
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import ValidationError

load_dotenv()


class GroqLLM(DeepEvalBaseLLM):
    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.0,
        )

    def load_model(self):
        return self.model

    def prepare_prompt(self, prompt, schema):
        return (
            f"{prompt}\n\n"
            "Return your response as a valid JSON object.\n"
            "Follow this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema())}\n"
            "Do not include markdown or text outside the JSON object."
        )

    def generate(self, prompt: str, schema=None):
        if schema is None:
            return self.model.invoke(prompt).content

        prompt = self.prepare_prompt(prompt, schema)
        judge = self.model.with_structured_output(schema, method="json_mode")

        for attempt in range(3):
            try:
                return judge.invoke(prompt)
            except (RateLimitError, BadRequestError, ValidationError, OutputParserException) as exc:
                if isinstance(exc, BadRequestError) and "json_validate_failed" not in str(exc):
                    raise
                if attempt == 2:
                    raise

                delay = 2 ** (attempt + 1)
                print(f"{type(exc).__name__}. Retrying in {delay}s ({attempt + 1}/2)")
                time.sleep(delay)


    async def a_generate(self, prompt: str, schema=None):
        if schema is None:
            return (await self.model.ainvoke(prompt)).content

        prompt = self.prepare_prompt(prompt, schema)
        judge = self.model.with_structured_output(schema, method="json_mode")

        for attempt in range(3):
            try:
                return await judge.ainvoke(prompt)
            except (RateLimitError, BadRequestError, ValidationError, OutputParserException) as exc:
                if isinstance(exc, BadRequestError) and "json_validate_failed" not in str(exc):
                    raise
                if attempt == 2:
                    raise

                delay = 2 ** (attempt + 1)
                print(f"{type(exc).__name__}. Retrying in {delay}s ({attempt + 1}/2)")
                time.sleep(delay)

    def get_model_name(self):
        return self.model.model_name


llm = GroqLLM()


def get_model():
    return llm