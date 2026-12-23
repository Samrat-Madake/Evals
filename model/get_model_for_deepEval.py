
import json
from dotenv import load_dotenv
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq


# 
import time
import asyncio
from groq import BadRequestError
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException
# 




load_dotenv()


class GroqLLM(DeepEvalBaseLLM):


    def __init__(self):
        self.model = ChatGroq(
            # model="openai/gpt-oss-120b",
            model="openai/gpt-oss-20b",
            temperature=0.0
        )

    def load_model(self):
        return self.model

    def prepare_prompt(self, prompt, schema):
        return (
            f"{prompt}\n\n"
            "Return your response as a valid JSON object.\n"
            "Follow this JSON schema exactly:\n"
            f"{json.dumps(schema.model_json_schema())}\n"
            "Do not include markdown or additional explanation."
        )

    # def generate(self, prompt: str, schema=None):
    #     if schema is not None:
    #         prompt = self.prepare_prompt(prompt, schema)

    #         return self.model.with_structured_output(
    #             schema,
    #             method="json_mode"
    #         ).invoke(prompt)

    #     return self.model.invoke(prompt).content

    # async def a_generate(self, prompt: str, schema=None):
    #     if schema is not None:
    #         prompt = self.prepare_prompt(prompt, schema)

    #         return await self.model.with_structured_output(
    #             schema,
    #             method="json_mode"
    #         ).ainvoke(prompt)

    #     return (await self.model.ainvoke(prompt)).content
    def generate(self, prompt: str, schema=None):

        if schema is None:
            return self.model.invoke(prompt).content

        prompt = self.prepare_prompt(prompt, schema)

        for attempt in range(3):
            try:
                return self.model.with_structured_output(
                    schema,
                    # method="json_mode"
                    method="json_schema",
                    strict=True
                ).invoke(prompt)

            except (BadRequestError, ValidationError,
                    OutputParserException) as e:

                if isinstance(e, BadRequestError):
                    if "json_validate_failed" not in str(e):
                        raise

                if attempt == 2:
                    raise

                print(f"JSON generation failed. Retry {attempt + 1}/2")
                time.sleep(2 ** (attempt + 1))


    async def a_generate(self, prompt: str, schema=None):

        if schema is None:
            return (await self.model.ainvoke(prompt)).content

        prompt = self.prepare_prompt(prompt, schema)

        for attempt in range(3):
            try:
                return await self.model.with_structured_output(
                    schema,
                    # method="json_mode"
                    method="json_schema",
                    strict=True
                ).ainvoke(prompt)

            except (BadRequestError, ValidationError,
                    OutputParserException) as e:

                if isinstance(e, BadRequestError):
                    if "json_validate_failed" not in str(e):
                        raise

                if attempt == 2:
                    raise

                print(f"JSON generation failed. Retry {attempt + 1}/2")
                await asyncio.sleep(2 ** (attempt + 1))

    def get_model_name(self):
        return self.model.model_name


# --- Initialize judge LLM ---

llm = GroqLLM()

def get_model():
    return llm
