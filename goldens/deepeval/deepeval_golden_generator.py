import os, re, glob, json, random
from dotenv import load_dotenv
from deepeval.synthesizer import Synthesizer
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq

load_dotenv()

# Custom code for Deepeval LLM wrapper
# DeepEval expects a supported model name or a compatible DeepEvalBaseLLM instance. 
# You cannot simply pass a LangChain ChatGroq object directly.


from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq

class GroqLLM(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.2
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

    def generate(self, prompt: str, schema=None):
        if schema is not None:
            prompt = self.prepare_prompt(prompt, schema)

            return self.model.with_structured_output(
                schema,
                method="json_mode"
            ).invoke(prompt)

        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None):
        if schema is not None:
            prompt = self.prepare_prompt(prompt, schema)

            return await self.model.with_structured_output(
                schema,
                method="json_mode"
            ).ainvoke(prompt)

        return (await self.model.ainvoke(prompt)).content

    def get_model_name(self):
        return "openai/gpt-oss-120b"

# //////////////////////////////////////
    

# --- reuse your own VTT cleaning + chunking (same as the retriever) ---
def load_chunks():
    texts = []
    for path in glob.glob("data/*.txt"):
        # with open(path) as f:
        with open(path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f
                     if ln.strip() and ln.strip() != "WEBVTT" and "-->" not in ln]
        texts.append(" ".join(lines))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_text("\n\n".join(texts))


# --- generate ---
chunks = load_chunks()
sample = random.sample(chunks, min(3, len(chunks)))     # ~12 chunks -> keep the set small
contexts = [[c] for c in sample]                          # each context = one chunk

# llm = ChatGroq(model="openai/gpt-oss-120b",temperature=1.5)
# synthesizer = Synthesizer(model=llm)                # the generator/critic model -- pin it

llm = GroqLLM()

synthesizer = Synthesizer(
    model=llm,
    async_mode=False
)



goldens = synthesizer.generate_goldens_from_contexts(
    contexts=contexts,
    include_expected_output=True,       # <-- THIS gives you the ideal_answer
    max_goldens_per_context=1,          # 1 question per chunk -> ~12 goldens
)


# --- convert to YOUR schema (id / query / ideal_answer / source) ---
rows = []
for i, g in enumerate(goldens, 1):
    rows.append({
        "id": f"g{i:03d}",
        "query": g.input,
        "ideal_answer": g.expected_output,
        "source": "TODO-verify",        # Synthesizer won't know the session -- you fill this
    })

# with open("goldens/retriever_deepeval_goldens.json", "w") as f:
#     json.dump(rows, f, indent=2, ensure_ascii=False)
os.makedirs("goldens", exist_ok=True)

with open(
    "goldens/retriever_deepeval_goldens.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

print(f"wrote {len(rows)} DRAFT goldens -> goldens/component_goldens_draft.json")
print("!! REVIEW EVERY ONE before using: check grounding, trim padding, fix leading questions.")