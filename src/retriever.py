import os
import re
import glob

from dotenv import load_dotenv
# from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()  # loads OPENAI_API_KEY from .env

DATA_DIR = "data"
# DB_DIR = "chroma_store"


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
# def load_transcripts():

#     docs = []
#     for path in glob.glob(f"{DATA_DIR}/*.txt"):
#         lines = []
#         for line in open(path):
#             line = line.strip()
#             if not line or line == "WEBVTT" or "-->" in line: # skip the line where timestamp is there
#                 continue
#             lines.append(line)
#         text = " ".join(lines)

#         session = re.search(r"Session[ _]*(\d+)", path).group(1)

#         docs.append(Document(page_content=text, metadata={"session": session}))

#     return docs

# 1. LOAD ---- read each transcript, remove VTT timestamps
def load_transcripts():

    docs = []

    for path in glob.glob(f"{DATA_DIR}/*.txt"):
        lines = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line or line == "WEBVTT" or "-->" in line:
                    continue

                lines.append(line)

        text = "\n".join(lines)


        filename = os.path.basename(path)
        session_match = re.fullmatch(r"lec\s+(\d+)\.txt", filename, re.IGNORECASE)
        session = session_match.group(1) if session_match else "unknown"
        print(f"File: {filename!r} | Session: {session}")

        docs.append(
            Document(
                page_content=text,
                metadata={"session": session}
            )
        )

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def load_store(DB_DIR):
    # embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    # embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-mpnet-base-v2')


    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_transcripts()

    # chunks = RecursiveCharacterTextSplitter(
    #     chunk_size=800,
    #     chunk_overlap=130,
    # ).split_documents(docs)

    splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", " ", ""]
    )

    # chunks = splitter.split_text(docs)  ///// Errror : expected string or bytes-like object, got 'list'
    chunks = splitter.split_documents(docs)
    print( "\n\n" ,"hii \n\n", "how many chunks : ",  len(chunks) ,  "\n\n" ,"///////////////", "\n\n\n")

    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)




def build_retriever(DB_DIR):
    return load_store(DB_DIR).as_retriever(search_kwargs={"k": 5})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke("what are two major types of LLM Evals?")
    
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content}...\n")