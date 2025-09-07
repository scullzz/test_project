from __future__ import annotations
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

def get_chat_model() -> object:
    openai_key = os.getenv("OPENAI_API_KEY")
    chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    if openai_key:
        return ChatOpenAI(model=chat_model, temperature=0.2)
    if os.getenv("OLLAMA_BASE_URL"):
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3"), temperature=0.2)
    raise RuntimeError("No LLM configured. Set OPENAI_API_KEY or provide OLLAMA_BASE_URL outside Docker.")

def get_embeddings() -> object:
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIEmbeddings(model=os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small"))
    return HuggingFaceEmbeddings(model_name=os.getenv("HF_EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
