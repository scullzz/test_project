from __future__ import annotations
import os
import pathlib
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .models import get_embeddings

_INDEX_DIR = pathlib.Path(os.getenv("RAG_INDEX_DIR", "storage/faiss_index")).resolve()
_INDEX_DIR.mkdir(parents=True, exist_ok=True)

_vstore: Optional[FAISS] = None


def _load_documents_from_paths(paths: List[str]) -> List[Document]:
    docs: List[Document] = []
    for p in paths:
        path = pathlib.Path(p)
        if path.is_dir():
            for f in path.rglob("*.txt"):
                docs += TextLoader(str(f), encoding="utf-8").load()
            for f in path.rglob("*.md"):
                docs += TextLoader(str(f), encoding="utf-8").load()
            for f in path.rglob("*.pdf"):
                try:
                    docs += PyPDFLoader(str(f)).load()
                except Exception:
                    pass
        elif path.is_file():
            if path.suffix.lower() in {".txt", ".md"}:
                docs += TextLoader(str(path), encoding="utf-8").load()
            elif path.suffix.lower() == ".pdf":
                try:
                    docs += PyPDFLoader(str(path)).load()
                except Exception:
                    pass
    return docs


def _build_vectorstore_from_docs(docs: List[Document]) -> FAISS:
    embeddings = get_embeddings()
    if not docs:
        docs = [Document(page_content="RAG is empty. Add documents via /ingest.")]
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    vstore = FAISS.from_documents(chunks, embeddings)
    vstore.save_local(str(_INDEX_DIR))
    return vstore


def rebuild_vectorstore(paths: List[str]) -> FAISS:
    for f in ["index.faiss", "index.pkl"]:
        p = _INDEX_DIR / f
        if p.exists():
            p.unlink()
    docs = _load_documents_from_paths(paths)
    global _vstore
    _vstore = _build_vectorstore_from_docs(docs)
    return _vstore


def load_vectorstore() -> Optional[FAISS]:
    embeddings = get_embeddings()
    index_file = _INDEX_DIR / "index.faiss"
    pkl_file = _INDEX_DIR / "index.pkl"
    if index_file.exists() and pkl_file.exists():
        return FAISS.load_local(str(_INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
    return None


def build_or_load_vectorstore(paths: Optional[List[str]] = None, force_rebuild: bool = False) -> FAISS:
    global _vstore
    if paths or force_rebuild:
        return rebuild_vectorstore(paths or [])
    if _vstore is not None:
        return _vstore
    loaded = load_vectorstore()
    if loaded is not None:
        _vstore = loaded
        return _vstore
    # нет готового индекса — строим placeholder
    _vstore = _build_vectorstore_from_docs([])
    return _vstore


def get_retriever():
    return build_or_load_vectorstore().as_retriever(search_kwargs={"k": 6})
