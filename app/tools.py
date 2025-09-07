from __future__ import annotations
import os
from typing import List, Optional
from duckduckgo_search import DDGS
from langchain.tools import BaseTool
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.documents import Document
from .rag import get_retriever


class DuckDuckGoWebSearch(BaseTool):
    name: str = "web_search"
    description: str = "Поиск свежей информации в интернете (DuckDuckGo)."
    return_direct: bool = False

    def _run(
        self,
        query: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        max_results = int(os.getenv("WEBSEARCH_MAX_RESULTS", "5"))
        with DDGS() as ddg:
            results = ddg.text(query, max_results=max_results)
        lines = [
            f"- {r.get('title')}: {r.get('href')}\n{r.get('body')}"
            for r in results
        ]
        return "\n".join(lines)

    async def _arun(
        self,
        query: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        return self._run(query)


def rag_tool_top_k(query: str, k: int = 4) -> List[Document]:
    retriever = get_retriever()
    return retriever.get_relevant_documents(query)[:k]
