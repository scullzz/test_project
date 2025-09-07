from __future__ import annotations
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .graph import build_graph
from .rag import build_or_load_vectorstore

app = FastAPI(title="Task Agent Memory")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

_graph = None


class ChatRequest(BaseModel):
    user_id: str
    message: str


class IngestRequest(BaseModel):
    paths: list[str]


@app.on_event("startup")
async def _startup():
    global _graph
    _graph = build_graph()
    build_or_load_vectorstore()


@app.get("/health")
async def health():
    return {"status": "ok"}


def _run_graph_collect_final(state_in: dict) -> dict:
    try:
        result = _graph.invoke(state_in)
        if isinstance(result, dict) and result:
            return result
    except Exception:
        pass

    try:
        final_state = None
        for step in _graph.stream(state_in):
            for name, payload in step.items():
                if name in ("END", "__end__"):
                    final_state = payload
        if isinstance(final_state, dict) and final_state:
            return final_state
    except Exception:
        pass

    try:
        from .graph import gather_context, decide_tools, use_tools, respond, write_memory, State
        st = State(state_in)
        for fn in (gather_context, decide_tools, use_tools, respond, write_memory):
            st = fn(st)
        return st
    except Exception:
        return dict(state_in)


@app.post("/chat")
async def chat(req: ChatRequest):
    state_in = {"user_id": req.user_id, "input": req.message}
    result = _run_graph_collect_final(state_in)

    return {
        "reply": result.get("answer", ""),
        "used_web": bool(result.get("web_snippets")),
        "used_rag": bool(result.get("rag_snippets")),
        "facts_hint": result.get("ltm_facts", []),
    }


@app.post("/ingest")
async def ingest(req: IngestRequest):
    from .rag import build_or_load_vectorstore
    build_or_load_vectorstore(paths=req.paths)
    return {"status": "ok", "indexed": req.paths}


@app.get("/memory/{user_id}")
async def read_memory(user_id: str):
    from .memory import LongTermMemory, LTMConfig
    import os
    ltm = LongTermMemory(LTMConfig(
        uri=os.getenv("MONGODB_URI", "mongodb://mongo:27017"),
        db=os.getenv("MONGODB_DB", "task_agent"),
        collection=os.getenv("MONGODB_COLLECTION", "longterm_memory"),
    ))
    facts = [
        {"fact": d["fact"], "created_at": d.get("created_at")}
        for d in ltm.col.find({"user_id": user_id}, {"fact": 1, "created_at": 1}).sort("created_at", -1)
    ]
    return {"user_id": user_id, "facts": facts}
