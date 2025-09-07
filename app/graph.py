from __future__ import annotations
import os
import re

from langgraph.graph import StateGraph, END

from .memory import (
    get_recent_history,
    push_to_history,
    LongTermMemory,
    LTMConfig,
    extract_facts,
    join_messages_as_text,
)
from .models import get_chat_model
from .tools import DuckDuckGoWebSearch, rag_tool_top_k


RECENCY_TERMS = [
    "сейчас", "сегодня", "последние", "новости", "актуаль", "текущ", "вышел ли", "релиз", "курс",
    "цена", "сколько стоит", "когда будет", "кто сейчас"
]


def should_use_web_search(q: str) -> bool:
    ql = q.lower()
    if any(t in ql for t in RECENCY_TERMS):
        return True
    if re.match(r"^(что|когда|кто|сколько|какой)\b", ql):
        return True
    return False


class State(dict):
    """состояние графа"""
    pass


def gather_context(state: State) -> State:
    """
    Нормализует вход: поддерживает формы
      A) {"user_id": "...", "input": "сообщение"}
      B) {"input": {"user_id": "...", "message": "сообщение"}}
    Обеспечивает наличие state["user_id"] и state["input"] (строкой).
    """
    raw_input = state.get("input")

    if "user_id" not in state and isinstance(raw_input, dict):
        state["user_id"] = raw_input.get("user_id")

    if isinstance(raw_input, dict):
        inp = raw_input.get("message") or raw_input.get("input") or ""
    else:
        inp = raw_input or ""
    state["input"] = inp

    user_id = state.get("user_id") or "anon"
    state["user_id"] = user_id

    # Short-Term
    history_msgs = get_recent_history(user_id, k=8)
    history_text = join_messages_as_text(history_msgs)

    # Long-Term
    ltm = LongTermMemory(LTMConfig(
        uri=os.getenv("MONGODB_URI", "mongodb://mongo:27017"),
        db=os.getenv("MONGODB_DB", "task_agent"),
        collection=os.getenv("MONGODB_COLLECTION", "longterm_memory"),
    ))
    facts = ltm.retrieve(user_id, inp, k=5)

    state.update({
        "history_text": history_text,
        "ltm": ltm,
        "ltm_facts": facts,
    })
    return state


def decide_tools(state: State) -> State:
    q = str(state.get("input", ""))
    state["use_web"] = should_use_web_search(q)
    state["use_rag"] = True
    return state


def use_tools(state: State) -> State:
    question = str(state.get("input", ""))
    web_snippets = None
    rag_snippets = None

    if state.get("use_web"):
        ws = DuckDuckGoWebSearch()
        web_snippets = ws.run(question)[:4000]

    if state.get("use_rag"):
        docs = rag_tool_top_k(question, k=4)
        rag_snippets = "\n\n".join(
            [f"[RAG] {d.metadata.get('source','')}: {d.page_content[:700]}" for d in docs]
        )

    state.update({
        "web_snippets": web_snippets,
        "rag_snippets": rag_snippets,
    })
    return state


def respond(state: State) -> State:
    llm = get_chat_model()

    sys = (
        "Ты — Task Agent с долговременной памятью и инструментами. Отвечай кратко и по делу. "
        "Если используешь источники, опиши в 1-2 строках что ты использовал (web/RAG). "
        "Если вопрос о личных фактах пользователя — используй извлечённые факты."
    )

    context_parts = []
    if state.get("ltm_facts"):
        context_parts.append("Важные факты о пользователе:\n- " + "\n- ".join(state["ltm_facts"]))
    if state.get("history_text"):
        context_parts.append("Недавняя история:\n" + state["history_text"])
    if state.get("web_snippets"):
        context_parts.append("Найдено в вебе:\n" + state["web_snippets"])
    if state.get("rag_snippets"):
        context_parts.append("Контекст из RAG:\n" + state["rag_snippets"])

    context_str = "\n\n".join(context_parts) if context_parts else "(пусто)"
    user_msg = str(state.get("input", ""))

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": f"Контекст:\n\n{context_str}\n\nВопрос: {user_msg}"},
    ]

    resp = llm.invoke(messages)
    answer = resp.content if hasattr(resp, "content") else str(resp)
    state["answer"] = answer
    return state


def write_memory(state: State) -> State:
    user_id = state.get("user_id", "anon")
    user_msg = str(state.get("input", ""))
    ai_msg = state.get("answer", "")

    push_to_history(user_id, user_msg, ai_msg)

    hist_text = state.get("history_text", "")
    facts = extract_facts(user_msg, hist_text)
    if facts:
        ltm = state["ltm"]
        ltm.save_facts(user_id, facts)
    return state


def build_graph():
    sg = StateGraph(State)
    sg.add_node("gather_context", gather_context)
    sg.add_node("decide_tools", decide_tools)
    sg.add_node("use_tools", use_tools)
    sg.add_node("respond", respond)
    sg.add_node("write_memory", write_memory)

    sg.set_entry_point("gather_context")
    sg.add_edge("gather_context", "decide_tools")
    sg.add_edge("decide_tools", "use_tools")
    sg.add_edge("use_tools", "respond")
    sg.add_edge("respond", "write_memory")
    sg.add_edge("write_memory", END)

    return sg.compile()
