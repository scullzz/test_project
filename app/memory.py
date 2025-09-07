from __future__ import annotations
import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import List

from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain.schema import HumanMessage, AIMessage, BaseMessage
from pymongo import MongoClient, ASCENDING
from pymongo.collection import Collection

from .models import get_chat_model, get_embeddings

# -------- Short-Term (Redis) --------
def get_history(user_id: str) -> RedisChatMessageHistory:
    url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    ttl = int(os.getenv("REDIS_TTL_SECONDS", "604800"))
    return RedisChatMessageHistory(session_id=f"chat:{user_id}", url=url, ttl=ttl)

def push_to_history(user_id: str, user_msg: str, ai_msg: str) -> None:
    hist = get_history(user_id)
    hist.add_message(HumanMessage(content=user_msg))
    hist.add_message(AIMessage(content=ai_msg))

def get_recent_history(user_id: str, k: int = 8) -> List[BaseMessage]:
    hist = get_history(user_id)
    msgs = hist.messages
    return msgs[-k:]

# -------- Long-Term (MongoDB) --------
@dataclass
class LTMConfig:
    uri: str
    db: str
    collection: str

class LongTermMemory:
    def __init__(self, cfg: LTMConfig):
        self.client = MongoClient(cfg.uri)
        self.col: Collection = self.client[cfg.db][cfg.collection]
        self.col.create_index([("user_id", ASCENDING)])
        self.embeddings = get_embeddings()

    def _fact_id(self, user_id: str, fact: str) -> str:
        return hashlib.md5(f"{user_id}:{fact}".encode("utf-8")).hexdigest()

    def save_facts(self, user_id: str, facts: List[str]) -> int:
        if not facts:
            return 0
        now = int(time.time())
        items = []
        for f in facts:
            fid = self._fact_id(user_id, f)
            emb = self.embeddings.embed_query(f)
            items.append({
                "_id": fid,
                "user_id": user_id,
                "fact": f,
                "embedding": emb,
                "created_at": now,
            })
        inserted = 0
        for it in items:
            try:
                self.col.insert_one(it)
                inserted += 1
            except Exception:
                pass
        return inserted

    def retrieve(self, user_id: str, query: str, k: int = 5) -> List[str]:
        records = list(self.col.find({"user_id": user_id}, {"fact": 1, "embedding": 1}))
        if not records:
            return []
        qemb = self.embeddings.embed_query(query)
        import numpy as np
        def cos(a, b):
            a = np.array(a); b = np.array(b)
            denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
            return float(np.dot(a, b) / denom)
        scored = [(cos(qemb, r.get("embedding", [])), r.get("fact", "")) for r in records]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:k]]

FACT_PROMPT = (
    "Ты помогаешь извлекать устойчивые факты о пользователе из его сообщения и недавней истории. "
    "Верни JSON-массив строк без лишнего текста. Примеры фактов: имя/ник, важные даты, предпочтения, "
    "проект над которым работает, локация, должность. Игнорируй мимолётные детали. "
    "Если фактов нет — верни пустой массив []."
)

def extract_facts(user_msg: str, history_text: str) -> List[str]:
    llm = get_chat_model()
    system = FACT_PROMPT
    prompt = (
        f"История (последние сообщения):\n{history_text}\n\n"
        f"Текущее сообщение пользователя:\n{user_msg}\n\n"
        "Верни ТОЛЬКО валидный JSON массив строк."
    )
    resp = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    text = resp.content if hasattr(resp, "content") else str(resp)
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x) for x in data if isinstance(x, (str, int, float))]
    except Exception:
        pass
    return []

def join_messages_as_text(msgs: List[BaseMessage]) -> str:
    parts = []
    for m in msgs:
        role = "user" if isinstance(m, HumanMessage) else "assistant"
        parts.append(f"[{role}] {m.content}")
    return "\n".join(parts)
