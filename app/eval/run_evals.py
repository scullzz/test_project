from __future__ import annotations
from app.graph import build_graph
from app.rag import build_or_load_vectorstore

def run():
    g = build_graph()
    build_or_load_vectorstore()

    passed = 0

    s = {"user_id": "eval1", "input": "Привет! Меня зовут Ира. Мой день рождения 3 июня."}
    g.invoke(s)
    s = {"user_id": "eval1", "input": "Когда у меня день рождения?"}
    r2 = g.invoke(s)
    ok1 = ("3 июня" in r2.get("answer", "")) or ("3 Июня" in r2.get("answer", ""))
    print("[EVAL LTM]", "OK" if ok1 else "FAIL", "→", r2.get("answer"))
    passed += int(ok1)

    s = {"user_id": "eval2", "input": "Какие сейчас новости по Python?"}
    r3 = g.invoke(s)
    ok2 = bool(r3.get("used_web")) or bool(r3.get("web_snippets"))
    print("[EVAL WEB]", "OK" if ok2 else "FAIL")
    passed += int(ok2)

    s = {"user_id": "eval3", "input": "Какая цель проекта \"Молния\" в компании ACME?"}
    r4 = g.invoke(s)
    ok3 = "30%" in r4.get("answer", "")
    print("[EVAL RAG]", "OK" if ok3 else "FAIL", "→", r4.get("answer"))
    passed += int(ok3)

    print(f"\nИтого пройдено: {passed}/3")

if __name__ == "__main__":
    run()
