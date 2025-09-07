from __future__ import annotations
import argparse, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag import build_or_load_vectorstore

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", nargs="+", help="Файлы/папки для индексации")
    args = parser.parse_args()
    build_or_load_vectorstore(paths=args.paths)
    print("[OK] Индекс обновлён")
