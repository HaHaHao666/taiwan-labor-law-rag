# -*- coding: utf-8 -*-
"""
compare_retrieval.py — 三方對照工具：bge vs gemini vs qwen3

輸入同一個問題，分別用三種 embedder 檢索，並排印出各自撈到的條號與相似度，
直接看出哪個 embedder 對「術語鴻溝」處理得最好。

前置：三種 embedder 都要先用 02_build_db.py 建過庫：
    set EMBEDDER=bge    & python 02_build_db.py
    set EMBEDDER=gemini & python 02_build_db.py
    set EMBEDDER=qwen3  & python 02_build_db.py

可用環境變數 EMBEDDERS 自訂要比較哪幾個（逗號分隔），預設三個全比。
若只想比本地兩個（不動用 Gemini）：set EMBEDDERS=bge,qwen3
"""
import os

import chromadb

from embedders import get_embedder

DB_DIR = "chroma_db"
TOP_K = 8

TEST_QUERIES = [
    "一例一休是什麼？加班費怎麼算？",
    "雇主可以隨便資遣員工嗎？",
    "試用期被開除有資遣費嗎？",
]


def retrieve(query: str, embedder, collection) -> list[tuple[str, float]]:
    q_emb = embedder.encode_query(query)
    res = collection.query(query_embeddings=[q_emb], n_results=TOP_K)
    return [
        (m["article"], 1 - d)
        for m, d in zip(res["metadatas"][0], res["distances"][0])
    ]


def main() -> None:
    names = os.environ.get("EMBEDDERS", "bge,gemini,qwen3").split(",")
    names = [n.strip() for n in names if n.strip()]

    client = chromadb.PersistentClient(path=DB_DIR)
    print(f"載入 embedder：{', '.join(names)} ...")
    setups = {}
    for name in names:
        emb = get_embedder(name)
        try:
            col = client.get_collection(emb.collection)
        except Exception:
            raise SystemExit(
                f"❌ 找不到 {name} 的庫，請先用 EMBEDDER={name} 跑 02_build_db.py"
            )
        setups[name] = (emb, col)

    col_w = 20  # 每欄寬度
    for q in TEST_QUERIES:
        print("\n" + "=" * (4 + col_w * len(names)))
        print(f"問題：{q}")
        print("=" * (4 + col_w * len(names)))

        results = {n: retrieve(q, e, c) for n, (e, c) in setups.items()}

        header = f"{'排名':<4}" + "".join(f"{n:<{col_w}}" for n in names)
        print(header)
        print("-" * (4 + col_w * len(names)))
        for i in range(TOP_K):
            row = f"{i+1:<4}"
            for n in names:
                art, score = results[n][i]
                row += f"{art} ({score:.3f})".ljust(col_w)
            print(row)


if __name__ == "__main__":
    main()
