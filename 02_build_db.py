# -*- coding: utf-8 -*-
"""
02_build_db.py — 階段三～五：切分 + 向量化 + 建立向量資料庫（可切換 embedder 版）

讀取 data/labor_law.json，以「一條一個 chunk」切分，
用指定的 embedder 向量化後存入 ChromaDB。

切換方式（兩種擇一）：
- 環境變數：  set EMBEDDER=gemini  然後 python 02_build_db.py
- 直接改下方 DEFAULT_EMBEDDER

每種 embedder 各自建立獨立的 collection（向量空間不可混用）。
bge 與 gemini 都建一次，之後才能用 compare_retrieval.py 對照。
"""
import json
import os
from pathlib import Path

import chromadb

from embedders import get_embedder

DATA_FILE = Path("data/labor_law.json")
DB_DIR = "chroma_db"
DEFAULT_EMBEDDER = "bge"  # 可改 "gemini"，或用環境變數 EMBEDDER 覆寫


def main() -> None:
    embedder_name = os.environ.get("EMBEDDER", DEFAULT_EMBEDDER)
    embedder = get_embedder(embedder_name)
    mode = "本地、免費、隱私" if embedder.is_local else "雲端、資料送 Google"
    print(f"=== 建庫模式：{embedder.name}（{mode}）→ collection: {embedder.collection} ===\n")

    articles = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    print(f"讀入 {len(articles)} 條法條")

    # 組合要向量化的文字：把法規名稱與條號一起放進去，提升檢索準確度
    documents = [f"{a['law']} {a['article']}\n{a['content']}" for a in articles]
    ids = [f"{a['law']}_{a['article']}" for a in articles]
    metadatas = [
        {"law": a["law"], "chapter": a.get("chapter", ""), "article": a["article"]}
        for a in articles
    ]

    # 向量化（底層用哪個模型由 embedder 決定，上層不必管）
    print("向量化中...")
    embeddings = embedder.encode_documents(documents)

    # 寫入 ChromaDB（每個 embedder 用自己的 collection）
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(embedder.collection)
    except Exception:
        pass
    collection = client.create_collection(
        name=embedder.collection, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"✅ 已寫入 {collection.count()} 筆向量至 collection「{embedder.collection}」")


if __name__ == "__main__":
    main()
