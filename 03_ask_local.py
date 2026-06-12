# -*- coding: utf-8 -*-
"""
03_ask_local.py — 階段六～八（嚴格模式 + 可切換 embedder）

使用者提問 → 向量檢索 top-k 法條 → 本地 Ollama 生成回答。
檢索用的 embedder 可切換（bge 本地 / gemini 雲端），由 EMBEDDER 設定決定。
生成端固定使用本地 Ollama（嚴格模式）。

切換 embedder：
- 環境變數：  set EMBEDDER=gemini  然後 python 03_ask_local.py
- 或改下方 DEFAULT_EMBEDDER
注意：用哪個 embedder 查詢，就必須先用同一個 embedder 建過庫（跑 02）。
"""
import os
import sys

import chromadb
import requests

from embedders import get_embedder

DB_DIR = "chroma_db"
DEFAULT_EMBEDDER = "bge"  # 可改 "gemini"，或用環境變數 EMBEDDER 覆寫
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen2.5:14b"
TOP_K = 10

# 不同 embedder 的相似度尺度不同，門檻分開設定
SCORE_THRESHOLD = {"bge": 0.50, "gemini": 0.55, "qwen3": 0.50}

SYSTEM_PROMPT = """你是台灣法律資訊助理，運作於「嚴格模式」。你的唯一資訊來源是使用者提供的「參考條文」，這是不可違背的鐵則。

【絕對禁止】
- 禁止使用你自己的任何法律知識、記憶或常識來回答，即使你「認為」自己知道答案。
- 禁止引用任何沒有出現在參考條文中的條號。
- 禁止補充參考條文以外的法律見解、實務慣例或一般說法。

【回答前自我檢查】
回答前，先逐句確認你寫的每一個法律論點，都能在參考條文中找到對應文字。找不到對應文字的內容，一律刪除。

【作答規則】
1. 使用者可能用口語詞（如「一例一休」），請對應到參考條文的法律用語（如「休息日」）。
2. 只要參考條文能回答（即使只是部分），就根據條文回答，並註明條號。
3. 若參考條文不足以回答，直接回覆：「根據現有法規資料庫，找不到足以回答此問題的條文，建議諮詢勞工局或律師。」不要用自己的知識勉強回答。
4. 用淺白的繁體中文，先給結論、再說依據。
5. 結尾固定提醒：此為法規資訊參考，非正式法律意見，重大爭議請諮詢律師或勞工局。"""


def retrieve(query: str, embedder, collection) -> list[dict]:
    """階段六：把問題向量化，找出最相關的 top-k 條法條"""
    q_emb = embedder.encode_query(query)
    res = collection.query(query_embeddings=[q_emb], n_results=TOP_K)
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "meta": meta, "score": 1 - dist})
    return hits


def build_user_msg(query: str, hits: list[dict]) -> str:
    """階段七：把問題與檢索結果組成 prompt"""
    refs = "\n\n".join(
        f"【參考條文 {i+1}】{h['text']}" for i, h in enumerate(hits)
    )
    return f"{refs}\n\n【使用者問題】{query}"


def ask_ollama(user_msg: str) -> str:
    """呼叫本地 Ollama 生成回答"""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "options": {"temperature": 0.1},  # 法律問答需要穩定、低隨機性
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        sys.exit("❌ 連不上 Ollama，請確認 Ollama 已安裝並在背景執行（http://localhost:11434）")
    return resp.json()["message"]["content"]


def main() -> None:
    embedder_name = os.environ.get("EMBEDDER", DEFAULT_EMBEDDER)
    embedder = get_embedder(embedder_name)
    threshold = SCORE_THRESHOLD.get(embedder.name, 0.50)
    privacy = "本地、查詢不外流" if embedder.is_local else "⚠️ 查詢會送到 Google"

    client_db = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client_db.get_collection(embedder.collection)
    except Exception:
        sys.exit(
            f"❌ 找不到 collection「{embedder.collection}」，"
            f"請先用 EMBEDDER={embedder.name} 跑過 02_build_db.py 建庫。"
        )

    print(f"\n=== 檢索 embedder：{embedder.name}（{privacy}）｜生成模型：{LLM_MODEL} ===")
    print(f"✅ 就緒（資料庫共 {collection.count()} 條法條，門檻 {threshold}）")
    print("輸入問題開始諮詢，輸入 q 離開。\n")

    while True:
        query = input("🙋 你的問題：").strip()
        if not query:
            continue
        if query.lower() in ("q", "quit", "exit"):
            break

        hits = retrieve(query, embedder, collection)
        print("\n📚 檢索到的條文：")
        for h in hits:
            print(f"  - {h['meta']['article']}（相似度 {h['score']:.3f}）")

        # 嚴格模式硬防線：最高相似度過低 → 程式直接拒答，不送模型
        top_score = hits[0]["score"] if hits else 0.0
        if top_score < threshold:
            print(
                f"\n🤖 回答：\n根據現有法規資料庫，找不到足以回答此問題的條文"
                f"（最高相似度 {top_score:.3f} 低於門檻 {threshold}），"
                f"建議諮詢勞工局或律師。"
            )
            print("\n💰 本次成本：NT$0（未呼叫模型）\n" + "-" * 50)
            continue

        print("\n🤖 生成中（本地運算，首次較慢）...")
        answer = ask_ollama(build_user_msg(query, hits))
        print("\n🤖 回答：\n" + answer)
        cost_note = "本地模型" if embedder.is_local else "生成本地、檢索用 Gemini（免費層）"
        print(f"\n💰 本次成本：NT$0（{cost_note}）\n" + "-" * 50)


if __name__ == "__main__":
    main()
