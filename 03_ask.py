# -*- coding: utf-8 -*-
"""
03_ask.py — 階段六～八：檢索 + 生成 + CLI 介面
使用者提問 → 本地向量檢索 top-k 法條 → 交給 claude-sonnet-4-6 生成回答。

省 token 的關鍵：
- 模型只看到檢索出的 5 條相關法條，而非整部法典。
- 使用 Sonnet 而非 Opus，單次問答成本低。
- System prompt 限制模型「只根據提供的條文回答」，降低幻覺。

執行前請先設定環境變數 ANTHROPIC_API_KEY。
"""
import os
import sys

import chromadb
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
COLLECTION_NAME = "taiwan_labor_law"
MODEL_NAME = "BAAI/bge-m3"
CLAUDE_MODEL = "claude-sonnet-4-6"
TOP_K = 5

SYSTEM_PROMPT = """你是台灣法律資訊助理。請嚴格遵守以下規則：
1. 只能根據使用者提供的「參考條文」回答，不可使用其他知識補充法條內容。
2. 回答時必須註明引用的條號（例如：依《勞動基準法》第36條）。
3. 若參考條文不足以回答問題，請明確說「提供的條文無法回答此問題」，不要猜測。
4. 用淺白的繁體中文解釋，先給結論、再說明依據。
5. 結尾固定提醒：此為法規資訊參考，非正式法律意見，重大爭議請諮詢律師或勞工局。"""


def retrieve(query: str, model: SentenceTransformer, collection) -> list[dict]:
    """階段六：把問題向量化，找出最相關的 top-k 條法條"""
    q_emb = model.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=TOP_K)
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "meta": meta, "score": 1 - dist})
    return hits


def build_prompt(query: str, hits: list[dict]) -> str:
    """階段七：把問題與檢索結果組成 prompt"""
    refs = "\n\n".join(
        f"【參考條文 {i+1}】{h['text']}" for i, h in enumerate(hits)
    )
    return f"{refs}\n\n【使用者問題】{query}"


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("❌ 請先設定環境變數 ANTHROPIC_API_KEY")

    print("載入 embedding 模型與向量資料庫...")
    model = SentenceTransformer(MODEL_NAME)
    client_db = chromadb.PersistentClient(path=DB_DIR)
    collection = client_db.get_collection(COLLECTION_NAME)
    claude = Anthropic()

    print(f"✅ 就緒（資料庫共 {collection.count()} 條法條）")
    print("輸入問題開始諮詢，輸入 q 離開。\n")

    while True:
        query = input("🙋 你的問題：").strip()
        if not query:
            continue
        if query.lower() in ("q", "quit", "exit"):
            break

        hits = retrieve(query, model, collection)
        print("\n📚 檢索到的條文：")
        for h in hits:
            print(f"  - {h['meta']['article']}（相似度 {h['score']:.3f}）")

        resp = claude.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(query, hits)}],
        )
        answer = "".join(b.text for b in resp.content if b.type == "text")

        print("\n🤖 回答：\n" + answer)
        print(
            f"\n💰 本次消耗：input {resp.usage.input_tokens} / "
            f"output {resp.usage.output_tokens} tokens\n"
            + "-" * 50
        )


if __name__ == "__main__":
    main()
