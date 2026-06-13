# -*- coding: utf-8 -*-
"""
embedders.py — 可切換的 Embedding 抽象層（策略模式）

提供統一介面 encode()，底層可切換：
- BGEEmbedder：本地 bge-m3，免費、隱私、離線
- GeminiEmbedder：雲端 gemini-embedding-001，高準度、支援 task_type

向量空間不可混用，故每種 embedder 對應獨立的 collection。
"""
import os
import time
from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """所有 embedder 的共同介面"""

    name: str          # 識別字串
    collection: str    # 對應的 ChromaDB collection 名稱
    is_local: bool     # 是否本地運算（影響隱私提醒）

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """建庫用：把多筆文件轉成向量"""

    @abstractmethod
    def encode_query(self, text: str) -> list[float]:
        """查詢用：把單一問題轉成向量"""


class BGEEmbedder(BaseEmbedder):
    """本地 bge-m3：免費、隱私、離線"""

    name = "bge"
    collection = "taiwan_labor_law_bge"
    is_local = True

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        print("載入本地 embedding 模型：BAAI/bge-m3 ...")
        self.model = SentenceTransformer("BAAI/bge-m3")
        print(f"運算裝置：{self.model.device}")

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            texts, show_progress_bar=True, normalize_embeddings=True
        ).tolist()

    def encode_query(self, text: str) -> list[float]:
        return self.model.encode(
            [text], normalize_embeddings=True
        ).tolist()[0]


class GeminiEmbedder(BaseEmbedder):
    """雲端 gemini-embedding-001：高準度、支援 task_type，需要 API key"""

    name = "gemini"
    collection = "taiwan_labor_law_gemini"
    is_local = False
    MODEL = "gemini-embedding-001"
    DIM = 768  # Matryoshka 截短，省儲存空間且品質損失極小
    BATCH = 20  # 分批送，避免觸發免費層速率限制
    SLEEP = 2.0  # 每批間延遲（秒）

    def __init__(self) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("❌ 請先設定環境變數 GEMINI_API_KEY（到 aistudio.google.com 申請）")
        from google import genai

        self.client = genai.Client(api_key=api_key)

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        out: list[list[float]] = []
        # 分批處理，避免 429 速率限制
        for i in range(0, len(texts), self.BATCH):
            batch = texts[i : i + self.BATCH]
            resp = self.client.models.embed_content(
                model=self.MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.DIM,
                ),
            )
            out.extend([e.values for e in resp.embeddings])
            if i + self.BATCH < len(texts):
                print(f"  已處理 {i + len(batch)}/{len(texts)}，稍候避免速率限制...")
                time.sleep(self.SLEEP)
        return out

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        # 建庫標記為 RETRIEVAL_DOCUMENT，提升檢索準度
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def encode_query(self, text: str) -> list[float]:
        # 查詢標記為 RETRIEVAL_QUERY
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class Qwen3Embedder(BaseEmbedder):
    """本地 Qwen3-Embedding 8B（透過 Ollama）：本地、免費、隱私，且 MTEB 多語言榜首"""

    name = "qwen3"
    collection = "taiwan_labor_law_qwen3"
    is_local = True
    MODEL = "qwen3-embedding:8b"
    EMBED_URL = "http://localhost:11434/api/embed"
    BATCH = 16  # 本地分批，避免一次塞太多爆顯卡記憶體

    # 查詢端 instruction 前綴：告訴模型「這次檢索的任務目標」，提升準度 1~5%。
    # 重點：只加在「使用者問題」這一端，文件（建庫）端不加，這是 Qwen3 官方設計。
    # 因此改這裡不需要重建資料庫，現有的 chroma_db 直接沿用即可。
    # 措辭可自由調整，描述得越貼近你的場景（台灣勞動法）效果通常越好。
    QUERY_INSTRUCTION = (
        "Given a question about Taiwan labor law, "
        "retrieve the most relevant legal articles that answer the question"
    )

    def __init__(self) -> None:
        import requests  # 區域 import，與其他 embedder 解耦

        self._requests = requests
        # 啟動時做一次連線檢查，提早抓出「模型沒下載」的問題
        try:
            r = requests.post(
                self.EMBED_URL,
                json={"model": self.MODEL, "input": "測試"},
                timeout=60,
            )
            r.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise SystemExit("❌ 連不上 Ollama，請確認 Ollama 在背景執行")
        except requests.exceptions.HTTPError:
            raise SystemExit(
                f"❌ 找不到模型 {self.MODEL}，請先執行：ollama pull {self.MODEL}"
            )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = texts[i : i + self.BATCH]
            resp = self._requests.post(
                self.EMBED_URL,
                json={"model": self.MODEL, "input": batch},
                timeout=300,
            )
            resp.raise_for_status()
            out.extend(resp.json()["embeddings"])  # /api/embed 已回傳正規化向量
            if i + self.BATCH < len(texts):
                print(f"  已處理 {i + len(batch)}/{len(texts)} ...")
        return out

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        # 文件端「不加」前綴，維持原樣（與官方建議一致）
        return self._embed(texts)

    def encode_query(self, text: str) -> list[float]:
        # 查詢端「加上」前綴，組成官方格式：Instruct: {任務}\nQuery:{問題}
        formatted = f"Instruct: {self.QUERY_INSTRUCTION}\nQuery:{text}"
        return self._embed([formatted])[0]


def get_embedder(name: str) -> BaseEmbedder:
    """工廠函式：依名稱取得 embedder"""
    name = name.lower()
    if name == "bge":
        return BGEEmbedder()
    if name == "gemini":
        return GeminiEmbedder()
    if name == "qwen3":
        return Qwen3Embedder()
    raise ValueError(f"未知的 embedder：{name}（可用：bge / gemini / qwen3）")
