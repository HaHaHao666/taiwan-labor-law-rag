# -*- coding: utf-8 -*-
"""
01_fetch_law.py — 階段二：法規資料收集
從「全國法規資料庫」抓取《勞動基準法》全文，
以「一條一筆」的格式存成 data/labor_law.json。

用意：RAG 的回答品質取決於資料正確性，法律領域必須使用逐字正確的官方條文。
"""
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# 勞動基準法在全國法規資料庫的法規代碼 (pcode)
PCODE = "N0030001"
URL = f"https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode={PCODE}"
OUTPUT = Path("data/labor_law.json")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def fetch_html(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    resp.encoding = "utf-8"
    return resp.text


def parse_articles(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")

    # 法規名稱
    name_tag = soup.select_one("#hlLawName") or soup.select_one("a#hlLawName")
    law_name = name_tag.get_text(strip=True) if name_tag else "勞動基準法"

    container = soup.select_one("div.law-reg-content")
    if container is None:
        raise RuntimeError("找不到 law-reg-content 區塊，網頁結構可能已變更")

    articles: list[dict] = []
    current_chapter = ""

    for block in container.find_all("div", recursive=False):
        cls = block.get("class") or []

        # 章節標題（例如：第 一 章 總則）
        if any(c.startswith("h3") or c == "char-2" for c in cls) or block.name == "div" and "h3" in cls:
            text = block.get_text(strip=True)
            if text:
                current_chapter = re.sub(r"\s+", " ", text)
            continue

        # 條文列：左欄條號、右欄內容
        no_tag = block.select_one(".col-no")
        content_tag = block.select_one(".law-article")
        if not (no_tag and content_tag):
            continue

        article_no = re.sub(r"\s+", "", no_tag.get_text(strip=True))  # 例如 第1條
        lines = [
            ln.get_text(strip=True)
            for ln in content_tag.find_all("div")
        ]
        content = "\n".join(l for l in lines if l) or content_tag.get_text(strip=True)

        articles.append(
            {
                "law": law_name,
                "chapter": current_chapter,
                "article": article_no,
                "content": content,
            }
        )

    return articles


def main() -> None:
    print(f"下載中：{URL}")
    html = fetch_html(URL)
    articles = parse_articles(html)

    if len(articles) < 50:
        print(f"⚠️ 只解析到 {len(articles)} 條，勞基法應有 80 條以上，請檢查網頁結構是否變更。")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(articles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 共擷取 {len(articles)} 條，已存至 {OUTPUT}")
    if articles:
        print("\n--- 範例（第一筆） ---")
        print(articles[0]["article"])
        print(articles[0]["content"][:100], "...")


if __name__ == "__main__":
    main()
