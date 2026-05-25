"""
HyDE: 假设性文档嵌入
=====================
用 LLM 生成假设性回答，将其向量化后用于检索。
中文问题 -> DeepSeek 生成英文假设回答 -> 英文向量检索英文论文
"""
import os
from openai import OpenAI

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-v4-flash"

HYDE_PROMPT = (
    "You are a research assistant. Given a question about solar cells or AI, "
    "write a short hypothetical answer that a research paper might contain. "
    "Write in English, about 100-150 words. "
    "Include relevant technical terms that would appear in a paper abstract."
)


def generate_hyde(query):
    """生成假设性回答用于检索"""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY")

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": HYDE_PROMPT},
            {"role": "user", "content": query}
        ],
        temperature=0.5,
    )
    return response.choices[0].message.content
