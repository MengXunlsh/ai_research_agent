"""
高级 RAG 检索管线
===================
HyDE 生成假设回答 -> 向量检索 Top20 -> CrossEncoder Rerank Top5 -> LLM 生成
"""
import os
from openai import OpenAI

from src.hyde   import generate_hyde
from src.rerank import rerank

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-v4-flash"

SYSTEM_PROMPT = (
    "你是一个太阳能电池与人工智能交叉领域的科研助手。"
    "基于下面提供的论文片段回答用户问题。"
    "每个片段标注了来源，回答时引用具体来源。"
    "如果提供的片段无法回答问题，请如实说明，不要编造。"
    "用中文回答，专业准确。"
)


def retrieve(embedder, vectordb_collection, reranker, query, hyde_top=20, final_top=5):
    """
    高级检索管线
    =============
    1. HyDE: 生成假设回答
    2. 用假设回答做向量检索（Top 20）
    3. Rerank: CrossEncoder 重排（Top 5）
    返回: 排序后最相关的文档列表
    """
    print("  [1/3] HyDE 生成假设性回答...")
    hypothetical = generate_hyde(query)
    print(f"  [2/3] 向量检索 (Top {hyde_top})...")

    # 用假设回答搜索
    q_emb = embedder.encode([f"query: {hypothetical}"])[0]
    results = vectordb_collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=hyde_top
    )

    retrieved = []
    for i in range(len(results['ids'][0])):
        retrieved.append({
            "content": results['documents'][0][i],
            "source": results['metadatas'][0][i]['source'],
            "chunk_id": results['metadatas'][0][i]['chunk_id'],
        })

    # Rerank
    print(f"  [3/3] Rerank 重排序 -> Top {final_top}...")
    ranked = rerank(query, retrieved, reranker, top_k=final_top)

    return ranked


def generate_answer(query, retrieved, stream=True):
    """用检索结果生成最终回答"""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("请设置 DEEPSEEK_API_KEY")

    contexts = []
    for i, chunk in enumerate(retrieved, 1):
        label = f"[来源 {i}: {chunk['source']}, 块{chunk['chunk_id']}]"
        contexts.append(f"{label}\n{chunk['content']}")

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"论文片段:\n\n{chr(10).join(contexts)}\n\n"
                f"问题: {query}\n\n请基于以上片段回答，引用具体来源。"
            )}
        ],
        temperature=0.3,
        stream=stream,
    )

    if stream:
        full = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                print(text, end="", flush=True)
                full += text
        print()
        return full

    return response.choices[0].message.content
