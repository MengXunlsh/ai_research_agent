"""
Rerank: 交叉编码器重排序
==========================
向量检索 Top20 -> CrossEncoder 逐条打分 -> 重排取 Top5

首次运行自动下载模型（约 90MB），之后走本地缓存。
"""
from sentence_transformers import CrossEncoder


# 轻量级 Rerank 模型，专为检索重排设计
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker():
    """加载 CrossEncoder 模型，优先本地缓存"""
    print(f"  加载 Rerank 模型: {MODEL_NAME}")
    try:
        model = CrossEncoder(MODEL_NAME, device="cpu", local_files_only=True)
        print("  (从本地缓存加载)")
    except Exception:
        print("  (首次运行需下载约 90MB)")
        model = CrossEncoder(MODEL_NAME, device="cpu")
    return model


def rerank(query, documents, reranker, top_k=5):
    """
    对检索结果重排序。

    query: 用户原始中文问题
    documents: [{"content":..., "source":..., "chunk_id":...}, ...]
    reranker: CrossEncoder 模型
    top_k: 最终保留数量

    返回: 重排后的文档列表（按相关性降序）
    """
    if not documents:
        return []

    # 构建 (query, document) 对
    pairs = [(query, doc["content"]) for doc in documents]

    # 打分
    scores = reranker.predict(pairs)

    # 按分数降序排列
    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, _ in ranked[:top_k]]
