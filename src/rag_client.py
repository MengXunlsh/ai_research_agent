"""
RAG Prompt 构建（供 tools.py 复用）
"""
SYSTEM_PROMPT = (
    "你是一个太阳能电池与人工智能交叉领域的科研助手。"
    "基于下面提供的论文片段回答用户问题。"
    "如果片段无法回答问题，请如实说明，不要编造。"
    "用中文回答，专业准确，引用来源。"
)


def build_prompt(query, retrieved_chunks):
    contexts = []
    for chunk in retrieved_chunks:
        label = f"[来源: {chunk['source']}, 块{chunk['chunk_id']}]"
        contexts.append(f"{label}\n{chunk['content']}")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"论文片段:\n\n{chr(10).join(contexts)}\n\n问题: {query}\n\n"
            "请基于以上片段回答，引用来源。"
        )}
    ]
