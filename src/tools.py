"""
Agent 工具定义
===============
search_arxiv: 搜索论文
list_papers:  查看库内论文
download_and_index: 下载PDF并入库（需用户确认）
query_knowledge_base: 检索已有论文库
"""
import os
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from sentence_transformers import SentenceTransformer

# ========== 配置 ==========
EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-small")

# ========== 工具 1: 搜索 arxiv ==========
def search_arxiv(query, max_results=5):
    """
    搜索 arxiv。LLM 负责构造搜索词，此函数仅做转发。
    返回: [{"title":..., "summary":..., "arxiv_id":..., "url":...}, ...]
    """
    url = (
        "http://export.arxiv.org/api/query?"
        f"search_query=all:{urllib.parse.quote(query)}"
        f"&start=0&max_results={max_results}&sortBy=relevance"
    )

    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = resp.read().decode('utf-8')
    except Exception as e:
        return [{"error": f"arxiv API 请求失败: {e}"}]

    # 解析 XML
    root = ET.fromstring(data)
    results = []
    ns = {'atom': 'http://www.w3.org/2005/Atom'}

    for entry in root.findall('atom:entry', ns):
        title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
        summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
        arxiv_id = entry.find('atom:id', ns).text.split('/abs/')[-1]
        results.append({
            "title": title,
            "summary": summary,
            "arxiv_id": arxiv_id,
            "url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        })

    return results


# ========== 工具 2: 查看库内论文 ==========
def list_papers(vectordb_collection):
    """返回已入库的论文文件名列表"""
    try:
        data = vectordb_collection.get()
        if data and data['metadatas']:
            sources = {}
            for m in data['metadatas']:
                if m and m.get('source'):
                    name = m['source']
                    if name not in sources:
                        sources[name] = 0
                    sources[name] += 1
            return [f"{name} ({count} 块)" for name, count in sources.items()]
        return []
    except Exception:
        return []


# ========== 工具 3: 下载并入库 ==========
def download_and_index(arxiv_id, url, papers_dir, embedder, vectordb_collection):
    """
    下载论文 PDF -> 提取文本 -> 向量化 -> 存入 ChromaDB
    返回: success/failure message
    """
    from src.chunker import extract_text, clean_text, chunk_text

    # 代码层去重：检查 arxiv_id 是否已在库中
    try:
        existing = vectordb_collection.get(where={"arxiv_id": arxiv_id})
        if existing and existing['ids']:
            return f"[跳过] {arxiv_id}.pdf 已在库中，不重复下载"
    except Exception:
        pass  # ChromaDB 没有 arxiv_id 索引时忽略，继续下载

    pdf_path = os.path.join(papers_dir, f"{arxiv_id}.pdf")

    # 下载（镜像优先，国内加速）
    mirror_urls = [
        url.replace("arxiv.org", "xxx.itp.ac.cn"),          # 中科院镜像
        url.replace("arxiv.org", "cn.arxiv.org"),            # 官方中国节点
        url,                                                  # 原地址兜底
    ]
    downloaded = False
    for u in mirror_urls:
        try:
            urllib.request.urlretrieve(u, pdf_path)
            downloaded = True
            break
        except Exception:
            continue

    if not downloaded:
        return f"下载失败: {url}（所有镜像源不可用）"

    # 提取 + 切分
    try:
        raw = extract_text(pdf_path)
        cleaned = clean_text(raw)
        chunks = chunk_text(cleaned, f"{arxiv_id}.pdf")
    except Exception as e:
        return f"PDF 解析失败: {e}"

    if not chunks:
        return "PDF 提取为空"

    # 向量化
    texts = [f"passage: {c['content']}" for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False)

    # 存入（附带 arxiv_id 做精确去重）
    ids = [f"agent_{arxiv_id}_{i}" for i in range(len(chunks))]
    documents = [c["content"] for c in chunks]
    metadatas = [{
        "source": c["source"],
        "chunk_id": c["chunk_id"],
        "arxiv_id": arxiv_id,
    } for c in chunks]

    vectordb_collection.add(
        ids=ids, documents=documents,
        embeddings=embeddings.tolist(), metadatas=metadatas
    )

    return f"已下载并索引 {arxiv_id}.pdf，{len(chunks)} 个文本块"


# ========== LLM 层验证: 过滤不相关论文 ==========
def verify_relevance(results, deepseek_client):
    """
    让 LLM 判断搜索结果是否与太阳能电池+AI交叉领域相关。
    返回: {"relevant": [...], "irrelevant": [...], "note": "..."}
    """
    if not results or "error" in results[0]:
        return results

    # 构建候选列表
    candidate_text = "\n\n".join(
        f"[{i}] {r['title']}\n摘要: {r['summary'][:300]}"
        for i, r in enumerate(results)
    )

    response = deepseek_client.chat.completions.create(
        model="deepseek-chat",
        messages=[{
            "role": "system",
            "content": (
                "你是一个论文筛选器。判断论文是否属于以下任一领域：\n"
                "A. 太阳能电池（钙钛矿/有机/硅基/叠层/薄膜/光伏等任何类型）\n"
                "B. 人工智能（机器学习/深度学习/优化/视觉/NLP/图网络等任何AI方法）\n"
                "论文可以同时涉及AB，也可以只属于A或只属于B。\n"
                "只有完全不属于A且不属于B的无关论文才标记为irrelevant。\n"
                "输出JSON: {\"relevant\": [0,1,3], \"irrelevant\": [2], \"note\": \"\"}"
            )
        }, {
            "role": "user", "content": f"请筛选以下论文:\n\n{candidate_text}"
        }],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        verdict = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return results  # 解析失败则全部保留

    relevant = [results[i] for i in verdict.get("relevant", []) if i < len(results)]
    return relevant


# ========== 工具 4: 查询知识库 ==========
def query_knowledge_base(question, embedder, vectordb_collection,
                         deepseek_client, reranker=None,
                         hyde_top=20, final_top=5):
    """高级 RAG: HyDE 生成 + 向量检索 + Rerank 重排 + LLM 回答"""
    from src.rag_client import build_prompt

    if reranker:
        # 高级管线: HyDE + Rerank
        from src.retriever import retrieve
        retrieved = retrieve(embedder, vectordb_collection, reranker,
                             question, hyde_top=hyde_top, final_top=final_top)
    else:
        # 基础管线（fallback）
        q_emb = embedder.encode([f"query: {question}"])[0]
        results = vectordb_collection.query(
            query_embeddings=[q_emb.tolist()], n_results=final_top
        )
        retrieved = []
        for i in range(len(results['ids'][0])):
            retrieved.append({
                "content": results['documents'][0][i],
                "source": results['metadatas'][0][i]['source'],
                "chunk_id": results['metadatas'][0][i]['chunk_id'],
            })

    messages = build_prompt(question, retrieved)
    response = deepseek_client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=messages,
        temperature=0.3,
        stream=False,
    )
    answer = response.choices[0].message.content

    # 附加来源
    sources = list(set(r['source'] for r in retrieved))
    answer += "\n\n引用来源:\n" + "\n".join(f"  - {s}" for s in sources)
    return answer
