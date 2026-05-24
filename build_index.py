"""
构建论文向量索引
===================
用法:
  python build_index.py          增量（仅新增）
  python build_index.py --full   全量重建
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

from src.chunker import extract_text, clean_text, chunk_text

BASE = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(BASE, "papers")
DB_PATH    = os.path.join(BASE, "chroma_db")
MODEL_NAME = "intfloat/multilingual-e5-small"


def get_existing_sources(collection):
    try:
        data = collection.get()
        if data and data['metadatas']:
            return set(m['source'] for m in data['metadatas'] if m)
    except Exception:
        pass
    return set()


def main():
    full_rebuild = "--full" in sys.argv
    print("=" * 50)
    print("构建向量索引" + (" (全量)" if full_rebuild else " (增量)"))
    print("=" * 50)

    pdf_files = [f for f in os.listdir(PAPERS_DIR) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print("错误: papers/ 目录没有 PDF 文件。")
        return

    # 加载向量库
    os.makedirs(DB_PATH, exist_ok=True)
    client = chromadb.PersistentClient(
        path=DB_PATH, settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(name="research_papers")

    # 增量过滤
    if not full_rebuild:
        existing = get_existing_sources(collection)
        pdf_files = [f for f in pdf_files if f not in existing]
        if not pdf_files:
            print("没有新增 PDF，索引已是最新。")
            return
        print(f"  已入库: {len(existing)} 篇, 新增: {len(pdf_files)} 篇")

    # 加载 Embedding 模型
    print("\n加载 Embedding 模型...")
    try:
        model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except Exception:
        model = SentenceTransformer(MODEL_NAME)

    # 处理每篇 PDF
    print(f"\n处理 {len(pdf_files)} 篇论文...")
    for fname in pdf_files:
        path = os.path.join(PAPERS_DIR, fname)
        print(f"  {fname}")

        try:
            raw = extract_text(path)
            cleaned = clean_text(raw)
            chunks = chunk_text(cleaned, fname)
        except Exception as e:
            print(f"    失败: {e}")
            continue

        if not chunks:
            print("    提取为空")
            continue

        # 向量化
        texts = [f"passage: {c['content']}" for c in chunks]
        embeddings = model.encode(texts, show_progress_bar=False)

        # 存入
        ids = [f"manual_{fname}_{i}" for i in range(len(chunks))]
        documents = [c["content"] for c in chunks]
        metadatas = [{"source": c["source"], "chunk_id": c["chunk_id"]}
                     for c in chunks]

        collection.add(
            ids=ids, documents=documents,
            embeddings=embeddings.tolist(), metadatas=metadatas
        )
        print(f"    {len(chunks)} 个文本块已入库")

    print(f"\n索引构建完成")
    print(f"  下一步: python main.py")


if __name__ == "__main__":
    main()
