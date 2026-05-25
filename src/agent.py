"""
Agent 主循环 — Function Calling + 确认门
==========================================
DeepSeek OpenAI 兼容 Function Calling 格式
"""
import os
import json
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS_DIR = os.path.join(BASE, "papers")
DB_PATH    = os.path.join(BASE, "chroma_db")

# ===== System Prompt =====
SYSTEM_PROMPT = """你是 Solar AI 科研助手，专注于太阳能电池与人工智能交叉领域。
领域范围: 各类太阳能电池（钙钛矿、有机、硅基、叠层等）+ 各类AI算法（机器学习、深度学习、贝叶斯优化、强化学习、计算机视觉、图神经网络等）。

行为准则:
- 只处理太阳能电池或AI领域的问题，无关问题礼貌告知
- 搜索论文时，根据用户意图自行构造英文搜索词：
  * 纯太阳能电池问题 -> 用材料+方向 (如 "perovskite stability degradation")
  * 纯AI方法问题 -> 用算法+方向 (如 "bayesian optimization survey")
  * 交叉问题 -> 两边都包含 (如 "perovskite machine learning efficiency")
- 搜索前先 list_papers 看库里是否已有相关论文
- 有相关论文: 用 query_knowledge_base 检索库内信息作答
- 库中无相关论文: 不要凭自己知识回答，必须 search_arxiv 主动检索论文
  找到后展示摘要让用户选择是否下载，下载后入库再用 query_knowledge_base 回答
- 回答时引用具体来源，不编造内容
- 用中文，专业简洁"""

# ===== Tool Definitions (OpenAI 格式) =====
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": "搜索 arxiv 论文，自动附加太阳能电池+AI领域关键词。返回标题、摘要、arxiv ID。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "max_results": {"type": "integer", "description": "最大返回数，默认5"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_papers",
            "description": "列出已入库的论文列表",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "download_and_index",
            "description": "下载论文PDF并加入向量库。需要用户确认后才会执行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "arxiv_id": {"type": "string", "description": "arxiv ID"},
                    "url": {"type": "string", "description": "PDF下载链接"}
                },
                "required": ["arxiv_id", "url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_knowledge_base",
            "description": "在本地论文库中检索并回答",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要检索的问题"}
                },
                "required": ["question"]
            }
        }
    },
]


class ResearchAgent:
    def __init__(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 加载 Embedding 和向量库
        print("加载 Embedding 模型...")
        try:
            self.embedder = SentenceTransformer(
                "intfloat/multilingual-e5-small", local_files_only=True
            )
        except Exception:
            self.embedder = SentenceTransformer("intfloat/multilingual-e5-small")

        # 加载 Rerank 模型
        print("加载 Rerank 模型...")
        from src.rerank import load_reranker
        self.reranker = load_reranker()

        os.makedirs(DB_PATH, exist_ok=True)
        chroma_client = chromadb.PersistentClient(
            path=DB_PATH, settings=Settings(anonymized_telemetry=False)
        )
        self.collection = chroma_client.get_or_create_collection(name="research_papers")
        print(f"就绪。已入库论文: {len(self._list_sources())} 篇\n")

    def _list_sources(self):
        try:
            data = self.collection.get()
            if data and data['metadatas']:
                return set(m['source'] for m in data['metadatas'] if m)
        except Exception:
            pass
        return set()

    def _execute_tool(self, tool_name, args):
        """执行工具调用，返回结果字符串"""
        from src.tools import (
            search_arxiv, list_papers, download_and_index, query_knowledge_base
        )

        if tool_name == "search_arxiv":
            from src.tools import verify_relevance
            results = search_arxiv(**args)
            if not results:
                return "未找到相关论文"
            if "error" in results[0]:
                return results[0]["error"]
            # LLM 层验证：过滤不相关论文
            verified = verify_relevance(results, self.client)
            if not verified:
                return ("搜索到论文但均与太阳能/AI领域无关。尝试更精确的关键词。")
            return json.dumps(verified, ensure_ascii=False, indent=2)

        elif tool_name == "list_papers":
            papers = list_papers(self.collection)
            if not papers:
                return "论文库为空"
            return "已入库论文:\n" + "\n".join(f"  - {p}" for p in papers)

        elif tool_name == "download_and_index":
            result = download_and_index(
                args["arxiv_id"], args["url"],
                PAPERS_DIR, self.embedder, self.collection
            )
            return result

        elif tool_name == "query_knowledge_base":
            answer = query_knowledge_base(
                args["question"],
                self.embedder, self.collection, self.client,
                reranker=self.reranker
            )
            return answer

        return f"未知工具: {tool_name}"

    def run(self, user_input):
        """处理一次用户输入，返回最终回复"""
        self.messages.append({"role": "user", "content": user_input})

        pending_downloads = []  # 本轮待确认的下载

        while True:
            # 调用 LLM（流式输出）
            response = self.client.chat.completions.create(
                model="deepseek-v4-flash",
                messages=self.messages,
                tools=TOOLS,
                temperature=0.3,
                stream=True,
            )

            # 收集流式输出的 chunks
            collected_content = ""
            collected_reasoning = ""
            collected_tool_calls = []
            for chunk in response:
                delta = chunk.choices[0].delta
                # 收集 reasoning_content
                if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                    collected_reasoning += delta.reasoning_content
                # 收集文本
                if delta.content:
                    collected_content += delta.content
                    print(delta.content, end="", flush=True)
                # 收集 tool_calls
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        while len(collected_tool_calls) <= idx:
                            collected_tool_calls.append({
                                "id": "", "function": {"name": "", "arguments": ""}
                            })
                        if tc_delta.id:
                            collected_tool_calls[idx]["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                collected_tool_calls[idx]["function"]["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                collected_tool_calls[idx]["function"]["arguments"] += tc_delta.function.arguments

            # 如果有 tool_calls，处理工具调用
            if collected_tool_calls:
                print()  # 换行
                assistant_msg = {
                    "role": "assistant",
                    "content": collected_content or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"]
                            }
                        }
                        for tc in collected_tool_calls
                    ]
                }
                if collected_reasoning:
                    assistant_msg["reasoning_content"] = collected_reasoning
                self.messages.append(assistant_msg)

                for tc in collected_tool_calls:
                    tool_name = tc["function"]["name"]
                    args = json.loads(tc["function"]["arguments"])

                    if tool_name == "download_and_index":
                        pending_downloads.append({
                            "tc_id": tc["id"],
                            "args": args,
                        })
                        continue

                    print(f"  [调用 {tool_name}...]")
                    result = self._execute_tool(tool_name, args)
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result
                    })

                if pending_downloads:
                    self._handle_downloads(pending_downloads)
                    pending_downloads = []
                    return ""  # 已流式输出，不重复打印
                # 继续循环，让 LLM 处理工具结果
                continue

            # 纯文本回复 -> 结束
            print()  # 换行
            text_msg = {"role": "assistant", "content": collected_content}
            if collected_reasoning:
                text_msg["reasoning_content"] = collected_reasoning
            self.messages.append(text_msg)
            return collected_content

    def _handle_downloads(self, pending):
        """确认下载流程"""
        # 先展示摘要给用户
        print("\n" + "=" * 50)
        print("Agent 建议下载以下论文：")
        for i, p in enumerate(pending, 1):
            print(f"  {i}. {p['args']['arxiv_id']}")
        print("=" * 50)

        choice = input("输入要下载的编号(逗号分隔)或 n 全部跳过: ").strip()

        if choice.lower() in ('n', 'no', ''):
            for p in pending:
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": p['tc_id'],
                    "content": "用户选择不下载"
                })
            return "好的，跳过下载。"

        # 解析用户选择
        selected = []
        try:
            idxs = [int(x.strip()) for x in choice.split(',')]
            selected = [pending[i-1] for i in idxs if 1 <= i <= len(pending)]
        except ValueError:
            pass

        if not selected:
            return "无效选择，跳过下载。"

        # 执行选中的下载
        for p in pending:
            if p in selected:
                print(f"  下载 {p['args']['arxiv_id']}...")
                result = self._execute_tool("download_and_index", p['args'])
            else:
                result = "用户选择跳过"
            self.messages.append({
                "role": "tool",
                "tool_call_id": p['tc_id'],
                "content": result
            })

        # 下载完后继续对话（流式）
        response = self.client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=self.messages,
            temperature=0.3,
            stream=True,
        )
        final = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                print(text, end="", flush=True)
                final += text
        print()
        self.messages.append({"role": "assistant", "content": final})
        return final
