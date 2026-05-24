# AI Research Agent — 科研论文助手

基于 Function Calling 的科研 Agent。自动搜索、下载论文并维护向量知识库，支持基于文献的问答。

## 技术栈

- Python 3.12+
- DeepSeek API (Function Calling)
- sentence-transformers + ChromaDB
- pdfplumber

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 设置 API Key（系统环境变量）
set DEEPSEEK_API_KEY=sk-你的key

# 3. 放入已有论文（可选）
# 将 PDF 放入 papers/ 目录

# 4. 构建初始索引
python build_index.py

# 5. 启动 Agent
python main.py
```

## 项目结构

```
ai_research_agent/
  README.md              项目说明
  main.py                 Agent 交互入口
  build_index.py          手动构建向量索引（增量/全量）
  requirements.txt        Python 依赖
  papers/                 论文 PDF 存放目录
  chroma_db/              向量数据库
  src/
    agent.py              Agent 循环（Function Calling + 流式输出）
    tools.py              工具定义（搜索/下载/检索/筛选）
    chunker.py            PDF 提取与文本切分
    rag_client.py         RAG Prompt 构建
```

## 工作流程

```
用户提问
  -> list_papers: 检查知识库
  -> 库中有相关论文 -> query_knowledge_base -> 引用作答
  -> 库中无相关论文 -> search_arxiv -> 展示摘要 -> 用户确认 -> download_and_index -> 入库 -> 回答
```

## 四层防线

| 层 | 机制 | 作用 |
|----|------|------|
| 搜索过滤 | LLM 构造搜索词时自行判断领域 | 减少无关论文 |
| LLM 验证 | `verify_relevance` 逐篇筛选 | 过滤无关领域论文 |
| 去重 | `arxiv_id` 查 ChromaDB metadata | 阻止重复入库 |
| 用户确认 | 下载前展示摘要，用户选择 | 最终决策权 |

## 工具

| 工具 | 功能 | 权限 |
|------|------|------|
| `list_papers` | 列出库内论文 | 自动 |
| `query_knowledge_base` | 检索 + LLM 生成回答 | 自动 |
| `search_arxiv` | 搜索 arxiv（优先国内镜像） | 自动 |
| `download_and_index` | 下载 PDF 并向量化入库 | 需用户确认 |

## 适配其他领域

只需修改 `src/agent.py` 中的 System Prompt 和 `src/tools.py` 中的 `verify_relevance` 筛选逻辑。

### 示例：换到医疗领域

**System Prompt（agent.py）：**

```
你是医疗科研助手，专注于临床医学与AI交叉领域。
领域范围: 医学影像、药物发现、基因组学 + 机器学习/深度学习。
搜索论文时根据用户意图自行构造英文搜索词。
```

**筛选逻辑（tools.py — verify_relevance）：**

```
判断论文是否属于以下领域：
A. 医学（影像/药物/基因/临床等）
B. 人工智能（机器学习/深度学习/视觉/NLP等）
```

两个文件各改几行，其余代码（搜索、下载、索引、问答循环）全部复

用。领域相关的关键词列表、筛选标准都可以根据实际需求调整。

## 下载镜像

下载 PDF 时优先使用国内镜像（中科院 `xxx.itp.ac.cn`、中国节点 `cn.arxiv.org`），失败后回退原地址。

## 注意事项

- API Key 通过系统环境变量传入，不硬编码
- DeepSeek `deepseek-chat` 将于 2026/07/24 弃用，建议使用 `deepseek-v4-flash`
- 向量库按 `arxiv_id` 精确去重，手动放入的论文不会误判
- Embedding 模型首次下载约 118MB，之后走本地缓存
