# AI Research Agent — 科研论文助手

基于 Function Calling 的科研 Agent。自动搜索、下载论文并维护向量知识库，支持基于文献的问答。配备 Streamlit Web UI。

## 技术栈

- Python 3.12
- DeepSeek API (`deepseek-v4-flash`, Function Calling, 流式)
- **Embedding**: `intfloat/multilingual-e5-small` (多语言跨语言检索)
- **向量库**: ChromaDB (持久化)
- **Re-rank**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **高级检索**: HyDE (假设性文档生成) → 向量检索 → Rerank 重排
- **文档处理**: pdfplumber + 正则清洗
- **Web UI**: Streamlit (流式输出, 多轮工具调用)

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 放入论文 PDF 到 papers/ 目录

# 3. 构建向量索引
python build_index.py

# 4. 启动 Web UI（推荐）
python ui.py
# 浏览器打开 http://localhost:8501，输入 DeepSeek API Key

# 4b. 或启动终端 Agent
python main.py
```

## 项目结构

```
ai_research_agent/
  README.md
  ui.py                   Streamlit Web UI（主入口）
  main.py                 Agent 终端交互入口
  build_index.py          手动构建向量索引
  requirements.txt
  papers/                 论文 PDF
  chroma_db/              向量数据库
  src/
    agent.py              Agent 循环（Function Calling + 流式 + 确认门）
    tools.py              工具定义（搜索/下载/检索/筛选）
    chunker.py            PDF 文本提取与切分
    hyde.py               HyDE 假设性文档生成
    rerank.py             CrossEncoder 重排序
    retriever.py          检索管线（向量检索 + Rerank）
    rag_client.py         RAG Prompt 构建
```

## 检索管线

```
用户中文提问
  → HyDE: DeepSeek 生成英文假设回答
  → 向量检索: multilingual-e5-small 编码 + ChromaDB 检索 Top20
  → Rerank: CrossEncoder 逐对打分 → 重排取 Top5
  → LLM: 基于 Top5 片段生成中文回答 + 引用来源
```

## Agent 工作流程

```
用户提问
  → LLM 决策调用哪些工具
    ├─ list_papers: 查看库内论文
    ├─ query_knowledge_base: 检索论文库作答
    ├─ search_arxiv: 搜索新论文（优先国内镜像）
    └─ download_and_index: 下载 → 提取 → 切分 → 向量化入库（需用户确认）
  → 工具结果回传 LLM
  → LLM 基于工具结果生成最终回答
```

## 四层防线

| 层 | 机制 | 作用 |
|----|------|------|
| 搜索过滤 | LLM 构造搜索词时自行判断领域 | 减少无关结果 |
| LLM 验证 | `verify_relevance` 逐篇领域筛选 | 过滤不相关论文 |
| 去重 | `arxiv_id` 查 ChromaDB metadata | 阻止重复入库 |
| 用户确认 | 下载前展示摘要，用户选择 | 最终决策权 |

## 工具

| 工具 | 功能 | 权限 |
|------|------|------|
| `list_papers` | 列出已入库论文 | 自动 |
| `query_knowledge_base` | HyDE + 向量检索 + Rerank + LLM 回答 | 自动 |
| `search_arxiv` | 搜索 arxiv（优先国内镜像） | 自动 |
| `download_and_index` | 下载 PDF → 提取文本 → 切分 → 向量化入库 | 需用户确认 |

## Web UI 功能

- 流式逐字输出（打字机效果）
- 多轮工具调用（LLM → 工具 → LLM 循环）
- 工具执行折叠显示
- 引用来源折叠按钮
- 宽屏布局
- 对话历史持久化

## 下载镜像

PDF 下载优先使用国内镜像：中科院 `xxx.itp.ac.cn` → 中国节点 `cn.arxiv.org` → 原始地址。

## 适配其他领域

修改 `src/agent.py` 的 System Prompt 和 `src/tools.py` 的 `verify_relevance` 筛选逻辑即可。其余代码（搜索、下载、索引、问答、UI）全部复用。

## 注意事项

- API Key 通过环境变量或 Web UI 侧边栏输入，不硬编码
- 模型首次加载约 10 秒，之后 `@st.cache_resource` 缓存秒回
- Embedding + Rerank 模型约 600MB，首次运行自动下载到本地缓存
