"""
Step 3: 完整 Agent UI — 基于 agent.py 的 ResearchAgent
"""
import os, sys, json, time

# 离线模式：禁止 HuggingFace 联网检查更新，避免因网络问题卡住
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import streamlit as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from src.agent import SYSTEM_PROMPT, TOOLS

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-v4-flash"


# ===== Agent 生命周期 =====
def get_agent(api_key: str):
    """获取或创建 ResearchAgent（存 session_state 避免反复初始化）"""
    if "agent" not in st.session_state or st.session_state.get("_api_key") != api_key:
        from src.agent import ResearchAgent
        orig = os.environ.get("DEEPSEEK_API_KEY", "")
        os.environ["DEEPSEEK_API_KEY"] = api_key
        st.session_state.agent = ResearchAgent()
        st.session_state._api_key = api_key
        if orig:
            os.environ["DEEPSEEK_API_KEY"] = orig
        else:
            os.environ.pop("DEEPSEEK_API_KEY", None)
    return st.session_state.agent


# ===== 工具：提取流式 tool_calls =====
def extract_tool_calls(chunks):
    """从流式 chunks 中提取完整的 tool_calls"""
    buf = []
    for chunk in chunks:
        delta = chunk.choices[0].delta if chunk.choices else None
        if delta and delta.tool_calls:
            for tc in delta.tool_calls:
                if tc.index is not None:
                    while len(buf) <= tc.index:
                        buf.append({
                            "id": "", "type": "function",
                            "function": {"name": "", "arguments": ""}
                        })
                    if tc.id:
                        buf[tc.index]["id"] += tc.id
                    if tc.type:
                        buf[tc.index]["type"] = tc.type
                    f = tc.function
                    if f:
                        if f.name:
                            buf[tc.index]["function"]["name"] += f.name
                        if f.arguments:
                            buf[tc.index]["function"]["arguments"] += f.arguments
    return buf


# ===== UI =====
def main():
    st.set_page_config(page_title="Solar AI 科研助手", page_icon="☀️", layout="wide")

    # 自定义样式：调小标题、拓宽内容区
    st.markdown("""
    <style>
        .stChatMessage h1 { font-size: 1.3rem !important; }
        .stChatMessage h2 { font-size: 1.15rem !important; }
        .stChatMessage h3 { font-size: 1.05rem !important; }
        .stChatMessage h4 { font-size: 1rem !important; }
        .block-container { max-width: 90% !important; padding: 2rem 3rem !important; }
    </style>
    """, unsafe_allow_html=True)

    st.title("Solar AI 科研助手")
    st.caption("太阳能电池 + AI 交叉领域")

    api_key = st.sidebar.text_input("DeepSeek API Key", type="password",
                                    value=os.environ.get("DEEPSEEK_API_KEY", ""))
    if st.sidebar.button("清空对话"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # 显示历史消息
    for msg in st.session_state.messages:
        if msg["role"] in ("user", "assistant"):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    prompt = st.chat_input("输入问题...")
    if not prompt or not api_key:
        if prompt and not api_key:
            st.warning("请先输入 API Key")
        return

    client = OpenAI(api_key=api_key, base_url=BASE_URL)
    agent = get_agent(api_key)

    # 用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 对话循环（同一 chat_message 内完成多轮工具调用）
    with st.chat_message("assistant"):
        max_rounds = 5
        for _ in range(max_rounds):
            # 流式 LLM 调用
            placeholder = st.empty()
            full_text = ""
            reasoning = ""
            chunks = []

            stream = client.chat.completions.create(
                model=MODEL,
                messages=st.session_state.messages,
                tools=TOOLS,
                temperature=0.3,
                stream=True,
            )

            for chunk in stream:
                chunks.append(chunk)
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        full_text += delta.content
                        placeholder.markdown(full_text + "▌")
                    if getattr(delta, "reasoning_content", None):
                        reasoning += delta.reasoning_content
                time.sleep(0.03)

            placeholder.markdown(full_text if full_text else " ")
            tool_calls = extract_tool_calls(chunks)

            if not tool_calls:
                # 纯文本回答
                msg = {"role": "assistant", "content": full_text}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                st.session_state.messages.append(msg)
                return  # 对话结束

            # 工具调用
            assistant_msg = {
                "role": "assistant",
                "content": full_text or None,
                "tool_calls": tool_calls,
            }
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            st.session_state.messages.append(assistant_msg)

            for tc in tool_calls:
                tool_name = tc["function"]["name"]
                tool_args = json.loads(tc["function"]["arguments"])

                with st.status(f"调用: {tool_name} ...", expanded=False):
                    result = agent._execute_tool(tool_name, tool_args)
                    preview = result[:300] + "..." if len(result) > 300 else result
                    st.text(preview)

                st.session_state.messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result
                })

            # 继续下一轮（LLM 处理工具结果）


# ===== 入口 =====
if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx():
        main()
    else:
        import sys
        from streamlit.web import cli as stcli
        sys.argv = [
            "streamlit", "run",
            os.path.abspath(__file__),
            "--server.headless", "true",
            "--logger.level", "info",
        ]
        sys.exit(stcli.main())
