"""
Solar AI 科研助手 — AI Agent
=================================
太阳能电池 + AI 交叉领域科研助手

用法:
  python main.py

依赖: pip install pdfplumber sentence-transformers chromadb openai
环境变量: DEEPSEEK_API_KEY
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent import ResearchAgent


def main():
    print("=" * 50)
    print("Solar AI 科研助手")
    print("=" * 50)

    agent = ResearchAgent()

    print("输入问题开始，输入 exit 退出")
    print("示例:")
    print("  最近有什么关于AI辅助太阳能电池材料筛选的研究？")
    print("  库里有哪些论文？")
    print("=" * 50 + "\n")

    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("再见!")
            break

        agent.run(query)
        print()


if __name__ == "__main__":
    main()
