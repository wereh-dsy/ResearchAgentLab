
import os

from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
from langchain.tools import tool


# 1. 加载环境变量
load_dotenv()

api_key = os.getenv("STEP_API_KEY")

if not api_key:
    raise RuntimeError("STEP_API_KEY is not configured.")


# 2. 配置模型
model = ChatOpenAI(
    model="step-5",
    api_key=api_key,
    base_url="https://co.air-outer.com/v1",
)


# 3. 定义一个业务工具
@tool
def get_project_status() -> str:
    """获取 ResearchAgentLab 当前的项目环境和技术栈信息。"""

    return """
    Project: ResearchAgentLab
    Python: 3.11
    Agent Framework: Deep Agents 0.7.46
    Runtime: LangGraph 1.2.25
    Model Adapter: LangChain OpenAI
    LLM: StepFun Step 5
    API: StepThesis dedicated gateway

    Current milestone: First Agent initialization.
    """


# 4. 创建 Deep Agent
agent = create_deep_agent(
    model=model,
    tools=[get_project_status],
    system_prompt="""
    You are the ResearchAgentLab development assistant.

    You can use tools to obtain project information.
    When asked about project status, call get_project_status.
    Never pretend to have called a tool if you did not.
    Do not execute shell commands or modify files in this test.
    """
)


# 5. 执行 Agent
def main():
    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    "请调用 get_project_status 工具，"
                    "获取当前项目配置，并说明下一步应该验证什么。"
                )
            }
        ]
    })

    # 输出工具调用记录
    for message in result["messages"]:
        if getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                print(f"\n[TOOL CALL] {call['name']}")
                print(f"[ARGUMENTS] {call['args']}")

        if message.type == "tool":
            print(f"\n[TOOL RESULT] {message.content}")

    # 输出最终回答
    print("\n========== FINAL ANSWER ==========")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
