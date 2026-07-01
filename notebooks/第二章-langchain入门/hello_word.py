import os

from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.load import dump

# 1.加载环境变量
load_dotenv()

# 2.定义工具，基础版，通过注释描述工具
@tool("get_weather")
def get_weather(location: str) -> str:
    """
    Get the weather in a given location.
    Args:
        location: city name or coordinates
    """
    return f"Current weather in {location} is sunny"


# 3.定义Agent
agent = create_agent(
    "deepseek-chat",
    tools=[get_weather]
)

# 4.调用Agent
print("正在调用大模型.........")
response = agent.invoke({
    "messages": [
        {"role": "user", "content": "杭州今天天气如何?"}
    ]
})

for message in response["messages"]:
    print(message.model_dump_json(indent=2))
