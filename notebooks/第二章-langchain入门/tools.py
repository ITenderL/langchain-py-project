from typing import Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from  langchain_tavily import TavilySearch

# 加载环境变量
load_dotenv()

# 定义工具，基础版，通过注释描述工具
# 1.注解的形式
# @tool("square_root", description="计算给定数字的平方根")
# def square_root1(number: float) -> float:
#     """
#     计算给定数字的平方根
#     Args:
#         number: 需要计算平方根的数字
#     """
#     return float(number ** 0.5)
#
#
# # 2.函数名称+文档描述
# @tool
# def square_root2(number: float) -> float:
#     """
#     计算给定数字的平方根
#     Args:
#         number: 需要计算平方根的数字
#     """
#     return float(number ** 0.5)
#
#
# # 定义一个查询天气的tool
# # 例如一个查询天气的tool
# class WeatherInput(BaseModel):
#     """查询天气的输入参数."""
#     location: str = Field(description="City name or coordinates")
#     units: Literal["celsius", "fahrenheit"] = Field(
#         default="celsius",
#         description="Temperature unit preference"
#     )
#     include_forecast: bool = Field(
#         default=False,
#         description="Include 5-day forecast"
#     )
#
#
# @tool(args_schema=WeatherInput)
# def get_weather(location: str, units: str = "celsius", include_forecast: bool = False) -> str:
#     """Get current weather and optional forecast."""
#     temp = 22 if units == "celsius" else 72
#     result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
#     if include_forecast:
#         result += "\nNext 5 days: Sunny"
#     return result
#
#
# # 测试工具的使用
# agent = create_agent(
#     model="deepseek-chat",
#     tools=[get_weather, square_root2]
# )
#
# for token, metadata in agent.stream(
#         {"messages": [HumanMessage("南京接下来几天的天气如何？")]},
#         stream_mode="messages"
# ):
#     print(token.content, end="", flush=True)
#
# resp = agent.invoke({"messages": [HumanMessage("467和529的平方根是多少？")]})
#
# for message in resp["messages"]:
#     print(message.pretty_print())

# 预定义tool

# 初始化工具，并设置参数，具体参数设置参考官网
search_tool = TavilySearch(
    max_results=5,
    topic="general",
    # include_answer=False,
    # include_raw_content=False,
    # include_images=False,
    # include_image_descriptions=False,
    # search_depth="basic",
    # time_range="day",
    # include_domains=None,
    # exclude_domains=None
)
# print(search_tool.invoke("蒸棒是什么梗？"))

# 优化
# 使用tavily作为web搜索工具
tavily = TavilySearch(
    max_results=5,
    topic="general"
)

@tool
def web_search(query: str):
    """Search the web for information"""
    return tavily.invoke(query)





# Agent回答内容引用的网页信息
class Reference(BaseModel):
    title: str = Field(description="The title of the web page cited in the answer")
    url: str = Field(description="The url of the web page cited in the answer")


# Agent的回答内容
class AnswerInfo(BaseModel):
    answer: str = Field(description="The final answer for user")
    reference: list[Reference] = Field(description="The web pages cited in the answer")


# 创建智能体，使用预定义工具tavily
agent = create_agent(
    model="deepseek-chat",
    tools=[web_search],
    system_prompt="你是一个智能助手，你使用工具来解决用户问题。",
    response_format=AnswerInfo
)

# response = agent.invoke(
#     {"messages": [HumanMessage("蒸蚌是什么梗？")]}
# )
# for message in response["messages"]:
#     print(message.pretty_print())

# 调用agent
response = agent.invoke(
    {"messages": [HumanMessage(content="蒸蚌是什么梗？")]},
)

# 获取结构化输出
# print(response['structured_response'])
print("Response keys:", response.keys())
print("Full response:", response)
print("\n--- Structured Response ---")
if 'structured_response' in response:
    print(response['structured_response'])
else:
    # 尝试其他可能的键
    if 'structured_outputs' in response:
        print(response['structured_outputs'])
    elif hasattr(response, 'structured_response'):
        print(response.structured_response)
    else:
        print("无法找到结构化响应，请检查上述输出")


