import os

from dotenv import load_dotenv
from openai import OpenAI
from langchain.tools import tool
from langchain.agents import create_agent

# 1.加载环境变量
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")


# 2.定义工具，基础版，通过注释描述工具
def get_weather(location: str) -> str:
    """
    Get the weather in a given location.
    Args:
        location: city name or coordinates
    """
    return f"Current weather in {location} is sunny"


# 创建 OpenAI 客户端
client = OpenAI(
    "deepseek-chat",
    base_url="https://api.deepseek.com"
)
