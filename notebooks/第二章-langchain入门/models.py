from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os
from langchain.agents import create_agent

# 1.加载环境变量
load_dotenv()
# 2.初始化模型
# model = init_chat_model(model="deepseek-chat")
# print(type(model))


# 阿里云百炼
# api_key = os.getenv("DASHSCOPE_API_KEY")
# base_url = os.getenv("DASHSCOPE_BASE_URL")
# model = init_chat_model(model="qwen-max", model_provider="openai", api_key=api_key, base_url=base_url)
# print(type(model))
# response = model.invoke("你是谁？")
# print(response)

# 智能体
# 1.阻塞调用
agent = create_agent("deepseek-chat")
# response = agent.invoke({"messages": [{"role": "user", "content": "你是谁？"}]})
# print(response)
# 2.流式调用
messages = agent.stream(
    {"messages": [{"role": "user", "content": "你是谁？"}]},
    stream_mode="messages"
)
print(type(messages))

for token, metadata in messages:
    if token.content:
        print(token.content, end="", flush=True)
