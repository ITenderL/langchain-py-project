from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
import os
import base64
from ipywidgets import FileUpload
from IPython.display import display

# 1.加载环境变量
load_dotenv()


# 2.自定义工具
@tool("get_weather")
def get_weather(location: str) -> str:
    """
    Get the weather in a given location.
    Args:
        location: city name or coordinates
    """
    return f"Current weather in {location} is sunny"


# # 3.创建 Agent
# agent = create_agent(model="deepseek-chat", tools=[get_weather])

# # 4.调用 Agent，发送消息
# print("正在调用大模型.........")
# response = agent.invoke({
#     "messages": [
#         # {"role": "system", "content": "你是一个热心的AI助手。"},
#         # {"role": "user", "content": "你好，我是帅哥。"},
#         # {"role": "assistant", "content": "你好帅哥，很高兴认识你。"},
#         # {"role": "user", "content": "南京今天天气如何?"},
#         SystemMessage(content="你是一个热心的AI助手。"),
#         HumanMessage(content="你好，我是帅哥。"),
#         AIMessage(content="你好帅哥，很高兴认识你。"),
#         HumanMessage(content="南京今天天气如何?")
#     ]
# })
# print(response)
#
# for message in response["messages"]:
#     print(message.pretty_print())

# 多模态模型
# 在线图片
# 1. 初始化模型
model = init_chat_model(
    model="qwen3.6-plus",
    model_provider="openai",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)
# 2. 创建智能体
agent = create_agent(model=model)

# 3. 准备多模态消息
# message = {
#     "role": "user",
#     "content": [
#         {"type": "text", "text": "描述一下这张图片."},
#         {"type": "image", "url": "https://example.com/path/to/image.jpg"},
#     ]
# }

message = HumanMessage(content=[
    {"type": "text", "text": "描述一下这张图片."},
    {"type": "image", "url": "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20241022/emyrja/dog_and_girl.jpeg"},
])

# 4. 调用智能体
stream = agent.stream(
    {"messages": [message]},
    stream_mode="messages"
)

for chunk, metadata in stream:
    if chunk.content:
        print(chunk.content)

# 本地图片
# 1. 读取图片，定义一个上传组件，模拟上传图片
uploader = FileUpload(accept="*", multiple=False)
display(uploader)
print(uploader.value)

# 2. 获取图片字节，获取第一个，也是唯一一个上传的文件
uploader_file = uploader.value[0]
# 3.获取上传视图
content_mv = uploader_file["content"]
# 4.转换内存视图字节
img_bytes = content_mv.to_bytes()

# 例如，有一个用户上传的文件，是字节格式img_bytes，我们先将其进行base64编码
img_b64 = base64.b64encode(img_bytes).decode("utf-8")

# 组织多模态消息
multimodal_question = HumanMessage(content=[
    {
        "type": "image",
        "base64": img_b64,
        "mime_type": "image/jpeg",
    },
    {"type": "text", "text": "给我讲讲图片中的城市"}
])

# 调用Agent，发送消息
response = agent.invoke(
    {"messages": [multimodal_question]}
)

print(response['messages'][-1].content)