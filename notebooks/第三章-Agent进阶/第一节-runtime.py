from datetime import datetime
from typing import NotRequired

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain_core.messages import ToolMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolRuntime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
import os

# 加载环境变量
load_dotenv()

############################# State短期记忆 ##################################
# # 1.自定义state结构
# class CustomState(AgentState):
#     """Agent的任务状态"""
#     model_call_count: NotRequired[int]  # 模型调用次数
#     session_start: NotRequired[str]  # 会话开始时间
#
#
# # 修改state则是通过返回一个update格式的Command指令
# @tool
# def my_tool(runtime: ToolRuntime):
#     """A tool that demonstrates basic runtime usage"""
#     return Command(update={
#         "model_call_count": 1,
#         "messages": [ToolMessage("Success!", tool_call_id=runtime.tool_call_id)]
#     })
#
#
# @tool
# def update_state(runtime: ToolRuntime):
#     """A tool that update agent state"""
#     # 1.获取state中的历史消息
#     messages = runtime.state['messages']
#     # 2.消息数量
#     message_count = len(messages)
#     # 3.组织结果
#     command = {
#         "model_call_count": runtime.state.get("model_call_count", 0) + 1,
#         "messages": [ToolMessage("Successfully updated agent state", tool_call_id=runtime.tool_call_id)]
#     }
#     if message_count <= 2:
#         command['session_start'] = datetime.now()
#     return Command(update=command)
#
#
# agent = create_agent(
#     "deepseek-chat",
#     tools=[update_state],
#     state_schema=CustomState,  # 告诉Agent使用我们自定义的state
#     checkpointer=InMemorySaver(),
#     system_prompt="你是一个热心的助手，你需要在每次请求时调用update_state工具以更新任务状态。"
# )
#
# config = {"configurable": {"thread_id": "1"}}
# response = agent.invoke(
#     {"messages": [HumanMessage(content="Hi, My name is 帅哥。")]},
#     config
# )
#
# for message in response['messages']:
#     message.pretty_print()
#
# res = agent.get_state(config)
# print(res)

############################# Store长期记忆 ##################################
# # 1. 创建Store
# memory_store = InMemoryStore()
# # 2. 向Store中存储数据：
# memory_store.put(
#     ("preferences",),  # namespace是一个tuple
#     "user_001",  # key，可以是任意类型
#     {  # value，是JSON格式文档
#         "style": "business_markdown",
#         "language": "zh-CN"
#     }
# )
# memory_store.put(("preferences",), "user_002", {
#     "style": "trump",
#     "language": "en-US"
# })
# # 3.读取store中的数据
# # 3.1 基于get获取数据，在指定namespace下根据key查找
# user_preferences = memory_store.get(("preferences",), "user_001")
# print(f"用户信息: {user_preferences.value if user_preferences else 'Not found'}")
#
# # 3.2基于search， search : 在指定namespace下对value做语义搜索或者过滤
# search_results = memory_store.search(
#     ("preferences",),
#     filter={"language": "en-US"},
#     limit=5
# )
# print(f"搜索结果数量: {len(search_results)}")
# print(search_results)

############################# 基于向量的store ###########################
from langgraph_cli.schemas import IndexConfig
from langchain_community.embeddings import DashScopeEmbeddings
#
# # 1.初始化向量模型
# embedding_model = DashScopeEmbeddings(
#     model="text-embedding-v4", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
# )
# # 2.初始化store
# embedding_memory_store = InMemoryStore(
#     index=IndexConfig(
#         embed=embedding_model,  # 向量模型
#         dims=1024  # 向量维度
#     )
# )
#
# # ==================== 2.初始化一些数据 ====================
# embedding_memory_store.put(("users",), "user_001", {
#     "id": "user_001",
#     "name": "张三",
#     "department": "技术部",
#     "clearance_level": 3
# })
#
# embedding_memory_store.put(("users",), "user_002", {
#     "id": "user_002",
#     "name": "李四",
#     "department": "市场部",
#     "clearance_level": 1
# })
#
# # ==================== 3.读取 ====================
#
# # 3.1.基于get查询
# user_data = embedding_memory_store.get(("users",), "user_001")
# print(f"用户信息: {user_data.value if user_data else 'Not found'}")
#
# # 3.2.基于search搜索数据
# search_results = embedding_memory_store.search(
#     ("users",),
#     query="001",  # 基于字段语义检索
#     limit=5
# )
# print(f"搜索结果数量: {len(search_results)}")
# print(search_results)
#
#
# # 3.3.在tool中访问store
# @tool
# def get_user_info(user_id: str, runtime: ToolRuntime) -> str:
#     """获取用户信息"""
#     if runtime.store is None:
#         return "Store is not available!"
#     # 通过runtime获取store，读取其中的数据
#     user_info = runtime.store.get(("users",), user_id)
#     if user_info is None:
#         return "没有找到用户"
#     return f"用户信息: {user_info.value}"
#
#
# # 3.4agent添加store
# agent = create_agent(
#     model="deepseek-chat",
#     tools=[get_user_info],
#     store=embedding_memory_store
# )
#
# response = agent.invoke({"messages": [HumanMessage("帮我查询user_001的信息")]})
# for message in response["messages"]:
#     message.pretty_print()

# ====================== 3. Context（运行上下文）=========================

# 3  定义Context Schema
# 3.1 首先，我们需要约定Context的数据结构，有两种方式：
# - 方式一：使用@dataclass来定义
from dataclasses import dataclass


@dataclass
class UserContext:
    """Agent运行时上下文"""
    user_id: str = ""


# - 方式二：继承TypedDict
from typing_extensions import TypedDict


class UserContext2(TypedDict):
    """运行时上下文类型"""
    user_id: str


# 3.2 在Tool中使用Context
@tool
def get_users(runtime: ToolRuntime[UserContext]):
    """查询所有用户信息"""
    # 获取store
    store = runtime.store
    if store is None:
        return "Store not available"
    # 获取当前用户信息
    user_id = runtime.context.user_id
    if user_id is None:
        return "当前用户未登录，无法查看"

    user = store.get(("users",), user_id)
    if user is None:
        return "当前用户未登录，无法查看"

    # 校验权限，至少是3级权限
    user_info = dict(user.value)
    if user_info['clearance_level'] < 3:
        return "权限不足！"
    # 查询用户
    results = runtime.store.search(("users",))
    if results is None or len(results) == 0:
        return "未查询到用户"
    users = [item.value for item in results]
    return users


@tool
def get_user_preferences(runtime: ToolRuntime[UserContext]):
    """查询当前用户的偏好，根据偏好输出结果"""
    # 获取当前用户id
    user_id = runtime.context.user_id
    # 获取用户偏好
    user_preference = runtime.store.get(("preferences",), user_id)
    if user_preference is None:
        return "未查找到用户偏好信息"

    return user_preference.value


# 3.3 初始化model和store并设置数据
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v4", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
)
embedding_memory_store = InMemoryStore(
    index=IndexConfig(
        embed=embedding_model,  # 向量模型
        dims=1024  # 向量维度
    )
)
embedding_memory_store.put(("users",), "user_001", {
    "id": "user_001",
    "name": "张三",
    "department": "技术部",
    "clearance_level": 3
})

embedding_memory_store.put(("users",), "user_002", {
    "id": "user_002",
    "name": "李四",
    "department": "市场部",
    "clearance_level": 1
})

embedding_memory_store.put(
    ("preferences",),  # namespace是一个tuple
    "user_001",  # key，可以是任意类型
    {  # value，是JSON格式文档
        "style": "business_markdown",
        "language": "zh-CN"
    }
)
embedding_memory_store.put(("preferences",), "user_002", {
    "style": "trump",
    "language": "en-US"
})

# 3.4 创建Agent时指定context_schema
agent = create_agent(
    model="deepseek-chat",
    tools=[get_users, get_user_preferences],
    store=embedding_memory_store,
    context_schema=UserContext,  # 指定Context类型
    system_prompt="""
    # indentify
    你是一个热心的助手，你可以调用工具获取用户信息，用户偏好。
    # instruction
    请务必按照用户偏好风格展示结果。
    """
)

# 调用时通过Context传递用户信息
response = agent.invoke(
    {"messages": [HumanMessage("Hello, 帮我查询所有用户信息")]},
    context=UserContext(user_id="user_001")
)

for message in response['messages']:
    message.pretty_print()
