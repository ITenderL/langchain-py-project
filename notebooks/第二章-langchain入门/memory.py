from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.agents.middleware import SummarizationMiddleware

# 加载环境变量
load_dotenv()

######################### 短期记忆
# agent = create_agent(
#     model="deepseek-chat",
#     checkpointer=InMemorySaver()
# )
#
# # 设定thread_id作为会话标识
# config = {"configurable": {"thread_id": "thread_1"}}
#
# # 第一次调用，告知我的ai标识
# response = agent.invoke(
#     {"messages": [HumanMessage("你好，我叫帅哥，我喜欢猪猪。")]},
#     config # 调用时添加thread_id
# )
# # print(response)
#
# response = agent.invoke(
#     {"messages": [HumanMessage("你好，我是谁，我最喜欢的动物是什么？")]},
#     config # 调用时添加thread_id
# )
# print(response)

##################### 长期记忆
# 1.初始化checkpointer
# checkpointer = SqliteSaver(sqlite3.connect("checkpoint.db", check_same_thread=False))
# # 2.自动创建表
# checkpointer.setup()
# # 3.创建agent
# agent = create_agent(
#     model="deepseek-chat",
#     checkpointer=checkpointer
# )
#
# # 设定thread_id作为会话标识
# config = {"configurable": {"thread_id": "thread_2"}}
#
# # 第一次调用，告知我的ai标识
# response = agent.invoke(
#     {"messages": [HumanMessage("你好，我叫帅哥，我喜欢猪猪。")]},
#     config # 调用时添加thread_id
# )
# # print(response)
#
# response = agent.invoke(
#     {"messages": [HumanMessage("你好，我是谁，我最喜欢的动物是什么？")]},
#     config # 调用时添加thread_id
# )
# print(response)


# 会话压缩
checkpointer = InMemorySaver()

# 初始化中间件
middleware = SummarizationMiddleware(
    model="deepseek-chat",
    trigger=("messages", 3), # 触发压缩的阈值
    keep=("messages", 1) # 保留的阈值
)

# 创建agent
agent = create_agent(
    model="deepseek-chat",
    checkpointer=checkpointer,
    middleware=[middleware]
)
config = RunnableConfig(configurable={"thread_id": "thread_3"})

# 模拟长会话历史
agent.invoke(
    {"messages": [HumanMessage(content="你好，我叫帅哥。")]},
    config # 调用时添加thread_id
)
agent.invoke(
    {"messages": [HumanMessage(content="我最喜欢的动物是猪猪。")]},
    config # 调用时添加thread_id
)
agent.invoke(
    {"messages": [HumanMessage(content="我最喜欢的运动是游泳。")]},
    config # 调用时添加thread_id
)
# 测试
response = agent.invoke({"messages": HumanMessage(content="你还记得我是谁吗？")}, config)
print(response)