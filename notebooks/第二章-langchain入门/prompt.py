from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage

# 加载环境变量
load_dotenv()

# 1. 指令
# system_prompt = """
# # 身份
# 你是一个编程助手，请你帮助用户编写python代码。
#
# # 指令
# - 定义变量时使用snake case命名法，而不是使用camel case命名法。
# - 不要返回markdown格式说明，仅仅返回代码即可。
# """
#
# # 创建智能体
# agent = create_agent(
#     "deepseek-chat",
#     system_prompt=system_prompt
# )
#
# for token, metadata in agent.stream(
#         {"messages": [HumanMessage(content="怎么编辑string变量，记录学校名字？")]},
#         stream_mode="messages"
# ):
#     print(token.content, end="", flush=True)



# 2. 示例
# # 创建提示词
# system_prompt1 = """
# # 身份
# - 你是一个科幻作家，根据用户的要求创建一个太空之都。
#
# # 示例
# user：月球的首都是什么？
# assistant：月华城（Lunara）—— 镶嵌在月球静海环形山中的水晶穹顶都市，其核心是一座利用月球潮汐能驱动的巨型生态循环塔。
#
# user：火星的首都是什么？
# assistant：赤晶城（Aresia）—— 深嵌于火星奥林匹斯山熔岩管内的蜂巢都市，地表仅露出由火星红土烧制而成的螺旋尖塔。
# """
#
# agent = create_agent(
#     "deepseek-chat",
#     system_prompt=system_prompt1
# )
# for token, metadata in agent.stream(
#         {"messages": [HumanMessage(content="金星的首都是什么？")]},
#         stream_mode="messages"
# ):
#     print(token.content, end="", flush=True)

# 3. 结构化输出
system_prompt2 = """
# 身份
- 你是一个科幻作家，根据用户的要求创建一个太空之都。

# 指令
- 请务必以JSON格式输出，不要加任何markdown样式。

# 示例：
user: 月球的首都是什么？
assistant:
{
    "name": "月华市（Lunaria）",
    "location": "位于月球正面赤道附近的静海基地遗址之上，依托巨大的穹顶与地下网络建成",
    "vibe": "冷冽、高效、革新",
    "economy": "氦-3能源开采、量子通信枢纽、尖端生物圈农业"
}
"""

agent = create_agent(
    "deepseek-chat",
    system_prompt=system_prompt2
)

response = agent.invoke(
    {"messages": [HumanMessage(content="金星的首都是什么?")]},
)

print(response['messages'][-1].content)