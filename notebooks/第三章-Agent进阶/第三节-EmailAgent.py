"""
Email Friend包含以下核心功能：
- 邮箱认证授权
- 读写邮件
- 邮件操作的人工确认
- 多会话管理
- 基于sse的异步通信

当然，这里的邮箱认证授权、读写操作都是基于Tool模拟的，并非真实操作。目的是通过案例让大家掌握与LangChain的Agent开发相关技能。

通过这个案例希望大家掌握以下技能：
- LangChain中Runtime的使用
- LangChain的中间件使用
  - 利用中间件实现动态提示词
  - 利用中间件实现动态工具选择
- LangChain中agent的异步调用

1.3 实现思路分析
之前说过，定义Agent的关键有三部分：
- 模型
- 工具
- 记忆

这个案例不包含多模态内容，我们可以直接使用文本模型。

工具需要定义3个：
- 邮箱鉴权工具
- 查看邮件工具
- 发送邮件工具

记忆，这里我们只需要短期记忆，也就是state，但不能仅仅是message信息，还应该包含用户的鉴权状态。所以我们应该自定义state，包含两个信息：
- messages：会话历史
- authenticated：鉴权状态

另外，为了保证Agent在完成用户鉴权之前不做邮箱等其它操作，我们需要两个不同的系统提示词
- 鉴权提示词：authenticated为False时使用，告知AI核心工作是完成鉴权，否则不能做其它事情
- 邮箱助手提示词：authenticated为True时使用，告知AI核心工作是操作邮箱
然后，我们需要通过中间件实现动态提示词。

与之类似，虽然工具有3个，但为了减少发送给AI的参数信息，我们也分为两种情况：
- 当authenticated为False时：仅提供邮箱鉴权工具
- 当authenticated为True时：仅提供查看邮件、发送邮件工具
"""
from typing import Callable, Any

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, wrap_model_call, ModelResponse, ModelRequest, \
    HumanInTheLoopMiddleware
from langchain.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool, ToolRuntime
from langchain.agents import AgentState
from dotenv import load_dotenv
from langgraph.types import Command

# 加载环境变量
load_dotenv()

# 1.state信息，记录用户是否授权邮箱操作
class AuthenticatedState(AgentState):
    authenticated: bool



# 2.定义工具

# authenticate : 用来模拟用户邮箱鉴权

@tool
def authenticate(email: str, password: str, runtime: ToolRuntime) -> Command:
    """
    Authenticate the user with the given email and password
    :param email:
    :param password:
    :param runtime:
    :return:
    """
    # 定义变量，记录校验结果
    authenticated = False
    message = "Authentication failed"

    # 校验邮箱和密码
    if email == "huge@itcast.cn" and password == "123":
        authenticated = True
        message = "Successfully authenticated"
        # 返回校验结果
    return Command(
        update={
            "authenticated": authenticated,
            "messages": [
                ToolMessage(message, tool_call_id=runtime.tool_call_id)
            ],
        }
    )

# check_inbox : 模拟收取邮件
def check_inbox() -> str:
    """
    Read an email from the given address.
    :return:
    """
 # 模拟收件箱邮件
    return [
        {
            "subject": "周末见个面？",
            "content": """
                嗨 虎哥，
                我下周会去城里，不知道我们有没有机会一起喝杯咖啡？

                祝好，简
            """,
            "from": "jane@itcast.cn",
            "status": "unread"
        },
        {
            "subject": "周五会议",
            "content": """
                嗨 虎哥，
                非常抱歉，我周五的会议无法准时参加了，能不能重新安排个时间？

                祝好，小李
            """,
            "from": "lixiaolong@itcast.cn",
            "status": "checked"
        }
    ]


# send_email : 模拟发送邮件
@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an response email"""
    return f"邮件已发送至 {to} , 主题： {subject} , 内容： {body}"

# 3.定义中间件

# 为了减少调用模型时传递的参数，我们通过自定义中间件实现动态工具：
# - 在用户邮箱授权之前，只能看到authenticate工具
# - 在用户邮箱授权之后，只能看到send_email和check_inbox工具

@wrap_model_call
def dynamic_tool_selection(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Allow read inbox and send email tools only if user provides correct email and password"""

    # 读取授权状态
    authenticated = request.state.get("authenticated", False)
    if authenticated:
        # 如果已授权，则返回所有工具
        tools = [check_inbox, send_email]
    else:
        # 如果未授权，则返回授权工具
        tools = [authenticate]
    # 重写工具
    request.override(tools=tools)
    return handler(request)


# 4 动态提示词中间件
# 由于业务分为两个阶段，所以每个阶段的提示词也不一样：
# - 鉴权阶段：告知AI的核心工作是鉴权
# - 工作阶段：告知AI的核心工作是处理邮件

from langchain.agents.middleware import dynamic_prompt

# 授权前，要求鉴定用户权限的系统提示词
unauthenticated_prompt = """You are a helpful email assistant.
    For system security protocols, you must authenticate user before any other interaction.
    """

# 授权后，邮件处理的系统提示词
authenticated_prompt = "You are a helpful assistant that can check the inbox and send emails."

@dynamic_prompt
def dynamic_prompt(request: ModelRequest) -> str:
    """Dynamically select prompt based on state"""
    authenticated = request.state.get("authenticated", False)
    if authenticated:
        return authenticated_prompt
    else:
        return unauthenticated_prompt

# 5.创建Agent

# 初始化checkpointer
checkpointer = InMemorySaver()

agent = create_agent(
    "deepseek-chat",
    tools=[authenticate, check_inbox, send_email],
    state_schema=AuthenticatedState,
    checkpointer=checkpointer,
    middleware=[
        dynamic_tool_selection,
        dynamic_prompt,
        HumanInTheLoopMiddleware(
            interrupt_on={
                "authenticate": False,
                "check_inbox": False,
                "send_email": True,
            }
        )
    ],
)

config = {"configurable" : {"thread_id": "2"}}

# response = agent.stream(
#     {"messages": [HumanMessage("帮我查看下邮件。")]},
#     config = config,
#     stream_mode= ["messages", "updates"],
#     version="v2"
# )
#
# for chunk in response:
#     print(f"---------------------{chunk["type"]}-----------------------")
#     print(chunk["data"])


# 用户授权
response = agent.stream(
    {"messages": [HumanMessage("huge@itcast.cn/123")]},
    config = config,
    stream_mode= ["messages", "updates"],
    version="v2"
)

def print_chunk(chunk: dict[str, Any]):
    type = chunk["type"]
    data = chunk["data"]
    if type == "messages":
        token, metadata = data
        if isinstance(token, AIMessage) and token.content:
            print(token.content, end="", flush=True)
    elif type == "updates":
        print("")
        print("=================updates=====================")
        print(data)

for chunk in response:
    print_chunk(chunk)

# 用户授权
response = agent.stream(
    {"messages": [HumanMessage("帮我回复Jane，告诉她很期待她能来，问问具体时间")]},
    config = config,
    stream_mode= ["messages", "updates"],
    version="v2"
)

# for chunk in response:
#     print_chunk(chunk)

# 在HITL存在时，stream采用的模式比较特殊，需要同时包含两种模式：
# - messages : 以token方式返回AI生成的内容
# - updates : 返回Agent调用时的每个步骤的完整信息，比如当出现interrupt时，完整展示interrupt信息
# 同时，当我们使用的LangGraph版本大于1.1时，我们还可以设定stream的version为v2，这样返回的结果格式会以dict返回，
# 而不是tuple，会更好处理。

# config = {"configurable" : {"thread_id": "2"}}
#
# response = agent.stream(
#     {"messages": [HumanMessage("帮我查看下邮件。")]},
#     config = config,
#     stream_mode= ["messages", "updates"],
#     version="v2"
# )

# for chunk in response:
#     print(f"---------------------{chunk["type"]}-----------------------")
#     print(chunk["data"])


# 用户授权
# response = agent.stream(
#     {"messages": [HumanMessage("huge@itcast.cn/123")]},
#     config = config,
#     stream_mode= ["messages", "updates"],
#     version="v2"
# )
#
# def print_chunk(chunk: dict[str, Any]):
#     type = chunk["type"]
#     data = chunk["data"]
#     if type == "messages":
#         token, metadata = data
#         if isinstance(token, AIMessage) and token.content:
#             print(token.content, end="", flush=True)
#     elif type == "updates":
#         print("")
#         print("=================updates=====================")
#         print(data)
#
# for chunk in response:
#     print_chunk(chunk)


# 用户授权  2.7.2 触发Interrupt
response = agent.stream(
    {"messages": [HumanMessage("帮我回复Jane，告诉她很期待她能来，问问具体时间")]},
    config = config,
    stream_mode= ["messages", "updates"],
    version="v2"
)

for chunk in response:
    print_chunk(chunk)


# 2.7.3 用户介入

# 用户处理interrupt，比如reject
response = agent.stream(
    Command(
        resume={
            "decisions": [
                {
                    "type": "reject",
                    # 告知AI拒绝的原因
                    "message": "语气太书面了，这不是工作邮件，Jane是我的好朋友，回复自然一点。"
                }
            ]
        }
    ),
    config = config,
    stream_mode= ["messages", "updates"],
    version="v2"
)

for chunk in response:
    print_chunk(chunk)

# 2.8.2 state获取历史  如果要同时获取到历史消息、interrupt等信息，必须通过AgentState：
agent.get_state(config)


def get_messages(thread_id: str) -> dict:
    """获取会话历史，如果存在中断则返回中断信息"""

    config = {"configurable": {"thread_id": thread_id}}
    state = agent.get_state(config)
    if state is None or not state.values:
        return {"messages": []}

    messages = state.values.get("messages", [])

    # 转换消息格式
    result = []
    for msg in messages:
        if not msg.content:
            continue
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})

    response = {"messages": result}

    # 检查是否存在中断
    interrupts = None
    if hasattr(state, 'interrupts') and state.interrupts:
        interrupts = state.interrupts
    elif hasattr(state, 'tasks') and state.tasks:
        for task in state.tasks:
            if hasattr(task, 'interrupts') and task.interrupts:
                interrupts = task.interrupts
                break

    if interrupts:
        response["has_interrupt"] = True
        response["interrupt"] = {
            "reason": "需要人工确认",
            "details": _serialize(interrupts)
        }

    return response

def _serialize(obj):
    """递归转换对象为可 JSON 序列化的格式"""
    if hasattr(obj, 'value'):
        return _serialize(obj.value)
    elif hasattr(obj, 'model_dump'):
        return obj.model_dump()
    elif isinstance(obj, (list, tuple)):
        return [_serialize(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    return obj
