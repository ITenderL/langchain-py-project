from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

"""1. PIIMiddleware"""

# # - PIIMiddleware
# from langchain.agents.middleware import PIIMiddleware
#
# # =================1.定义PIIMiddleware==========================
# # 也可以添加多个PII中间件来检测不同类型的敏感信息
# #- 'block' - 抛出异常
# # - 'redact' - 用 [REDACTED_{PII_TYPE}] 来替代
# # - 'mask' - 关键信息采用**掩码 (例如., ****-****-****-1234)
# # - 'hash' - 用哈希值来替换
# pii_middleware_email = PIIMiddleware(
#     "email",
#     strategy="redact", # 默认为redact,mask
#     apply_to_input=False,
#     apply_to_output=True,
# )
#
# pii_middleware_phone = PIIMiddleware(
#     "phone_number",
#     # 使用自定义正则表达式
#     detector=r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{4}",
#     strategy="block",
#     # strategy="redact",
#     apply_to_input=True
# )
#
# # ====================2.在Agent中注册PIIMiddleware================
#
# agent_with_builtin_middleware  = create_agent(
#     model="deepseek-chat",
#     middleware=[pii_middleware_email, pii_middleware_phone]
# )
#
# response = agent_with_builtin_middleware.invoke(
#     {"messages": [HumanMessage("我的邮箱是: huge@itcast.cn,我的电话是13698023405,你要记住这些信息，后续要用到。如果记住了请确认一遍。")]}
# )
#
# # 由于手机号的处理策略是block，所以运行时会抛出异常：
# for message in response["messages"]:
#     print(message.pretty_print())

""" 1.2 ModelFallbackMiddleware """
from langchain.agents.middleware import ModelFallbackMiddleware

# ModelFallbackMiddleware的作用是在模型调用失败时给出降级处理方案。可以在创建时设置多个模型，如果主模型调用失败，会自动调用备用模型。
# 1.Middleware，设置主模型和备用模型
# model_fallback_middleware = ModelFallbackMiddleware(
#     "gpt-4o-mini",  # 默认模型
#     "deepseek-chat"  #
# )
#
# # 2.创建Agent，设置Middleware
# agent_with_model_fallback = create_agent(
#     model="deepseek-chat",
#     middleware=[model_fallback_middleware]
# )
#
# # 3.测试
# response = agent_with_model_fallback.invoke({
#     "messages": [HumanMessage("你好，你是谁？")]
# })
# for m in response['messages']:
#     m.pretty_print()


"""1.3 HumanInTheLoopMiddleware - 人工审核"""
# HumanInTheLoop，简称为HITL，其作用是让人工介入到Agent执行流程中，在执行工具调用前暂停，等待人工确认。
# 通常用于Agent执行敏感操作前的确认，例如：
# - 发送邮件
# - 转账
# - 执行脚本
# - 读写文件


# 1.定义工具
@tool
def transfer_money(amount: int, to: str):
    """向指定账户转账
    :arg
    amount: 金额
    to: 收款人
    """
    return f"已向账户{to}转账{amount}元"

from langchain.agents.middleware import HumanInTheLoopMiddleware

# 2.创建人工审核中间件，设定需要人工审核的 tool，以及审核的可选操作
# 代码解读：
# - interrupt_on：就是需要人工确认的tool信息，可以设置多个
# - transfer_money：就是需要人工确认的tool名字
# - description：是人工确认时的提示信息
# - allowed_decisions：是人工确认时的可选操作，包括三种：
#   - approve：允许执行
#   - reject：拒绝执行
#   - edit：修改tool参数后执行
# human_in_loop_middleware = HumanInTheLoopMiddleware(
#     interrupt_on={
#         "transfer_money": {
#             "description": "请确认转账操作",
#             "allowed_decisions": ["approve", "reject", "edit"]
#         }
#     }
# )
#
# agent_with_hitl = create_agent(
#     model="deepseek-chat",
#     tools=[transfer_money],
#     middleware=[human_in_loop_middleware],
#     checkpointer=InMemorySaver(),
#     system_prompt="你是一个账户管理助手，你可以调用工具帮助用户转账，用户提出明确需求后，不要重复向用户确认信息。"
# )
#
# config = {"configurable": {"thread_id": "3"}}
# response = agent_with_hitl.invoke(
#     {"messages": [HumanMessage("帮我转2000元给王小明(6123008415124395223)")]},
#     config=config
# )
#
# for message in response['messages']:
#     message.pretty_print()
#
# # print(response)
#
# # 1.3.2 approve
#
# from langgraph.types import Command
#
# response = agent_with_hitl.invoke(
#     Command(
#         resume={"decisions": [{"type": "approve"}]}
#     ),
#     config=config  # Same thread ID to resume the paused conversation
# )
#
# print(response)
#
# response = agent_with_hitl.invoke(
#     Command(
#         resume={
#             "decisions": [
#                 {
#                     "type": "reject",
#                     # 用户reject的原因告知给ai
#                     "message": "用户取消转账。"
#                 }
#             ]
#         }
#     ),
#     config=config
# )
#
# print(response)
#
#
# response = agent_with_hitl.invoke(
#     Command(
#         resume={
#             "decisions": [
#                 {
#                     "type": "edit",
#                     # Edited action with tool name and args
#                     "edited_action": {
#                         # Tool name to call.
#                         # Will usually be the same as the original action.
#                         "name": "transfer_money",
#                         # Arguments to pass to the tool.
#                         "args": {"amount": 1000, "to": "王小明"},
#                     }
#                 }
#             ]
#         }
#     ),
#     config=config  # Same thread ID to resume the paused conversation
# )
#
# print(response)

"""2. 自定义中间件"""

# 根据hook的种类，中间件可以分为两类：
# - Node-style hooks：在具体某个节点执行的中间件，包含：
#   - before_agent
#   - before_model
#   - after_model
#   - after_agent
# - Wrap-style hooks：环绕model或tool调用的中间件，包括：
#   - wrap_model_call
#   - wrap_tool_call
# 为了便于开发中间件，LangChain为每一种hook都提供了装饰器，我们只有定义函数并使用装饰器标记即可快速开发中间件。

# =====================2.1 node-style装饰器==========================

from langgraph.runtime import Runtime
from langchain.agents import AgentState
from typing import NotRequired, Any
from langchain.agents.middleware import after_model


# 1.定义自定义state，记录模型调用次数
# class CustomAgentState(AgentState):
#     """扩展Agent状态，添加自定义字段"""
#     model_call_count: NotRequired[int]  # 模型调用次数
#
#
# # 2.定义中间件
# @after_model(state_schema=CustomAgentState)
# def increment_counter(state: CustomAgentState, runtime: Runtime) -> dict[str, Any]:
#     """使用装饰器的after_model钩子 - 增加调用计数"""
#     current_count = state.get("model_call_count", 0)
#     return {"model_call_count": current_count + 1}
#
# # 创建智能体，设置middleware
# agent = create_agent(
#     model="deepseek-chat",
#     middleware=[increment_counter],
#     checkpointer=InMemorySaver()
# )
# config = {"configurable": {"thread_id": "1"}}
#
# # 调用智能体，并初始化state
# response = agent.invoke({
#     "messages": [HumanMessage("Hello")],
#     "model_call_count": 0,
# }, config)
#
# print(response)

# ======================== 2.2 wrap-style装饰器 =========================
from langchain.agents.middleware import (
    wrap_model_call,
    ModelRequest,
    ModelResponse,
)
from typing import Any, Callable


@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    for attempt in range(3):
        try:
            return handler(request) # 这一步就是调用模型
        except Exception as e:
            print(f"Retry {attempt + 1}/3 after error: {e}")
            if attempt == 2:
                raise
    return None


# agent = create_agent(
#     model="deepseek-chat",
#     middleware=[retry_model]
# )
#
# config = {"configurable": {"thread_id": "1"}}
#
# # 调用智能体，并初始化state
# response = agent.invoke(
#     {"messages": [HumanMessage("Hello")]},
#     config,
# )
#
# print(response)

# ========================== 2.3 类装饰器 ==================================

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ToolCallRequest
from langgraph.types import Command


# class LoggingMiddleware(AgentMiddleware):
#
#     def wrap_model_call(
#         self,
#         request: ModelRequest,
#         handler: Callable[[ModelRequest], ModelResponse],
#     ) -> ModelCallResult:
#         try:
#             print(f"\n=======About to call model with {len(request.messages)} messages=======")
#             return handler(request)
#         except Exception as e:
#             print(f"\n=======[错误]: {str(e)}=======")
#             return AIMessage("调用模型失败，请重试~")
#
#     def wrap_tool_call(
#         self,
#         request: ToolCallRequest,
#         handler: Callable[[ToolCallRequest], ToolMessage | Command],
#     ) -> ToolMessage | Command:
#         print(f"\n=======调用工具: {request.tool_call['name']}=======")
#         print(f"\n=======参数: {request.tool_call['args']}=======")
#         try:
#             result = handler(request)
#             print("\n=======工具调用成功！=======")
#             return result
#         except Exception as e:
#             print(f"\n=======工具调用失败: {e}=======")
#             raise
#
#
# @tool
# def get_weather(location: str):
#     """查询指定城市的天气信息"""
#     return f"Current weather in {location} is sunny, 25℃."
#
#
# agent = create_agent(
#     model="deepseek-chat",
#     middleware=[LoggingMiddleware()],
#     tools=[get_weather],
# )
#
# for chunk, metadata in agent.stream(
#     {"messages": [HumanMessage("杭州今天天气如何？")]},
#     stream_mode="messages"
# ):
#     if chunk and chunk.content:
#         print(chunk.content, end="", flush=True)

# ====================== 3.1 动态修改请求参数 =======================

# 使用 @wrap_model_call 装饰器创建中间件
# 这种方式适合简单的请求修改
from langchain.agents.middleware import wrap_model_call
from collections.abc import Callable
from pydantic.dataclasses import dataclass

# 初始化不同的模型
# reasoning_model = init_chat_model(model="deepseek-reasoner")
# chat_model = init_chat_model(model="deepseek-chat")
#
#
# # 定义一个context，记录用户是否使用推理模型
# @dataclass
# class UserContext:
#     reasoning: bool = False
#
#
# @wrap_model_call
# def dynamic_model_selector(
#     request: ModelRequest,
#     handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
#     """
#     根据context中的reasoning来选择模型：
#     - True: 选择推理模型
#     - False: 选择普通对话模型
#     """
#     # 获取上下文参数
#     is_reasoning = getattr(request.runtime.context, 'reasoning', False)
#
#     # 根据消息数量选择模型
#     selected_model = reasoning_model if is_reasoning else chat_model
#     print(f"选择模型: {selected_model.model_name} (reasoning={is_reasoning})")
#
#     # 覆盖request中的model参数
#     modified_request = request.override(model=selected_model)
#     return handler(modified_request)
#
#
# # 创建智能体，设置middleware
# agent = create_agent(
#     model="deepseek-chat",
#     middleware=[dynamic_model_selector],
#     checkpointer=InMemorySaver(),
#     context_schema=UserContext
# )
# config = {"configurable": {"thread_id": "1"}}
#
# # 调用智能体，并初始化state
# response = agent.invoke(
#     {"messages": [HumanMessage("Hello")]},
#     config,
#     context=UserContext(reasoning=True) # 通过传递Context控制模型的类型
# )
#
# print(response)

# ========================== 3.2 条件跳转 =============================

from langgraph.runtime import Runtime
from typing import NotRequired, Any
from langchain.agents.middleware import AgentMiddleware, hook_config, AgentState


# 1.定义自定义state，记录模型调用次数
class CustomAgentState(AgentState):
    """扩展Agent状态，添加自定义字段"""
    model_call_count: NotRequired[int]  # 模型调用次数


# 2.定义中间件
class ModelCallLimitMiddleware(AgentMiddleware[CustomAgentState]):

    def __init__(self, max_limit: int = 10):
        super().__init__()
        self.max_limit = max_limit

    # after_model hook，模型调用次数计数
    def after_model(self, state: CustomAgentState, runtime: Runtime) -> dict[str, Any] | None:
        current_count = state.get("model_call_count", 0)
        return {"model_call_count": current_count + 1}

    # before_model hook，校验模型调用次数是否超限
    @hook_config(can_jump_to=["end"])
    def before_model(self, state: CustomAgentState, runtime: Runtime) -> dict[str, Any] | None:
        # 获取模型调用次数
        current_count = state.get("model_call_count", 0) + 1
        # 判断是否超限
        print(f"当前模型调用次数：{current_count}/{self.max_limit}")
        if current_count > self.max_limit:
            return {
                "jump_to": "end",
                "messages": AIMessage(f"模型调用次数超过最大限制：{self.max_limit}！")
            }
        return None

# 创建智能体，设置middleware
agent = create_agent(
    model="deepseek-chat",
    middleware=[ModelCallLimitMiddleware(max_limit=2)],
    checkpointer=InMemorySaver(),
    state_schema=CustomAgentState
)
config = {"configurable": {"thread_id": "1"}}

# 调用智能体，并初始化state
response = agent.invoke({
    "messages": [HumanMessage("Hello")],
    "model_call_count": 0,
}, config)

print(response)