from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
import asyncio
from dotenv import load_dotenv

load_dotenv()

async def main():
    # 链接time mcp服务器
    # client = MultiServerMCPClient(
    #     {
    #         "time": {
    #             "transport": "stdio",
    #             "command": "uvx",
    #             "args": [
    #                 "mcp-server-time",
    #                 "--local-timezone=Asia/Shanghai"
    #             ]
    #         }
    #     }
    # )
    #
    #
    #
    # # 注意MultiServerMCPClient是异步的，结果都是协程对象，需要await
    # tools = await client.get_tools()
    #
    # agent = create_agent("deepseek-chat", tools)
    #
    # response = await agent.ainvoke({
    #     "messages": [HumanMessage("现在几点了？")]
    # })
    #
    # for message in response["messages"]:
    #     message.pretty_print()
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage

    # 连接自定义MCP服务
    client = MultiServerMCPClient(
        {
            "time": {
                "transport": "stdio",
                "command": "python",
                "args": ["math_mcp_server.py"]
            }
        }
    )
    # 获取工具
    tools = await client.get_tools()

    # 创建agent
    agent = create_agent(
        model="deepseek-chat",
        tools=tools,
        system_prompt="You are a helpful agent. You must use tools to answer math question."
    )

    # 调用测试
    response = await agent.ainvoke({
        "messages": [HumanMessage("467和529的平方根之和是多少?")]
    })

    for message in response["messages"]:
        message.pretty_print()


if __name__ == "__main__":
    asyncio.run(main())