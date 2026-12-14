import asyncio
import os

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from model.factory import chat_model
from utils.prompt_loader import compose_agent_prompt
from utils.observability import get_langfuse_handler
from utils.config_handler import agent_conf
from agent.tools.context_budget import ModelContextBudgetMiddleware
from agent.tools.web_search import completed_web_calls, web_search, with_web_sources
from agent.tools.agent_tools import (rag_summarize, get_user_location, get_user_id,
                                     get_current_month, fetch_external_data, fill_context_for_report)
from agent.tools.middleware import (ToolArgumentMiddleware, monitor_tool,
                                    report_prompt_switch)


class ReactAgent:
    def __init__(self, checkpointer=None, model=None, tools=None, system_prompt=None, context_budget=None, summary_model=None):
        """由 api/deps.py 首次创建：注册内置/MCP工具、中间件，并构造 Agent 图。

        可注入持久化Checkpointer与测试模型；执行线程按请求隔离，跨轮上下文仍由业务层选择。
        搜索工具在已配置TAVILY_API_KEY时注册，不要求所有部署都配置联网服务。
        工具参数在模型返回后、工具执行前统一校验；每执行最多纠正一次，次数随检查点保存。
        context_budget默认读agent.yml；summary_model可注入测试模型，默认复用本轮模型。
        接近阈值只压缩旧轨迹的请求视图，原始消息和最近完整工具批次保留。
        """
        # 内置工具（自己写的 @tool）；天气工具改由 MCP 服务提供
        builtin_tools = [rag_summarize, get_user_location, get_user_id,
                         get_current_month, fetch_external_data, fill_context_for_report]
        if os.getenv('TAVILY_API_KEY', '').strip():
            builtin_tools.append(web_search)
        mcp_tools = self._load_weather_mcp_tools() if tools is None else []
        self.checkpointer = checkpointer
        self.system_prompt_override = system_prompt
        registered_tools = tools if tools is not None else builtin_tools + mcp_tools

        self.agent = create_agent(
            model=model or chat_model,
            system_prompt=compose_agent_prompt(system_prompt),
            tools=registered_tools,
            # 模型包装器按注册顺序从外向内执行；预算放最后，才能看到已切换的真实系统提示。
            # 压缩只更新本次模型视图和少量摘要元数据，原消息及SQL原文不变。
            middleware=[ToolArgumentMiddleware(registered_tools), monitor_tool, report_prompt_switch,
                        ModelContextBudgetMiddleware(summary_model=summary_model,
                            **(agent_conf['model_context'] if context_budget is None else context_budget))],
            checkpointer=checkpointer,
        )
        # Langfuse 链路追踪（可选：未配置 key 则为 None，不启用追踪）
        self.langfuse_handler = get_langfuse_handler()

    def _load_weather_mcp_tools(self):
        """从天气 MCP 服务加载工具；服务不可用时降级为空列表，不影响其他能力"""
        url = os.getenv("WEATHER_MCP_URL", "http://127.0.0.1:8001/mcp")
        try:
            return asyncio.run(self._load_weather_mcp_tools_async(url))
        except Exception:
            return []

    async def _load_weather_mcp_tools_async(self, url: str):
        """接收天气 MCP 地址，返回服务公开的工具列表，由同步加载包装方法调用。

        使用 Streamable HTTP 异步发现工具；连接失败向外抛出，再由包装层降级为空列表。
        """
        client = MultiServerMCPClient({
            "weather": {"transport": "streamable_http", "url": url},
        })
        return await client.get_tools()

    async def execute_stream(self, messages: list[dict], user_id: str | None = None, callbacks=None,
                             execution_id=None, resume=False):
        """由 ChatService.reply_turn 调用，接收上下文消息、认证身份和可选回调。

        创建本轮 Runtime Context，执行 Agent 图并将状态更新转换成事件字典；
        图框架负责真正执行工具，本方法只提取调用请求与回答用于展示。
        stream_mode='values' 是状态事件，不是逐 Token 流；action 不表示工具已成功。
        带工具调用的消息须等参数校验钩子通过后才展示，防止把失败调用伴随的文字当成最终答案。
        恢复时尚未校验的末条工具消息保留展示机会；历史消息继续去重，校验失败仍向外抛出。

        每段输出是一个 dict：
        - {"type": "action", "content": "调用工具 xxx，参数 ..."}  # 工具调用请求展示
        - {"type": "answer", "content": "..."}                      # 最终回答，成功联网时补实际来源

        user_id：当前登录用户，通过 runtime context 传给工具（供 get_user_id 使用）。

        注意：必须走异步链路——MCP 工具仅支持异步调用，同步调用会 NotImplementedError。
        """
        # 新请求提交服务选择的上下文；恢复传None，让图运行时从同一执行线程的快照继续。
        input_dict = None if resume else {
            "messages": messages,
        }

        # runtime context：report 用于提示词切换；user_id 用于工具获取当前用户
        context = {"report": False, "web_search_calls": 0,
                   "system_prompt_override": self.system_prompt_override}
        if user_id:
            context["user_id"] = user_id

        # 第三个参数 context 是 runtime 上下文
        # 若启用了 Langfuse，则挂上 callback handler，自动追踪本次执行的完整链路
        stream_kwargs = {"stream_mode": "values", "context": context}
        handlers = list(callbacks or [])
        if self.langfuse_handler:
            handlers.append(self.langfuse_handler)
        stream_kwargs["config"] = {
            "callbacks": handlers,
            "metadata": {"langfuse_user_id": user_id or "anonymous"},
            "recursion_limit": 30,
        }
        if self.checkpointer:
            if not execution_id:
                raise ValueError("持久执行必须提供服务端生成的execution_id")
            stream_kwargs["config"]["configurable"] = {"thread_id": execution_id}
            # 每个图步骤继续前等待快照提交，减少运行状态已前进但数据库快照尚未落盘的窗口。
            stream_kwargs["durability"] = "sync"
        elif resume:
            raise ValueError("未配置持久检查点，不能恢复")

        # 恢复时values会先返回已有状态；仅展示本次新产生的事件，完成但尚未归档的答案除外。
        seen = set()
        if resume:
            snapshot = await self.agent.aget_state(stream_kwargs["config"])
            if not snapshot.values:
                raise ValueError("找不到可恢复的检查点")
            # 恢复同一轮时沿用已经保存的搜索计数，不因重连重置搜索预算。
            context['web_search_calls'] = completed_web_calls(snapshot.values.get('messages', []))
            if any(getattr(message, "name", None) == "fill_context_for_report" for message in snapshot.values.get("messages", [])):
                context["report"] = True
            # 图已经生成最终回答但服务还没归档也可恢复：返回已保存答案，不再调用回答模型。
            latest = snapshot.values.get("messages", [])[-1]
            if not snapshot.next:
                if latest.type == "ai" and not latest.tool_calls and latest.content:
                    yield {"type": "answer", "content": with_web_sources(latest.content.strip(), snapshot.values.get('messages', []))}
                    return
                raise ValueError("检查点没有待继续步骤或有效最终回答")
            # 模型输出已落盘、校验钩子尚未执行时，这条消息还没有向前端展示过。
            # 只为末条待校验调用保留机会，历史已完成调用仍进入seen，避免恢复时重播action。
            unvalidated_tool_message_id = (
                latest.id if latest.type == "ai" and (latest.tool_calls or latest.invalid_tool_calls)
                and snapshot.values.get("validated_tool_message_id") != latest.id else None
            )
            seen.update(message.id for message in snapshot.values.get("messages", [])
                        if message.id and message.id != unvalidated_tool_message_id)

        # 异步流式（MCP 工具仅支持异步调用）
        async for chunk in self.agent.astream(input_dict, **stream_kwargs):
            latest_message = chunk["messages"][-1]
            # 模型节点会先产生状态事件，after_model随后才校验；此时不能提前展示未校验调用。
            # 不加入seen，让同一AI消息在校验通过后的状态事件中正常展示一次。
            if latest_message.type == 'ai' and (latest_message.tool_calls or latest_message.invalid_tool_calls):
                if chunk.get('validated_tool_message_id') != latest_message.id:
                    continue
            if latest_message.id and latest_message.id in seen:
                continue
            if latest_message.id:
                seen.add(latest_message.id)

            # report是请求级运行上下文；恢复时根据已保存工具轨迹重建，身份始终来自JWT。
            if any(getattr(message, "name", None) == "fill_context_for_report" for message in chunk["messages"]):
                context["report"] = True

            # 1. 模型发起工具调用 → 作为「动作」输出（把 ReAct 的思考动作化）
            if latest_message.type == "ai" and latest_message.tool_calls:
                for tc in latest_message.tool_calls:
                    name = tc.get("name", "unknown")
                    args = tc.get("args", {})
                    yield {"type": "action", "content": f"调用工具 {name}，参数 {args}"}

            # 2. 最终回答（AI 消息、无工具调用、content 非空）
            elif latest_message.type == "ai" and latest_message.content:
                yield {"type": "answer", "content": with_web_sources(latest_message.content.strip(), chunk['messages'])}

    async def checkpoints(self, execution_id, limit=30):
        """服务层授权后调用，返回有限检查点摘要；不暴露序列化原始状态或允许客户端指定线程。"""
        if not self.checkpointer:
            return []
        config = {"configurable": {"thread_id": execution_id}}
        return [{"checkpoint_id": row.config["configurable"]["checkpoint_id"],
                 "next": list(row.next), "created_at": row.created_at,
                 "message_count": len(row.values.get("messages", []))}
                async for row in self.agent.aget_state_history(config, limit=limit)]


if __name__ == '__main__':
    async def _main():
        """直接运行本文件时的调试入口，以显式用户1001执行一条报告请求并打印事件。"""
        agent = ReactAgent()

        async for item in agent.execute_stream([{"role": "user", "content": "给我生成我的使用报告"}], user_id="1001"):
            print(f"[{item['type']}] {item['content']}", flush=True)

    asyncio.run(_main())
