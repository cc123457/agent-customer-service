"""真实Agent图执行搜索、硬次数限制与来源附加；模型及HTTP替身不冒充真实质量评测。"""

import asyncio
import json
from unittest.mock import Mock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from agent.react_agent import ReactAgent
from agent.tools import web_search as search_module
from memory.answer_policy import MEMORY_ANSWER_POLICY


class CaptureModel(BaseChatModel):
    """记录真实框架交给模型的消息与提示，按预置动作驱动真实工具节点。"""

    responses: list[AIMessage]
    position: int = 0
    received: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        """向LangChain标明测试模型，不使用真实模型名称伪装联网生成效果。"""
        return "controlled-web-search-test"

    def bind_tools(self, tools, **kwargs):
        """接受框架注册工具；执行仍由真实图和工具节点负责。"""
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """记录输入，按序给动作或答案；耗尽时抛错以制造可恢复的生成失败。"""
        self.received.append(list(messages))
        if self.position >= len(self.responses):
            raise RuntimeError("controlled model interrupted")
        response = self.responses[self.position]
        self.position += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


def action(number):
    """产生不同公开查询动作，避免把次数限制与相同请求去重混为一谈。"""
    return AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": f"公开维护说明第{number}项"}, "id": f"search-{number}"}])


def fake_search(monkeypatch):
    """只替换外部搜索响应，其余真实图、中间件和最终来源整理均执行生产逻辑。"""
    calls = []

    async def respond(query):
        """记录一次实际到达搜索函数的查询，返回固定公开来源。"""
        calls.append(query)
        return search_module.search_message("ok", "联网摘要", results=[{
            "title": "官方维护", "url": "https://support.example.com/manual", "content": "请按说明书维护。"}])

    monkeypatch.setattr(search_module, "search_public_web", respond)
    return calls


def test_real_graph_limits_calls_and_keeps_custom_memory_prompt(monkeypatch):
    """第三次搜索动作被中间件拦住；模型漏来源时最终输出仍包含实际链接及联网标识。"""
    calls = fake_search(monkeypatch)
    model = CaptureModel(responses=[action(1), action(2), action(3), AIMessage(content="请按说明维护。")])
    agent = ReactAgent(model=model, tools=[search_module.web_search], system_prompt="自定义测试提示")

    async def run():
        """从用户输入到最终事件真实走图，不连接天气或模型服务。"""
        return [row async for row in agent.execute_stream([{"role": "user", "content": "请联网查公开维护说明"}], "1001")]

    events = asyncio.run(run())
    assert len(calls) == 2
    tool_messages = [row for row in model.received[-1] if isinstance(row, ToolMessage)]
    assert json.loads(tool_messages[-1].content)["status"] == "limit"
    assert "联网查询结果参考" in events[-1]["content"] and "https://support.example.com/manual" in events[-1]["content"]
    assert "自定义测试提示" in model.received[0][0].content and MEMORY_ANSWER_POLICY in model.received[0][0].content


def test_checkpoint_resume_does_not_reset_search_budget_or_drop_sources(monkeypatch):
    """搜索两次后模型失败；真实检查点恢复时第三次仍被阻止，旧来源继续随最终回答展示。"""
    calls = fake_search(monkeypatch)
    saver = InMemorySaver()

    async def run():
        """在同一执行线程恢复，检查实际到达搜索函数的累计次数没有增长。"""
        first = ReactAgent(checkpointer=saver, model=CaptureModel(responses=[action(1), action(2)]),
                           tools=[search_module.web_search], system_prompt="测试")
        try:
            async for _ in first.execute_stream([{"role": "user", "content": "联网查"}], "1001", execution_id="search-budget"):
                pass
        except RuntimeError as error:
            assert "controlled model interrupted" in str(error)
        else:
            raise AssertionError("没有制造出模型中断")
        second_model = CaptureModel(responses=[action(3), AIMessage(content="依据已有资料回答。")])
        second = ReactAgent(checkpointer=saver, model=second_model, tools=[search_module.web_search], system_prompt="测试")
        output = [row async for row in second.execute_stream([], "1001", execution_id="search-budget", resume=True)]
        assert json.loads([row for row in second_model.received[-1] if isinstance(row, ToolMessage)][-1].content)["status"] == "limit"
        assert "联网查询结果参考" in output[-1]["content"]

    asyncio.run(run())
    assert len(calls) == 2


def test_search_registration_requires_key(monkeypatch):
    """普通部署无搜索密钥时不注册工具；配置密钥后才把同一个搜索实现加入工具列表。"""
    import agent.react_agent as module
    captured = []

    def create(**kwargs):
        """只记录构造注册信息，避免测试访问天气MCP或调用真实模型。"""
        captured.append(kwargs)
        return Mock()

    monkeypatch.setattr(module, "create_agent", create)
    monkeypatch.setattr(module.ReactAgent, "_load_weather_mcp_tools", lambda self: [])
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    module.ReactAgent(model=CaptureModel(responses=[]))
    assert "web_search" not in [tool.name for tool in captured[-1]["tools"]]
    monkeypatch.setenv("TAVILY_API_KEY", "test-only-key")
    module.ReactAgent(model=CaptureModel(responses=[]))
    assert "web_search" in [tool.name for tool in captured[-1]["tools"]]


def test_parallel_search_calls_share_the_same_budget(monkeypatch):
    """同一模型同时提出3个搜索，真实工具节点并行调度时仍只有2次执行搜索函数。"""
    calls = fake_search(monkeypatch)
    parallel = AIMessage(content="", tool_calls=[action(number).tool_calls[0] for number in (1, 2, 3)])
    model = CaptureModel(responses=[parallel, AIMessage(content="已有依据。")])
    agent = ReactAgent(model=model, tools=[search_module.web_search], system_prompt="测试")

    async def run():
        """完整消费图事件，确保不是只统计模型提出的action。"""
        return [row async for row in agent.execute_stream([{"role": "user", "content": "公开查询"}], "1001")]

    asyncio.run(run())
    assert len(calls) == 2
    results = [json.loads(row.content) for row in model.received[-1] if isinstance(row, ToolMessage)]
    assert sorted(row["status"] for row in results) == ["limit", "ok", "ok"]


def test_completed_checkpoint_reply_still_includes_search_sources(monkeypatch):
    """图已生成答案但需恢复取结果时，不重查搜索或模型，也能重新附上真实来源。"""
    calls = fake_search(monkeypatch)
    saver = InMemorySaver()

    async def run():
        """先完成一次真实图执行，再以空模型恢复已完成的检查点。"""
        first = ReactAgent(checkpointer=saver, model=CaptureModel(responses=[action(1), AIMessage(content="回答。")]),
                           tools=[search_module.web_search], system_prompt="测试")
        original = [row async for row in first.execute_stream([{"role": "user", "content": "查公开资料"}], "1001", execution_id="done-search")]
        model = CaptureModel(responses=[])
        second = ReactAgent(checkpointer=saver, model=model, tools=[search_module.web_search], system_prompt="测试")
        recovered = [row async for row in second.execute_stream([], "1001", execution_id="done-search", resume=True)]
        assert recovered[-1]["content"] == original[-1]["content"]
        assert model.received == [] and "联网查询结果参考" in recovered[-1]["content"]

    asyncio.run(run())
    assert len(calls) == 1


def test_report_prompt_switch_keeps_memory_and_source_rules():
    """真实调用报告切换工具后，动态提示仍包含记忆约束和联网来源规则。"""
    from agent.tools.agent_tools import fill_context_for_report
    model = CaptureModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "fill_context_for_report", "args": {}, "id": "report-mode"}]), AIMessage(content="需要本人记录。")])
    agent = ReactAgent(model=model, tools=[fill_context_for_report], system_prompt="初始测试提示")

    async def run():
        """完整执行工具与后续模型节点，核对实际送往模型的系统提示。"""
        return [row async for row in agent.execute_stream([{"role": "user", "content": "生成报告"}], "1001")]

    asyncio.run(run())
    changed = model.received[-1][0].content
    assert "报告写手" in changed and MEMORY_ANSWER_POLICY in changed
    assert "联网查询结果" in changed and "不能把网上资料当作本人使用数据" in changed
