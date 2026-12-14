"""真实Agent图/检查点/HTTP边界验证；脚本响应不冒充真实千问质量或Token测评。"""
import asyncio
import json

import httpx
import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import Field

from agent.react_agent import ReactAgent
from agent.tools.context_budget import ModelContextBudgetMiddleware, measure_request
from services.chat_types import ContextBudgetError


class CaptureModel(BaseChatModel):
    """记录真实框架交来的输入和输出上限，只将网络推理替换为预设响应。"""
    responses: list[AIMessage]
    inputs: list = Field(default_factory=list)
    settings: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        """声明本地测试类型，避免误称真实模型或自动访问外网。"""
        return 'context-budget-offline-test'

    def bind_tools(self, tools, **kwargs):
        """保留框架下发的输出配置，真实工具节点仍由LangGraph执行。"""
        return self.bind(**kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """记录本次完整输入并返回下一响应；响应耗尽立即失败以暴露意外额外调用。"""
        position = len(self.inputs)
        self.inputs.append([message.model_copy(deep=True) for message in messages])
        self.settings.append(kwargs)
        return ChatResult(generations=[ChatGeneration(message=self.responses[position].model_copy(deep=True))])


def evidence_tool(content, calls):
    """构造真实执行、可计数的检索工具，返回指定证据而非伪造ToolMessage。"""
    @tool
    def lookup(query: str) -> str:
        """查询设备维护说明，返回带来源的原始证据。"""
        calls.append(query)
        return content
    return lookup


def action(identity='lookup-1', query='X10'):
    """产生原生工具调用，以唯一调用ID关联随后真实结果。"""
    return AIMessage(content='', tool_calls=[{'name': 'lookup', 'args': {'query': query}, 'id': identity}])


async def events(agent, **kwargs):
    """消费项目真实execute_stream，覆盖参数校验、动态提示词、工具节点及模型包装器。"""
    return [event async for event in agent.execute_stream([{'role': 'user', 'content': 'X10怎么维护？'}], **kwargs)]


def budget_rows(caplog):
    """只解析本轮预算诊断，返回程序记录的数据，不从正文猜测统计值。"""
    return [json.loads(record.getMessage().split('[model_budget] ', 1)[1])
            for record in caplog.records if '[model_budget] ' in record.getMessage()]


def test_normal_tool_flow_preserves_entire_evidence_and_adds_no_model_calls(caplog):
    """两次调用均检查；长于旧日志预览的关键尾部完整保留，多工具结果不损坏配对。"""
    calls = []
    content = json.dumps({'source': '说明书.txt', 'evidence': '维护说明' * 120 + '必要数值：4000Pa'}, ensure_ascii=False)
    model = CaptureModel(responses=[action(), AIMessage(content='按说明维护')])
    agent = ReactAgent(model=model, tools=[evidence_tool(content, calls)], system_prompt='根据证据回答')
    assert asyncio.run(events(agent))[-1] == {'type': 'answer', 'content': '按说明维护'}
    assert calls == ['X10'] and len(model.inputs) == 2
    result = next(message for message in model.inputs[1] if isinstance(message, ToolMessage))
    assert result.content == content and result.tool_call_id == 'lookup-1'
    rows = budget_rows(caplog)
    assert len(rows) == 2 and all(not row['blocked'] for row in rows)
    assert rows[0]['tool_result_count'] == 0 and rows[1]['tool_result_count'] == 1
    assert rows[1]['input_units'] > rows[0]['input_units']
    assert rows[1]['largest_tool_result_units'] > len(content.encode('utf-8'))
    assert all(settings['max_tokens'] == 4096 for settings in model.settings)
    assert all('4000Pa' not in json.dumps(row) for row in rows)


@pytest.mark.parametrize('part', ['system', 'schema', 'user'])
def test_oversized_system_schema_or_user_blocks_first_model(part, caplog):
    """系统提示、工具说明和用户消息各自超长时，不能因为只检查消息正文而漏过去。"""
    calls = []
    lookup = evidence_tool('证据', calls)
    prompt = '根据证据回答'
    if part == 'schema':
        lookup.description = '工具说明' * 10000
    if part == 'system':
        prompt += '系统规则' * 10000
    model = CaptureModel(responses=[AIMessage(content='不应调用')])
    agent = ReactAgent(model=model, tools=[lookup], system_prompt=prompt)
    async def run():
        """使超长用户输入也经过真实Agent入口，而不只单测计数函数。"""
        message = '问题' * 12000 if part == 'user' else '请查询'
        async for _ in agent.execute_stream([{'role': 'user', 'content': message}]):
            pass
    with pytest.raises(ContextBudgetError):
        asyncio.run(run())
    assert not model.inputs and not calls
    assert len(budget_rows(caplog)) == 1 and budget_rows(caplog)[0]['blocked']


def test_large_tool_result_blocks_next_model_and_is_retained_in_checkpoint():
    """首个模型/工具成功后阻止第二次请求；检查点保留整条原文，恢复不重放已执行工具。"""
    from langgraph.checkpoint.memory import InMemorySaver
    calls = []
    content = '长篇原始证据' * 5000
    saver = InMemorySaver()
    model = CaptureModel(responses=[action(), AIMessage(content='不应调用')])
    agent = ReactAgent(model=model, tools=[evidence_tool(content, calls)], system_prompt='查询证据', checkpointer=saver)
    async def run():
        """超限后检查真实图状态，再用相同配置恢复，仍须拦截而非重复执行业务。"""
        for resume in (False, True):
            with pytest.raises(ContextBudgetError):
                await events(agent, execution_id='oversized-tool', resume=resume)
        snapshot = await agent.agent.aget_state({'configurable': {'thread_id': 'oversized-tool'}})
        result = next(message for message in snapshot.values['messages'] if isinstance(message, ToolMessage))
        assert result.content == content and result.tool_call_id == 'lookup-1'
        assert snapshot.next
    asyncio.run(run())
    assert len(model.inputs) == 1 and calls == ['X10']


def test_multi_tool_batch_is_never_partially_trimmed():
    """正常多工具调用时所有原生调用ID都有完整结果，没有预算代码删掉其中一半。"""
    calls = []
    request = AIMessage(content='', tool_calls=action('a').tool_calls + action('b', 'Y20').tool_calls)
    model = CaptureModel(responses=[request, AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[evidence_tool('完整证据', calls)], system_prompt='查询证据')
    asyncio.run(events(agent))
    assert sorted(calls) == ['X10', 'Y20']
    assert {row.tool_call_id for row in model.inputs[1] if isinstance(row, ToolMessage)} == {'a', 'b'}


def test_argument_correction_request_is_also_checked(caplog):
    """非法参数的一次纠正仍经过同一预算入口，正常纠正保留原有三次模型调用。"""
    calls = []
    bad = AIMessage(content='', invalid_tool_calls=[{'name': 'lookup', 'args': '{broken', 'id': 'bad', 'error': 'JSON'}])
    model = CaptureModel(responses=[bad, action(), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[evidence_tool('证据', calls)], system_prompt='查询证据')
    asyncio.run(events(agent))
    assert len(model.inputs) == len(budget_rows(caplog)) == 3 and calls == ['X10']


def test_exact_boundary_output_reserve_and_existing_smaller_limit():
    """边界相等允许，少1单位阻止；上游更小输出限制不被4096默认值放宽。"""
    request = ModelRequest(model=CaptureModel(responses=[]), messages=[HumanMessage(content='你好')],
                           system_message=SystemMessage(content='系统规则'), tools=[], model_settings={'max_completion_tokens': 64})
    input_units = measure_request(request, {'max_tokens': 64})['input_units']
    exact = input_units + 64 + 32
    assert ModelContextBudgetMiddleware(exact, 128, 32)._prepare(request).model_settings == {'max_tokens': 64}
    with pytest.raises(ContextBudgetError):
        ModelContextBudgetMiddleware(exact - 1, 128, 32)._prepare(request)
    assert request.model_settings == {'max_completion_tokens': 64}


@pytest.mark.parametrize('options', [{'budget_units': 0}, {'output_tokens': True}, {'safety_units': -1},
                                     {'budget_units': 1000, 'output_tokens': 900, 'safety_units': 100}])
def test_invalid_budget_configuration_fails_at_startup(options):
    """无效配置在装配阶段报错，不带着负数或布尔预算启动后端。"""
    with pytest.raises(ValueError):
        ModelContextBudgetMiddleware(**options)


def test_non_text_input_is_not_counted_as_ordinary_characters():
    """图片URL长度不代表图片Token，未适配模态明确拒绝，而非给出虚假的预算通过。"""
    request = ModelRequest(model=CaptureModel(responses=[]), tools=[], messages=[HumanMessage(content=[
        {'type': 'text', 'text': '这是什么？'}, {'type': 'image_url', 'image_url': {'url': 'https://example.com/a.png'}}])])
    with pytest.raises(ContextBudgetError, match='文本'):
        ModelContextBudgetMiddleware()._prepare(request)


def test_dynamic_report_prompt_is_measured_after_switch(monkeypatch, caplog):
    """工具切换后的报告提示也计入预算；不是只计算create_agent创建时的旧提示。"""
    from agent.tools import middleware
    original = middleware.compose_agent_prompt
    def compose(override, report=False):
        """仅放大报告分支，正常初次提示仍可调用，以定位包装器先后顺序。"""
        return '报告规则' * 10000 if report else original(override)
    monkeypatch.setattr(middleware, 'compose_agent_prompt', compose)
    @tool
    def fill_context_for_report() -> str:
        """设置报告场景，实际由已有monitor_tool更新请求上下文。"""
        return '报告资料'
    model = CaptureModel(responses=[AIMessage(content='', tool_calls=[{
        'name': 'fill_context_for_report', 'args': {}, 'id': 'report'}]), AIMessage(content='不应调用')])
    agent = ReactAgent(model=model, tools=[fill_context_for_report], system_prompt='生成报告')
    with pytest.raises(ContextBudgetError):
        asyncio.run(events(agent))
    rows = budget_rows(caplog)
    assert len(model.inputs) == 1 and len(rows) == 2
    assert not rows[0]['blocked'] and rows[1]['blocked'] and rows[1]['system_units'] > 100000


def test_real_chat_sdk_receives_output_cap_and_blocked_request_sends_no_http():
    """真实ChatOpenAI序列化到HTTP：输出上限确实下发；超限不抵达HTTP，更不重试它。"""
    sent = []
    def respond(request):
        """记录SDK最终发送的JSON并返回受控聊天响应，不使用真实Key或外网。"""
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={'id': 'offline-budget', 'object': 'chat.completion', 'created': 0,
            'model': 'offline-test', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '完成'}, 'finish_reason': 'stop'}]})
    async def run():
        """分别走有工具/无工具绑定；二者都要保留model_settings中的输出上限。"""
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for tools in ([], [evidence_tool('证据', [])]):
                model = ChatOpenAI(model='offline-test', api_key='offline-test-key', base_url='https://offline.test/v1',
                                   http_async_client=client, max_retries=0, max_tokens=256)
                agent = ReactAgent(model=model, tools=tools, system_prompt='回答',
                                   context_budget={'budget_units': 32768, 'output_tokens': 512, 'safety_units': 128})
                await events(agent)
                blocked = ReactAgent(model=model, tools=tools, system_prompt='规则' * 30000)
                with pytest.raises(ContextBudgetError):
                    await events(blocked)
    asyncio.run(run())
    assert len(sent) == 2
    assert all(body.get('max_completion_tokens', body.get('max_tokens')) == 256 for body in sent)


def test_sql_failure_cleanup_and_sse_are_explicit(tmp_path):
    """超长工具结果导致SSE明确报预算错误；SQL不保存假答案，两层租约释放，检查点原文保留。"""
    from api.chat import stream_response
    from db.memory_repository import MemoryRepository
    from memory.checkpointer import SqlCheckpointSaver
    from memory.session_lease import SessionLeaseStore
    from services.chat_service import ChatService
    repository = MemoryRepository('sqlite:///' + (tmp_path / 'budget.db').as_posix())
    repository.initialize()
    async def run():
        """运行服务open_turn到真实SSE收尾；所有归档只使用临时SQLite。"""
        calls = []
        model = CaptureModel(responses=[action(), AIMessage(content='不应调用')])
        agent = ReactAgent(model=model, tools=[evidence_tool('原始资料' * 10000, calls)], system_prompt='查询',
                           checkpointer=SqlCheckpointSaver(repository.engine))
        leases = SessionLeaseStore()
        service = ChatService(agent, leases, repository)
        turn = await service.open_turn('budget-session', '查X10维护', 'budget-user', 'budget-request')
        response = stream_response(service, turn, 'budget-user')
        payloads = [chunk async for chunk in response.body_iterator]
        items = [json.loads(chunk[6:]) for chunk in payloads if chunk != 'data: [DONE]\n\n']
        assert [item['type'] for item in items] == ['action', 'error']
        assert items[-1]['code'] == 'context_budget_exceeded' and items[-1]['resumable'] is False
        assert '缩小问题范围' in items[-1]['content'] and payloads[-1] == 'data: [DONE]\n\n'
        assert repository.request(turn.scope, 'budget-user', 'budget-request')['status'] == 'failed'
        assert len(model.inputs) == 1 and calls == ['X10']
        assert leases.claim(turn.scope, 'next-owner', 120)
        assert repository.claim(turn.scope, 'budget-user', 'budget-session', 'next-owner', 120)
        repository.release(turn.scope, 'next-owner')
        leases.release(turn.scope, 'next-owner')
        snapshot = await agent.agent.aget_state({'configurable': {'thread_id': turn.turn_id}})
        assert next(row.content for row in snapshot.values['messages'] if isinstance(row, ToolMessage)) == '原始资料' * 10000
    try:
        asyncio.run(run())
    finally:
        repository.engine.dispose()


@pytest.mark.parametrize('with_call', [False, True])
def test_output_limit_never_becomes_success_or_executes_partial_call(with_call):
    """新增实际输出上限后，供应商明确报告length时既不发成功答案，也不执行附带调用。"""
    calls = []
    reply = action() if with_call else AIMessage(content='未写完的回答')
    reply.response_metadata['finish_reason'] = 'length'
    model = CaptureModel(responses=[reply])
    agent = ReactAgent(model=model, tools=[evidence_tool('证据', calls)], system_prompt='查询')
    with pytest.raises(ContextBudgetError, match='输出上限'):
        asyncio.run(events(agent))
    assert len(model.inputs) == 1 and calls == []


def test_sync_graph_uses_the_same_budget_and_output_cap():
    """项目日常走异步，保留的同步图入口也不能绕过同一预算规则。"""
    model = CaptureModel(responses=[AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[], system_prompt='直接回答')
    assert agent.agent.invoke({'messages': [{'role': 'user', 'content': '你好'}]},
                              context={'system_prompt_override': '直接回答'})['messages'][-1].content == '完成'
    assert model.settings[0]['max_tokens'] == 4096
    with pytest.raises(ContextBudgetError):
        agent.agent.invoke({'messages': [{'role': 'user', 'content': '长问题' * 30000}]},
                           context={'system_prompt_override': '直接回答'})
    assert len(model.inputs) == 1


def test_many_small_results_eventually_hit_total_request_budget(caplog):
    """每条结果单独不大，累积多次后仍会在整包预算处停住，证明不只是检查单工具长度。"""
    calls = []
    model = CaptureModel(responses=[action(f'call-{index}') for index in range(12)])
    agent = ReactAgent(model=model, tools=[evidence_tool('相关证据' * 250, calls)], system_prompt='继续查询',
                       context_budget={'budget_units': 16000, 'output_tokens': 1024, 'safety_units': 512,
                                       'compression_enabled': False})
    with pytest.raises(ContextBudgetError):
        asyncio.run(events(agent))
    rows = budget_rows(caplog)
    assert 1 < len(model.inputs) < 12
    assert len(rows) == len(model.inputs) + 1 and rows[-1]['blocked']
    assert all(not row['blocked'] for row in rows[:-1])
    assert rows[-1]['tool_result_count'] == len(calls) == len(model.inputs)
    assert all(before['input_units'] < after['input_units'] for before, after in zip(rows, rows[1:]))
