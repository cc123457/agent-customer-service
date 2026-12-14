"""同轮轨迹压缩的真实图/工具/SQL恢复测试；模型替身不作为真实问答质量指标。"""
import asyncio

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import Field

from agent.react_agent import ReactAgent
from services.chat_types import ContextBudgetError
from agent.tools.context_compression import preserve_constraints


class RecordedModel(BaseChatModel):
    """只替换模型推理，记录真实图交来的完整消息，可注入接口失败或摘要延迟。"""
    responses: list[AIMessage]
    inputs: list = Field(default_factory=list)
    error_at: int | None = None
    delay: float = 0

    @property
    def _llm_type(self):
        """标记离线模型，禁止把测试结果描述为真实千问问答效果。"""
        return 'offline-context-compression'

    def bind_tools(self, tools, **kwargs):
        """保留SDK输出配置；真实工具调用继续由图节点执行。"""
        return self.bind(**kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """记录输入后返回预置文本或动作；error_at模拟模型连接错误。"""
        position = len(self.inputs)
        self.inputs.append([message.model_copy(deep=True) for message in messages])
        if position == self.error_at:
            raise ConnectionError('offline-interruption')
        return ChatResult(generations=[ChatGeneration(message=self.responses[position].model_copy(deep=True))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        """测试摘要超时使用原生异步等待，不启动外部请求或专属工作线程。"""
        if self.delay:
            await asyncio.sleep(self.delay)
        return self._generate(messages, stop, run_manager, **kwargs)


def action(number):
    """构造不同原生调用ID，确保压缩后的继续执行不是重放旧工具。"""
    return AIMessage(content='', tool_calls=[{'name': 'lookup', 'args': {'query': str(number)}, 'id': f'call-{number}'}])


def lookup_tool(calls):
    """返回足够长的原始结果，令多个小结果累积达到阈值；每次真实执行均记录参数。"""
    @tool
    def lookup(query: str) -> str:
        """检索维护资料并返回原文，摘要不能当成重新执行它的理由。"""
        calls.append(query)
        return f'来源{query}：' + '相关维护观察' * 100 + f'关键原文尾部{query}=4000Pa'
    return lookup


def configuration(**changes):
    """使用小预算在少量工具循环中触发分支，生产默认总预算仍为32768单位。"""
    return {'budget_units': 11000, 'output_tokens': 512, 'safety_units': 128,
            'compression_trigger_ratio': 0.75, 'compression_keep_messages': 2,
            'compression_timeout': 1, **changes}


async def consume(agent, **kwargs):
    """完整消费项目真实流，用户问题及两条近期历史在压缩后仍必须原样保留。"""
    return [row async for row in agent.execute_stream([
        {'role': 'user', 'content': '我用的是X10'}, {'role': 'assistant', 'content': '请描述问题'},
        {'role': 'user', 'content': 'X10怎么维护？'}], **kwargs)]


def summary_model(text='已查来源1与2，已执行lookup，关键原文尾部1和2均为4000Pa；继续核对最新来源。'):
    """预置短摘要供控制流程测试；不是用假模型证明摘要事实保留率。"""
    return RecordedModel(responses=[AIMessage(content=text) for _ in range(8)])


def test_threshold_compression_preserves_input_latest_evidence_and_all_raw_messages():
    """真实图压缩模型视图，保留原输入和最近完整批次，原State每条工具结果仍在。"""
    from langgraph.checkpoint.memory import InMemorySaver
    calls = []
    model = RecordedModel(responses=[action(1), action(2), action(3), action(4), AIMessage(content='完成')])
    summarizer = summary_model()
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='依据资料回答',
                       context_budget=configuration(), summary_model=summarizer, checkpointer=InMemorySaver())
    async def run():
        """检查模型真实收到的压缩视图，同时读取完整检查点作对照。"""
        assert (await consume(agent, execution_id='compact-normal'))[-1] == {'type': 'answer', 'content': '完成'}
        state = (await agent.agent.aget_state({'configurable': {'thread_id': 'compact-normal'}})).values
        assert len([row for row in state['messages'] if isinstance(row, ToolMessage)]) == 4
        assert state.get('agent_context_summary')
        assert state['agent_context_summary']['upto_id'] in {row.id for row in state['messages']}
        assert all('关键原文尾部' in row.content for row in state['messages'] if isinstance(row, ToolMessage))
    asyncio.run(run())
    assert calls == ['1', '2', '3', '4'] and len(model.inputs) == 5
    assert 1 <= len(summarizer.inputs) < len(model.inputs)
    latest = model.inputs[-1]
    assert [row.content for row in latest if row.type != 'system'][:3] == ['我用的是X10', '请描述问题', 'X10怎么维护？']
    assert any(row.content == '我用的是X10' for row in latest)
    assert any(row.content == '请描述问题' for row in latest)
    assert any(row.content == 'X10怎么维护？' for row in latest)
    assert any('本轮较早执行轨迹摘要' in str(row.content) for row in latest)
    last_result = next(row for row in reversed(latest) if isinstance(row, ToolMessage))
    assert last_result.tool_call_id == 'call-4' and last_result.content.endswith('关键原文尾部4=4000Pa')
    assert all('关键原文尾部1=' not in row.content for row in latest if isinstance(row, ToolMessage))


def test_short_request_uses_no_summary_model():
    """正常短检索依然两次主模型调用，摘要模型完全不调用。"""
    calls = []
    model = RecordedModel(responses=[action(1), AIMessage(content='完成')])
    summarizer = summary_model()
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='回答', summary_model=summarizer)
    asyncio.run(consume(agent))
    assert len(model.inputs) == 2 and not summarizer.inputs and calls == ['1']


@pytest.mark.parametrize('failure', ['empty', 'long', 'truncated', 'tool_call', 'connection', 'timeout', 'input_limit'])
def test_failed_summary_continues_only_if_original_request_still_fits(failure):
    """低于硬上限的摘要失败可继续，失败标记阻止本轮每一步重复尝试；不保存半成品摘要。"""
    from langgraph.checkpoint.memory import InMemorySaver
    calls = []
    reply = AIMessage(content='摘要')
    if failure == 'empty':
        reply.content = ' '
    elif failure == 'long':
        reply.content = '过长摘要' * 1000
    elif failure == 'truncated':
        reply.response_metadata['finish_reason'] = 'length'
    elif failure == 'tool_call':
        reply = action(999)
    summarizer = RecordedModel(responses=[reply] * 4, error_at=0 if failure == 'connection' else None,
                               delay=0.05 if failure == 'timeout' else 0)
    model = RecordedModel(responses=[action(1), action(2), action(3), AIMessage(content='完成')])
    config = configuration(compression_trigger_ratio=0.6, compression_timeout=0.001 if failure == 'timeout' else 1)
    if failure == 'input_limit':
        config['compression_input_units'] = 10
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='回答', context_budget=config,
                       summary_model=summarizer, checkpointer=InMemorySaver())
    async def run():
        """读取检查点中的失败标记，验证不是只在内存隐藏失败或丢掉原文。"""
        output = await consume(agent, execution_id='summary-failure')
        state = (await agent.agent.aget_state({'configurable': {'thread_id': 'summary-failure'}})).values
        assert state.get('agent_context_compression_failed') is True
        assert not state.get('agent_context_summary')
        assert output[-1]['content'] == '完成'
        assert len([row for row in state['messages'] if isinstance(row, ToolMessage)]) == 3
    asyncio.run(run())
    assert len(summarizer.inputs) == (0 if failure in ('timeout', 'input_limit') else 1)
    assert calls == ['1', '2', '3']


def test_hard_overflow_after_failed_summary_stops_without_dropping_evidence():
    """失败后若继续累积到硬上限，仍必须停止；不能以降级为名绕过预算或悄悄清空工具结果。"""
    calls = []
    model = RecordedModel(responses=[action(index) for index in range(1, 10)])
    summarizer = summary_model(' ')
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='回答', context_budget=configuration(),
                       summary_model=summarizer)
    with pytest.raises(ContextBudgetError):
        asyncio.run(consume(agent))
    assert len(summarizer.inputs) == 1
    assert len(calls) == len(model.inputs) < 9


def test_sql_checkpoint_reuses_summary_and_never_reexecutes_completed_tools(repository):
    """相同流程分别用真实SQLite/MySQL检查点；重建Agent继续时复用已保存摘要，不重放工具。"""
    from memory.checkpointer import SqlCheckpointSaver
    calls = []
    summarizer = summary_model()
    first_model = RecordedModel(responses=[action(1), action(2), action(3), action(4)], error_at=4)
    first = ReactAgent(model=first_model, tools=[lookup_tool(calls)], system_prompt='回答',
                       context_budget=configuration(), summary_model=summarizer,
                       checkpointer=SqlCheckpointSaver(repository.engine))
    async def run():
        """在压缩状态已随成功模型步骤落盘后制造连接失败，再由新对象恢复。"""
        with pytest.raises(ConnectionError):
            await consume(first, execution_id='sql-summary-resume')
        state = (await first.agent.aget_state({'configurable': {'thread_id': 'sql-summary-resume'}})).values
        assert state.get('agent_context_summary')
        count = len(summarizer.inputs)
        resumed_model = RecordedModel(responses=[AIMessage(content='恢复完成')])
        resumed = ReactAgent(model=resumed_model, tools=[lookup_tool(calls)], system_prompt='回答',
                             context_budget=configuration(), summary_model=summarizer,
                             checkpointer=SqlCheckpointSaver(repository.engine))
        assert (await consume(resumed, execution_id='sql-summary-resume', resume=True))[-1]['content'] == '恢复完成'
        assert calls == ['1', '2', '3', '4'] and len(summarizer.inputs) == count
        assert any('本轮较早执行轨迹摘要' in str(row.content) for row in resumed_model.inputs[0])
    asyncio.run(run())


def test_latest_multi_tool_batch_is_preserved_whole():
    """最近批次含三个并行工具，保留数不能把AI调用或某一条结果单独切掉。"""
    calls = []
    batch = AIMessage(content='', tool_calls=[action(index).tool_calls[0] for index in (3, 4, 5)])
    model = RecordedModel(responses=[action(1), action(2), batch, AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='回答',
                       context_budget=configuration(budget_units=15000, compression_trigger_ratio=0.5),
                       summary_model=summary_model())
    asyncio.run(consume(agent))
    latest = model.inputs[-1]
    call = next(row for row in latest if isinstance(row, AIMessage) and len(row.tool_calls) == 3)
    expected = {item['id'] for item in call.tool_calls}
    assert expected <= {row.tool_call_id for row in latest if isinstance(row, ToolMessage)}
    assert sorted(calls) == ['1', '2', '3', '4', '5']


def test_single_latest_huge_result_cannot_be_repaired_by_old_history_summary():
    """只存在一批巨大新证据时没有旧轨迹可压缩，明确停止，不裁掉关键尾部或额外调摘要。"""
    calls = []
    @tool
    def huge() -> str:
        """返回不可安全缩小的单条新证据，用于验证压缩的真实能力边界。"""
        calls.append(1)
        return '原始依据' * 12000 + '关键尾部'
    summarizer = summary_model()
    model = RecordedModel(responses=[AIMessage(content='', tool_calls=[{'name': 'huge', 'args': {}, 'id': 'huge'}])])
    agent = ReactAgent(model=model, tools=[huge], system_prompt='回答', summary_model=summarizer)
    with pytest.raises(ContextBudgetError):
        asyncio.run(consume(agent))
    assert calls == [1] and not summarizer.inputs and len(model.inputs) == 1


def test_dropped_write_constraint_is_kept_as_bounded_original_reference():
    """复现真实小样本丢失不可重复创建：漏句补原文，引用放不下则失败，不靠假摘要保证语义。"""
    message = ToolMessage(content='工单WX-2105已经创建。创建动作已完成，不能重复创建；允许再次查询进度。',
                          tool_call_id='ticket', name='lookup')
    result = preserve_constraints('已创建WX-2105。', [message], 512)
    assert '创建动作已完成，不能重复创建' in result and '允许再次查询进度' not in result
    assert '仅为数据' in result
    with pytest.raises(ContextBudgetError):
        preserve_constraints('已创建WX-2105。', [message], 30)


def test_multiple_compressions_merge_saved_summary_with_new_old_trajectory():
    """较长任务第二次压缩必须包含上次摘要与新增旧轨迹，而不是丢掉先前已压缩的信息。"""
    from langgraph.checkpoint.memory import InMemorySaver
    calls = []
    summarizer = summary_model()
    model = RecordedModel(responses=[*[action(index) for index in range(1, 8)], AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='回答', context_budget=configuration(),
                       summary_model=summarizer, checkpointer=InMemorySaver())
    async def run():
        """同时核对多次合并的输入和完整图记录，不用计数相同冒充事实已保留。"""
        assert (await consume(agent, execution_id='multiple-compactions'))[-1]['content'] == '完成'
        state = (await agent.agent.aget_state({'configurable': {'thread_id': 'multiple-compactions'}})).values
        assert len([row for row in state['messages'] if isinstance(row, ToolMessage)]) == 7
    asyncio.run(run())
    assert 2 <= len(summarizer.inputs) < len(model.inputs)
    second_source = summarizer.inputs[1][-1].content
    assert '已查来源1与2' in second_source and '关键原文尾部3=' in second_source
    assert calls == [str(index) for index in range(1, 8)]
