"""真实LangGraph与可控模型验证执行前校验、一次纠正、整批阻断与SQL恢复；不调用外部模型。"""
import asyncio
from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel, ConfigDict, Field

from agent.react_agent import ReactAgent
from agent.tools.middleware import ToolArgumentsError


class ScriptedModel(BaseChatModel):
    """只写死模型响应来制造边界；工具执行、校验、Agent图和检查点均使用真实实现。"""
    responses: list[AIMessage]
    position: int = 0
    inputs: list = Field(default_factory=list)
    error_at: int | None = None

    @property
    def _llm_type(self):
        """返回测试模型类型，防止测试误连真实API。"""
        return 'tool-argument-scripted-model'

    def bind_tools(self, tools, **kwargs):
        """框架仍注册真实工具；脚本模型仅按预定响应生成，不通过网络推理。"""
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        """记录本次实际输入并返回下一条响应；可制造模型接口失败以验证不走参数纠正。"""
        position = self.position
        self.position += 1
        self.inputs.append([message.model_copy(deep=True) for message in messages])
        if position == self.error_at:
            raise ConnectionError('model_unavailable')
        return ChatResult(generations=[ChatGeneration(message=self.responses[position].model_copy(deep=True))])


class LookupArgs(BaseModel):
    """给测试工具设置常见字符串/长度/额外字段约束；执行前观察器必须遵守同一Schema。"""
    model_config = ConfigDict(strict=True, extra='forbid')
    query: str = Field(min_length=1, max_length=30)


def lookup_tool(calls, dict_schema=False):
    """创建有真实执行计数的工具；可改用MCP同类字典Schema，模型响应不会伪造执行结果。"""
    def lookup(query: str) -> str:
        """记录实际被执行的查询，用于发现非法调用或历史成功工具被重复执行。"""
        calls.append(query)
        return '实际结果:' + query
    schema = LookupArgs.model_json_schema() if dict_schema else LookupArgs
    return StructuredTool.from_function(lookup, args_schema=schema)


def valid(query='X10', identity='valid', name='lookup'):
    """生成语法合法的原生调用；字段仍由真实中间件校验。"""
    return AIMessage(content='', tool_calls=[{'name': name, 'args': {'query': query}, 'id': identity}])


def invalid(identity='invalid', content=''):
    """复现真实探针中多一个右括号的invalid_tool_calls，不能直接当成可执行调用。"""
    return AIMessage(content=content, invalid_tool_calls=[{
        'name': 'lookup', 'args': '{"query":"X10"}}', 'id': identity, 'error': 'invalid JSON',
    }])


async def events(agent, **kwargs):
    """完整消费项目真实execute_stream，返回前端会看到的事件，而不只测试内部辅助函数。"""
    return [event async for event in agent.execute_stream([{'role': 'user', 'content': '查询设备'}], **kwargs)]


def test_valid_call_has_no_extra_model_request():
    """正常工具调用仍是一次决策加一次回答，不增加纠正请求，也不重复展示action。"""
    calls = []
    model = ScriptedModel(responses=[valid(), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    output = asyncio.run(events(agent))
    assert model.position == 2 and calls == ['X10']
    assert [event['type'] for event in output] == ['action', 'answer']
    assert output[-1]['content'] == '完成'


def test_plain_answer_has_one_model_request():
    """纯自然语言回答不触发参数检查分支或额外推理。"""
    model = ScriptedModel(responses=[AIMessage(content='你好')])
    agent = ReactAgent(model=model, tools=[lookup_tool([])], system_prompt='正常回答')
    assert asyncio.run(events(agent)) == [{'type': 'answer', 'content': '你好'}]
    assert model.position == 1


def test_invalid_json_is_corrected_before_any_tool_executes():
    """非法响应及其附带文字均不发前端；纠正后才执行，重试输入没有悬空错误调用。"""
    calls = []
    model = ScriptedModel(responses=[invalid(content='这段不是最终回答'), valid(), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    output = asyncio.run(events(agent))
    assert model.position == 3 and calls == ['X10']
    assert [event['type'] for event in output] == ['action', 'answer']
    assert all('这段不是最终回答' not in event['content'] for event in output)
    assert not any(getattr(message, 'invalid_tool_calls', []) for message in model.inputs[1])
    assert '本批工具均未执行' in model.inputs[1][-1].content


def test_second_invalid_response_fails_without_executing_tool():
    """连续两次非法即明确失败，预留的第三条合法响应不能被偷偷消费。"""
    calls = []
    model = ScriptedModel(responses=[invalid('a'), invalid('b'), valid()])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    with pytest.raises(ToolArgumentsError, match='未执行'):
        asyncio.run(events(agent))
    assert model.position == 2 and calls == []


@pytest.mark.parametrize('name,args', [
    ('unknown', {'query': 'X10'}), ('lookup', {}), ('lookup', {'query': 123}),
    ('lookup', {'query': ''}), ('lookup', {'query': 'x' * 31}),
    ('lookup', {'query': 'X10', 'unexpected': True}),
])
def test_schema_errors_are_corrected_once(name, args):
    """合法JSON中的未知工具/缺字段/类型/长度/多余字段错误，同样在执行前阻断。"""
    calls = []
    bad = AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': 'bad'}])
    model = ScriptedModel(responses=[bad, valid(), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    asyncio.run(events(agent))
    assert model.position == 3 and calls == ['X10']


def test_mcp_style_dictionary_schema_uses_same_guard():
    """工具Schema为字典而非Pydantic类时也检查同样约束，不为MCP另造Agent执行路径。"""
    calls = []
    model = ScriptedModel(responses=[valid(123), valid(), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls, dict_schema=True)], system_prompt='查询并回答')
    asyncio.run(events(agent))
    assert calls == ['X10'] and model.position == 3


def test_mixed_batch_is_not_partially_executed():
    """同一批存在非法调用时，合法那条也暂不执行；重生成后两条各执行一次。"""
    calls = []
    bad = AIMessage(content='', tool_calls=[{'name': 'lookup', 'args': {'query': 'X10'}, 'id': 'first'}],
                    invalid_tool_calls=invalid().invalid_tool_calls)
    corrected = AIMessage(content='', tool_calls=[
        {'name': 'lookup', 'args': {'query': 'X10'}, 'id': 'new-a'},
        {'name': 'lookup', 'args': {'query': 'Y20'}, 'id': 'new-b'},
    ])
    model = ScriptedModel(responses=[bad, corrected, AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    output = asyncio.run(events(agent))
    assert sorted(calls) == ['X10', 'Y20'] and model.position == 3
    assert sum(event['type'] == 'action' for event in output) == 2


def test_previous_successful_tool_is_not_replayed_during_correction():
    """第二轮工具决策出错时，第一轮工具结果保留；纠正只继续待执行操作。"""
    calls = []
    model = ScriptedModel(responses=[valid('X10', 'first'), invalid('bad-second'),
                                     valid('Y20', 'second'), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    asyncio.run(events(agent))
    assert calls == ['X10', 'Y20'] and model.position == 4
    assert any(isinstance(message, ToolMessage) and message.content == '实际结果:X10' for message in model.inputs[2])


def test_correction_budget_is_per_execution_not_shared_service():
    """一个共享Agent中上一执行失败，不消耗下一执行的纠正机会。"""
    calls = []
    model = ScriptedModel(responses=[invalid('a'), invalid('b'), invalid('c'), valid(), AIMessage(content='完成')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    with pytest.raises(ToolArgumentsError):
        asyncio.run(events(agent))
    assert asyncio.run(events(agent))[-1]['content'] == '完成'
    assert calls == ['X10'] and model.position == 5


def test_later_invalid_round_cannot_get_second_correction():
    """一次纠正已成功后，同执行的后续模型再产坏参数也直接失败，预算不会按工具轮次刷新。"""
    calls = []
    model = ScriptedModel(responses=[invalid('first-bad'), valid(), invalid('later-bad'), valid('Y20', 'unused')])
    agent = ReactAgent(model=model, tools=[lookup_tool(calls)], system_prompt='查询并回答')
    with pytest.raises(ToolArgumentsError):
        asyncio.run(events(agent))
    assert model.position == 3 and calls == ['X10']


def test_model_network_error_is_not_argument_correction():
    """模型接口错误仍传播，不把网络失败伪装为参数错误并另调用一次。"""
    model = ScriptedModel(responses=[], error_at=0)
    agent = ReactAgent(model=model, tools=[lookup_tool([])], system_prompt='查询并回答')
    with pytest.raises(ConnectionError):
        asyncio.run(events(agent))
    assert model.position == 1


def test_authorization_failure_is_not_retried_with_another_user(monkeypatch):
    """Schema通过后仍执行原授权；越权直接失败，不反馈模型猜另一个用户编号。"""
    from agent.tools import agent_tools
    repository = Mock()
    monkeypatch.setattr(agent_tools, 'repo', repository)
    model = ScriptedModel(responses=[AIMessage(content='', tool_calls=[{
        'name': 'fetch_external_data', 'args': {'user_id': '1002', 'month': '2026-12'}, 'id': 'forbidden',
    }])])
    agent = ReactAgent(model=model, tools=[agent_tools.fetch_external_data], system_prompt='查询记录')
    with pytest.raises(PermissionError):
        asyncio.run(events(agent, user_id='1001'))
    assert model.position == 1
    repository.get_record.assert_not_called()


def test_sql_resume_does_not_reset_exhausted_correction_budget(tmp_path):
    """真实SQL检查点保存次数；同一失败执行恢复时不能获得第二次纠正或再调用模型。"""
    from db.memory_repository import MemoryRepository
    from memory.checkpointer import SqlCheckpointSaver

    async def run():
        """在一个持久执行中耗尽预算后重建Agent，直接恢复失败钩子而非重复生成模型输出。"""
        repository = MemoryRepository('sqlite:///' + (tmp_path / 'checkpoint.db').as_posix())
        repository.initialize()
        try:
            model = ScriptedModel(responses=[invalid('a'), invalid('b'), valid()])
            agent = ReactAgent(model=model, tools=[lookup_tool([])], system_prompt='查询并回答',
                               checkpointer=SqlCheckpointSaver(repository.engine))
            with pytest.raises(ToolArgumentsError):
                await events(agent, execution_id='argument-test')
            snapshot = await agent.agent.aget_state({'configurable': {'thread_id': 'argument-test'}})
            assert snapshot.values['tool_argument_corrections'] == 1
            rebuilt = ReactAgent(model=model, tools=[lookup_tool([])], system_prompt='查询并回答',
                                 checkpointer=SqlCheckpointSaver(repository.engine))
            with pytest.raises(ToolArgumentsError):
                await events(rebuilt, execution_id='argument-test', resume=True)
            assert model.position == 2
        finally:
            repository.engine.dispose()
    asyncio.run(run())


def test_sql_resume_displays_unvalidated_action_once_and_deduplicates_history(tmp_path):
    """真实SQL保存校验前消息；重建Agent后只展示待校验action，旧工具和已完成回答不重复执行。"""
    from db.memory_repository import MemoryRepository
    from memory.checkpointer import SqlCheckpointSaver

    async def run():
        """先执行旧工具，再在下一模型消息的after_model前中断，验证恢复事件及实际工具执行次数。"""
        repository = MemoryRepository('sqlite:///' + (tmp_path / 'action-checkpoint.db').as_posix())
        repository.initialize()
        calls = []
        execution_id = 'argument-action-resume'
        config = {'configurable': {'thread_id': execution_id}}
        try:
            first_model = ScriptedModel(responses=[valid('X10', 'first')], error_at=1)
            first = ReactAgent(model=first_model, tools=[lookup_tool(calls)], system_prompt='查询并回答',
                               checkpointer=SqlCheckpointSaver(repository.engine))
            first_output = []
            with pytest.raises(ConnectionError):
                async for event in first.execute_stream([{'role': 'user', 'content': '查询设备'}],
                                                        execution_id=execution_id):
                    first_output.append(event)
            assert [event['type'] for event in first_output] == ['action'] and calls == ['X10']

            # 通过框架真实中断点保存下一条模型消息，不伪造快照或工具成功结果。
            pending_model = ScriptedModel(responses=[valid('Y20', 'pending')])
            pending = ReactAgent(model=pending_model, tools=[lookup_tool(calls)], system_prompt='查询并回答',
                                 checkpointer=SqlCheckpointSaver(repository.engine))
            pending.agent.interrupt_before_nodes = ['ToolArgumentMiddleware.after_model']
            assert await events(pending, execution_id=execution_id, resume=True) == []
            snapshot = await pending.agent.aget_state(config)
            assert snapshot.next == ('ToolArgumentMiddleware.after_model',)
            assert snapshot.values['validated_tool_message_id'] != snapshot.values['messages'][-1].id
            assert calls == ['X10'] and pending_model.position == 1

            resumed_model = ScriptedModel(responses=[AIMessage(content='完成')])
            resumed = ReactAgent(model=resumed_model, tools=[lookup_tool(calls)], system_prompt='查询并回答',
                                 checkpointer=SqlCheckpointSaver(repository.engine))
            output = await events(resumed, execution_id=execution_id, resume=True)
            assert [event['type'] for event in output] == ['action', 'answer']
            assert 'Y20' in output[0]['content'] and 'X10' not in output[0]['content']
            assert calls == ['X10', 'Y20'] and resumed_model.position == 1
            tool_results = [message.content for message in resumed_model.inputs[0] if isinstance(message, ToolMessage)]
            assert tool_results == ['实际结果:X10', '实际结果:Y20']
            assert sum(message.type == 'human' for message in resumed_model.inputs[0]) == 1
            assert await events(resumed, execution_id=execution_id, resume=True) == [{'type': 'answer', 'content': '完成'}]
            assert calls == ['X10', 'Y20'] and resumed_model.position == 1
        finally:
            repository.engine.dispose()
    asyncio.run(run())
