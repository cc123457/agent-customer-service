"""每次Agent请求先检查预算，必要时压缩旧轨迹；只改变模型视图，不裁剪原始消息。"""
import asyncio
import json
from typing import NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, ExtendedModelResponse
from langchain_core.messages import ToolMessage, convert_to_openai_messages
from langchain_core.utils.function_calling import convert_to_openai_tool

from memory.budget import estimate_tokens
from agent.tools.context_compression import AgentContextCompressor
from langgraph.types import Command
from services.chat_types import ContextBudgetError
from utils.logger_handler import logger


def json_units(value) -> int:
    """把将要发送的文本结构按UTF-8序列化，返回本地预算单位；不是供应商精确Token。

    Schema、参数及JSON转义也占空间，不能只数message.content；不可序列化内容直接抛错。
    """
    return estimate_tokens(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


def measure_request(request, settings):
    """接收最终动态提示词后的ModelRequest及输出配置，返回大小诊断，不修改消息。

    计入系统提示、消息、原生工具调用参数、工具结果、注册工具Schema及模型附加参数。
    当前仅支持文本Agent；图片/音频等不能用字符串长度替代其Token成本，发现即明确拒绝。
    未接入本Agent的结构化输出策略也拒绝，避免框架随后注入未计量的隐藏Schema。
    """
    if request.response_format is not None:
        raise ContextBudgetError('当前Agent预算检查尚未适配结构化输出策略，请先配置对应计量方式')
    messages = convert_to_openai_messages(request.messages)
    system = convert_to_openai_messages(request.system_message) if request.system_message else None
    all_messages = ([system] if system else []) + messages
    for message in all_messages:
        content = message.get('content')
        if isinstance(content, list) and any(block.get('type') != 'text' for block in content):
            raise ContextBudgetError('当前Agent预算检查仅支持文本，图片或音频需要专门计量')
    tools = [convert_to_openai_tool(tool) for tool in request.tools]
    options = {
        'settings': settings,
        'model_kwargs': getattr(request.model, 'model_kwargs', {}),
        'extra_body': getattr(request.model, 'extra_body', None),
        'tool_choice': request.tool_choice,
    }
    # 每条结果只记录工具名、位置和大小，不把正文、用户ID、参数或凭据放进预算日志。
    results = [{'message_index': index, 'name': message.name or '', 'units': json_units(messages[index])}
               for index, message in enumerate(request.messages) if isinstance(message, ToolMessage)]
    return {
        'count_method': 'utf8_json_bytes',
        'input_units': json_units({'messages': all_messages, 'tools': tools, 'options': options}),
        'system_units': json_units(system) if system else 0,
        'message_units': json_units(messages),
        'tool_schema_units': json_units(tools),
        'option_units': json_units(options),
        'message_count': len(messages),
        'tool_count': len(tools),
        'tool_result_count': len(results),
        'tool_result_units': sum(row['units'] for row in results),
        'largest_tool_result_units': max((row['units'] for row in results), default=0),
        'tool_results': results,
    }


class ContextBudgetState(AgentState):
    """同轮摘要与失败标记跟随现有图检查点保存；不替代SQL中的跨轮历史摘要。"""
    agent_context_summary: NotRequired[dict]
    agent_context_compression_failed: NotRequired[bool]


class ModelContextBudgetMiddleware(AgentMiddleware[ContextBudgetState]):
    """所有模型请求（含工具返回、参数纠正及恢复）共享一个末端预算入口，无跨用户可变状态。"""
    state_schema = ContextBudgetState

    def __init__(self, budget_units=32768, output_tokens=4096, safety_units=1024,
                 compression_enabled=True, compression_trigger_ratio=0.8, compression_keep_messages=4,
                 compression_input_units=24000, compression_summary_units=2048, compression_timeout=8,
                 summary_model=None):
        """由ReactAgent装配，接收本地总预算、实际输出Token上限和估算安全余量。

        预算公式为input_units + output_tokens + safety_units；输出预留同时下发给模型。
        总预算是保守的应用配置，不等于模型宣传的窗口大小；配置无效在创建Agent时抛错。
        compression_enabled/trigger_ratio控制开关与触发水位，keep_messages保护近期完整批次；
        input_units/summary_units/timeout约束摘要本身，summary_model只用于注入摘要模型。
        """
        if any(type(value) is not int or value <= 0 for value in (budget_units, output_tokens, safety_units)):
            raise ValueError('Agent预算、输出上限和安全余量必须为正整数')
        if output_tokens + safety_units >= budget_units:
            raise ValueError('Agent总预算必须大于输出预留与安全余量之和')
        self.budget_units = budget_units
        self.output_tokens = output_tokens
        self.safety_units = safety_units
        if (type(compression_enabled) is not bool or isinstance(compression_trigger_ratio, bool)
                or not isinstance(compression_trigger_ratio, (int, float)) or not 0 < compression_trigger_ratio < 1):
            raise ValueError('轨迹压缩开关须为布尔值，触发比例须在0与1之间')
        self.compression_enabled = compression_enabled
        self.compression_trigger_ratio = compression_trigger_ratio
        self.compressor = AgentContextCompressor(summary_model, compression_keep_messages,
            compression_input_units, compression_summary_units, compression_timeout)

    def _inspect(self, request):
        """生成输出设置与完整大小诊断供压缩前后共用；此处不发模型、不改消息、不判断是否停止。

        上游已设更小输出上限时沿用较小值，不因添加保护而放宽原约束。
        """
        settings = dict(request.model_settings)
        limits = [self.output_tokens]
        for value in (settings.pop('max_tokens', None), settings.pop('max_completion_tokens', None),
                      getattr(request.model, 'max_tokens', None)):
            if value is not None:
                if type(value) is not int or value <= 0:
                    raise ValueError('模型输出上限必须为正整数')
                limits.append(value)
        output_tokens = min(limits)
        settings['max_tokens'] = output_tokens
        usage = measure_request(request, settings)
        usage.update(budget_units=self.budget_units, output_tokens=output_tokens, safety_units=self.safety_units)
        usage['total_units'] = usage['input_units'] + output_tokens + self.safety_units
        usage['blocked'] = usage['total_units'] > self.budget_units
        return request.override(model_settings=settings), usage

    def _prepare(self, request):
        """对最终模型视图执行同一个硬预算兜底；超限不发送、不截断最近结果或原始消息。"""
        prepared, usage = self._inspect(request)
        logger.info('[model_budget] %s', json.dumps(usage, ensure_ascii=False, separators=(',', ':')))
        if usage['blocked']:
            raise ContextBudgetError('本轮上下文超过Agent输入预算，请缩小问题范围后重新提问；已有历史已保留')
        return prepared

    async def _aprepare(self, request):
        """恢复已有轨迹摘要，达到阈值才尝试一次压缩，最后重算完整预算；返回请求与状态更新。

        失败仍在硬预算内可继续；同一执行保存失败标记，避免每一步反复调用失败摘要。
        成功/失败状态仅与这次模型结果一起提交检查点；模型调用失败时原始轨迹仍然完整。
        """
        view, prefix = self.compressor.restore(request) if self.compression_enabled else (request, 0)
        _, usage = self._inspect(view)
        state_update = {}
        if (self.compression_enabled and not request.state.get('agent_context_compression_failed')
                and usage['total_units'] >= self.budget_units * self.compression_trigger_ratio):
            try:
                result = await self.compressor.compress(view, prefix)
                if result is not None:
                    compressed, saved = result
                    _, after = self._inspect(compressed)
                    # 压缩不变短或仍超限时不能提交；原始视图未改，交给下方原预算决定能否继续。
                    if after['total_units'] >= usage['total_units'] or after['blocked']:
                        raise ContextBudgetError('摘要未让完整请求回到安全预算')
                    logger.info('[context_compression] before_units=%s after_units=%s', usage['total_units'], after['total_units'])
                    view = compressed
                    state_update['agent_context_summary'] = saved
            except Exception as error:
                # 不把数据正文或模型原始错误写进该日志；取消不属于Exception，会继续向上传播。
                logger.warning('[context_compression] failed=%s original_retained=true', type(error).__name__)
                state_update['agent_context_compression_failed'] = True
        return self._prepare(view), state_update

    def _with_update(self, response, update):
        """校验回答后把摘要覆盖位置随同模型结果提交；不发RemoveMessage，不覆盖原始轨迹。"""
        self._check_response(response)
        return ExtendedModelResponse(model_response=response, command=Command(update=update)) if update else response

    def wrap_model_call(self, request, handler):
        """同步模型入口：检查后调用一次原handler，超限不调用；模型异常照常向上传播。"""
        prepared, update = asyncio.run(self._aprepare(request))
        return self._with_update(handler(prepared), update)

    async def awrap_model_call(self, request, handler):
        """原生异步入口：必要时摘要，再await原回答模型；短请求不增加调用，不额外创建线程。"""
        prepared, update = await self._aprepare(request)
        return self._with_update(await handler(prepared), update)

    def _check_response(self, response):
        """检查原模型返回的停止原因；达到输出上限时抛错，不执行残缺调用或归档成完整答案。

        供应商没有返回停止原因时不能自行推断截断；这里只处理明确的length标记，不重试模型。
        """
        for message in response.result:
            if message.response_metadata.get('finish_reason') == 'length':
                raise ContextBudgetError('回答达到本次输出上限，未保存为完整回答，请缩小问题范围后重新提问')
        return response
