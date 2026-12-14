from typing import Callable, NotRequired
from jsonschema.validators import validator_for
from utils.prompt_loader import compose_agent_prompt
from agent.tools.web_search import MAX_WEB_CALLS, search_message
from langchain.agents import AgentState
from langchain.agents.middleware import (AgentMiddleware, hook_config, wrap_tool_call,
                                        dynamic_prompt, ModelRequest)
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.types import Command
from utils.logger_handler import logger


class ToolArgumentState(AgentState):
    """本执行的参数纠正次数及已校验消息ID；随图检查点保存，不放进跨会话长期记忆。"""
    tool_argument_corrections: NotRequired[int]
    validated_tool_message_id: NotRequired[str]


class ToolArgumentsError(ValueError):
    """参数一次纠正后仍不合法；终止本执行，不把未执行工具伪装成无记录或成功。"""


class ToolArgumentMiddleware(AgentMiddleware[ToolArgumentState]):
    """模型返回后统一检查本批工具调用；通过才交给原工具节点，错误最多纠正一次。"""
    state_schema = ToolArgumentState

    def __init__(self, tools):
        """接收本Agent实际注册的工具，预编译其原有JSON Schema；非法Schema在装配时直接报错。

        Python工具的Schema由原Pydantic模型/函数签名生成，MCP工具复用服务端Schema；
        这里只做执行前的格式/结构检查，工具内部授权和业务验证继续保留。
        """
        self.validators = {}
        for tool in tools:
            # 字典Schema（如MCP）直接取原定义；通用get_input_jsonschema可能退成空参数包装。
            schema = tool.args_schema if isinstance(tool.args_schema, dict) else tool.get_input_jsonschema()
            validator = validator_for(schema)
            validator.check_schema(schema)
            self.validators[tool.name] = validator(schema)

    def _error(self, message, history):
        """返回一个受控错误提示或None；不执行工具，不回显参数原文、密钥或原始异常。

        无法解析的原生参数由框架放入invalid_tool_calls；可解析参数按已有工具Schema检查。
        同批ID重复/缺失或再次使用已完成ID也拒绝，避免错误关联工具结果。
        """
        if message.invalid_tool_calls:
            return '工具参数不是合法JSON对象，请按照已提供的工具Schema重新生成。'
        completed = {row.tool_call_id for row in history if isinstance(row, ToolMessage)}
        seen = set()
        for call in message.tool_calls:
            name, identity = call.get('name'), call.get('id')
            validator = self.validators.get(name)
            if validator is None:
                return '调用了未注册的工具，请只使用本轮工具清单中的工具。'
            if not isinstance(identity, str) or not identity or identity in seen or identity in completed:
                return '工具调用ID缺失、重复或已经执行，请生成当前待执行调用的唯一ID。'
            seen.add(identity)
            error = next(validator.iter_errors(call.get('args')), None)
            if error is not None:
                # 只提供字段位置和规则名；error.message可能携带用户原文，因此不直接转发。
                location = '.'.join(str(part)[:40] for part in error.absolute_path)[:120] or '参数对象'
                return f'工具{name}的{location}未通过{error.validator}校验，请按工具Schema修正。'
        return None

    @hook_config(can_jump_to=['model'])
    def after_model(self, state, runtime):
        """检查末条模型消息；通过返回已校验ID，首次失败移除本条并请求模型纠正，第二次失败抛错。

        失败的一整批尚未执行，不保留悬空原生调用再追加ToolMessage，避免兼容接口拒绝消息配对。
        先前成功工具消息留在历史中；这里不重新提交用户请求、不调用工具，也不重跑整个Agent。
        """
        message = state['messages'][-1]
        if not isinstance(message, AIMessage) or not (message.tool_calls or message.invalid_tool_calls):
            return None
        error = self._error(message, state['messages'][:-1])
        if error is None:
            return {'validated_tool_message_id': message.id}
        if state.get('tool_argument_corrections', 0) >= 1:
            logger.warning('工具参数纠正机会已用完，本批工具未执行')
            raise ToolArgumentsError('工具参数纠正后仍未通过校验，本批工具未执行')
        logger.warning('工具参数校验失败，本批工具未执行，将请求一次纠正')
        feedback = HumanMessage(content=(
            '后端工具参数校验失败：' + error +
            '本批工具均未执行。请基于原用户问题重新生成本批待执行调用，'
            '不要重复历史中已经成功执行的工具。若缺少用户提供的必要信息，请直接澄清，不要编造。'
        ))
        return {'messages': [RemoveMessage(id=message.id), feedback],
                'tool_argument_corrections': 1, 'jump_to': 'model'}

    @hook_config(can_jump_to=['model'])
    async def aafter_model(self, state, runtime):
        """原生异步Agent使用同一校验逻辑；不增加线程或额外模型循环，异常原样交给聊天服务。"""
        return self.after_model(state, runtime)


@wrap_tool_call
async def monitor_tool(
        # 请求的数据封装
        request: ToolCallRequest,
        # 执行的函数本身（异步上下文中 handler 返回 coroutine，需 await）
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:             # 工具执行的监控（异步版：链路异步化后必须提供异步实现）
    """框架在执行工具时调用：记录名称和参数，await handler 后返回实际工具结果。

    报告切换工具成功后设置runtime.context['report']；联网工具每轮最多执行两次。
    超出预算直接返回带limit状态的工具消息，实际搜索函数不执行；其他失败记录日志再抛出。
    本函数不代替工具内部授权，action 展示也不等于这里的执行成功。
    """
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    if request.tool_call['name'] == 'web_search':
        logger.info('[tool monitor]联网检索词由工具校验，日志不记录原始查询')
    else:
        logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    if request.tool_call['name'] == 'web_search':
        # 在await执行前递增请求级计数，同一事件循环中并行工具调用也不能同时越过这一步。
        used = request.runtime.context.get('web_search_calls', 0)
        if used >= MAX_WEB_CALLS:
            return ToolMessage(content=search_message('limit', '本轮联网搜索次数已用完。请基于已有依据回答，并说明仍无法确认的部分，不要继续搜索。'),
                               tool_call_id=request.tool_call['id'], name='web_search')
        request.runtime.context['web_search_calls'] = used + 1
    try:
        result = await handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")

        if request.tool_call['name'] == "fill_context_for_report":
            request.runtime.context["report"] = True

        return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败，原因：{str(e)}")
        raise e


@dynamic_prompt                 # 每一次在生成提示词之前，调用此函数
def report_prompt_switch(request: ModelRequest):     # 动态切换提示词
    """每次模型请求前选择普通/报告提示并保留记忆约束，返回同一装配入口生成的系统提示。

    report由工具成功后设置；显式自定义提示来自Agent构造参数，本函数不保存记忆。
    """
    return compose_agent_prompt(request.runtime.context.get('system_prompt_override'),
                                report=request.runtime.context.get('report', False))
