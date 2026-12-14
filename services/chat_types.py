"""共享聊天资料、结果状态与异常，不导入模型、数据库或HTTP模块。"""
from dataclasses import dataclass
from enum import StrEnum


class CompressionStatus(StrEnum):
    """压缩结果包含部分成功；调用方可区分无进度失败与已提交完整前缀后中断。"""
    SKIPPED = "skipped"
    SUCCESS = "success"
    PARTIAL = "partial"  # 已提交完整前缀，但后续段失败/超时/达到本轮调用上限，可从新水位续跑。
    FAILED = "failed"
    CONFLICT = "conflict"
    COOLDOWN = "cooldown"


class ContextBudgetError(ValueError):
    """本轮模型输入或输出超出配置预算。"""


class SessionBusyError(ValueError):
    """同一用户会话已有请求正在处理。"""


class SessionCapacityError(ValueError):
    """持久正文或记忆条数达到配额，拒绝新增且不静默删历史。"""


class SessionLeaseError(ValueError):
    """会话租约已过期或owner不匹配，旧请求无权写回。"""


@dataclass
class ChatTurn:
    """一轮请求资料；scope隔离会话，owner标识处理权，turn_id定位图检查点。"""
    scope: str                     # 认证user_id与session_id组合；同会话编号在不同用户下仍隔离。
    owner: str                     # 本次执行的随机租约令牌；写入和释放锁时都必须匹配。
    messages: list[dict]            # 已筛选、计入预算的本轮模型输入；不是完整历史档案。
    deadline: float                # asyncio事件循环时钟上的绝对截止点；准备和回答共用它。
    compression: CompressionStatus # 本轮摘要结果，如skipped/success/failed/conflict/cooldown。
    user_id: str                   # 来自JWT验证，不能采用模型生成的身份。
    session_id: str                # 客户端会话编号，一位用户可以有多个会话。
    request_id: str                # 客户端请求编号，用于重复提交检查和恢复接口定位。
    turn_id: str                   # SQL内部请求编号，同时用作图的执行线程ID。
    user_message_id: int           # 本轮原话的SQL消息ID，长期事实用它记录来源。
    resume: bool = False           # True表示从图检查点继续，不重复执行图外的原文归档。
    direct_answer: str = ""        # 明确澄清/遗忘确认，可由服务直接回复而不调用回答模型。
    memory_analysis: dict | None = None  # 路由诊断信息，不是完整分析器输出或长期事实正文。
