"""验证真实SQL冲突经召回生成对应话术、绕过回答Agent并保存为正常助手回复。"""
import asyncio
from uuid import uuid4
from unittest.mock import Mock

import pytest

from memory.conflict_resolution import clarification_message
from memory.long_term import MemoryCandidate, recall_memories
from memory.request_analyzer import ReadPlan
from services.chat_service import ChatService
from tests.memory_helpers import complete, service


def _save_conflict(repository, candidate, source):
    """提供带原文依据的conflict操作，经正常SQL事务入库；专测后续澄清而非模拟提取准确率。"""
    session_id = "conflict-seed-" + uuid4().hex
    scope = ChatService.session_scope("1001", session_id)
    owner = uuid4().hex
    assert repository.claim(scope, "1001", session_id, owner, 120)
    try:
        turn_id, _ = repository.start_request(scope, "1001", owner, uuid4().hex, source, [candidate])
        repository.finish_request(scope, owner, turn_id, "已收到需要确认的信息。")
    finally:
        repository.release(scope, owner)


@pytest.mark.parametrize("attribute,entity,value,source,query,subject", [
    ("device_model", "客厅", "X20", "客厅的机器人型号是X10。客厅的机器人型号是X20。",
     "客厅的机器人型号是什么？", "客厅的设备型号"),
    ("floor_type", "profile", "瓷砖", "我家的地面是木地板。我家的地面是瓷砖。",
     "我家的地面是什么？", "地面类型"),
    ("pet_status", "profile", "我家没有猫", "我家养猫。我家没有猫。",
     "我家有猫吗？", "养宠情况"),
    ("reply_style", "profile", "详细", "我希望回答简短。我希望回答详细。",
     "我的回答风格是什么？", "回答风格"),
])
def test_attribute_conflict_is_recalled_and_answered_directly(repository, attribute, entity, value, source, query, subject):
    """不同属性保留自己的冲突目标，澄清经真实服务归档且不交给回答Agent自行裁决。"""
    _save_conflict(repository, MemoryCandidate(attribute, value, "conflict", entity, source), source)
    rows = recall_memories(repository, "1001", query, [], read_plan=ReadPlan(
        fact_keys=[attribute], entity=entity, query=query,
    ))
    markers = [row for row in rows if row.get("needs_clarification")]
    assert len(markers) == 1
    assert markers[0]["clarification_reason"] == "conflicting_values"
    assert subject in markers[0]["value"]

    async def run():
        """让正式open_turn/reply_turn读取冲突并输出澄清，检查助手归档内容与发送内容一致。"""
        chat = service(repository)
        chat.agent.execute_stream = Mock(side_effect=AssertionError("澄清不得交给回答Agent"))
        turn = await complete(chat, "conflict-query", query)
        assert subject in turn.direct_answer
        assert "冲突" in turn.direct_answer
        if attribute != "device_model":
            assert "型号" not in turn.direct_answer and "哪台设备" not in turn.direct_answer
        history = repository.history(turn.scope, "1001")
        # 历史接口按消息ID倒序分页；按本轮ID与角色定位，不能把列表末尾当最新回答。
        answers = [row for row in history if row["turn_id"] == turn.turn_id and row["role"] == "assistant"]
        assert len(answers) == 1
        assert answers[0]["content"] == turn.direct_answer
        assert answers[0]["status"] == "completed"
        chat.agent.execute_stream.assert_not_called()
    asyncio.run(run())


def test_multiple_devices_asks_for_object_without_claiming_conflict(repository):
    """两台设备的不同型号都有效，只询问本轮对象，不把有效事实描述成相互矛盾。"""
    async def run():
        """先通过正常输入保存两台设备，再确认未指明对象的问题走直接澄清分支。"""
        chat = service(repository)
        await complete(chat, "device-write", "客厅的机器人型号是X10，卧室的机器人型号是B8。")
        chat.agent.execute_stream = Mock(side_effect=AssertionError("多设备歧义不得由回答Agent猜测"))
        turn = await complete(chat, "device-query", "我的设备型号是什么？")
        assert "哪台设备" in turn.direct_answer
        assert "冲突" not in turn.direct_answer and "矛盾" not in turn.direct_answer
        assert {"X10", "B8"}.issubset({row["value"] for row in repository.active_memories("1001")})
        chat.agent.execute_stream.assert_not_called()
    asyncio.run(run())


def test_clarification_keeps_multiple_subjects_and_deduplicates_sources():
    """同一问题涉及多个冲突时保留各自对象/属性，多条来源不重复询问同一事项。"""
    rows = [
        {"memory_key": "device_model", "entity_id": "客厅", "needs_clarification": True},
        {"memory_key": "floor_type", "entity_id": "卧室", "needs_clarification": True},
        {"memory_key": "device_model", "entity_id": "客厅", "needs_clarification": True},
        {"memory_key": "reply_style", "value": "详细"},
    ]
    text = clarification_message(rows)
    assert text.count("客厅的设备型号") == 1
    assert "卧室的地面类型" in text
    assert "回答风格" not in text
    assert clarification_message([rows[-1]]) == ""


@pytest.mark.parametrize("attribute,subject", [
    ("note:budget:device", "购机预算"),
    ("note:0123456789abcdef", "偏好或笔记内容"),
    ("future_attribute", "记忆内容"),
])
def test_note_and_unknown_attributes_use_readable_fallback(attribute, subject):
    """笔记与未知属性使用中性名称；内部键及不可信正文不进入澄清话术。"""
    text = clarification_message([{
        "memory_key": attribute, "entity_id": "profile", "needs_clarification": True,
        "clarification_reason": "conflicting_values", "value": "未经确认的设备型号X10",
    }])
    assert subject in text
    assert attribute not in text and "profile" not in text
    assert "型号" not in text and "X10" not in text
