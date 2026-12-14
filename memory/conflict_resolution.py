"""上下文前的确定性冲突处理：区分已知失效值与待澄清信息，不让旧摘要直接覆盖当前事实。"""
import re


_ATTRIBUTE_LABELS = {
    "device_model": "设备型号",
    "floor_type": "地面类型",
    "pet_status": "养宠情况",
    "reply_style": "回答风格",
    "note:budget:accessories": "配件预算",
    "note:budget:device": "购机预算",
    "note:budget:purchase": "采购预算",
}
_NAMED_ENTITIES = {"客厅", "卧室", "书房", "厨房", "阳台"}


def _clarification_subject(row):
    """把待澄清记录的属性/对象转为可读名称；未知属性使用通用名称，不暴露内部键。"""
    attribute = row.get("attribute") or row.get("memory_key", "")
    label = _ATTRIBUTE_LABELS.get(attribute)
    if label is None:
        label = "偏好或笔记内容" if attribute.startswith("note:") else "记忆内容"
    entity = row.get("entity_id", "profile")
    # profile表示用户层面的信息；不把它或存储键中的哈希显示在澄清回复里。
    return f"{entity}的{label}" if entity in _NAMED_ENTITIES else label


def clarification_message(facts):
    """由召回层和聊天服务复用，按待澄清记录生成直接回复，不访问存储或调用模型。

    facts可混合普通事实与处理标记；只消费needs_clarification为真的记录。
    属性冲突按对象/属性合并，多设备对象不明单独询问；无标记返回空串。
    未知属性降为通用名称，不把记忆正文、型号值或内部ID当作已确认结论输出。
    """
    subjects = []
    multiple_devices = False
    for row in facts:
        if not row.get("needs_clarification"):
            continue
        # 多台设备本身可以同时正确；只有本轮未指明对象，不能称为事实矛盾。
        if (row.get("clarification_reason") == "multiple_devices"
                or row.get("memory_key") == "device_selection"):
            multiple_devices = True
        else:
            subjects.append(_clarification_subject(row))
    messages = []
    if subjects:
        # 同一冲突可能有多条来源记录；只询问一次，也保留不同属性/对象的澄清目标。
        subjects = list(dict.fromkeys(subjects))
        messages.append(f"关于{'、'.join(subjects)}，现有记录存在冲突，请确认以哪条信息为准。")
    if multiple_devices:
        messages.append("您有多台设备，请说明本次指的是哪台设备。")
    return "\n".join(messages)


def sanitize_reference(text, superseded):
    """只遮蔽已知旧值的字面出现，不声称能理解所有自然语言矛盾；数据库原文始终不变。"""
    result = text
    for value in superseded:
        pattern = re.escape(value)
        if value.isascii():
            pattern = r"(?<![A-Za-z0-9_-])" + pattern + r"(?![A-Za-z0-9_-])"
        result = re.sub(pattern, "[该历史值已更正或停用]", result)
    return result
