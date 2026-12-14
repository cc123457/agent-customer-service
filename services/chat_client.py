"""页面的聊天传输流程：新请求发送一次，断线后先查状态再决定取结果、等待或恢复。"""
import json
from urllib.parse import quote

import requests


def _error_detail(response):
    """提取后端公开的错误说明；非JSON响应只返回通用提示，不把网关原文直接展示给用户。"""
    try:
        payload = response.json()
        return str(payload.get("detail", "请稍后重试")) if isinstance(payload, dict) else "请稍后重试"
    except ValueError:
        return "请稍后重试"


def stream_request(base_url, token, session_id, pending, check_status=False):
    """输入已保留的request_id和原问题，产出页面事件；网络异常抛给页面并保留待处理请求。

    check_status=True时先GET：完成则复用答案，运行中只提示等待，失败且可恢复才POST恢复。
    找不到记录时复用同一ID重发原问题；409/服务暂不可用不清掉ID，不盲目启动新的一轮。
    只有收到DONE且没有error，页面才确认本次完成；提前断流明确抛错而非假装成功。
    """
    request_id = pending["request_id"]
    request_path = (f"/conversations/{quote(session_id, safe='')}/requests/"
                    f"{quote(request_id, safe='')}")
    headers = {"Authorization": f"Bearer {token}"}
    endpoint = "/chat"
    body = {"message": pending["message"], "session_id": session_id, "request_id": request_id}
    if check_status:
        with requests.get(base_url + request_path, headers=headers, timeout=(5, 10)) as response:
            if response.status_code == 200:
                status = response.json()
                if not isinstance(status, dict) or status.get("request_id") != request_id:
                    raise ValueError("请求状态与当前请求不一致")
                if status.get("status") == "completed":
                    answer = status.get("answer")
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("已完成请求缺少有效回答")
                    yield {"type": "answer", "content": answer}
                    yield {"type": "done"}
                    return
                if status.get("status") == "running":
                    yield {"type": "pending", "content": "原请求仍在处理中，请稍后查询，无需重新输入问题。"}
                    return
                if status.get("status") != "failed":
                    raise ValueError("后端返回了未知请求状态")
                if status.get("resumable") is not True:
                    yield {"type": "unavailable", "content": "本次请求无法从检查点继续，原问题已保留在页面，请重新提问。"}
                    return
                endpoint, body = request_path + "/resume", None
            elif response.status_code != 404:
                yield {"type": "pending", "content": f"暂未取得请求状态（{response.status_code}）：{_error_detail(response)}"}
                return
            # 404也可能发生在第一次请求尚未归档时；重发仍由服务端租约与去重保护。
    with requests.post(base_url + endpoint, json=body, headers=headers, stream=True, timeout=(5, 120)) as response:
        if response.status_code != 200:
            event_type = "pending" if response.status_code == 409 or response.status_code >= 500 else "unavailable"
            yield {"type": event_type, "content": f"请求未完成（{response.status_code}）：{_error_detail(response)}"}
            return
        answer_parts = []
        failed = False
        for line in response.iter_lines():
            if not line.startswith(b"data: "):
                continue
            payload = line[6:]
            if payload == b"[DONE]":
                if not failed and not "".join(answer_parts).strip():
                    raise ValueError("响应结束但没有有效回答")
                yield {"type": "done"}
                return
            event = json.loads(payload)
            if not isinstance(event, dict) or event.get("type") not in ("action", "answer", "error"):
                raise ValueError("聊天响应事件无效")
            if not isinstance(event.get("content"), str):
                raise ValueError("聊天响应正文无效")
            if event["type"] == "answer":
                answer_parts.append(event["content"])
            elif event["type"] == "error":
                failed = True
            yield event
    raise requests.ConnectionError("连接在完成标记之前中断")
