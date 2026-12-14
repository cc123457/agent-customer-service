"""页面传输与恢复验收：模拟HTTP/SSE，不调用模型，也不依赖真实后端进程。"""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from services import chat_client


class Response:
    """提供requests响应所需的上下文与流接口，测试只控制网络边界。"""

    def __init__(self, status=200, payload=None, events=(), done=True):
        """指定HTTP码、JSON和事件序列；done=False模拟连接提前结束。"""
        self.status_code, self.payload, self.events, self.done = status, payload, events, done

    def __enter__(self):
        """返回响应替身供with语句消费。"""
        return self

    def __exit__(self, *errors):
        """测试替身无需关闭真实连接，不吞掉消费过程异常。"""
        return False

    def json(self):
        """返回预设JSON，供状态接口或公开错误说明使用。"""
        return self.payload

    def iter_lines(self):
        """产出真实格式SSE字节行，必要时故意省略完成标记。"""
        for event in self.events:
            yield b"data: " + json.dumps(event, ensure_ascii=False).encode()
        if self.done:
            yield b"data: [DONE]"


PENDING = {"request_id": "request-1", "message": "原问题"}


@pytest.mark.parametrize("status", ["running", "completed", "failed", "missing", "unavailable"])
def test_recovery_chooses_one_path_after_status_query(monkeypatch, status):
    """运行中只等，完成只取结果，可恢复失败走resume，404才复用ID重发，503保留待查询。"""
    payload = {"request_id": "request-1", "status": status, "answer": "已保存答案", "resumable": True}
    get_status = 404 if status == "missing" else 503 if status == "unavailable" else 200
    get = Mock(return_value=Response(get_status, payload))
    post = Mock(return_value=Response(events=[{"type": "answer", "content": "新取得答案"}]))
    monkeypatch.setattr(chat_client.requests, "get", get)
    monkeypatch.setattr(chat_client.requests, "post", post)
    events = list(chat_client.stream_request("http://test", "token", "session", PENDING, check_status=True))
    get.assert_called_once()
    if status in ("running", "completed", "unavailable"):
        post.assert_not_called()
        assert events[0]["type"] == ("answer" if status == "completed" else "pending")
        if status == "completed":
            assert events == [{"type": "answer", "content": "已保存答案"}, {"type": "done"}]
    else:
        post.assert_called_once()
        if status == "failed":
            assert post.call_args.args[0].endswith("/requests/request-1/resume")
            assert post.call_args.kwargs["json"] is None
        else:
            assert post.call_args.args[0].endswith("/chat")
            assert post.call_args.kwargs["json"] == {"message": "原问题", "session_id": "session", "request_id": "request-1"}


def test_unrecoverable_failure_does_not_automatically_create_new_request(monkeypatch):
    """无检查点时说明无法继续，不偷偷换ID重跑可能已执行过的业务。"""
    monkeypatch.setattr(chat_client.requests, "get", Mock(return_value=Response(payload={
        "request_id": "request-1", "status": "failed", "resumable": False,
    })))
    post = Mock()
    monkeypatch.setattr(chat_client.requests, "post", post)
    events = list(chat_client.stream_request("http://test", "token", "session", PENDING, True))
    assert events[0]["type"] == "unavailable"
    post.assert_not_called()


@pytest.mark.parametrize("status", [409, 503])
def test_http_conflict_or_unavailability_keeps_request_pending(monkeypatch, status):
    """重复或服务暂不可用不冒充完成，页面收到pending后保留同一ID。"""
    monkeypatch.setattr(chat_client.requests, "post", Mock(return_value=Response(status, {"detail": "稍后再试"})))
    events = list(chat_client.stream_request("http://test", "token", "session", PENDING))
    assert len(events) == 1 and events[0]["type"] == "pending"


def test_missing_done_is_connection_failure_not_success(monkeypatch):
    """即使已收到部分回答，连接无DONE结束也要保留恢复机会。"""
    monkeypatch.setattr(chat_client.requests, "post", Mock(return_value=Response(
        events=[{"type": "answer", "content": "部分回答"}], done=False,
    )))
    events = chat_client.stream_request("http://test", "token", "session", PENDING)
    assert next(events)["content"] == "部分回答"
    with pytest.raises(requests.ConnectionError):
        next(events)


@pytest.mark.parametrize("events", [[], [{"type": "answer", "content": 42}], [{"type": "answer", "content": " "}]])
def test_invalid_or_empty_stream_is_not_confirmed_as_completed(monkeypatch, events):
    """无有效答案或事件正文类型错误时保留待确认状态，不能仅因DONE就清掉原请求。"""
    monkeypatch.setattr(chat_client.requests, "post", Mock(return_value=Response(events=events)))
    with pytest.raises(ValueError):
        list(chat_client.stream_request("http://test", "token", "session", PENDING))


@pytest.mark.parametrize("failure", ["connection", "conflict", "stream-error"])
def test_streamlit_keeps_same_question_and_id_until_completed(monkeypatch, failure):
    """真实Streamlit页面经历断线/409/error后仍保留按钮，查询完成只替换原回答而不追加问答。"""
    from streamlit.testing.v1 import AppTest
    calls = []

    def scripted_stream(base_url, token, session_id, pending, check_status=False):
        """第一次注入故障，第二次仍运行，第三次返回已保存答案。"""
        calls.append((dict(pending), check_status))
        if len(calls) == 1:
            if failure == "connection":
                raise requests.ConnectionError("test disconnect")
            if failure == "conflict":
                yield {"type": "pending", "content": "原请求仍在处理"}
            else:
                yield {"type": "error", "content": "本轮执行失败"}
                yield {"type": "done"}
        elif len(calls) == 2:
            yield {"type": "pending", "content": "仍在处理，请稍后查询"}
        else:
            yield {"type": "answer", "content": "已保存的完整回答"}
            yield {"type": "done"}

    monkeypatch.setattr(chat_client, "stream_request", scripted_stream)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10)
    app.session_state["token"] = "test-token"
    app.run()
    app.chat_input[0].set_value("原问题").run()
    assert not app.exception
    original = dict(app.session_state["pending_request"])
    assert original["message"] == "原问题" and len(app.session_state["messages"]) == 2
    app.button[0].click().run()
    assert not app.exception and app.session_state["pending_request"] == original
    app.button[0].click().run()
    assert not app.exception and app.session_state["pending_request"] is None
    assert app.session_state["messages"] == [
        {"role": "user", "content": "原问题"}, {"role": "assistant", "content": "已保存的完整回答"},
    ]
    assert [check_status for pending, check_status in calls] == [False, True, True]
    assert all(pending["request_id"] == original["request_id"] for pending, check_status in calls)
