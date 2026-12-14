"""校验Embedding批量限制与聊天SDK重试边界，网络响应均受控，不调用收费模型。"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest


def test_embedding_sdk_splits_large_input_without_losing_vectors():
    """真实SDK须将21条文本分成不超过10条的批次，返回顺序与数量仍完整。"""
    from model.factory import embed_model
    batches = []

    def create(input, **kwargs):
        """模拟服务端的10条上限；不发送真实请求，只替换SDK最末端HTTP客户端。"""
        assert len(input) <= 10
        batches.append(list(input))
        return {"data": [{"embedding": [float(text), 1.0]} for text in input]}

    model = embed_model.model_copy(update={"client": SimpleNamespace(create=create)})
    vectors = model.embed_documents([str(index) for index in range(21)])
    assert [len(batch) for batch in batches] == [10, 10, 1]
    assert [vector[0] for vector in vectors] == list(range(21))


@pytest.mark.parametrize("failure", ["connection", "timeout", "server", "auth", "exhausted"])
def test_chat_sdk_retries_only_transient_errors(monkeypatch, failure):
    """真实聊天SDK接收模拟HTTP响应：验证暂时性错误重试、鉴权不重试及重试上限，不联网。"""
    import openai
    import openai._base_client as sdk_module
    from model import factory
    from langchain_openai import ChatOpenAI

    attempts = []

    def respond(request):
        """首次注入指定故障，后续返回合法聊天响应；exhausted持续返回503。"""
        attempts.append(request)
        if failure == "auth":
            return httpx.Response(401, json={"error": {"message": "test denied", "type": "authentication_error"}})
        if failure == "exhausted" or (failure == "server" and len(attempts) == 1):
            return httpx.Response(503, json={"error": {"message": "test unavailable", "type": "server_error"}})
        if len(attempts) == 1 and failure == "connection":
            raise httpx.ConnectError("test disconnected", request=request)
        if len(attempts) == 1 and failure == "timeout":
            raise httpx.ReadTimeout("test timeout", request=request)
        return httpx.Response(200, json={
            "id": "chat-test", "object": "chat.completion", "created": 0, "model": "offline-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "恢复成功"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        def build_client(**options):
            """保留工厂传入的超时和次数，仅替换HTTP传输以防止真实请求。"""
            return ChatOpenAI(**options, http_client=http_client)

        monkeypatch.setattr(factory, "ChatOpenAI", build_client)
        monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test-key")
        monkeypatch.setenv("DASHSCOPE_BASE_URL", "http://offline.test/v1")
        monkeypatch.setattr(sdk_module.time, "sleep", lambda seconds: None)
        model = factory.ChatModelFactory().generator()
        assert model.request_timeout == factory.rag_conf["chat_timeout_seconds"] == 20
        assert model.max_retries == factory.rag_conf["chat_max_retries"] == 2
        if failure in ("auth", "exhausted"):
            expected_error = openai.AuthenticationError if failure == "auth" else openai.InternalServerError
            with pytest.raises(expected_error):
                model.invoke("测试")
            assert len(attempts) == (1 if failure == "auth" else 3)
        else:
            assert model.invoke("测试").content == "恢复成功"
            assert len(attempts) == 2


@pytest.mark.parametrize("failure", ["timeout", "auth", "exhausted"])
def test_async_chat_sdk_obeys_same_retry_limit(monkeypatch, failure):
    """真实异步聊天SDK也须遵守暂时性错误重试与鉴权立即失败，避免只验证同步路径。"""
    import openai
    import openai._base_client as sdk_module
    from model import factory
    from langchain_openai import ChatOpenAI

    attempts = []

    def respond(request):
        """控制HTTP边界：首个请求超时后成功，或持续返回鉴权/服务错误。"""
        attempts.append(request)
        if failure in ("auth", "exhausted"):
            return httpx.Response(401 if failure == "auth" else 503,
                                  json={"error": {"message": "offline test error"}})
        if len(attempts) == 1:
            raise httpx.ReadTimeout("test timeout", request=request)
        return httpx.Response(200, json={
            "id": "chat-test", "object": "chat.completion", "created": 0, "model": "offline-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "异步恢复成功"}, "finish_reason": "stop"}],
        })

    async def run():
        """注入异步HTTP客户端并调用ainvoke，退出时关闭测试连接。"""
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
            def build_client(**options):
                """保留工厂配置，只把真实外网传输替换为受控HTTP响应。"""
                return ChatOpenAI(**options, http_async_client=http_client)

            monkeypatch.setattr(factory, "ChatOpenAI", build_client)
            model = factory.ChatModelFactory().generator()
            if failure == "timeout":
                assert (await model.ainvoke("测试")).content == "异步恢复成功"
                assert len(attempts) == 2
            else:
                expected = openai.AuthenticationError if failure == "auth" else openai.InternalServerError
                with pytest.raises(expected):
                    await model.ainvoke("测试")
                assert len(attempts) == (1 if failure == "auth" else 3)

    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "http://offline.test/v1")
    monkeypatch.setattr(sdk_module.anyio, "sleep", AsyncMock())
    asyncio.run(run())
