"""验证断线后的只读状态查询、结果复用、权限隔离和恢复资格，不调用真实模型。"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import update
from sqlalchemy.exc import SQLAlchemyError

from api.chat import router as chat_router
from api.memory import router as memory_router
from api.deps import get_chat_service
from db.memory_schema import conversations
from memory.archive import MemoryArchive
from tests.memory_helpers import complete, service
from utils.security import create_token


def make_status_app(chat):
    """装配真实JWT依赖与聊天/状态路由，只注入临时SQL聊天服务。"""
    app = FastAPI()
    app.include_router(chat_router)
    app.include_router(memory_router)
    app.dependency_overrides[get_chat_service] = lambda: chat
    return app


def test_completed_result_is_reused_without_executing_agent(repository, authenticated_accounts):
    """完成后多次GET均复用同一条回答；重复POST仍409，不能跨用户或会话取回结果。"""
    async def run():
        """先真正写入一轮，再禁用Agent，证明状态查询不产生第二次执行。"""
        chat = service(repository)
        turn = await complete(chat, "status", "查询设备", request_id="same-request")
        chat.agent.execute_stream = Mock(side_effect=AssertionError("must not execute"))
        headers = {"Authorization": "Bearer " + create_token("1001")}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_status_app(chat)), base_url="http://test") as client:
            path = "/conversations/status/requests/same-request"
            for attempt in range(2):
                response = await client.get(path, headers=headers)
                assert response.status_code == 200
                assert response.json() == {"request_id": "same-request", "status": "completed", "answer": "测试回答", "resumable": False}
                assert "turn_id" not in response.text and turn.turn_id not in response.text
            duplicate = await client.post("/chat", json={"message": "查询设备", "session_id": "status", "request_id": "same-request"}, headers=headers)
            assert duplicate.status_code == 409
            assert (await client.get(path, headers={"Authorization": "Bearer " + create_token("1002")})).status_code == 404
            assert (await client.get("/conversations/other/requests/same-request", headers=headers)).status_code == 404
            assert (await client.get(path)).status_code in (401, 403)
        assert len(repository.history(turn.scope, "1001")) == 2
        chat.agent.execute_stream.assert_not_called()

    asyncio.run(run())


def test_running_status_does_not_restart_or_release_original_request(repository):
    """正在执行只返回running；不返回半截答案，不占新租约，也不结束原请求。"""
    async def run():
        """保持原租约有效，查询状态后确认其他执行者仍不能取得处理权。"""
        chat = service(repository)
        turn = await chat.open_turn("running", "原问题", "1001", "running-request")
        try:
            result = await chat.request_status("running", "running-request", "1001")
            assert result == {"request_id": "running-request", "status": "running", "answer": None, "resumable": False}
            assert repository.request(turn.scope, "1001", "running-request")["status"] == "running"
            assert not repository.claim(turn.scope, "1001", "running", "other-owner", 120)
        finally:
            await chat.close_turn(turn)

    asyncio.run(run())


def test_failed_resume_requires_latest_request_current_memory_and_checkpoint(repository):
    """失败须同时满足最后一轮、遗忘版本有效、检查点存在；不能仅凭一个resumable提示放行。"""
    async def run():
        """通过真实记忆删除与后续问答改变恢复资格，检查点本身用可控替身。"""
        chat = service(repository)
        chat.agent.checkpointer = SimpleNamespace(aget_tuple=AsyncMock(return_value=object()))
        failed = await chat.open_turn("failed", "我用的是X10", "1001", "failed-request")
        await chat.close_turn(failed)
        assert (await chat.request_status("failed", "failed-request", "1001"))["resumable"]
        memory = repository.list_memories("1001")[0]
        repository.delete_memory("1001", memory["id"])
        assert not (await chat.request_status("failed", "failed-request", "1001"))["resumable"]
        chat.agent.checkpointer = None
        await complete(chat, "failed", "后来的问题", request_id="later-request")
        chat.agent.checkpointer = SimpleNamespace(aget_tuple=AsyncMock(return_value=object()))
        assert not (await chat.request_status("failed", "failed-request", "1001"))["resumable"]

    asyncio.run(run())


def test_failed_request_without_checkpoint_cannot_resume(repository):
    """SQL失败记录仍可查询，但没有持久快照时明确返回不可恢复。"""
    async def run():
        """关闭未生成答案的一轮，检查默认无检查点Agent的返回。"""
        chat = service(repository)
        turn = await chat.open_turn("no-checkpoint", "原问题", "1001", "request")
        await chat.close_turn(turn)
        chat.agent.checkpointer = SimpleNamespace(aget_tuple=AsyncMock(return_value=None))
        result = await chat.request_status("no-checkpoint", "request", "1001")
        assert result["status"] == "failed" and not result["resumable"]

    asyncio.run(run())


def test_expired_running_is_reported_as_failed_without_mutating_active_state(repository):
    """进程退出遗留的running租约过期后可进入恢复判断；只读查询不提前写状态或拿锁。"""
    async def run():
        """显式模拟SQL租约过期，检查真正重新claim后才将旧running标成failed。"""
        chat = service(repository)
        chat.agent.checkpointer = SimpleNamespace(aget_tuple=AsyncMock(return_value=object()))
        turn = await chat.open_turn("expired", "原问题", "1001", "expired-request")
        with repository.engine.begin() as connection:
            connection.execute(update(conversations).where(conversations.c.scope == repository.scope_key(turn.scope)).values(lease_until=0))
        result = await chat.request_status("expired", "expired-request", "1001")
        assert result["status"] == "failed" and result["resumable"]
        assert repository.request(turn.scope, "1001", "expired-request")["status"] == "running"
        assert repository.claim(turn.scope, "1001", "expired", "next-owner", 120)
        assert repository.request(turn.scope, "1001", "expired-request")["status"] == "failed"
        repository.release(turn.scope, "next-owner")
        await chat.close_turn(turn)

    asyncio.run(run())


def test_completed_cold_archive_is_restored_and_corruption_is_not_hidden(repository, tmp_path):
    """完成回答归档后仍能取回；归档损坏时报明确异常，不能返回completed加空答案。"""
    async def run():
        """沿用真实归档流程，查询原请求时只恢复该轮关联正文。"""
        repository.clock = Mock(return_value=100)
        chat = service(repository)
        for request_id in ("first", "second", "third"):
            await complete(chat, "archive-status", "问题" + request_id, request_id=request_id)
        repository.clock.return_value = 100 + 100 * 86400
        archive = MemoryArchive(repository, tmp_path / "archives")
        assert archive.archive(100 + 10 * 86400, apply=True)["eligible_messages"] == 2
        chat.history_retriever.archive = archive
        assert (await chat.request_status("archive-status", "first", "1001"))["answer"] == "测试回答"
        next(archive.directory.glob("*.gz")).write_bytes(b"corrupted")
        from memory.history_retrieval import HistoryArchiveError
        with pytest.raises(HistoryArchiveError):
            await chat.request_status("archive-status", "first", "1001")

    asyncio.run(run())


def test_status_database_failure_returns_public_503(repository, authenticated_accounts, monkeypatch):
    """状态查询失败返回503和公开说明，不能把SQL异常细节发送给用户。"""
    async def run():
        """替换SQL入口注入错误，HTTP路由与鉴权仍使用真实实现。"""
        chat = service(repository)
        monkeypatch.setattr(repository, "request_snapshot", Mock(side_effect=SQLAlchemyError("internal-secret")))
        headers = {"Authorization": "Bearer " + create_token("1001")}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_status_app(chat)), base_url="http://test") as client:
            response = await client.get("/conversations/session/requests/request", headers=headers)
            assert response.status_code == 503 and "internal-secret" not in response.text

    asyncio.run(run())
