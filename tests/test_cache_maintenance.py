"""维护任务在真实SQL上预览/激活计划，后台循环不会因健康检查额外创建仓库。"""
import asyncio
from unittest.mock import Mock

import pytest

from db.fact_cache_outbox import pending_events
from memory.cache_maintenance import cache_maintenance_loop, maintain_fact_cache
from memory.fact_rules import effective_timestamp
from tests.memory_helpers import complete, service


def test_preview_keeps_future_plan_and_apply_activates(repository):
    """预览不改变事实/版本/待办；显式apply激活已到期计划并保留没有Redis时的可靠待办。"""
    before = effective_timestamp("2026-12-01") - 10
    repository.clock = Mock(return_value=before)

    async def seed():
        """通过聊天服务存当前型号和带原文日期的未来计划，不调用真实模型。"""
        chat = service(repository)
        await complete(chat, "maintenance", "我用的是X10")
        await complete(chat, "maintenance", "从2026-12-01起，我换成X20")
    asyncio.run(seed())
    original_version = repository.memory_version("1001")
    repository.clock.return_value = before + 11
    preview = maintain_fact_cache(repository)
    assert preview["applied"] is False and preview["due_users"] == 1
    # active_memories会主动激活计划，不能拿它验证“预览没有写入”；直接读取本轮持久版本。
    from sqlalchemy import select
    from db.memory_schema import memory_cache_versions
    with repository.engine.connect() as connection:
        assert connection.execute(select(memory_cache_versions.c.version).where(
            memory_cache_versions.c.user_id == "1001")).scalar_one() == original_version
    applied = maintain_fact_cache(repository, apply=True)
    assert applied["applied"] is True
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X20"
    assert repository.memory_version("1001") > original_version
    assert pending_events(repository, user_id="1001")[0]["version"] == repository.memory_version("1001")


def test_background_loop_does_not_initialize_repository(monkeypatch):
    """未处理过聊天/记忆请求的进程只等待停止事件，不为维护创建数据库或连接模型服务。"""
    from db import memory_factory
    getter = Mock(return_value=None)
    constructor = Mock(side_effect=AssertionError("维护不应主动组装数据库"))
    monkeypatch.setattr(memory_factory, "get_initialized_repository", getter)
    monkeypatch.setattr(memory_factory, "get_memory_repository", constructor)

    async def run():
        """给循环一次调度机会再停止，验证任务能够正常结束且没有初始化副作用。"""
        stop = asyncio.Event()
        task = asyncio.create_task(cache_maintenance_loop(stop, {"interval_seconds": .01}))
        await asyncio.sleep(0)
        stop.set()
        await asyncio.wait_for(task, timeout=1)
    asyncio.run(run())
    getter.assert_called()
    constructor.assert_not_called()


def test_mysql_old_snapshot_cannot_lose_forget_epoch_increment(repository):
    """真实MySQL RR事务保留旧快照时，原子写仍叠加另一事务的遗忘递增，不覆盖新版本。"""
    if repository.engine.dialect.name != "mysql":
        pytest.skip("此用例专测MySQL可重复读的旧快照")
    from db.memory_privacy import advance_epoch, epoch
    user = "epoch_old_snapshot"
    with repository.engine.connect().execution_options(isolation_level="REPEATABLE READ") as reader:
        with reader.begin():
            assert epoch(reader, user) == 0
            with repository.engine.begin() as writer:
                assert advance_epoch(writer, user) == 1
            assert epoch(reader, user) == 0  # 证明事务的普通SELECT确实仍看到旧快照。
            assert advance_epoch(reader, user) == 2
    with repository.engine.connect() as connection:
        assert epoch(connection, user) == 2


def test_bad_due_plan_does_not_block_other_users_or_outbox(repository, monkeypatch):
    """单个计划失败后继续其他用户，并始终尝试投递独立的缓存失效待办。"""
    from db import memory_schedule
    from sqlalchemy import insert
    from db.memory_extensions import scheduled_facts
    repository.clock = Mock(return_value=100)

    async def seed():
        """先保存两位合成用户的真实原文ID，让计划来源外键在SQLite和MySQL中都有效。"""
        chat = service(repository)
        return [await complete(chat, "plan-source", "计划原话", user=user)
                for user in ("bad_plan_user", "good_plan_user")]
    sources = asyncio.run(seed())
    # 本例只测批次隔离；候选正文的业务提取/激活由已有真实事务用例覆盖。
    with repository.engine.begin() as connection:
        for user, turn in zip(("bad_plan_user", "good_plan_user"), sources):
            connection.execute(insert(scheduled_facts).values(
                id=user, user_id=user, storage_key="device_model", source_message_id=turn.user_message_id,
                effective_at=99, candidate_json="{}", source="测试计划", status="pending",
            ))
    attempted = []

    def activate(repo, user):
        """记录各用户被尝试，坏计划抛错，验证它不能阻断后续独立工作。"""
        attempted.append(user)
        if user == "bad_plan_user":
            raise ValueError("故意损坏的计划")
    monkeypatch.setattr(memory_schedule, "activate_due", activate)
    delivery = Mock(return_value={"processed": 1})
    monkeypatch.setattr(repository, "flush_cache_outbox", delivery)
    result = maintain_fact_cache(repository, apply=True)
    assert set(attempted) == {"bad_plan_user", "good_plan_user"}
    assert result["activation_errors"] == {"ValueError": 1}
    assert result["outbox"]["processed"] == 1
    delivery.assert_called_once()


def test_cli_preview_does_not_initialize_or_migrate_legacy_deletions(repository):
    """真实库中预留旧软删除，预览后仍没有新增遗忘屏障/版本，防止预览触发initialize迁移。"""
    from sqlalchemy import select, update
    from db.memory_schema import memories, memory_cache_versions
    from db.memory_extensions import forget_rules
    from scripts.maintain_fact_cache import preview

    async def seed():
        """先保存有来源的事实，之后只模拟旧版软删除状态，不执行现版遗忘逻辑。"""
        await complete(service(repository), "preview-legacy", "我用的是X10")
    asyncio.run(seed())
    with repository.engine.begin() as connection:
        connection.execute(update(memories).where(memories.c.user_id == "1001").values(status="deleted"))
    with repository.engine.connect() as connection:
        before = connection.execute(select(memory_cache_versions.c.version).where(
            memory_cache_versions.c.user_id == "1001")).scalar_one()
    result = preview(repository.engine.url, 20)
    assert result["applied"] is False and result["schema_ready"] is True
    with repository.engine.connect() as connection:
        assert connection.execute(select(forget_rules).where(forget_rules.c.user_id == "1001")).first() is None
        assert connection.execute(select(memory_cache_versions.c.version).where(
            memory_cache_versions.c.user_id == "1001")).scalar_one() == before


def test_preview_missing_sqlite_does_not_create_file(tmp_path):
    """不存在的SQLite只报告未初始化，不创建数据库文件或记忆表。"""
    from scripts.maintain_fact_cache import preview
    target = tmp_path / "not-created.db"
    result = preview("sqlite:///" + target.as_posix(), 20)
    assert result["database_exists"] is False and result["applied"] is False
    assert not target.exists()


def test_deployment_enable_switch_overrides_yaml_without_agent(tmp_path, monkeypatch):
    """环境启用开关覆盖默认关闭；只有一套旁路实现，不创建模型或Agent。"""
    from db.memory_factory import _build_repository
    from utils.config_handler import memory_conf
    import utils.redis_client
    monkeypatch.setitem(memory_conf, "fact_cache", {"enabled": False})
    monkeypatch.setenv("MEMORY_FACT_CACHE_ENABLED", "true")
    monkeypatch.setattr(utils.redis_client, "get_fact_cache_client", lambda: Mock())
    repository = _build_repository.__wrapped__("sqlite:///" + (tmp_path / "factory-mode.db").as_posix())
    try:
        assert repository.fact_cache is not None
    finally:
        repository.engine.dispose()


def test_cleanup_factory_ignores_disabled_read_cache(monkeypatch):
    """读取禁用但保留URL时仍可清理本人单键；连接由装配层注入，不实际连接Redis。"""
    from db.memory_factory import get_fact_cache_for_cleanup
    from utils.config_handler import memory_conf
    import utils.redis_client
    cache_client = Mock()
    monkeypatch.setenv("FACT_CACHE_REDIS_URL", "redis://configured-cache:6380/0")
    monkeypatch.setitem(memory_conf, "fact_cache", {"enabled": False, "key_prefix": "cleanup:test"})
    clients = Mock(return_value=cache_client)
    monkeypatch.setattr(utils.redis_client, "get_fact_cache_client", clients)
    cache = get_fact_cache_for_cleanup()
    assert cache._key_prefix == "cleanup:test"
    clients.assert_called_once()


def test_background_cleanup_is_lazy_and_bounded(repository):
    """真实SQL没有待办时不组装清理组件；删除产生pending后才调用，且每批最多5项。"""
    from db.memory_lifecycle import delete_conversation
    from services.chat_service import ChatService
    provider = Mock()
    maintain_fact_cache(repository, apply=True, cleanup_provider=provider)
    provider.assert_not_called()

    async def seed():
        """保存一轮完整原文，删除入口据此创建真实清理任务，不触发模型。"""
        await complete(service(repository), "cleanup-lazy", "我用的是X10")
    asyncio.run(seed())
    scope = ChatService.session_scope("1001", "cleanup-lazy")
    job = delete_conversation(repository, scope, "1001")
    assert job
    provider.return_value.retry.return_value = [{"cleanup": "pending"}]
    result = maintain_fact_cache(repository, limit=20, apply=True, cleanup_provider=provider)
    provider.assert_called_once()
    provider.return_value.retry.assert_called_once_with(5)
    assert result["cleanup"] == {"attempted": 1, "done": 0}
