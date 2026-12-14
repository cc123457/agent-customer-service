"""单用户旁路缓存回归：真实SQL/Redis，无模型调用，覆盖旧机制保护的实际业务行为。"""
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import pytest
from redis.exceptions import ConnectionError
from sqlalchemy import event, select

from db.fact_cache_outbox import cache_outbox, pending_events
from db.memory_repository import MemoryRepository
from memory.archive import MemoryArchive
from memory.fact_cache import MAX_FACT_ROWS, RedisFactCache
from memory.fact_rules import effective_timestamp
from memory.lifecycle import MemoryLifecycle
from tests.memory_helpers import complete, service


@pytest.fixture
def cache(fact_cache_redis):
    """独立测试Redis仅使用随机前缀；不创建目录，不触碰业务6379或清空整个实例。"""
    prefix = "memory:pytest_aside:" + uuid4().hex
    instance = RedisFactCache(fact_cache_redis, key_prefix=prefix, ttl_jitter_seconds=0, retry_cooldown=0)
    yield instance
    for key in fact_cache_redis.scan_iter(match=prefix + ":*"):
        fact_cache_redis.delete(key)


def seed(repository, text="我用的是X10，我家是木地板", user="1001", session="facts"):
    """通过现有聊天事务保存带来源的事实；服务使用测试Agent，不请求真实模型。"""
    return asyncio.run(complete(service(repository), session, text, user=user))


def key_for(repository, cache, user="1001"):
    """生成本测试用户的稳定键，便于证明不同字段查询共用一份缓存。"""
    return cache.cache_key(repository._cache_partition, user)


def test_miss_then_hit_share_one_key_for_all_fields(repository, cache, redis_client):
    """冷读一次加载全部固定事实，查询不同字段/limit仍命中同一键，控制实例没有事实目录。"""
    repository.fact_cache = cache
    seed(repository)
    model = repository.search_memories("1001", keys=["device_model"], limit=1)
    floor = repository.search_memories("1001", keys=["floor_type"], limit=20)
    assert model[0]["value"] == "X10" and floor[0]["value"] == "木地板"
    assert cache.stats("1001")["sql_loads"] == 1 and cache.stats("1001")["hits"] == 1
    assert list(cache._redis.scan_iter(match=cache._key_prefix + ":*")) == [key_for(repository, cache).encode()]
    assert not list(redis_client.scan_iter(match=cache._key_prefix + ":*"))


def test_warm_read_reuses_request_policy_without_sql(repository, cache):
    """聊天同阶段已读取策略时，暖读无事实/版本SQL；独立调用仍执行自己的SQL遗忘核验。"""
    repository.fact_cache = cache
    seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    policy = repository.access_policy("1001")
    statements = []

    def record(connection, cursor, sql, parameters, context, executemany):
        """仅记录当前引擎的SQL文本，用于验证缓存命中没有重复访问SQL，不保存参数。"""
        statements.append(sql)
    event.listen(repository.engine, "before_cursor_execute", record)
    try:
        assert repository.search_memories("1001", keys=["device_model"], policy=policy)[0]["value"] == "X10"
        assert statements == []
        repository.search_memories("1001", keys=["device_model"])
        assert not any("memory_cache_versions" in sql or "user_memories" in sql for sql in statements)
        assert len(statements) == 2
    finally:
        event.remove(repository.engine, "before_cursor_execute", record)


def test_update_invalidates_entire_bundle_and_outbox_done(repository, cache):
    """更正任一事实删除整份缓存，下一次查到SQL新值；待办只有成功投递后才done。"""
    repository.fact_cache = cache
    seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    seed(repository, "我换成X20了")
    assert not cache._redis.exists(key_for(repository, cache))
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X20"
    with repository.engine.connect() as connection:
        assert connection.execute(select(cache_outbox.c.state).where(cache_outbox.c.user_id == "1001")).scalar_one() == "done"


def test_failed_invalidation_retries_and_current_write_bypasses_cache(repository, cache, monkeypatch):
    """通知失败允许普通读短暂旧值，但更正请求强制SQL；后台退避到期后删除旧缓存。"""
    repository.fact_cache = cache
    seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    original = cache.invalidate
    monkeypatch.setattr(cache, "invalidate", Mock(return_value=False))
    seed(repository, "我换成X20了")
    assert repository.search_memories("1001", keys=["device_model"], require_fresh=True)[0]["value"] == "X20"
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"
    pending = pending_events(repository, user_id="1001")[0]
    assert pending["state"] == "pending" and pending["attempts"] >= 1
    monkeypatch.setattr(cache, "invalidate", original)
    repository.clock = Mock(return_value=pending["next_attempt_at"] + .01)
    assert repository.flush_cache_outbox(user_id="1001")["processed"] == 1
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X20"


def test_crashed_writer_without_cache_keeps_durable_outbox(repository, cache):
    """没有Redis的写进程仍同事务保存待办；后来接入缓存的进程能投递已提交版本。"""
    seed(repository)
    assert pending_events(repository, user_id="1001")
    repository.fact_cache = cache
    assert repository.flush_cache_outbox(user_id="1001")["processed"] == 1
    assert not pending_events(repository, user_id="1001")


def test_transaction_rollback_keeps_facts_and_outbox_unchanged(repository, monkeypatch):
    """在事实版本及待办入库后注入SQL事务异常，证明不能只提交其中一项。"""
    seed(repository)
    before = repository.memory_version("1001")
    old = pending_events(repository, user_id="1001")[0]
    original = repository._advance_memory_version

    def fail_after_enqueue(connection, user_id):
        """让生产入队逻辑真实执行后再失败，验证调用者事务会同时回滚事实/版本/待办。"""
        original(connection, user_id)
        raise RuntimeError("injected transaction failure")
    monkeypatch.setattr(repository, "_advance_memory_version", fail_after_enqueue)
    with pytest.raises(RuntimeError, match="injected"):
        seed(repository, "我换成X20了")
    assert repository.memory_version("1001") == before
    assert pending_events(repository, user_id="1001")[0]["version"] == old["version"]
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"


def test_forget_rejects_stale_cache_when_notification_failed(repository, cache, monkeypatch):
    """用户遗忘后即使旧正文还在Redis，遗忘epoch/来源过滤仍阻止它重新注入。"""
    repository.fact_cache = cache
    seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    monkeypatch.setattr(cache, "invalidate", Mock(return_value=False))
    seed(repository, "忘记我的设备型号")
    assert cache._redis.exists(key_for(repository, cache))
    assert repository.search_memories("1001", keys=["device_model"]) == []


def test_conversation_delete_epoch_blocks_stale_cache_and_cleanup_retries(repository, cache, tmp_path, monkeypatch):
    """整会话删除没有逐事实遗忘规则，也必须拒绝旧缓存；Redis恢复后物理任务可重试完成。"""
    repository.fact_cache = cache
    turn = seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    original = cache.invalidate
    monkeypatch.setattr(cache, "invalidate", Mock(return_value=False))
    lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"))
    assert lifecycle.delete(turn.scope, "1001")["cleanup"] == "pending"
    assert repository.search_memories("1001", keys=["device_model"]) == []
    monkeypatch.setattr(cache, "invalidate", original)
    assert lifecycle.retry()[0]["cleanup"] == "done"
    assert not cache._redis.exists(key_for(repository, cache))


def test_disabled_reading_still_cleans_configured_cache(repository, cache, tmp_path):
    """关闭读取不移除缓存URL，生命周期可以独立取得清理组件，删除本人唯一键。"""
    repository.fact_cache = cache
    turn = seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    repository.fact_cache = None
    lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"), cache_cleanup_provider=lambda: cache)
    assert lifecycle.delete(turn.scope, "1001")["cleanup"] == "done"
    assert not cache._redis.exists(key_for(repository, cache))


def test_users_and_databases_do_not_share_keys(repository, cache, tmp_path):
    """同一Redis区分认证用户和数据库；用户1002或另一SQL库不能读到1001的X10。"""
    repository.fact_cache = cache
    seed(repository)
    seed(repository, "我用的是X20", user="1002")
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"
    assert repository.search_memories("1002", keys=["device_model"])[0]["value"] == "X20"
    other = MemoryRepository("sqlite:///" + (tmp_path / "other.db").as_posix(), fact_cache=cache)
    other.initialize()
    try:
        assert other.search_memories("1001", keys=["device_model"]) == []
    finally:
        other.engine.dispose()


def test_corrupt_or_cross_user_payload_is_rebuilt(repository, cache):
    """缓存结构或归属错误不当成正常命中；从本人SQL重建，记录无效条目。"""
    repository.fact_cache = cache
    seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    key = key_for(repository, cache)
    entry = json.loads(cache._redis.hget(key, "payload"))
    entry["user_id"] = "1002"
    cache._redis.hset(key, "payload", json.dumps(entry))
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"
    assert cache.stats("1001")["invalid_entries"] == 1


def test_fixed_ttl_does_not_slide_on_hit(repository, cache):
    """连续命中不续期，避免漏失效的普通事实无限存活；无需真实等待300秒。"""
    repository.fact_cache = cache
    seed(repository)
    repository.search_memories("1001", keys=["device_model"])
    key = key_for(repository, cache)
    cache._redis.pexpire(key, 5000)
    before = cache._redis.pttl(key)
    repository.search_memories("1001", keys=["floor_type"])
    assert 0 < cache._redis.pttl(key) <= before


def test_empty_snapshot_expires_before_future_plan(repository, cache):
    """未来首次事实尚未生效时也保存next_due，不能用空缓存跨过计划生效点。"""
    repository.fact_cache = cache
    from datetime import datetime
    from memory.fact_rules import BUSINESS_TZ
    date = datetime.fromtimestamp(time.time() + 86400, BUSINESS_TZ).date().isoformat()
    due = effective_timestamp(date)
    repository.clock = Mock(return_value=due - 5)
    cache._wall_clock = repository.clock
    seed(repository, f"从{date}起，我用的是X20")
    assert repository.search_memories("1001", keys=["device_model"]) == []
    entry = json.loads(cache._redis.hget(key_for(repository, cache), "payload"))
    assert entry["expires_at"] == due
    repository.clock.return_value = due + 1
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X20"


def test_redis_failure_falls_back_but_sql_error_propagates(repository, cache, monkeypatch):
    """只吞Redis错误并读取SQL；真正SQL异常直接上抛，不返回空事实冒充成功。"""
    repository.fact_cache = cache
    seed(repository)
    monkeypatch.setattr(cache._redis, "hget", Mock(side_effect=ConnectionError("injected")))
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"
    monkeypatch.setattr(repository, "_fact_snapshot", Mock(side_effect=RuntimeError("sql failure")))
    with pytest.raises(RuntimeError, match="sql failure"):
        repository.search_memories("1001", keys=["device_model"])


def test_oversized_snapshot_is_not_cached(repository, cache):
    """超过正文预算照常返回SQL结果，但不写不完整缓存；回填占位也被释放。"""
    repository.fact_cache = cache
    seed(repository)
    cache.max_payload_bytes = 20
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"
    assert not cache._redis.exists(key_for(repository, cache))
    assert cache.stats("1001")["oversized"] == 1


def test_update_during_sql_load_cancels_old_refill(repository, cache, monkeypatch):
    """真实SQL旧读暂停后更正并失效；旧请求可持其快照，但原标记失效，不能重新回填旧值。"""
    repository.fact_cache = cache
    seed(repository)
    loaded, resume = Event(), Event()
    original = repository._fact_snapshot

    def delayed(user, keys, limit):
        """只暂停本次全字段冷读，SQL事务已结束，不持锁等待另一个请求。"""
        snapshot = original(user, keys, limit)
        if limit == MAX_FACT_ROWS + 1:
            loaded.set()
            assert resume.wait(5)
        return snapshot
    monkeypatch.setattr(repository, "_fact_snapshot", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(repository.search_memories, "1001", keys=["device_model"])
        try:
            assert loaded.wait(5)
            seed(repository, "我换成X20了")
        finally:
            resume.set()
        future.result(timeout=5)
    assert not cache._redis.exists(key_for(repository, cache))
    monkeypatch.setattr(repository, "_fact_snapshot", original)
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X20"
    assert cache.stats("1001")["publication_bypasses"] == 1


def test_eviction_or_new_reservation_rejects_old_token(cache):
    """键被淘汰并被新读者占用后，旧标记不能创建或覆盖缓存；仅操作一个真实Redis键。"""
    key = cache.cache_key("db", "user")
    deadline = time.time() + 30
    assert cache._fill(key, "reserve", "old", deadline=deadline)
    cache._redis.delete(key)
    assert not cache._fill(key, "commit", "old", "old payload", deadline)
    assert cache._fill(key, "reserve", "new", deadline=deadline)
    assert not cache._fill(key, "commit", "old", "old payload", deadline)
    assert cache._redis.hget(key, "token") == b"new"


def test_sql_failure_releases_reservation(cache):
    """SQL加载失败时只撤销本次标记；下一次请求可立即尝试，不空占整个TTL。"""
    loader = Mock(side_effect=RuntimeError("SQL unavailable"))
    with pytest.raises(RuntimeError, match="SQL unavailable"):
        cache.get_or_load("db", "user", loader)
    assert not cache._redis.exists(cache.cache_key("db", "user"))


@pytest.mark.parametrize("replacement", ["new_version", "expired_lease"])
@pytest.mark.parametrize("late_failure", [False, True])
def test_outbox_old_worker_cannot_ack_replacement(repository, cache, monkeypatch, replacement, late_failure):
    """迟到成功/失败均不能确认新版本或新owner的任务；真实SQL领取、真实Redis失效，暂停不占SQL锁。"""
    seed(repository)
    clock = Mock(return_value=time.time())
    repository.clock = clock
    repository.fact_cache = cache
    started, resume = Event(), Event()
    original = cache.invalidate

    def delayed(partition, user_id):
        """暂停旧投递，让另一SQL消费者接管；恢复后只操作本人键，可额外模拟迟到失败。"""
        started.set()
        assert resume.wait(5)
        result = original(partition, user_id)
        if late_failure:
            raise ConnectionError("late notification failure")
        return result

    def outbox_row():
        """取得真实待办当前状态用于CAS对照，不修改租约或返回内存假记录。"""
        with repository.engine.connect() as connection:
            return dict(connection.execute(select(cache_outbox).where(cache_outbox.c.user_id == "1001")).mappings().one())
    monkeypatch.setattr(cache, "invalidate", delayed)
    peer_cache = RedisFactCache(cache._redis, key_prefix=cache._key_prefix)
    peer = MemoryRepository(repository.engine.url, clock=clock)
    peer.initialize()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(repository.flush_cache_outbox, user_id="1001")
            try:
                assert started.wait(5)
                claimed = outbox_row()
                peer.fact_cache = peer_cache
                assert peer.flush_cache_outbox(user_id="1001")["claimed"] == 0
                if replacement == "new_version":
                    peer.fact_cache = None
                    seed(peer, "我换成X20了")
                    peer.fact_cache = peer_cache
                else:
                    clock.return_value = claimed["lease_until"] + .01
                assert peer.flush_cache_outbox(user_id="1001")["processed"] == 1
                completed = outbox_row()
            finally:
                resume.set()
            assert future.result(timeout=5)["superseded"] == 1
        assert outbox_row() == completed and completed["state"] == "done"
    finally:
        peer.engine.dispose()


def test_notes_use_sql_and_do_not_create_fixed_fact_cache(repository, cache):
    """自由笔记关键词沿用SQL，不把全部笔记混入固定事实缓存。"""
    repository.fact_cache = cache
    seed(repository, "记住：阳台插座需要检查")
    rows = repository.search_memories("1001", terms=["阳台"], keys=[])
    assert rows and "阳台" in rows[0]["value"]
    assert not cache._redis.exists(key_for(repository, cache))
    assert cache.stats("1001")["misses"] == 0


def test_overflow_does_not_hide_older_requested_field(repository, cache):
    """超过200条固定候选时不缓存截断前缀，按本次字段SQL重查，仍能取得较早的地面事实。"""
    from sqlalchemy import insert
    from db.memory_schema import memories
    from db.memory_extensions import fact_details
    repository.fact_cache = cache
    seed(repository)
    source = seed(repository, "这是新的设备记录来源", session="more-devices")
    with repository.engine.begin() as connection:
        for index in range(MAX_FACT_ROWS + 1):
            identity = uuid4().hex
            connection.execute(insert(memories).values(id=identity, user_id="1001", memory_key=f"entity-{index}",
                value=f"MODEL{index}", source_message_id=source.user_message_id, status="active", updated_at=repository.clock()))
            connection.execute(insert(fact_details).values(memory_id=identity, attribute="device_model", entity_id=f"device-{index}",
                evidence="合成多设备", valid_at=""))
    # 本例手工准备大量候选，没有走生产写入失效入口；清掉seed时可能建立的缓存后才测超限冷读。
    cache.invalidate(repository._cache_partition, "1001")
    assert repository.search_memories("1001", keys=["floor_type"])[0]["value"] == "木地板"
    assert not cache._redis.exists(key_for(repository, cache))
    assert cache.stats("1001")["oversized"] == 1


def test_deletion_during_sql_load_cannot_refill_or_return_old_fact(repository, cache, tmp_path, monkeypatch):
    """整会话删除发生在SQL旧快照之后，独立查询后取策略必须发现epoch变化，拒绝旧正文与回填。"""
    repository.fact_cache = cache
    turn = seed(repository)
    loaded, resume = Event(), Event()
    original = repository._fact_snapshot

    def delayed(user, keys, limit):
        """只暂停缓存全字段加载，释放SQL事务后允许真实删除提交。"""
        snapshot = original(user, keys, limit)
        if limit == MAX_FACT_ROWS + 1:
            loaded.set()
            assert resume.wait(5)
        return snapshot
    monkeypatch.setattr(repository, "_fact_snapshot", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(repository.search_memories, "1001", keys=["device_model"])
        try:
            assert loaded.wait(5)
            lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"))
            assert lifecycle.delete(turn.scope, "1001")["cleanup"] == "done"
        finally:
            resume.set()
        assert future.result(timeout=5) == []
    assert not cache._redis.exists(key_for(repository, cache))
