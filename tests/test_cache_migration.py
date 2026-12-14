"""一次性旧缓存退役：真实SQL/Redis只删除可证明归属的测试键，预览不写，故障不清登记。"""
import hashlib
import json
from unittest.mock import Mock
from uuid import uuid4

import pytest
from redis.exceptions import ConnectionError
from sqlalchemy import Column, Float, Boolean, MetaData, String, Table, insert, select

from memory.archive import MemoryArchive
from memory.lifecycle import MemoryLifecycle
from scripts.retire_legacy_fact_cache import retire
from tests.test_cache_aside import seed


@pytest.fixture
def legacy(repository, fact_cache_redis, redis_client):
    """局部建旧登记表，不恢复旧运行时模块；每例仅清理自己的登记和UUID键。"""
    table = Table("memory_cache_namespaces", MetaData(),
                  Column("partition", String(64), primary_key=True), Column("prefix", String(255), primary_key=True),
                  Column("lease_seconds", Float, nullable=False), Column("legacy", Boolean, nullable=False))
    table.create(repository.engine, checkfirst=True)
    seed(repository)
    prefix = "memory:legacy_test:" + uuid4().hex
    scope = hashlib.sha256(json.dumps([repository._cache_partition, "1001"], ensure_ascii=False).encode()).hexdigest()
    with repository.engine.begin() as connection:
        connection.execute(insert(table).values(partition=repository._cache_partition, prefix=prefix, lease_seconds=15, legacy=True))
    own = f"{prefix}:data:{scope}:{'a' * 64}:r1"
    other = f"{prefix}:data:{'b' * 64}:{'c' * 64}:r1"
    directory = prefix + ":directory:" + scope
    fact_cache_redis.set(own, b"synthetic own", ex=60)
    fact_cache_redis.set(other, b"synthetic other", ex=60)
    redis_client.hset(directory, "_version", 1)
    try:
        yield table, own, other, directory
    finally:
        with repository.engine.begin() as connection:
            connection.execute(table.delete().where(table.c.prefix == prefix))
        for client in (fact_cache_redis, redis_client):
            for key in client.scan_iter(match=prefix + ":*"):
                client.delete(key)


def test_preview_then_apply_preserves_other_scope(repository, fact_cache_redis, redis_client, legacy):
    """预览保留正文和登记；显式停旧写入后apply删除本人旧键，其他scope和SQL事实保留。"""
    table, own, other, directory = legacy
    result = retire(repository.engine, fact_cache_redis, redis_client)
    assert result["old_body_keys"] == 1 and result["old_control_keys"] == 1 and result["retired"] is False
    assert fact_cache_redis.exists(own) and redis_client.exists(directory)
    with pytest.raises(ValueError, match="停止"):
        retire(repository.engine, fact_cache_redis, redis_client, apply=True)
    result = retire(repository.engine, fact_cache_redis, redis_client, apply=True, writers_stopped=True)
    assert result["retired"] and not fact_cache_redis.exists(own) and not redis_client.exists(directory)
    assert fact_cache_redis.exists(other)
    assert repository.search_memories("1001", keys=["device_model"])[0]["value"] == "X10"
    with repository.engine.connect() as connection:
        assert connection.execute(select(table)).first() is None


def test_migration_failure_preserves_registration(repository, fact_cache_redis, redis_client, legacy, monkeypatch):
    """Redis删除失败时保留旧登记；不能因新命名空间启用而宣告旧副本已清除。"""
    table, own, _, _ = legacy
    monkeypatch.setattr(fact_cache_redis, "delete", Mock(side_effect=ConnectionError("injected")))
    with pytest.raises(ConnectionError):
        retire(repository.engine, fact_cache_redis, redis_client, apply=True, writers_stopped=True)
    with repository.engine.connect() as connection:
        assert connection.execute(select(table)).first() is not None
    assert fact_cache_redis.exists(own)
    monkeypatch.undo()


def test_legacy_registration_blocks_false_cleanup_done(repository, tmp_path, legacy):
    """初始化发现未退役登记后，删除任务保持pending；即使当前未开启缓存也不假装已清除。"""
    repository.initialize()
    assert repository.legacy_cache_pending
    turn = seed(repository, "我用的是X20", session="delete-pending")
    lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"))
    assert lifecycle.delete(turn.scope, "1001")["cleanup"] == "pending"
