"""装配时保留实例隔离验证；不修改Redis配置，不在普通命中时重复验证。"""
from unittest.mock import Mock

import pytest

from utils import redis_client as clients


def test_factory_returns_only_independent_cache(monkeypatch, redis_client, fact_cache_redis):
    """真实两个测试实例通过预算验证，仅返回可淘汰正文客户端，不创建控制目录。"""
    monkeypatch.setenv("FACT_CACHE_REDIS_URL", "redis://test-cache/15")
    monkeypatch.setattr(clients, "get_redis", lambda: redis_client)
    monkeypatch.setattr(clients, "_pooled_client", lambda url: fact_cache_redis)
    assert clients.get_fact_cache_client() is fact_cache_redis


def test_factory_rejects_same_physical_instance(monkeypatch, redis_client):
    """即使URL写法不同，INFO相同run_id仍拒绝把可淘汰事实放入控制实例。"""
    monkeypatch.setenv("FACT_CACHE_REDIS_URL", "redis://alias-of-control/15")
    monkeypatch.setattr(clients, "get_redis", lambda: redis_client)
    monkeypatch.setattr(clients, "_pooled_client", lambda url: redis_client)
    assert clients.get_fact_cache_client() is None


@pytest.mark.parametrize("policy", ["noeviction", "volatile-lru"])
def test_factory_rejects_unsuitable_body_policy(monkeypatch, redis_client, fact_cache_redis, policy):
    """只替换INFO响应模拟错误策略，不执行CONFIG SET，不更改测试服务或业务实例。"""
    original = fact_cache_redis.info

    def info(section):
        """保留真实实例run_id与预算，仅为策略校验注入不适合的正文淘汰方式。"""
        result = dict(original(section))
        if section == "memory":
            result["maxmemory_policy"] = policy
        return result
    monkeypatch.setenv("FACT_CACHE_REDIS_URL", "redis://test-cache/15")
    monkeypatch.setattr(clients, "get_redis", lambda: redis_client)
    monkeypatch.setattr(clients, "_pooled_client", lambda url: fact_cache_redis)
    monkeypatch.setattr(fact_cache_redis, "info", info)
    assert clients.get_fact_cache_client() is None


def test_unconfigured_cache_does_not_borrow_control(monkeypatch):
    """未配置正文URL时直接SQL，不为了凑缓存功能借用控制实例。"""
    monkeypatch.delenv("FACT_CACHE_REDIS_URL", raising=False)
    connect = Mock(side_effect=AssertionError("未配置时不应联网"))
    monkeypatch.setattr(clients, "_pooled_client", connect)
    assert clients.get_fact_cache_client() is None
    connect.assert_not_called()
