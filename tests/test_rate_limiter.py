from utils.rate_limiter import RateLimiter
from concurrent.futures import ThreadPoolExecutor


def test_memory_rate_limiter():
    """内存版：阈值内放行，超限拒绝"""
    rl = RateLimiter(max_requests=3, window_seconds=60)  # 无 redis → 内存版
    results = [rl.is_allowed("user1") for _ in range(5)]
    assert results == [True, True, True, False, False]


def test_redis_rate_limiter(redis_client):
    """Redis 版（Lua 滑动窗口）：阈值内放行，超限拒绝"""
    rl = RateLimiter(max_requests=3, window_seconds=60, redis_client=redis_client)
    results = [rl.is_allowed("pytest_user") for _ in range(5)]
    assert results == [True, True, True, False, False]


def test_redis_rate_limiter_sets_ttl(redis_client):
    """Redis 版：限流 key 会被设置过期时间（停止请求后自动删除）"""
    rl = RateLimiter(max_requests=3, window_seconds=60, redis_client=redis_client)
    rl.is_allowed("pytest_ttl")
    ttl = redis_client.ttl("ratelimit:pytest_ttl")
    assert ttl > 0


def test_memory_window_recovers_after_expiry(monkeypatch):
    """内存额度到窗口边界自动释放，避免合法用户被永久锁定；不进行真实等待。"""
    import utils.rate_limiter as limiter_module
    stamp = [100.0]
    monkeypatch.setattr(limiter_module.time, "monotonic", lambda: stamp[0])
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    assert limiter.is_allowed("user") and not limiter.is_allowed("user")
    stamp[0] = 160.0
    assert limiter.is_allowed("user")


def test_memory_limit_is_shared_by_concurrent_threads():
    """同进程40次并发只放行3次；线程安全额度用于同步登录依赖。"""
    limiter = RateLimiter(max_requests=3, window_seconds=60)
    with ThreadPoolExecutor(max_workers=10) as pool:
        assert sum(pool.map(lambda index: limiter.is_allowed("user"), range(40))) == 3
