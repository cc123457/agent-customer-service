"""登录与JWT入口回归：真实临时账号库，模型和正式数据均不参与。"""
import asyncio
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from uuid import uuid4

import httpx
import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from redis.exceptions import ConnectionError

import api.deps as deps
import db.repository as account_module
import utils.security as security
from api.auth import router
from main import validation_error_response
from utils.rate_limiter import RateLimiter


@pytest.fixture
def auth_app(authenticated_accounts, monkeypatch):
    """装配真实登录/鉴权入口，替换为临时账号库和独立内存额度；Spy统计实际账号查询。"""
    monkeypatch.setenv("REDIS_CONTROL_REQUIRED", "0")
    monkeypatch.setattr(deps, "login_rate_limiter", RateLimiter(max_requests=3, window_seconds=60))
    repository = Mock(wraps=authenticated_accounts)
    app = FastAPI()
    app.add_exception_handler(RequestValidationError, validation_error_response)
    app.include_router(router)
    app.dependency_overrides[deps.get_user_repository] = lambda: repository

    @app.get("/private")
    def private(user_id: str = Depends(deps.get_current_user)):
        """仅在鉴权成功后返回身份，以HTTP结果证明拒绝分支没有进入受保护业务。"""
        return {"user_id": user_id}

    return app, repository


def send(app, path, *, method="POST", body=None, token=None, ip="203.0.113.10", headers=None):
    """用指定连接IP发送真实ASGI请求；Token放请求头，不使用模型或网络服务。"""
    async def request():
        """建立有界客户端连接，返回HTTP响应；连接地址由传输层提供，转发头仍是普通输入。"""
        request_headers = dict(headers or {})
        if token is not None:
            request_headers["Authorization"] = "Bearer " + token
        transport = httpx.ASGITransport(app=app, client=(ip, 12000))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, json=body, headers=request_headers)
    return asyncio.run(request())


@pytest.mark.parametrize("username", ["", "-1", " 1001", "1001 ", "a/b", "a" * 65, 1001, None])
def test_invalid_login_identity_never_queries_accounts(auth_app, username):
    """空、负数、空格、越界、错误类型登录名在字段校验阶段拒绝，用户查询次数为零。"""
    app, repository = auth_app
    response = send(app, "/login", body={"username": username, "password": "test-password"})
    assert response.status_code == 422
    repository.get_user_by_id.assert_not_called()


@pytest.mark.parametrize("password", ["", "   ", "private-password-" * 20, 123, None])
def test_invalid_password_does_not_query_or_echo_input(auth_app, password):
    """非法密码不查账号，422只包含字段说明，不返回input/ctx或原密码内容。"""
    app, repository = auth_app
    response = send(app, "/login", body={"username": "1001", "password": password})
    assert response.status_code == 422
    assert all("input" not in item and "ctx" not in item for item in response.json()["detail"])
    assert "private-password-" not in response.text
    repository.get_user_by_id.assert_not_called()


def test_valid_login_then_token_checks_current_account(auth_app):
    """正确密码签发Token，受保护接口再做真实账号状态读取，不缓存账号有效性。"""
    app, repository = auth_app
    response = send(app, "/login", body={"username": "1001", "password": "test-password"})
    assert response.status_code == 200
    token = response.json()["access_token"]
    assert security.decode_token(token)["sub"] == "1001"
    assert send(app, "/private", method="GET", token=token).json() == {"user_id": "1001"}
    assert repository.get_user_by_id.call_count == repository.get_user_status.call_count == 1


@pytest.mark.parametrize("username,password", [("unknown-user", "test-password"), ("1001", "wrong")])
def test_unknown_user_and_wrong_password_have_same_response(auth_app, username, password):
    """格式合法但不存在的账号仍需一次查询；返回同样401正文，不透露账号是否存在。"""
    app, repository = auth_app
    response = send(app, "/login", body={"username": username, "password": password})
    assert response.status_code == 401 and response.json()["detail"] == "用户名或密码错误"
    assert repository.get_user_by_id.call_count == 1


def test_changing_usernames_and_forwarded_headers_cannot_bypass_ip_limit(auth_app):
    """同一连接IP不断换用户名和自报转发头，第四次在查库前429；另一IP仍有独立额度。"""
    app, repository = auth_app
    responses = [send(app, "/login", body={"username": "unknown" + str(index), "password": "wrong"},
                      headers={"X-Forwarded-For": f"198.51.100.{index + 1}"}) for index in range(4)]
    assert [response.status_code for response in responses] == [401, 401, 401, 429]
    assert responses[-1].headers["Retry-After"] == "60"
    assert repository.get_user_by_id.call_count == 3
    assert send(app, "/login", ip="203.0.113.11",
                body={"username": "unknown", "password": "wrong"}).status_code == 401
    assert repository.get_user_by_id.call_count == 4


def test_concurrent_login_attempts_respect_same_ip_limit(auth_app):
    """同步登录的多个线程共享一个IP额度，30次并发中只有3次能进入账号查询。"""
    app, repository = auth_app
    with ThreadPoolExecutor(max_workers=10) as pool:
        responses = list(pool.map(lambda index: send(app, "/login",
                         body={"username": "unknown" + str(index), "password": "wrong"}), range(30)))
    assert sum(response.status_code == 401 for response in responses) == 3
    assert sum(response.status_code == 429 for response in responses) == 27
    assert repository.get_user_by_id.call_count == 3


@pytest.mark.parametrize("status", ["disabled", "deleted"])
def test_disabled_or_deleted_account_rejects_previously_valid_token(auth_app, status):
    """已签发Token不等于账号永远有效；停用/删除提交后，下一次受保护请求必须401。"""
    app, repository = auth_app
    token = security.create_token("1001")
    assert send(app, "/private", method="GET", token=token).status_code == 200
    with sqlite3.connect(account_module.DB_PATH) as connection:
        if status == "deleted":
            connection.execute("DELETE FROM users WHERE user_id = ?", ("1001",))
        else:
            connection.execute("UPDATE users SET status = 'disabled' WHERE user_id = ?", ("1001",))
    response = send(app, "/private", method="GET", token=token)
    assert response.status_code == 401
    assert repository.get_user_status.call_count == 2
    login = send(app, "/login", body={"username": "1001", "password": "test-password"})
    assert login.status_code == 401


def test_validly_signed_but_nonexistent_user_is_rejected(auth_app):
    """即使Token签名正确，格式合法的未知账号也不能进入受保护业务。"""
    app, repository = auth_app
    response = send(app, "/private", method="GET", token=security.create_token("unknown-user"))
    assert response.status_code == 401
    repository.get_user_status.assert_called_once_with("unknown-user")


@pytest.mark.parametrize("claims", [
    {"sub": "-1", "exp": 4102444800}, {"sub": "", "exp": 4102444800},
    {"sub": "a" * 65, "exp": 4102444800}, {"sub": "bad/id", "exp": 4102444800},
    {"sub": 1001, "exp": 4102444800}, {"sub": "1001"}, {"exp": 4102444800},
    {"sub": "1001", "exp": 1},
])
def test_invalid_token_claims_never_query_accounts(auth_app, claims):
    """使用专用测试密钥签出异常载荷，验证格式、必填和过期检查均在查库前拒绝。"""
    app, repository = auth_app
    token = jwt.encode(claims, security.SECRET_KEY, algorithm=security.ALGORITHM)
    assert send(app, "/private", method="GET", token=token).status_code == 401
    repository.get_user_status.assert_not_called()


def test_forged_signature_never_queries_accounts(auth_app):
    """攻击者用其他密钥自签1001身份，验签失败不能进入账号查询。"""
    app, repository = auth_app
    token = jwt.encode({"sub": "1001", "exp": int(time.time()) + 60},
                       "another-test-key-with-at-least-thirty-two-bytes", algorithm="HS256")
    assert send(app, "/private", method="GET", token=token).status_code == 401
    repository.get_user_status.assert_not_called()


@pytest.mark.parametrize("endpoint", ["login", "private"])
def test_account_database_failure_is_503_without_private_details(auth_app, endpoint):
    """账号库故障不当作不存在或无记忆，不返回SQL/路径，且不进入受保护业务。"""
    app, repository = auth_app
    if endpoint == "login":
        repository.get_user_by_id.side_effect = sqlite3.OperationalError("private-database-path")
        response = send(app, "/login", body={"username": "1001", "password": "test-password"})
    else:
        repository.get_user_status.side_effect = sqlite3.OperationalError("private-database-path")
        response = send(app, "/private", method="GET", token=security.create_token("1001"))
    assert response.status_code == 503 and "private-database-path" not in response.text


@pytest.mark.parametrize("required,redis_error", [(True, False), (False, True)])
def test_login_control_failure_stops_before_account_query(auth_app, monkeypatch, required, redis_error):
    """强制控制Redis但未连接，或实际限流命令故障时503；不能静默绕过登录保护。"""
    app, repository = auth_app
    monkeypatch.setenv("REDIS_CONTROL_REQUIRED", "1" if required else "0")
    if redis_error:
        deps.login_rate_limiter._redis = Mock()
        deps.login_rate_limiter._redis.eval.side_effect = ConnectionError("private-redis-address")
    response = send(app, "/login", body={"username": "1001", "password": "test-password"})
    assert response.status_code == 503 and "private-redis-address" not in response.text
    repository.get_user_by_id.assert_not_called()


def test_existing_database_migration_preserves_rows_and_is_idempotent(tmp_path, monkeypatch):
    """旧表仅加列，账号及原字段逐字保留；第二次运行不修改，非法状态由约束拒绝。"""
    database = tmp_path / "legacy.db"
    monkeypatch.setattr(account_module, "DB_PATH", str(database))
    original = [("1001", "深圳", "old-password-hash"), ("named-user", "北京", "another-hash")]
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE users (user_id TEXT PRIMARY KEY, city TEXT, password_hash TEXT)")
        connection.executemany("INSERT INTO users VALUES (?, ?, ?)", original)
    assert account_module.migrate_user_status() is True
    assert account_module.migrate_user_status() is False
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT user_id, city, password_hash FROM users ORDER BY user_id").fetchall() == original
        assert connection.execute("SELECT status FROM users").fetchall() == [("active",), ("active",)]
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE users SET status = 'unknown'")


def test_missing_user_table_is_not_replaced_with_demo_accounts(tmp_path, monkeypatch):
    """库未初始化时明确失败，不调用会重建数据的演示初始化函数。"""
    monkeypatch.setattr(account_module, "DB_PATH", str(tmp_path / "missing.db"))
    with pytest.raises(RuntimeError, match="用户表不存在"):
        account_module.migrate_user_status()


def test_multiple_limiter_instances_share_real_redis_budget(redis_client):
    """两个独立限流器共用真实测试Redis键，模拟多后端进程共享额度，不接触6379业务实例。"""
    identity = "pytest_login_" + uuid4().hex
    first = RateLimiter(max_requests=3, window_seconds=60, redis_client=redis_client)
    second = RateLimiter(max_requests=3, window_seconds=60, redis_client=redis_client)
    try:
        assert [first.is_allowed(identity), second.is_allowed(identity), first.is_allowed(identity),
                second.is_allowed(identity)] == [True, True, True, False]
        assert 0 < redis_client.ttl("ratelimit:" + identity) <= 60
    finally:
        redis_client.delete("ratelimit:" + identity)
