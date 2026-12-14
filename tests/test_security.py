from utils.security import create_token, decode_token, hash_password, verify_password
import pytest
import utils.security as security


def test_hash_and_verify():
    """正确密码校验通过，错误密码校验失败"""
    stored = hash_password("123456")
    assert verify_password("123456", stored) is True
    assert verify_password("wrong", stored) is False


def test_salt_makes_hash_different():
    """相同密码因随机盐不同，哈希也不同（防彩虹表）"""
    h1 = hash_password("123456")
    h2 = hash_password("123456")
    assert h1 != h2


def test_create_and_decode_token():
    """签发的 token 能解析出正确的用户 ID"""
    token = create_token("1001")
    payload = decode_token(token)
    assert payload["sub"] == "1001"


@pytest.mark.parametrize("identity", ["-1", "", "user/name", "a" * 65, 1001, None])
def test_token_creation_rejects_invalid_identity(identity):
    """应用不得自行签出非法sub；合法但不存在的账号由HTTP鉴权另查用户表拒绝。"""
    with pytest.raises(ValueError):
        create_token(identity)


@pytest.mark.parametrize("key", ["", "short-key", "dev-secret-change-me", "你的随机密钥"])
def test_known_or_short_signing_key_is_rejected(monkeypatch, key):
    """配置缺失或公开开发密钥时不继续签发/验签，避免攻击者利用默认值伪造身份。"""
    monkeypatch.setattr(security, "SECRET_KEY", key)
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        create_token("1001")
