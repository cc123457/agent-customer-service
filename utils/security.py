"""安全工具：密码哈希 + JWT 签发/验证"""
import hashlib
import os
import re
import time

import jwt
from dotenv import load_dotenv

from utils.path_tool import get_abs_path

# 显式加载项目根的 .env，确保无论从哪个目录启动都能读到密钥
load_dotenv(get_abs_path(".env"), override=False)

SECRET_KEY = os.getenv("SECRET_KEY", "")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = 60   # token 有效期（分钟）
USER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


def validate_signing_key():
    """启动及签发/验签前检查配置；返回签名密钥，缺失、过短或公开占位值则拒绝服务。"""
    if (len(SECRET_KEY.encode("utf-8")) < 32
            or SECRET_KEY in ("dev-secret-change-me", "你的随机密钥")):
        raise RuntimeError("请配置至少32字节的随机SECRET_KEY")
    return SECRET_KEY


def valid_user_id(user_id):
    """验证登录名或JWT身份；仅接受1～64位受限字符串，不查数据库，也不认定账号存在。"""
    return isinstance(user_id, str) and re.fullmatch(USER_ID_PATTERN, user_id) is not None


def hash_password(password: str, salt: bytes = None) -> str:
    """用 PBKDF2 对密码做加盐哈希，返回 '盐$哈希' 字符串。

    加盐：即使两个用户密码相同，随机盐不同，哈希也不同，防彩虹表攻击。
    """
    if salt is None:
        salt = os.urandom(16)  # 16 字节随机盐
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """校验密码是否与存储的哈希匹配"""
    try:
        salt_hex, hash_hex = stored.split("$")
    except ValueError:
        return False
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
    return dk.hex() == hash_hex


def create_token(user_id: str) -> str:
    """为已通过账号校验的身份签发JWT；格式非法抛ValueError，密钥配置错误拒绝签发。"""
    if not valid_user_id(user_id):
        raise ValueError("用户ID格式无效")
    payload = {
        "sub": user_id,                                       # subject，标准字段放用户标识
        "exp": int(time.time()) + TOKEN_EXPIRE_MINUTES * 60,  # 过期时间（Unix 秒）
    }
    return jwt.encode(payload, validate_signing_key(), algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """验签并要求sub和exp；返回合法载荷，过期、缺字段或身份非法抛JWT异常，不查用户表。"""
    payload = jwt.decode(token, validate_signing_key(), algorithms=[ALGORITHM],
                         options={"require": ["sub", "exp"]})
    if not valid_user_id(payload["sub"]):
        raise jwt.InvalidTokenError("token用户ID格式无效")
    return payload
