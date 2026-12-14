import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, SecretStr, field_validator

from api.deps import get_user_repository, limit_login_attempts
from db.repository import RecordRepository
from utils.security import USER_ID_PATTERN, create_token, verify_password

router = APIRouter()

class LoginRequest(BaseModel):
    """演示系统以用户ID登录；限制格式与长度，SecretStr使模型对象的日志表示隐藏密码。"""
    username: str = Field(min_length=1, max_length=64, pattern=USER_ID_PATTERN)
    password: SecretStr = Field(min_length=1, max_length=128)

    @field_validator("password")
    @classmethod
    def nonblank_password(cls, value):
        """保留真实密码中的空格，仅拒绝全空白输入；校验失败422，不查询用户表。"""
        if not value.get_secret_value().strip():
            raise ValueError("密码不能为空白")
        return value


@router.post("/login", dependencies=[Depends(limit_login_attempts)])
def login(req: LoginRequest, repository: RecordRepository = Depends(get_user_repository)):
    """IP限流和字段校验后查账号；正确且active才签发Token，错误401，存储/配置故障503。"""
    try:
        user = repository.get_user_by_id(req.username)
    except sqlite3.Error as error:
        raise HTTPException(status_code=503, detail="账号数据库暂不可用") from error
    if (user is None or user["status"] != "active"
            or not verify_password(req.password.get_secret_value(), user["password_hash"])):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    try:
        token = create_token(user["user_id"])
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail="认证服务暂不可用") from error
    return {"access_token": token, "token_type": "bearer"}
