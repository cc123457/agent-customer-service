"""依赖组装：首次需要时创建聊天服务并按进程缓存，路由通过Depends取得共享组件。"""
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from functools import lru_cache
from sqlalchemy.exc import SQLAlchemyError
from redis.exceptions import RedisError
import os
import sqlite3

from jwt import InvalidTokenError
from db.repository import RecordRepository

from memory.session_lease import SessionLeaseStore
from services.chat_service import ChatService
from db.memory_factory import get_memory_repository
from utils.rate_limiter import RateLimiter
from utils.redis_client import get_redis
from utils.security import decode_token
from utils.config_handler import memory_conf

# 开发模式可使用单进程兜底；REDIS_CONTROL_REQUIRED=1时控制实例不可用应明确503。
redis_client = get_redis()

# 快速租约只管互斥；聊天消息、摘要与长期事实统一存入SQL。
session_leases = SessionLeaseStore(redis_client=redis_client)

# 限流器：每个用户每分钟最多 10 次请求
rate_limiter = RateLimiter(max_requests=10, window_seconds=60, redis_client=redis_client)
login_rate_limiter = RateLimiter(max_requests=10, window_seconds=60, redis_client=redis_client)

# HTTPBearer：从请求头 Authorization: Bearer <token> 中提取 token
security = HTTPBearer()


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """供/chat取得唯一ChatService对象；缓存组件而非用户数据，每轮输入由open_turn另行接收。

    将共享 SessionLeaseStore、Agent 和 memory.yml 的策略参数组装在这里，
    使接口层不需要自己构造模型或配置存储；测试可替换这个依赖。
    """
    # lru_cache复用本进程的组件，不缓存用户输入/回答；每轮参数仍由open_turn单独接收。
    # 首次并发调用不在这里承诺只构造一次；SQL仓库工厂另用锁保护初始化。
    repository = get_history_repository()
    from agent.react_agent import ReactAgent
    from memory.checkpointer import SqlCheckpointSaver
    from memory.request_analyzer import MemoryRequestAnalyzer
    from utils.path_tool import get_abs_path
    from model.factory import chat_model
    semantic = get_personal_memory_index()
    # 这些对象的职责：Agent执行、leases快速互斥、repository权威存储、analyzer生成读写计划，
    # semantic_index召回个人笔记、history_retriever召回过去完整问答。
    # 前3个位置参数分别是agent、leases、repository；本轮用户身份和消息由open_turn接收。
    # summarizer、keep_after_compress、clock没有显式传入，使用ChatService默认行为。
    return ChatService(
        ReactAgent(checkpointer=SqlCheckpointSaver(repository.engine)), session_leases, repository,
        # 分析器的3秒/4096来自analysis配置，与摘要的20秒/16000分别控制。
        request_analyzer=MemoryRequestAnalyzer(chat_model if memory_conf.get("analysis", {}).get("model_enabled", False) else None,
                                               timeout=memory_conf.get("analysis", {}).get("timeout", 3),
                                               input_budget=memory_conf.get("analysis", {}).get("input_budget", 4096),
                                               enabled=memory_conf.get("analysis", {}).get("enabled", True)),
        semantic_index=semantic,
        history_retriever=get_history_retriever(),
        # 双星号将service字典展开成同名参数，例如history_window=20、context_budget=8192。
        # 只展开service这一节；analysis、fact_cache等配置另交对应组件，不能整份混传。
        **memory_conf["service"],
    )


@lru_cache(maxsize=1)
def get_history_retriever():
    """聊天与历史搜索API共用历史检索器；不为搜索初始化Agent或产品知识库。"""
    from memory.archive import MemoryArchive
    from memory.history_retrieval import HistoryRetriever
    from utils.path_tool import get_abs_path
    repository = get_history_repository()
    options = dict(memory_conf.get("history_retrieval", {}))
    semantic_options = dict(options.pop("semantic", {}))
    index = None
    if options.get("enabled", True) and semantic_options.pop("enabled", False):
        from memory.history_index import HistorySemanticIndex
        from model.factory import embed_model
        directory = get_abs_path(semantic_options.pop("directory"))
        index = HistorySemanticIndex(repository, directory, embed_model, **semantic_options)
    archive = MemoryArchive(repository, get_abs_path(memory_conf["retention"]["archive_directory"]))
    return HistoryRetriever(repository, semantic_index=index, archive=archive, **options)


@lru_cache(maxsize=1)
def get_personal_memory_index():
    """聊天与删除清理共用个人索引；构造不调用Embedding，避免为删除初始化整个Agent。"""
    options = memory_conf.get("semantic", {})
    if not options.get("enabled", False):
        return None
    from memory.semantic_index import SemanticMemoryIndex
    from model.factory import embed_model
    from utils.path_tool import get_abs_path
    return SemanticMemoryIndex(get_history_repository(), get_abs_path(options["directory"]), embed_model,
                               min_similarity=options.get("min_similarity", 0.3))


@lru_cache(maxsize=1)
def get_memory_lifecycle():
    """删除组件不依赖Agent/Embedding；即使关闭检索或额度用尽，也要清理旧模型集合。"""
    from memory.lifecycle import MemoryLifecycle
    from memory.index_cleanup import IndexCleanup
    from memory.archive import MemoryArchive
    from db.memory_factory import get_fact_cache_for_cleanup
    from utils.path_tool import get_abs_path
    repository = get_history_repository()
    history = memory_conf["history_retrieval"].get("semantic", {})
    personal = memory_conf.get("semantic", {})
    return MemoryLifecycle(repository, MemoryArchive(repository, get_abs_path(memory_conf["retention"]["archive_directory"])),
        history_index=IndexCleanup(get_abs_path(history.get("directory", "data/history_index")), "conversation_history_", repository._cache_partition),
        personal_index=IndexCleanup(get_abs_path(personal.get("directory", "data/personal_memory_index")), "personal_memory_"),
        # 关闭读取后仍按保留的缓存URL清理本人单键；连接失败继续pending。
        cache_cleanup_provider=get_fact_cache_for_cleanup)


def get_history_repository():
    """API侧数据库依赖：初始化失败返回503，不打印数据库凭据，不静默换另一份数据库。"""
    try:
        return get_memory_repository()
    except SQLAlchemyError as error:
        raise HTTPException(status_code=503, detail="历史数据库暂不可用") from error


def get_user_repository():
    """返回无会话状态的账号仓库；连接由每次查询创建和关闭，测试可注入独立账号库。"""
    return RecordRepository()


def enforce_rate_limit(limiter, key):
    """共用入口保护：输入限流器与范围键；超限429，控制Redis不可用503，不继续查账号。"""
    if limiter._redis is None and os.getenv("REDIS_CONTROL_REQUIRED", "0") == "1":
        raise HTTPException(status_code=503, detail="请求控制服务暂不可用")
    try:
        allowed = limiter.is_allowed(key)
    except RedisError as error:
        raise HTTPException(status_code=503, detail="请求控制服务暂不可用") from error
    if not allowed:
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试",
                            headers={"Retry-After": str(limiter.window_seconds)})


def limit_login_attempts(request: Request):
    """登录查库前按连接来源IP计数；不读取客户端自报的转发头，无法识别来源时拒绝处理。"""
    if request.client is None:
        raise HTTPException(status_code=503, detail="无法识别请求来源")
    enforce_rate_limit(login_rate_limiter, "login:" + request.client.host)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security),
                     repository: RecordRepository = Depends(get_user_repository)) -> str:
    """先验签和身份格式，再查账号当前状态；返回有效身份，失效401、账号库或密钥故障503。"""
    try:
        payload = decode_token(credentials.credentials)
    except InvalidTokenError as error:
        raise HTTPException(status_code=401, detail="无效或过期的 token",
                            headers={"WWW-Authenticate": "Bearer"}) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail="认证服务暂不可用") from error

    # sub是后端签发token时记录的用户编号；不能由正文或模型工具参数替换。
    user_id = payload["sub"]
    try:
        status = repository.get_user_status(user_id)
    except sqlite3.Error as error:
        raise HTTPException(status_code=503, detail="账号数据库暂不可用") from error
    if status != "active":
        raise HTTPException(status_code=401, detail="账号不存在或已停用",
                            headers={"WWW-Authenticate": "Bearer"})
    return user_id


def get_limited_user(user_id: str = Depends(get_current_user)) -> str:
    """有效账号再按本人限流；返回身份供业务使用，限流或控制故障时不进入业务函数。"""
    enforce_rate_limit(rate_limiter, user_id)
    return user_id
