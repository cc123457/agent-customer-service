"""部署配置与记忆数据库对象组装，不在导入模块时连接MySQL或创建文件。"""
import os
from functools import lru_cache
from threading import Lock

from sqlalchemy.engine import URL

from db.memory_repository import MemoryRepository
from utils.path_tool import get_abs_path


_factory_lock = Lock()
_initialized_repository = None


@lru_cache(maxsize=1)
def _build_repository(database_url):
    """在外层锁内初始化并缓存一个显式URL对应的仓库，避免首次并发重复建表。"""
    global _initialized_repository
    from utils.config_handler import memory_conf
    retention = memory_conf.get("retention", {})
    limits = {key: retention[key] for key in ("max_hot_bytes_per_user", "max_active_notes_per_user", "max_answer_bytes") if key in retention}
    cache_config = dict(memory_conf.get("fact_cache", {}))
    # 只保留启用开关；SQLite/MySQL均默认关闭，实测值得使用时再开启同一旁路实现。
    if os.getenv("MEMORY_FACT_CACHE_ENABLED") is not None:
        cache_config["enabled"] = os.environ["MEMORY_FACT_CACHE_ENABLED"].lower() in ("1", "true")
    fact_cache = None
    if cache_config.pop("enabled", False):
        from memory.fact_cache import RedisFactCache
        from utils.redis_client import get_fact_cache_client
        fact_cache = RedisFactCache(get_fact_cache_client(), client_provider=get_fact_cache_client, **cache_config)
    repository = MemoryRepository(database_url, limits=limits, fact_cache=fact_cache)
    # 先创建缺失表再交给服务使用；initialize不删除原文、不自动迁移另一数据库的数据。
    repository.initialize()
    _initialized_repository = repository
    return repository


def get_initialized_repository():
    """维护循环只取得已经组装的仓库；健康检查不会为了启动后台任务创建数据库连接。"""
    return _initialized_repository if _build_repository.cache_info().currsize else None


def get_fact_cache_for_cleanup():
    """配置保留缓存URL时，即使关闭读取也构造单键清理客户端；不可达时保留pending。

    未配置缓存URL表示本部署不使用事实缓存；停用旧部署前必须先执行旧缓存迁移清理。
    不初始化Agent/Embedding，连接工厂只有首次使用或失败恢复时验证独立实例。
    """
    from memory.fact_cache import RedisFactCache
    from utils.config_handler import memory_conf
    from utils.redis_client import get_fact_cache_client
    if not os.getenv("FACT_CACHE_REDIS_URL", "").strip():
        return None
    options = dict(memory_conf.get("fact_cache", {}))
    options.pop("enabled", None)
    return RedisFactCache(get_fact_cache_client(), client_provider=get_fact_cache_client, **options)


def get_memory_repository():
    """使用MEMORY_DATABASE_URL创建缓存仓库；未配置时显式使用独立本地memory.db。

    只增建记忆表，不迁移或清空现有agent.db；MySQL部署通过URL选择，不静默回退。
    """
    database_url = os.getenv("MEMORY_DATABASE_URL") or URL.create(
        "sqlite", database=get_abs_path("data/memory.db"),
    )
    with _factory_lock:
        return _build_repository(database_url)
