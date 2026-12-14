"""有限批次维护事实生效计划及缓存Outbox，API生命周期和手动命令共用。"""
import asyncio
import logging

from sqlalchemy import select
from db.fact_cache_outbox import pending_events
from db.memory_extensions import scheduled_facts

logger = logging.getLogger(__name__)


def maintain_fact_cache(repository, limit=20, apply=False, cleanup_provider=None):
    """默认只统计到期用户和待办；apply激活计划、投递失效，并按需重试最多5个物理清理任务。

    cleanup_provider由API装配层注入；没有待清理SQL记录时不初始化索引或清理Redis客户端。
    手动事实维护命令不注入它，物理清理另可使用maintain_memory命令显式重试。
    """
    if not 1 <= limit <= 1000:
        raise ValueError("缓存维护批量必须在1到1000之间")
    with repository.engine.connect() as connection:
        users = list(connection.execute(select(scheduled_facts.c.user_id).where(
            scheduled_facts.c.status == "pending", scheduled_facts.c.effective_at <= repository.clock(),
        ).distinct().limit(limit)).scalars())
    result = dict(applied=apply, due_users=len(users), pending_events=len(pending_events(repository, limit)))
    if apply:
        from db.memory_schedule import activate_due
        result["activation_errors"] = {}
        for user_id in users:
            try:
                activate_due(repository, user_id)
            except Exception as error:
                # 单个坏计划/配额失败不能阻塞其他用户，更不能跳过已提交事实的失效待办。
                kind = type(error).__name__
                result["activation_errors"][kind] = result["activation_errors"].get(kind, 0) + 1
        result["outbox"] = repository.flush_cache_outbox(limit)
        if cleanup_provider is not None:
            from db.memory_lifecycle import cleanup_jobs
            with repository.engine.connect() as connection:
                pending_cleanup = connection.execute(select(cleanup_jobs.c.id).where(
                    cleanup_jobs.c.state == "pending", cleanup_jobs.c.lease_until <= repository.clock(),
                ).limit(1)).first()
            if pending_cleanup:
                try:
                    # 物理清理需等旧发布租约结束；用后续有限批次重试，不占住删除请求等待。
                    jobs = cleanup_provider().retry(min(limit, 5))
                    result["cleanup"] = dict(attempted=len(jobs), done=sum(
                        bool(job and job.get("cleanup") == "done") for job in jobs))
                except Exception as error:
                    result["cleanup_error"] = type(error).__name__
    return result


async def cache_maintenance_loop(stop, options=None, cleanup_provider=None):
    """API启动一个可停止循环；只使用已有仓库，SQL/Redis同步操作交线程池，不调用模型。

    多API进程可同时运行，Outbox租约与版本确认避免旧工作者覆盖新待办；
    任一批失败保留SQL待办，下一次再试，退出时等待当前有界批次收尾。
    """
    from db.memory_factory import get_initialized_repository
    options = options or {}
    if not options.get("enabled", True):
        return
    interval = options.get("interval_seconds", 2)
    limit = options.get("batch_size", 20)
    if interval <= 0 or not 1 <= limit <= 1000:
        raise ValueError("缓存后台维护配置无效")
    while not stop.is_set():
        repository = get_initialized_repository()
        if repository is not None:
            try:
                await asyncio.to_thread(maintain_fact_cache, repository, limit, True, cleanup_provider)
            except Exception as error:
                logger.warning("缓存维护批次失败，待办保留：%s", type(error).__name__)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except TimeoutError:
            pass
