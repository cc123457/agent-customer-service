"""会话删除与异步物理清理编排；SQL立即失效，其他存储失败时任务保留并可重试。"""
import json
from uuid import uuid4

from sqlalchemy import func, select, update
from db.memory_lifecycle import cleanup_jobs, chunks, delete_conversation
from db.memory_schema import conversations, messages


class MemoryLifecycle:
    """API和维护命令复用的删除入口；不调用聊天模型，索引清理也不需要Embedding。"""

    def __init__(self, repository, archive, history_index=None, personal_index=None, cache_cleanup_provider=None):
        """注入SQL/档案/索引及可选清理缓存工厂；工厂返回RedisFactCache，失败保留pending，共享客户端由装配方管理。"""
        self.repository, self.archive = repository, archive
        self.history_index, self.personal_index = history_index, personal_index
        self.cache_cleanup_provider, self._cleanup_cache = cache_cleanup_provider, None

    def delete(self, scope, user_id):
        """API传入认证身份和服务端scope；返回SQL删除及物理清理状态，不存在返回None。"""
        job_id = delete_conversation(self.repository, scope, user_id)
        return self.cleanup(job_id, user_id) if job_id else None

    def close(self):
        """服务退出只关闭已经注入的清理客户端；不会为了关闭而调用延迟索引工厂。"""
        for index in (self.history_index, self.personal_index):
            if index is not None and not callable(index) and hasattr(index, "close"):
                index.close()

    def _purge_fact_cache(self, user_id):
        """删除本人唯一v3缓存键及回填标记；关闭读取仍使用显式清理工厂，不可达则保留pending。"""
        if self.repository.legacy_cache_pending:
            raise RuntimeError("旧缓存尚未迁移清理，任务保持pending")
        cache = self.repository.fact_cache
        if cache is None and self.cache_cleanup_provider is not None:
            if self._cleanup_cache is None:
                self._cleanup_cache = self.cache_cleanup_provider()
            cache = self._cleanup_cache
        if cache is not None and not cache.invalidate(self.repository._cache_partition, user_id):
            raise RuntimeError("缓存暂不可用，物理删除稍后重试")

    def cleanup(self, job_id, user_id):
        """领取任务租约后清理单用户缓存、索引和档案；任何配置存储不可达则保留pending。"""
        repo, owner = self.repository, uuid4().hex
        with repo.engine.begin() as connection:
            row = connection.execute(select(cleanup_jobs).where(
                cleanup_jobs.c.id == job_id, cleanup_jobs.c.user_id == user_id).with_for_update()).mappings().first()
            if row is None:
                return None
            if row["state"] == "done":
                return dict(deleted=True, cleanup="done", job_id=job_id)
            if row["lease_until"] > repo.clock():
                return dict(deleted=True, cleanup="pending", job_id=job_id)
            payload = json.loads(row["payload"])
            connection.execute(update(cleanup_jobs).where(cleanup_jobs.c.id == job_id).values(
                owner=owner, lease_until=repo.clock() + 120, attempts=cleanup_jobs.c.attempts + 1))
        error = ""
        try:
            # 历史原文到期任务故意没有事实cutoff：长期事实继续有效，不能清事实缓存或阻塞档案清理。
            if payload["cache_version"] is not None:
                self._purge_fact_cache(user_id)
            if self.history_index is not None:
                for ids in chunks(payload["turn_ids"]):
                    self.history_index.remove_ids(user_id, ids)
            index = (self.personal_index() if callable(self.personal_index) else self.personal_index) if payload["memory_ids"] else None
            if index is not None:
                for ids in chunks(payload["memory_ids"]):
                    index.remove_ids(user_id, ids)
            self.archive.purge_deleted(payload["batch_ids"])
        except Exception as failure:
            # 不把原文、数据库URL或模型密钥写进任务错误信息；状态接口只显示异常类型。
            error = type(failure).__name__
        with repo.engine.begin() as connection:
            updated = connection.execute(update(cleanup_jobs).where(cleanup_jobs.c.id == job_id, cleanup_jobs.c.owner == owner).values(
                state="pending" if error else "done", last_error=error, owner="", lease_until=0))
            if updated.rowcount != 1:
                # 任务租约过期并被其他工作者接手时，以SQL当前状态为准，不能自行宣称清理完成。
                state = connection.execute(select(cleanup_jobs.c.state).where(cleanup_jobs.c.id == job_id)).scalar_one()
                return dict(deleted=True, cleanup=state, job_id=job_id)
        return dict(deleted=True, cleanup="pending" if error else "done", job_id=job_id)

    def retry(self, limit=100):
        """维护命令批量重试到期租约任务；每次有上限，不在后台无限循环。"""
        with self.repository.engine.connect() as connection:
            rows = connection.execute(select(cleanup_jobs.c.id, cleanup_jobs.c.user_id).where(
                cleanup_jobs.c.state == "pending", cleanup_jobs.c.lease_until <= self.repository.clock())
                .order_by(cleanup_jobs.c.created_at).limit(limit)).all()
        return [self.cleanup(identity, user) for identity, user in rows]

    def inactive(self, cutoff, limit=100, apply=False):
        """按最近一条消息时间识别不活跃会话；默认只预览，显式apply才发起同一删除闭环。"""
        last_activity = func.max(messages.c.created_at)
        with self.repository.engine.connect() as connection:
            rows = connection.execute(select(conversations.c.user_id, conversations.c.session_id, last_activity.label("last_activity"))
                .join(messages, messages.c.scope == conversations.c.scope).where(conversations.c.lease_until <= self.repository.clock())
                .group_by(conversations.c.scope, conversations.c.user_id, conversations.c.session_id)
                .having(last_activity < cutoff).order_by(last_activity).limit(limit)).mappings().all()
        result = dict(eligible_conversations=len(rows), applied=apply)
        if apply:
            from services.chat_service import ChatService
            result["jobs"] = [self.delete(ChatService.session_scope(row["user_id"], row["session_id"]), row["user_id"]) for row in rows]
        return result
