"""事实缓存失效待办：和事实版本同事务保存，每用户合并为一条，可租约重试。"""
from uuid import uuid4

from sqlalchemy import Column, Float, Index, Integer, String, Table, select, update
from db.memory_schema import metadata


cache_outbox = Table(
    "memory_cache_outbox", metadata,
    Column("user_id", String(128), primary_key=True),
    Column("version", Integer, nullable=False),
    Column("state", String(16), nullable=False),
    Column("attempts", Integer, nullable=False, default=0),
    Column("next_attempt_at", Float(precision=53), nullable=False),
    Column("owner", String(32), nullable=False, default=""),
    Column("lease_until", Float(precision=53), nullable=False, default=0),
    Column("last_error", String(100), nullable=False, default=""),
    Column("updated_at", Float(precision=53), nullable=False),
    Index("ix_memory_cache_outbox_due", "state", "next_attempt_at", "lease_until"),
)
cache_outbox.dialect_options["mysql"].update(engine="InnoDB", charset="utf8mb4", collate="utf8mb4_bin")


def enqueue(connection, user_id, version, now):
    """由推进事实版本的事务调用；较新版本覆盖本用户旧待办，不保存正文、不另开事务。"""
    from memory.checkpointer import upsert
    upsert(connection, cache_outbox, dict(
        user_id=user_id, version=version, state="pending", attempts=0,
        next_attempt_at=now, owner="", lease_until=0, last_error="", updated_at=now,
    ))


def pending_events(repository, limit=20, user_id=None):
    """只读待办预览，含尚未到重试时间的记录；不抢租约、不触发Redis网络请求。"""
    query = select(cache_outbox).where(cache_outbox.c.state == "pending")
    if user_id is not None:
        query = query.where(cache_outbox.c.user_id == user_id)
    with repository.engine.connect() as connection:
        return [dict(row) for row in connection.execute(
            query.order_by(cache_outbox.c.updated_at).limit(min(max(limit, 1), 1000)),
        ).mappings()]


def dispatch_pending(repository, limit=20, user_id=None):
    """短事务领取到期任务，事务外通知Redis，再按版本/owner确认；失败保留并指数退避。

    由提交后的即时通知、后台循环和维护命令共用；重复投递允许，旧任务不能确认新版本。
    缓存逻辑失效成功不等于全部旧正文物理清理完成，后者仍由生命周期清理任务负责。
    """
    result = dict(claimed=0, processed=0, failed=0, superseded=0)
    if repository.fact_cache is None:
        return result
    now, owner = repository.clock(), uuid4().hex
    with repository.engine.begin() as connection:
        if connection.dialect.name == "sqlite":
            # SQLite不支持行锁；先取得短写事务，避免多个工作者先读后写产生锁升级竞争。
            connection.execute(update(cache_outbox).where(cache_outbox.c.user_id == "").values(owner=""))
        query = select(cache_outbox).where(
            cache_outbox.c.state == "pending", cache_outbox.c.next_attempt_at <= now,
            cache_outbox.c.lease_until <= now,
        )
        if user_id is not None:
            query = query.where(cache_outbox.c.user_id == user_id)
        rows = list(connection.execute(query.order_by(cache_outbox.c.updated_at)
                    .limit(min(max(limit, 1), 1000)).with_for_update(skip_locked=True)).mappings())
        claimed = []
        for row in rows:
            changed = connection.execute(update(cache_outbox).where(
                cache_outbox.c.user_id == row["user_id"], cache_outbox.c.version == row["version"],
                cache_outbox.c.state == "pending", cache_outbox.c.lease_until <= now,
            ).values(owner=owner, lease_until=now + 30, attempts=cache_outbox.c.attempts + 1))
            if changed.rowcount == 1:
                claimed.append(dict(row))
    result["claimed"] = len(claimed)
    for row in claimed:
        error = ""
        try:
            if not repository.fact_cache.invalidate(repository._cache_partition, row["user_id"]):
                error = "CacheUnavailable"
        except Exception as failure:
            # 不记录连接URL、异常正文或事实值，事件只保存可审计的异常类型。
            error = type(failure).__name__
        finished = repository.clock()
        values = dict(owner="", lease_until=0, last_error=error)
        if error:
            values.update(state="pending", next_attempt_at=finished + min(60, 2 ** min(row["attempts"] + 1, 6)))
        else:
            values.update(state="done", next_attempt_at=finished)
        with repository.engine.begin() as connection:
            changed = connection.execute(update(cache_outbox).where(
                cache_outbox.c.user_id == row["user_id"], cache_outbox.c.version == row["version"],
                cache_outbox.c.owner == owner,
            ).values(**values))
        if changed.rowcount != 1:
            result["superseded"] += 1
        else:
            result["failed" if error else "processed"] += 1
    return result
