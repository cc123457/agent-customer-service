"""删除会话的SQL原子入口及可重试清理任务；任务只保留定位ID，不复制被删除正文。"""
import json
from uuid import uuid4

from sqlalchemy import Column, Float, Integer, String, Table, Text, delete, insert, select, update
from sqlalchemy.dialects.mysql import LONGTEXT
from db.memory_schema import metadata, conversations, messages, turns, memories, memory_events, summary_versions, memory_users
from services.chat_types import SessionBusyError

deleted_conversations = Table(
    "memory_deleted_conversations", metadata,
    Column("scope", String(64), primary_key=True),
    Column("user_id", String(128), nullable=False, index=True),
    Column("session_id", String(128), nullable=False),
    Column("job_id", String(32), nullable=False),
    Column("created_at", Float(precision=53), nullable=False),
)
cleanup_jobs = Table(
    "memory_cleanup_jobs", metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", String(128), nullable=False, index=True),
    Column("payload", Text().with_variant(LONGTEXT(), "mysql"), nullable=False),
    Column("state", String(16), nullable=False),
    Column("attempts", Integer, nullable=False, default=0),
    Column("last_error", String(100), nullable=False, default=""),
    Column("owner", String(32), nullable=False, default=""),
    Column("lease_until", Float(precision=53), nullable=False, default=0),
    Column("created_at", Float(precision=53), nullable=False),
)
garbage_files = Table(
    "memory_archive_garbage", metadata,
    Column("file_name", String(128), primary_key=True),
    Column("not_before", Float(precision=53), nullable=False),
)
for table in (deleted_conversations, cleanup_jobs, garbage_files):
    table.dialect_options["mysql"].update(engine="InnoDB", charset="utf8mb4", collate="utf8mb4_bin")


def chunks(values, size=400):
    """限制IN参数数量，供SQL、Chroma和Redis批量清理共同使用。"""
    for offset in range(0, len(values), size):
        yield values[offset:offset + size]


def delete_conversation(repository, scope, user_id):
    """只删除本人非活动会话；SQL正文/派生记忆/检查点删除与失效版本、清理任务同事务提交。

    Redis和文件不能参与SQL事务，因此先保证SQL不可再召回，再由MemoryLifecycle重试物理清理。
    不存在或越权返回None；重复删除返回原任务，客户端可用同一接口查询其完成状态。
    """
    from db.history_search import documents, postings, pending_vectors
    from db.memory_extensions import archived_messages, conflicts, fact_details, scheduled_facts, request_epochs
    from db.checkpoint_schema import checkpoints, checkpoint_writes
    from db.memory_privacy import advance_epoch
    key, now = repository.scope_key(scope), repository.clock()
    with repository.engine.begin() as connection:
        # 和普通写入保持“用户→会话”的锁顺序，避免跨会话删除和事实更正交错时反向抢锁。
        connection.execute(update(memory_users).where(memory_users.c.user_id == user_id).values(user_id=user_id))
        connection.execute(select(memory_users).where(memory_users.c.user_id == user_id).with_for_update()).first()
        tombstone = connection.execute(select(deleted_conversations).where(
            deleted_conversations.c.scope == key, deleted_conversations.c.user_id == user_id)).mappings().first()
        if tombstone:
            return tombstone["job_id"]
        conversation = connection.execute(select(conversations).where(
            conversations.c.scope == key, conversations.c.user_id == user_id).with_for_update()).mappings().first()
        if conversation is None:
            return None
        if conversation["lease_until"] > now:
            raise SessionBusyError("会话仍在处理请求，请结束后再删除")
        # 先取清理定位信息。后续任务保存的是ID/版本，不把正文复制进任务表。
        source_ids = list(connection.execute(select(messages.c.id).where(messages.c.scope == key)).scalars())
        turn_ids = list(connection.execute(select(turns.c.id).where(turns.c.scope == key)).scalars())
        memory_ids, index_memory_ids, batch_ids = [], set(), set()
        for ids in chunks(source_ids):
            memory_ids.extend(connection.execute(select(memories.c.id).where(
                memories.c.user_id == user_id, memories.c.source_message_id.in_(ids))).scalars())
            # 当前事实可能已由另一会话更正、沿用同一个记忆ID；旧模型集合仍可能留着旧正文。
            # 这些ID只清索引，不删除由其他有效来源支持的当前SQL事实。
            index_memory_ids.update(connection.execute(select(memory_events.c.memory_id).join(
                memories, memories.c.id == memory_events.c.memory_id).where(
                    memories.c.user_id == user_id, memory_events.c.source_message_id.in_(ids))).scalars())
            batch_ids.update(connection.execute(select(archived_messages.c.batch_id).where(
                archived_messages.c.message_id.in_(ids))).scalars())
        # 任何会话摘要/检查点都可能包含对已删除会话的引用，保守作废本人旧摘要及图状态。
        user_turns = select(turns.c.id).join(conversations, conversations.c.scope == turns.c.scope).where(conversations.c.user_id == user_id)
        connection.execute(delete(checkpoint_writes).where(checkpoint_writes.c.thread_id.in_(user_turns)))
        connection.execute(delete(checkpoints).where(checkpoints.c.thread_id.in_(user_turns)))
        user_scopes = select(conversations.c.scope).where(conversations.c.user_id == user_id)
        connection.execute(delete(summary_versions).where(summary_versions.c.scope.in_(user_scopes)))
        connection.execute(update(conversations).where(conversations.c.user_id == user_id).values(
            summary="", summary_upto=0, revision=conversations.c.revision + 1))
        advance_epoch(connection, user_id)
        for ids in chunks(memory_ids):
            connection.execute(delete(fact_details).where(fact_details.c.memory_id.in_(ids)))
            connection.execute(delete(memory_events).where(memory_events.c.memory_id.in_(ids)))
            connection.execute(delete(memories).where(memories.c.id.in_(ids)))
        for ids in chunks(source_ids):
            connection.execute(delete(memory_events).where(memory_events.c.source_message_id.in_(ids)))
            connection.execute(delete(conflicts).where(conflicts.c.source_message_id.in_(ids)))
            connection.execute(delete(scheduled_facts).where(scheduled_facts.c.source_message_id.in_(ids)))
            connection.execute(delete(archived_messages).where(archived_messages.c.message_id.in_(ids)))
        for ids in chunks(turn_ids):
            connection.execute(delete(request_epochs).where(request_epochs.c.turn_id.in_(ids)))
            connection.execute(delete(postings).where(postings.c.turn_id.in_(ids)))
            connection.execute(delete(documents).where(documents.c.turn_id.in_(ids)))
            connection.execute(delete(pending_vectors).where(pending_vectors.c.turn_id.in_(ids)))
        connection.execute(delete(messages).where(messages.c.scope == key))
        connection.execute(delete(turns).where(turns.c.scope == key))
        connection.execute(delete(conversations).where(conversations.c.scope == key))
        version = repository._advance_memory_version(connection, user_id)
        job_id = uuid4().hex
        connection.execute(insert(cleanup_jobs).values(id=job_id, user_id=user_id, state="pending", attempts=0,
            last_error="", owner="", lease_until=0, created_at=now, payload=json.dumps(dict(
                source_ids=source_ids, turn_ids=turn_ids, memory_ids=sorted(index_memory_ids | set(memory_ids)),
                batch_ids=sorted(batch_ids), cache_version=version), separators=(",", ":"))))
        connection.execute(insert(deleted_conversations).values(scope=key, user_id=user_id,
            session_id=conversation["session_id"], job_id=job_id, created_at=now))
    return job_id
