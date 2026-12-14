"""可增量维护的历史关键词倒排表：范围过滤后在全量已索引问答上计算BM25候选。"""
import hashlib
import math
from collections import Counter

from sqlalchemy import Column, Float, ForeignKey, Index, Integer, String, Table, delete, func, select
from db.memory_schema import metadata, turns, conversations


documents = Table(
    "memory_history_documents", metadata,
    Column("turn_id", String(32), ForeignKey(turns.c.id), primary_key=True),
    Column("user_id", String(128), nullable=False),
    Column("source_id", Integer, nullable=False),
    Column("length", Integer, nullable=False),
    Column("fingerprint", String(64), nullable=False),
    Column("created_at", Float(precision=53), nullable=False),
    Index("ix_history_user_source", "user_id", "source_id"),
)
postings = Table(
    "memory_history_postings", metadata,
    Column("turn_id", String(32), ForeignKey(documents.c.turn_id), primary_key=True),
    Column("term_hash", String(64), primary_key=True),
    Column("frequency", Integer, nullable=False),
    Index("ix_history_term_turn", "term_hash", "turn_id"),
)
pending_vectors = Table(
    "memory_history_vector_jobs", metadata,
    Column("turn_id", String(32), ForeignKey(turns.c.id), primary_key=True),
    Column("user_id", String(128), nullable=False, index=True),
    Column("fingerprint", String(64), nullable=False),
)
for table in (documents, postings, pending_vectors):
    table.dialect_options["mysql"].update(engine="InnoDB", charset="utf8mb4", collate="utf8mb4_bin")


def term_hash(term):
    """固定长度保存分词摘要，避免长词突破MySQL索引宽度；哈希不代替访问控制。"""
    return hashlib.sha256(term.encode("utf-8")).hexdigest()


def index_turn(connection, user_id, turn):
    """完成回答/后台回填调用；同事务更新词频与向量待办，不额外复制整段历史正文。"""
    from memory.history_retrieval import tokenize_history
    from memory.history_index import turn_fingerprint
    from memory.history_evidence import turn_text
    from memory.checkpointer import upsert
    fingerprint = turn_fingerprint(turn)
    previous = connection.execute(select(documents.c.fingerprint).where(documents.c.turn_id == turn["turn_id"])).scalar_one_or_none()
    if previous == fingerprint:
        return False
    frequencies = Counter(tokenize_history(turn_text(turn)))
    upsert(connection, documents, dict(turn_id=turn["turn_id"], user_id=user_id,
        source_id=turn["messages"][0]["id"], length=sum(frequencies.values()),
        fingerprint=fingerprint, created_at=turn["created_at"]))
    connection.execute(delete(postings).where(postings.c.turn_id == turn["turn_id"]))
    if frequencies:
        connection.execute(postings.insert(), [dict(turn_id=turn["turn_id"], term_hash=term_hash(term), frequency=count)
                                               for term, count in frequencies.items()])
    upsert(connection, pending_vectors, dict(turn_id=turn["turn_id"], user_id=user_id, fingerprint=fingerprint))
    return True


def keyword_candidates(repository, user_id, terms, limit, **filters):
    """全量倒排查询先限定认证用户/时间/会话，SQL只返回有界轮次ID，原文随后再复核。"""
    hashes = [term_hash(term) for term in dict.fromkeys(terms)][:64]
    if not hashes:
        return []
    base = select(documents).join(turns, turns.c.id == documents.c.turn_id).join(
        conversations, conversations.c.scope == turns.c.scope).where(
            documents.c.user_id == user_id, conversations.c.user_id == user_id, turns.c.status == "completed")
    if filters.get("session_id") is not None:
        base = base.where(conversations.c.session_id == filters["session_id"])
    if filters.get("after") is not None:
        base = base.where(turns.c.created_at >= filters["after"])
    if filters.get("before") is not None:
        base = base.where(turns.c.created_at < filters["before"])
    if filters.get("exclude_turn_ids"):
        base = base.where(turns.c.id.not_in(filters["exclude_turn_ids"]))
    if filters.get("after_message_id") is not None:
        base = base.where(documents.c.source_id > filters["after_message_id"])
    scoped = base.subquery()
    with repository.engine.connect() as connection:
        count, average = connection.execute(select(func.count(), func.avg(scoped.c.length)).select_from(scoped)).one()
        if not count:
            return []
        frequencies = connection.execute(select(postings.c.term_hash, func.count()).join(
            scoped, scoped.c.turn_id == postings.c.turn_id).where(postings.c.term_hash.in_(hashes))
            .group_by(postings.c.term_hash)).all()
        if not frequencies:
            return []
        # 各词IDF在Python计算；TF/文长归一化、聚合排序与LIMIT在SQL执行，避免拉取全量原文。
        from sqlalchemy import case
        weights = {key: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5)) for key, frequency in frequencies}
        idf = case(weights, value=postings.c.term_hash, else_=0)
        frequency = postings.c.frequency * 1.0
        score = func.sum(idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * scoped.c.length / max(average or 1, 1))))
        statement = select(postings.c.turn_id).join(scoped, scoped.c.turn_id == postings.c.turn_id).where(
            postings.c.term_hash.in_(hashes)).group_by(postings.c.turn_id, scoped.c.source_id).order_by(
                score.desc(), scoped.c.source_id.desc()).limit(limit)
        return list(connection.execute(statement).scalars())


def index_stats(repository, user_id):
    """管理接口只报告本人已建关键词索引数和向量待办数，不把待办清零当成召回质量。"""
    with repository.engine.connect() as connection:
        total = connection.execute(select(func.count()).select_from(turns).join(
            conversations, conversations.c.scope == turns.c.scope).where(
                conversations.c.user_id == user_id, turns.c.status == "completed")).scalar_one()
        indexed = connection.execute(select(func.count()).select_from(documents).where(documents.c.user_id == user_id)).scalar_one()
        pending = connection.execute(select(func.count()).select_from(pending_vectors).where(pending_vectors.c.user_id == user_id)).scalar_one()
        from db.memory_schema import messages
        from db.memory_extensions import archived_messages, retired_archives
        expired_turn = select(messages.c.id).join(archived_messages, archived_messages.c.message_id == messages.c.id).join(
            retired_archives, retired_archives.c.batch_id == archived_messages.c.batch_id).where(messages.c.turn_id == turns.c.id).exists()
        searchable = connection.execute(select(func.count()).select_from(turns).join(
            conversations, conversations.c.scope == turns.c.scope).where(
                conversations.c.user_id == user_id, turns.c.status == "completed", ~expired_turn)).scalar_one()
    return dict(completed_turns=total, searchable_turns=searchable, keyword_indexed_turns=indexed, pending_vector_turns=pending,
                keyword_coverage=indexed / searchable if searchable else None)
