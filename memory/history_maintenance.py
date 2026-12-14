"""旧历史关键词/向量索引的有界回填；游标可跨次执行，不在每次聊天中扫描全历史。"""
from sqlalchemy import select

from db.history_search import index_stats, index_turn
from db.memory_schema import turns, conversations


def backfill(repository, user_id, archive, semantic_index=None, *, before_id=None, page_size=100, max_pages=10, apply=False):
    """维护命令输入本人范围、消息主键游标；返回扫描数/续跑游标，预览不写SQL或请求Embedding。"""
    from memory.history_retrieval import HistoryRetriever
    if not 1 <= page_size <= 200 or not 1 <= max_pages <= 100:
        raise ValueError("索引回填分页配置无效")
    reader = HistoryRetriever(repository, archive=archive)
    cursor, scanned, changed, exhausted = before_id, 0, 0, False
    for _ in range(max_pages):
        raw = repository.history_turns(user_id, limit=page_size, before_message_id=cursor)
        if not raw:
            exhausted = True
            break
        cursor = raw[-1]["source_id"]
        scanned += len(raw)
        policy = repository.access_policy(user_id)
        allowed = policy.turns(reader._hydrate(raw))
        if apply:
            from db.memory_privacy import epoch
            for turn in allowed:
                with repository.engine.begin() as connection:
                    # 回填与删除可能并发；锁定仍属于本人且已完成的轮次，再检查遗忘版本。
                    exists = connection.execute(select(turns.c.id).join(conversations, conversations.c.scope == turns.c.scope).where(
                        turns.c.id == turn["turn_id"], conversations.c.user_id == user_id,
                        turns.c.status == "completed").with_for_update()).first()
                    if exists and epoch(connection, user_id) == policy.version:
                        changed += index_turn(connection, user_id, turn)
            if semantic_index is not None and allowed:
                semantic_index._sync(user_id, allowed)
        if len(raw) < page_size:
            exhausted = True
            break
    return dict(scanned_turns=scanned, updated_keyword_turns=changed, applied=apply,
                next_before_id=None if exhausted else cursor, exhausted=exhausted, **index_stats(repository, user_id))
