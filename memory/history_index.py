"""历史问答独立Chroma集合：按轮次分块，索引只提供候选，原文由SQL与冷档案复核。"""
import hashlib
import json
from pathlib import Path
from threading import Lock
from memory.history_evidence import turn_text


def turn_fingerprint(turn):
    """绑定轮次、消息ID、角色和正文，防止旧向量代表另一版历史原文。"""
    source = [turn["turn_id"], [[row["id"], row["role"], row["content"]] for row in turn["messages"]]]
    return hashlib.sha256(json.dumps(source, ensure_ascii=False).encode("utf-8")).hexdigest()


class HistorySemanticIndex:
    """仅索引当前SQL授权的候选窗口；不同数据库、用户和长期事实集合相互隔离。"""

    def __init__(self, repository, directory, embeddings, candidate_limit=12,
                 min_similarity=0.3, chunk_chars=1000, chunk_overlap=150):
        """创建独立持久集合；Embedding在按用户分条带的同步锁内，不持有全局索引锁。"""
        import chromadb
        from model.embedding_space import embedding_space
        if candidate_limit < 1 or not 0 <= min_similarity <= 1 or not 0 <= chunk_overlap < chunk_chars:
            raise ValueError("历史向量索引配置无效")
        self.embeddings = embeddings
        self.repository = repository
        # 复用数据库隔离指纹，与Redis是否可用无关。
        self.partition = repository._cache_partition
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(directory))
        self.collection = self.client.get_or_create_collection(
            "conversation_history_" + embedding_space(embeddings), metadata={"hnsw:space": "cosine"}, embedding_function=None,
        )
        self.candidate_limit = candidate_limit
        self.min_similarity = min_similarity
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self._sync_locks = tuple(Lock() for _ in range(32))

    def _where(self, user_id, turns):
        """查询前限定数据库、用户及SQL已过滤的轮次，避免全库召回后才过滤。"""
        return {"$and": [{"partition": self.partition}, {"user_id": user_id},
                          {"turn_id": {"$in": [turn["turn_id"] for turn in turns]}}]}

    def _chunks(self, user_id, turns):
        """按字符窗口分块双方原文；保留整轮指纹，命中任一块后恢复完整问答。"""
        chunks = []
        for turn in turns:
            fingerprint = turn_fingerprint(turn)
            text = turn_text(turn)
            for position in range(0, len(text), self.chunk_chars - self.chunk_overlap):
                content = text[position:position + self.chunk_chars]
                identity = hashlib.sha256(
                    f"v2:{self.chunk_chars}:{self.chunk_overlap}:{self.partition}:{user_id}:{turn['turn_id']}:{fingerprint}:{position}".encode("utf-8")
                ).hexdigest()
                chunks.append((identity, content, {
                    "partition": self.partition, "user_id": user_id, "turn_id": turn["turn_id"],
                    "session_id": turn["session_id"], "fingerprint": fingerprint,
                    "created_at": turn["created_at"],
                    "source_id": turn["messages"][0]["id"],
                    # v2块记录规范原文中的字符范围；更换ID前缀使旧索引自动补建位置元数据。
                    "start": position, "end": min(len(text), position + self.chunk_chars),
                }))
                if position + self.chunk_chars >= len(text):
                    break
        return chunks

    def _sync(self, user_id, turns):
        """只补充变化的块，分批生成向量；不删除候选窗口以外的其他轮次。"""
        slot = int(hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:8], 16) % len(self._sync_locks)
        with self._sync_locks[slot]:
            chunks = self._chunks(user_id, turns)
            old = self.collection.get(where=self._where(user_id, turns), include=["metadatas"])
            existing = set(old["ids"])
            wanted = {row[0] for row in chunks}
            changed = [row for row in chunks if row[0] not in existing]
            for offset in range(0, len(changed), 16):
                batch = changed[offset:offset + 16]
                vectors = self.embeddings.embed_documents([row[1] for row in batch])
                if len(vectors) != len(batch):
                    raise ValueError("历史Embedding返回数量不匹配")
                self.collection.upsert(ids=[row[0] for row in batch], embeddings=vectors,
                                       metadatas=[row[2] for row in batch])
            stale = existing - wanted
            if stale:
                self.collection.delete(ids=list(stale))
            # 只确认与当前SQL词法版本一致的待办；并发更正产生的新任务不会被旧索引者误删。
            from db.history_search import documents, pending_vectors
            from sqlalchemy import delete, select
            with self.repository.engine.begin() as connection:
                for turn in turns:
                    fingerprint = turn_fingerprint(turn)
                    current = connection.execute(select(documents.c.fingerprint).where(
                        documents.c.turn_id == turn["turn_id"], documents.c.user_id == user_id)).scalar_one_or_none()
                    if current == fingerprint:
                        connection.execute(delete(pending_vectors).where(
                            pending_vectors.c.turn_id == turn["turn_id"], pending_vectors.c.fingerprint == fingerprint))
                    elif current is None:
                        # 生成向量期间会话可能被删除；写后再验SQL，清掉这次晚到的旧向量。
                        self.remove_ids(user_id, [turn["turn_id"]])
            return len(chunks)

    def search(self, user_id, query, turns):
        """先同步授权候选，再余弦召回并按轮次取最高分；不返回索引中的正文。"""
        if not turns:
            return []
        chunk_count = self._sync(user_id, turns)
        return self._rank(query, self._where(user_id, turns), min(self.candidate_limit, chunk_count))

    def _rank(self, query, where, limit):
        """统一保留每轮的最高分及全部命中范围；仅返回候选元数据，正文由SQL复核。"""
        if limit < 1:
            return []
        vector = self.embeddings.embed_query(query)
        result = self.collection.query(query_embeddings=[vector], where=where,
                                       n_results=limit, include=["metadatas", "distances"])
        best = {}
        for meta, distance in zip(result["metadatas"][0], result["distances"][0]):
            score = 1 - distance
            identity = meta["turn_id"]
            if score >= self.min_similarity:
                entry = best.setdefault(identity, {"turn_id": identity, "fingerprint": meta["fingerprint"],
                                                    "score": score, "spans": []})
                entry["score"] = max(entry["score"], score)
                if "start" in meta and "end" in meta:
                    entry["spans"].append((meta["start"], meta["end"]))
        return sorted(best.values(), key=lambda row: row["score"], reverse=True)

    def search_all(self, user_id, query, turns, **filters):
        """先补建本次SQL种子，再查询本人全部已建立向量；旧历史由维护命令分页回填。

        用户/数据库/日期/会话在向量查询前过滤，结果仍需SQL指纹、完成状态、遗忘规则复核。
        返回量有上限；未回填的旧轮次不会被声称已有语义覆盖，index-stats暴露待办数。
        """
        if turns:
            self._sync(user_id, turns)
        conditions = [{"partition": self.partition}, {"user_id": user_id}]
        for field, op, value in (("session_id", "$eq", filters.get("session_id")),
                                 ("created_at", "$gte", filters.get("after")),
                                 ("created_at", "$lt", filters.get("before")),
                                 ("source_id", "$gt", filters.get("after_message_id"))):
            if value is not None:
                conditions.append({field: {op: value}})
        if filters.get("exclude_turn_ids"):
            conditions.append({"turn_id": {"$nin": list(filters["exclude_turn_ids"])}})
        if not self.collection.get(where={"$and": conditions}, limit=1)["ids"]:
            return []
        return self._rank(query, {"$and": conditions}, self.candidate_limit)

    def remove_turns(self, user_id, turns):
        """清理本次候选中已被遗忘策略排除的旧向量，不跨用户/数据库删除。"""
        if turns:
            self.collection.delete(where=self._where(user_id, turns))

    def remove_ids(self, user_id, identities):
        """跨本目录历史模型集合清理本人轮次；不需要原文，也不调用Embedding。"""
        if identities:
            for collection in self.client.list_collections():
                if collection.name.startswith("conversation_history_"):
                    self.client.get_collection(collection.name, embedding_function=None).delete(where={"$and": [
                        {"partition": self.partition}, {"user_id": user_id}, {"turn_id": {"$in": list(identities)}}]})

    def close(self):
        """服务退出时释放本地Chroma句柄；调用方不应与正在执行的检索同时关闭。"""
        self.client.close()
