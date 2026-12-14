"""历史是原文档案，摘要只推进水位；支持 MySQL/InnoDB 和本地 SQLite。"""
import hashlib
import logging
import time
from pathlib import Path
from uuid import uuid4

from sqlalchemy import LargeBinary, and_, cast, create_engine, func, insert, inspect, or_, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from db.memory_schema import conversations, memories, memory_cache_versions, memory_events, memory_users, messages, metadata, summary_versions, turns
from db.memory_extensions import conflicts, fact_details, scheduled_facts
from db.fact_cache_outbox import enqueue as enqueue_cache_invalidation
from memory.fact_rules import current_rows, effective_timestamp, normalize_candidate, note_key
from memory.fact_cache import FACT_FIELDS, MAX_FACT_ROWS
from services.chat_types import SessionCapacityError, SessionLeaseError

logger = logging.getLogger(__name__)


class DuplicateRequestError(ValueError):
    """同一用户会话重复提交已存在的 request_id，调用方应查询既有记录而不是重复追加。"""


class MemoryRepository:
    """关系存储入口；方法各自完成短事务，不在模型等待期间持有数据库事务。"""

    def __init__(self, database_url, clock=time.time, limits=None, fact_cache=None):
        """输入显式数据库 URL；仅接受 SQLite 或 MySQL，初始化连接池但不删除/迁移原有表。"""
        url = make_url(database_url)
        if url.get_backend_name() not in ("sqlite", "mysql"):
            raise ValueError("记忆数据库仅支持 SQLite 或 MySQL")
        options = {"pool_pre_ping": True}
        if url.get_backend_name() == "sqlite":
            if url.database and url.database != ":memory:":
                Path(url.database).parent.mkdir(parents=True, exist_ok=True)
            options["connect_args"] = {"check_same_thread": False, "timeout": 10}
        else:
            options["connect_args"] = {"connect_timeout": 3, "read_timeout": 5, "write_timeout": 5}
        self.engine = create_engine(url, **options)
        self.fact_cache = fact_cache
        self.legacy_cache_pending = False
        identity = url.render_as_string(hide_password=False)
        if url.get_backend_name() == "sqlite" and url.database in (None, "", ":memory:"):
            identity += uuid4().hex
        self._cache_partition = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        self.clock = clock
        self.limits = dict(max_hot_bytes_per_user=10000000, max_active_notes_per_user=200, max_answer_bytes=32000)
        self.limits.update(limits or {})
        if any(value <= 0 for value in self.limits.values()):
            raise ValueError("记忆配额必须大于0")

    def initialize(self):
        """增建缺失记忆表；已有MySQL身份列必须区分大小写，否则拒绝启动，要求显式迁移。"""
        from db import checkpoint_schema, memory_extensions, history_search, memory_lifecycle  # 只增建缺失表。
        metadata.create_all(self.engine)
        # 一次性升级检查，不进入普通读取路径；旧目录未退役时不能冒称旧副本已物理清除。
        if inspect(self.engine).has_table("memory_cache_namespaces"):
            with self.engine.connect() as connection:
                self.legacy_cache_pending = connection.execute(text(
                    "SELECT 1 FROM memory_cache_namespaces LIMIT 1")).first() is not None
        if self.legacy_cache_pending and self.fact_cache is not None:
            raise ValueError("请先运行retire_legacy_fact_cache迁移，停止旧发布者并清理旧缓存后再启用v3")
        from db.memory_extensions import schedule_due_index
        schedule_due_index.create(self.engine, checkfirst=True)
        from db.memory_privacy import migrate_legacy_deletions
        migrate_legacy_deletions(self)
        if self.engine.dialect.name == "mysql":
            with self.engine.connect() as connection:
                rows = connection.execute(text(
                    "SELECT TABLE_NAME, COLLATION_NAME FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA=DATABASE() AND COLUMN_NAME='user_id' "
                    "AND TABLE_NAME IN ('memory_users','memory_conversations','user_memories')"
                )).all()
            if len(rows) != 3 or any(row[1] != "utf8mb4_bin" for row in rows):
                raise SQLAlchemyError("记忆库user_id排序规则不安全，请先显式迁移为utf8mb4_bin；未修改已有数据")

    @staticmethod
    def scope_key(scope):
        """将服务端生成的用户/会话 scope 哈希为定长数据库键，不用哈希代替授权。"""
        return hashlib.sha256(scope.encode("utf-8")).hexdigest()

    def _ensure(self, scope, user_id, session_id):
        """首次访问时补齐用户互斥行与会话行；唯一约束处理并发创建，不重置已有摘要。"""
        key = self.scope_key(scope)
        from db.memory_lifecycle import deleted_conversations
        with self.engine.connect() as connection:
            if connection.execute(select(deleted_conversations.c.scope).where(deleted_conversations.c.scope == key)).first():
                raise ValueError("会话已删除，请使用新的session_id")
        for table, identity, values in (
            (memory_users, memory_users.c.user_id == user_id, {"user_id": user_id}),
            (conversations, conversations.c.scope == key, {
                "scope": key, "user_id": user_id, "session_id": session_id,
                "summary": "", "summary_upto": 0, "revision": 0, "owner": "", "lease_until": 0,
            }),
        ):
            try:
                with self.engine.begin() as connection:
                    if connection.execute(select(table).where(identity)).first() is None:
                        connection.execute(insert(table).values(**values))
            except IntegrityError:
                with self.engine.connect() as connection:
                    if connection.execute(select(table).where(identity)).first() is None:
                        raise
        return key

    def claim(self, scope, user_id, session_id, owner, ttl):
        """申请数据库中的会话租约，配合 Redis 租约防止缓存丢失后发生并发写；返回 bool。"""
        key = self._ensure(scope, user_id, session_id)
        now = self.clock()
        # 比较过期时间与更新owner在同一个UPDATE里完成，不能先SELECT再无条件UPDATE。
        with self.engine.begin() as connection:
            result = connection.execute(update(conversations).where(
                conversations.c.scope == key, conversations.c.user_id == user_id,
                conversations.c.lease_until <= now,
            ).values(owner=owner, lease_until=now + ttl))
            if result.rowcount == 1:
                connection.execute(update(turns).where(
                    turns.c.scope == key, turns.c.status == "running",
                ).values(status="failed"))
            return result.rowcount == 1

    def _owned(self, connection, key, owner):
        """事务内锁定并返回会话行；只有未过期的匹配 owner 可写，失效则抛异常。"""
        row = connection.execute(select(conversations).where(
            conversations.c.scope == key,
        ).with_for_update()).mappings().one()
        if row["owner"] != owner or row["lease_until"] <= self.clock():
            raise SessionLeaseError("数据库会话处理权已失效")
        return row

    def release(self, scope, owner):
        """释放匹配owner的租约，并将其遗留running请求标失败；不删除历史，正常完成状态不变。"""
        key = self.scope_key(scope)
        with self.engine.begin() as connection:
            result = connection.execute(update(conversations).where(
                conversations.c.scope == key, conversations.c.owner == owner,
            ).values(owner="", lease_until=0))
            if result.rowcount == 1:
                connection.execute(update(turns).where(
                    turns.c.scope == key, turns.c.status == "running",
                ).values(status="failed"))
            return result.rowcount == 1

    def start_request(self, scope, user_id, owner, request_id, text, candidates, expected_forget_version=None):
        """原子保存用户原文、running请求及分析器确认的记忆操作。

        由ChatService.open_turn调用；candidates是规则/模型分析后经过业务校验的操作，
        expected_forget_version是分析前读取的遗忘版本。成功返回(turn_id, message_id)。
        原文/事实/请求状态/事实缓存版本共同提交，任一步骤抛异常则由事务一起回滚。
        """
        key = self.scope_key(scope)
        turn_id = uuid4().hex
        with self.engine.begin() as connection:
            # SQLite也取得写锁；不同会话共享本人事实/遗忘版本，不能仅锁会话行。
            connection.execute(update(memory_users).where(memory_users.c.user_id == user_id).values(user_id=user_id))
            from db.memory_privacy import epoch
            if expected_forget_version is not None and epoch(connection, user_id) != expected_forget_version:
                raise ValueError("分析期间遗忘规则已变化，请重新发送请求")
            row = self._owned(connection, key, owner)
            if row["user_id"] != user_id:
                raise PermissionError("会话不属于当前用户")
            connection.execute(select(memory_users).where(
                memory_users.c.user_id == user_id,
            ).with_for_update()).one()
            # 去重范围是scope+request_id；不同用户或会话可有相同外部请求编号。
            existing = connection.execute(select(turns.c.id).where(
                turns.c.scope == key, turns.c.request_id == request_id,
            )).first()
            if existing:
                raise DuplicateRequestError("request_id 已存在，请查询历史确认结果，不要重复追加")
            self._check_hot_quota(connection, user_id, text)
            now = self.clock()
            connection.execute(insert(turns).values(
                id=turn_id, scope=key, request_id=request_id, status="running", created_at=now,
            ))
            # SQL消息ID由数据库生成，事实来源引用它；turn_id则标识用户与助手组成的一轮。
            message_id = connection.execute(insert(messages).values(
                turn_id=turn_id, scope=key, role="user", content=text, created_at=now,
            )).inserted_primary_key[0]
            # changed只追踪事实集合/遗忘等是否变化；不是“用户消息是否写入成功”。
            changed = False
            for candidate in candidates:
                changed = self._apply_memory(connection, user_id, message_id, candidate, text, now) or changed
            from db.memory_privacy import record_request
            record_request(connection, user_id, turn_id)
            # 事实缓存版本按用户共享；会话revision只描述本会话快照，二者用途不同。
            if changed:
                new_version = self._advance_memory_version(connection, user_id)
            connection.execute(update(conversations).where(conversations.c.scope == key).values(
                revision=conversations.c.revision + 1,
            ))
        # 已离开engine.begin，SQL事务已提交后才通知Redis；缓存故障不撤销已提交事实。
        if changed and self.fact_cache:
            self._notify_cache_outbox(user_id)
        return turn_id, message_id

    def _apply_memory(self, connection, user_id, message_id, candidate, source, now):
        """保存有原文依据的候选，保留更正事件和删除墓碑。

        返回是否改变事实/冲突状态，供start_request在同一事务里推进缓存版本。
        """
        # 模型返回了合法JSON不代表事实正确，入库前仍核验值/对象/证据确实来自本轮原话。
        candidate = normalize_candidate(candidate, source)
        if candidate.action not in ("upsert", "delete", "conflict"):
            raise ValueError("记忆操作无效")
        if candidate.action != "delete" and candidate.value not in source:
            raise ValueError("长期记忆值必须直接来自当前用户原文")
        if candidate.action != "delete" and candidate.entity != "profile" and candidate.entity not in source:
            raise ValueError("记忆对象必须有当前原文依据")
        if candidate.evidence and candidate.evidence not in source:
            raise ValueError("记忆证据必须是用户原文片段")
        if candidate.valid_at and candidate.valid_at not in source:
            raise ValueError("有效时间必须来自原文，不能推测")
        # 遗忘不是简单DELETE事实行：还需禁止旧历史/摘要/检查点在以后恢复相同来源。
        if candidate.action == "delete":
            from db.memory_privacy import forget
            return forget(connection, self, user_id, candidate, message_id, now)
        from db.memory_extensions import forget_rules
        if connection.execute(select(forget_rules.c.id).where(
            forget_rules.c.user_id == user_id, forget_rules.c.attribute == candidate.key,
            forget_rules.c.entity_id.in_(["*", candidate.entity]), forget_rules.c.cutoff_id >= message_id,
        ).limit(1)).first():
            return False
        key = candidate.storage_key
        starts = effective_timestamp(candidate.valid_at)
        # “下月起换型号”只保存待生效计划；不能让后来写入的未来值提前覆盖当前值。
        if starts is not None and starts > now and candidate.action != "delete":
            from db.memory_schedule import schedule
            return schedule(connection, self, user_id, message_id, candidate, source, starts)
        row = connection.execute(select(memories).where(
            memories.c.user_id == user_id, memories.c.memory_key == key,
        )).mappings().first()
        # 旧计划晚激活时也必须服从来源消息顺序，不能倒过来覆盖后来明确更新的事实。
        if row and row["source_message_id"] >= message_id:
            return False
        if candidate.key.startswith("note:budget:"):
            legacy = connection.execute(self._memory_query().where(memories.c.user_id == user_id,
                     memories.c.status == "active", memories.c.memory_key != key)).mappings().all()
            for previous in legacy:
                if (previous.get("entity_id") == candidate.entity and previous.get("attribute", "").startswith("note:")
                        and note_key(previous["value"]) == candidate.key and previous["source_message_id"] < message_id):
                    connection.execute(update(memories).where(memories.c.id == previous["id"]).values(status="superseded"))
        if candidate.key.startswith("note:") and (row is None or row["status"] != "active"):
            count = connection.execute(select(func.count()).select_from(memories).where(
                memories.c.user_id == user_id, memories.c.status == "active", memories.c.memory_key.startswith("note:")
            )).scalar_one()
            if count >= self.limits["max_active_notes_per_user"]:
                raise SessionCapacityError("有效记忆笔记数量已达配额，请先整理已有笔记")
        # 相同属性出现多个未确认值时标记conflicted，供服务澄清，不擅自选一个当当前值。
        if candidate.action == "conflict":
            connection.execute(insert(conflicts).values(
                user_id=user_id, memory_key=candidate.key, entity_id=candidate.entity,
                source_message_id=message_id, evidence=source, status="unresolved", created_at=now,
            ))
            if row:
                connection.execute(update(memories).where(memories.c.id == row["id"]).values(status="conflicted"))
            return True
        connection.execute(update(conflicts).where(
            conflicts.c.user_id == user_id, conflicts.c.memory_key == candidate.key,
            conflicts.c.entity_id == candidate.entity, conflicts.c.status == "unresolved",
        ).values(status="resolved"))
        memory_id = row["id"] if row else uuid4().hex
        value = candidate.value
        values = {
            "value": value, "source_message_id": message_id,
            "status": "active", "updated_at": now,
        }
        if row:
            connection.execute(update(memories).where(memories.c.id == memory_id).values(**values))
        else:
            connection.execute(insert(memories).values(
                id=memory_id, user_id=user_id, memory_key=key, **values,
            ))
        from memory.checkpointer import upsert
        upsert(connection, fact_details, dict(memory_id=memory_id, attribute=candidate.key,
                                            entity_id=candidate.entity, evidence=candidate.evidence or candidate.value,
                                            valid_at=candidate.valid_at))
        connection.execute(insert(memory_events).values(
            memory_id=memory_id, event=candidate.action, value=value,
            source_message_id=message_id, created_at=now,
        ))
        return True

    def _advance_memory_version(self, connection, user_id):
        """同事务推进并返回新版本，提交后据此回收旧键；回滚时事实与版本一起回滚。"""
        result = connection.execute(update(memory_cache_versions).where(
            memory_cache_versions.c.user_id == user_id,
        ).values(version=memory_cache_versions.c.version + 1))
        if result.rowcount == 0:
            connection.execute(insert(memory_cache_versions).values(user_id=user_id, version=1))
        version = connection.execute(select(memory_cache_versions.c.version).where(
            memory_cache_versions.c.user_id == user_id)).scalar_one()
        # 所有事实变化入口都经过这里；即使写入进程没有Redis，也必须同事务保存失效待办。
        enqueue_cache_invalidation(connection, user_id, version, self.clock())
        return version

    def flush_cache_outbox(self, limit=20, user_id=None):
        """后台/维护命令投递到期失效事件；SQL领取与确认失败继续抛出，事件不会提前完成。"""
        from db.fact_cache_outbox import dispatch_pending
        return dispatch_pending(self, limit, user_id)

    def _notify_cache_outbox(self, user_id):
        """SQL提交后立即尝试本用户待办；故障不能把已提交事实误报为回滚，后台可继续重试。"""
        try:
            self.flush_cache_outbox(limit=1, user_id=user_id)
        except Exception as error:
            logger.warning("事实已提交，缓存失效待办稍后重试：%s", type(error).__name__)

    def memory_version(self, user_id):
        """一次SELECT同时查缓存版本与最近生效点；跨过日期时先原子激活，再读取新版本。"""
        due = select(func.min(scheduled_facts.c.effective_at)).where(
            scheduled_facts.c.user_id == user_id, scheduled_facts.c.status == "pending").scalar_subquery()
        with self.engine.connect() as connection:
            row = connection.execute(select(memory_cache_versions.c.version, due.label("next_due")).where(
                memory_cache_versions.c.user_id == user_id,
            )).first()
        if row and row.next_due is not None and row.next_due <= self.clock():
            from db.memory_schedule import activate_due
            activate_due(self, user_id)
            return self.memory_version(user_id)
        return row.version if row else 0

    def memory_cache_stats(self, user_id):
        """API读取本人当前进程缓存统计；禁用时明确返回不适用。"""
        if self.fact_cache is None:
            return {"enabled": False, "available": False, "scope": "current_process", "hit_rate": None}
        return self.fact_cache.stats(user_id)

    def snapshot(self, scope, owner, keep=10, pending_limit=200):
        """事务内读取本会话快照，供open_turn分析、摘要及组装上下文。

        summary：旧摘要；summary_upto：摘要已覆盖到的原文消息ID；revision：会话快照版本。
        pending：水位之后最早的有限消息（待摘要）；recent：最近keep条，恢复为时间正序。
        forget_version：本次快照读取时的用户遗忘版本。两种消息窗口可能重叠，均不删除原文。
        """
        key = self.scope_key(scope)
        with self.engine.begin() as connection:
            row = dict(self._owned(connection, key, owner))
            # 当前running轮的用户原话要参与本轮准备；failed轮不混入普通近期窗口。
            eligible = and_(
                messages.c.scope == key,
                or_(turns.c.status == "completed", turns.c.status == "running"),
            )
            # 已物理到期的冷消息不应占满最早200条待处理窗口，否则后来的有效原文永远轮不到摘要。
            from db.memory_extensions import archived_messages, retired_archives
            expired = select(archived_messages.c.message_id).join(
                retired_archives, retired_archives.c.batch_id == archived_messages.c.batch_id).where(
                    archived_messages.c.message_id == messages.c.id).exists()
            eligible = and_(eligible, ~expired)
            base = select(messages).join(turns, turns.c.id == messages.c.turn_id).where(eligible)
            pending = connection.execute(base.where(
                messages.c.id > row["summary_upto"],
            ).order_by(messages.c.id).limit(pending_limit)).mappings().all()
            recent = connection.execute(base.order_by(
                messages.c.id.desc(),
            ).limit(keep)).mappings().all()
            # pending按正序查最早原文；recent按倒序取最近N条，再反转供模型按时间阅读。
            row["pending"] = [dict(message) for message in pending]
            row["recent"] = list(reversed([dict(message) for message in recent]))
            from db.memory_privacy import epoch
            row["forget_version"] = epoch(connection, row["user_id"])
            return row

    def access_policy(self, user_id):
        """读取本人持久遗忘规则，供近期窗口、摘要和两类检索共同执行。"""
        from db.memory_privacy import policy
        with self.engine.connect() as connection:
            return policy(connection, user_id)

    def deletion_targets(self, user_id):
        """删除定位同时考虑尚未生效计划；相同属性/对象合并，不向模型暴露任意数据库键。"""
        import json
        rows = self.active_memories(user_id)
        with self.engine.connect() as connection:
            pending = connection.execute(select(scheduled_facts).where(
                scheduled_facts.c.user_id == user_id, scheduled_facts.c.status == "pending")).mappings()
            for row in pending:
                item = json.loads(row["candidate_json"])
                rows.append(dict(memory_key=item["key"], attribute=item["key"], value=item["value"],
                                 entity_id=item["entity"], source_message_id=row["source_message_id"]))
        return list({(row["attribute"], row["entity_id"]): row for row in rows}.values())

    def assert_request_current(self, user_id, turn_id):
        """输出/恢复前复核SQL版本；不能让旧检查点重新恢复已遗忘的上下文。"""
        from db.memory_privacy import assert_current
        with self.engine.connect() as connection:
            assert_current(connection, user_id, turn_id)

    def commit_summary(self, scope, owner, revision, upto_id, summary):
        """版本和租约匹配后保存摘要及覆盖水位，并留摘要版本；不会 DELETE 原文。"""
        key = self.scope_key(scope)
        with self.engine.begin() as connection:
            row = self._owned(connection, key, owner)
            # 生成摘要期间不持有SQL事务；提交时再比快照版本，防止覆盖并发变化后的摘要。
            if row["revision"] != revision or upto_id <= row["summary_upto"]:
                return False
            covered = connection.execute(select(messages.c.id).join(turns, turns.c.id == messages.c.turn_id).where(
                messages.c.scope == key, messages.c.id == upto_id,
                messages.c.role == "assistant", turns.c.status == "completed",
            )).first()
            if covered is None or not summary.strip():
                raise ValueError("摘要水位或正文无效")
            # 覆盖当前摘要并前移水位；原文仍在memory_messages，不执行消息DELETE。
            connection.execute(update(conversations).where(conversations.c.scope == key).values(
                summary=summary, summary_upto=upto_id, revision=revision + 1,
            ))
            connection.execute(insert(summary_versions).values(
                scope=key, summary=summary, upto_id=upto_id, created_at=self.clock(),
            ))
            return True

    def finish_request(self, scope, owner, turn_id, answer):
        """正常结束时事务保存助手回答并标记completed；失效owner不能写入，异常会回滚。"""
        key = self.scope_key(scope)
        with self.engine.begin() as connection:
            # 必须仍持有当前owner；Redis快速锁即使丢失，SQL也拒绝旧请求继续写入。
            conversation = self._owned(connection, key, owner)
            connection.execute(update(memory_users).where(memory_users.c.user_id == conversation["user_id"]).values(user_id=conversation["user_id"]))
            from db.memory_privacy import assert_current
            assert_current(connection, conversation["user_id"], turn_id)
            connection.execute(select(memory_users).where(memory_users.c.user_id == conversation["user_id"]).with_for_update()).one()
            if len(answer.encode("utf-8")) > self.limits["max_answer_bytes"]:
                raise SessionCapacityError("回答超过归档长度上限")
            self._check_hot_quota(connection, conversation["user_id"], answer)
            row = connection.execute(select(turns).where(
                turns.c.id == turn_id, turns.c.scope == key,
            )).mappings().one()
            if row["status"] != "running":
                raise DuplicateRequestError("该请求已经结束")
            connection.execute(insert(messages).values(
                scope=key, turn_id=turn_id, role="assistant", content=answer, created_at=self.clock(),
            ))
            connection.execute(update(turns).where(turns.c.id == turn_id).values(status="completed"))
            # 只在完整回答入库成功后维护倒排索引和向量待办；事务回滚时三者一起回滚。
            # 向量生成留给检索增量补建/维护命令，不在回答落库事务中等待Embedding接口。
            from db.history_search import index_turn
            pair = [dict(item) for item in connection.execute(select(messages).where(
                messages.c.turn_id == turn_id).order_by(messages.c.id)).mappings()]
            index_turn(connection, conversation["user_id"], dict(turn_id=turn_id, messages=pair, created_at=row["created_at"]))
            connection.execute(update(conversations).where(conversations.c.scope == key).values(
                revision=conversations.c.revision + 1,
            ))

    def _check_hot_quota(self, connection, user_id, added_text):
        """在用户互斥行锁内统计热正文UTF-8字节；超额拒绝新增，不静默删除旧消息。"""
        used = connection.execute(select(func.coalesce(func.sum(func.length(cast(messages.c.content, LargeBinary))), 0)).select_from(
            messages.join(conversations, conversations.c.scope == messages.c.scope)
        ).where(conversations.c.user_id == user_id)).scalar_one()
        if used + len(added_text.encode("utf-8")) > self.limits["max_hot_bytes_per_user"]:
            raise SessionCapacityError("聊天热正文已达存储配额，请先归档或整理历史")

    def fail_request(self, turn_id):
        """异常/取消后将仍在running的本请求标成failed，不伪造助手回答，也不删除用户原文。"""
        with self.engine.begin() as connection:
            connection.execute(update(turns).where(
                turns.c.id == turn_id, turns.c.status == "running",
            ).values(status="failed"))

    def request(self, scope, user_id, request_id):
        """按已认证用户与会话读取请求；用于恢复和检查点列表，其他用户与不存在均返回None。"""
        with self.engine.connect() as connection:
            row = connection.execute(select(turns).join(conversations, conversations.c.scope == turns.c.scope).where(
                turns.c.scope == self.scope_key(scope), conversations.c.user_id == user_id,
                turns.c.request_id == request_id,
            )).mappings().first()
            return dict(row) if row else None

    def request_snapshot(self, scope, user_id, request_id):
        """按本人会话读取请求状态与原问答，供断线查询；不存在或属于他人时返回None。

        状态和正文用一次查询读取，防止读到completed却漏掉刚提交的回答。
        已过期的running在返回视图中按failed处理；真正恢复仍先重新取得租约。
        失败请求仅在最后一轮且遗忘版本有效时有恢复资格，SQL错误继续向上抛出。
        """
        key = self.scope_key(scope)
        statement = select(
            turns.c.id.label("turn_id"), turns.c.status, conversations.c.lease_until,
            messages.c.id.label("message_id"), messages.c.role, messages.c.content,
        ).join(conversations, conversations.c.scope == turns.c.scope).outerjoin(
            messages, messages.c.turn_id == turns.c.id,
        ).where(
            turns.c.scope == key, conversations.c.user_id == user_id,
            turns.c.request_id == request_id,
        ).order_by(messages.c.id)
        with self.engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
            if not rows:
                return None
            first = rows[0]
            status = first["status"]
            if status == "running" and first["lease_until"] <= self.clock():
                status = "failed"
            can_resume = status == "failed"
            if can_resume:
                latest = connection.execute(select(messages.c.turn_id).where(
                    messages.c.scope == key, messages.c.role == "user",
                ).order_by(messages.c.id.desc()).limit(1)).scalar_one_or_none()
                from db.memory_privacy import assert_current
                try:
                    assert_current(connection, user_id, first["turn_id"])
                except ValueError:
                    can_resume = False
                can_resume = can_resume and latest == first["turn_id"]
            return {
                "id": first["turn_id"], "status": status, "can_resume": can_resume,
                "messages": [dict(id=row["message_id"], turn_id=row["turn_id"],
                                  role=row["role"], content=row["content"])
                             for row in rows if row["message_id"] is not None],
            }

    def resume_request(self, scope, user_id, owner, request_id):
        """在持有新租约时重开本会话最后一个失败请求，不重复归档用户消息或提取长期记忆。"""
        key = self.scope_key(scope)
        with self.engine.begin() as connection:
            self._owned(connection, key, owner)
            row = connection.execute(select(turns).join(conversations, conversations.c.scope == turns.c.scope).where(
                turns.c.scope == key, turns.c.request_id == request_id, conversations.c.user_id == user_id,
            )).mappings().first()
            if row is None:
                raise LookupError("未找到本人请求")
            from db.memory_privacy import assert_current
            # 归属正确也不一定能恢复：后来发生遗忘时，旧检查点携带的上下文必须拒用。
            assert_current(connection, user_id, row["id"])
            source = connection.execute(select(messages.c.id).where(
                messages.c.turn_id == row["id"], messages.c.role == "user",
            )).scalar_one()
            latest = connection.execute(select(messages.c.turn_id).where(
                messages.c.scope == key, messages.c.role == "user",
            ).order_by(messages.c.id.desc()).limit(1)).scalar_one()
            # 仅继续最后一次失败执行，避免在已有后续对话后再写入一条过时回答。
            if row["status"] != "failed" or latest != row["id"]:
                raise DuplicateRequestError("只能恢复会话最后一个失败请求；已有后续对话请新建请求")
            connection.execute(update(turns).where(turns.c.id == row["id"]).values(status="running"))
            return row["id"], source

    def history(self, scope, user_id, limit=50, before_id=None):
        """按认证用户和会话分页返回原始记录及请求状态，不能借session_id读取其他用户。"""
        statement = select(messages, turns.c.status, turns.c.request_id).join(
            turns, turns.c.id == messages.c.turn_id,
        ).join(conversations, conversations.c.scope == messages.c.scope).where(
            messages.c.scope == self.scope_key(scope), conversations.c.user_id == user_id,
        )
        if before_id is not None:
            statement = statement.where(messages.c.id < before_id)
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(
                statement.order_by(messages.c.id.desc()).limit(min(max(limit, 1), 100)),
            ).mappings()]

    def _fact_snapshot(self, user_id, keys, limit):
        """旁路未命中/强制SQL时，在新短事务取得本人事实、遗忘版本与下一生效点。

        元数据和正文共享SQL快照；回填标记须先于此事务取得，才能让并发删除撤销旧回填。
        若未来计划已到期，退出事务再激活并重读；不在读事务内升级锁或等待Redis。
        """
        from db.memory_extensions import forget_epochs
        for _ in range(2):
            read_at = self.clock()
            with self.engine.connect() as connection:
                if connection.dialect.name == "mysql":
                    connection = connection.execution_options(isolation_level="REPEATABLE READ")
                with connection.begin():
                    if connection.dialect.name == "sqlite":
                        connection.exec_driver_sql("BEGIN")
                    version = select(forget_epochs.c.version).where(forget_epochs.c.user_id == user_id).scalar_subquery()
                    due = select(func.min(scheduled_facts.c.effective_at)).where(
                        scheduled_facts.c.user_id == user_id, scheduled_facts.c.status == "pending").scalar_subquery()
                    meta = connection.execute(select(func.coalesce(version, 0).label("forget_version"),
                                                     due.label("next_due"))).one()
                    rows = [dict(row) for row in connection.execute(self._memory_query().where(
                        memories.c.user_id == user_id, memories.c.status == "active",
                        func.coalesce(fact_details.c.attribute, memories.c.memory_key).in_(keys),
                    ).order_by(memories.c.source_message_id.desc()).limit(limit)).mappings()] if keys else []
            if meta.next_due is not None and meta.next_due <= self.clock():
                from db.memory_schedule import activate_due
                activate_due(self, user_id)
                continue
            rows = [row for row in rows if row.get("expires_at") is None or row["expires_at"] > self.clock()]
            return dict(rows=current_rows(rows), forget_version=meta.forget_version,
                        next_due=meta.next_due, read_at=read_at, cacheable=len(rows) <= MAX_FACT_ROWS)
        raise ValueError("计划生效点持续变化，请重新读取事实")

    def _append_memory_keywords(self, user_id, terms, keys, rows, limit):
        """在字段查询剩余名额内追加本人有效正文匹配；自由笔记关键词结果不写事实缓存。"""
        rows = list(rows)
        remaining = min(limit, 100) - len(rows)
        if terms and remaining > 0:
            with self.engine.connect() as connection:
                base = self._memory_query().where(memories.c.user_id == user_id, memories.c.status == "active")
                attribute = func.coalesce(fact_details.c.attribute, memories.c.memory_key)
                matched = connection.execute(base.where(
                    attribute.not_in(keys),
                    or_(*(func.lower(memories.c.value).contains(term.lower(), autoescape=True) for term in terms)),
                ).order_by(memories.c.source_message_id.desc()).limit(1000)).mappings()
                rows.extend(current_rows([dict(row) for row in matched])[:remaining])
        return rows

    def search_memories(self, user_id, terms=(), keys=(), limit=20, require_fresh=False, policy=None):
        """固定字段采用单用户旁路缓存；笔记继续SQL关键词；最终统一执行遗忘与来源过滤。

        聊天同一阶段传入已取得的policy避免重复读取；独立调用自行查SQL策略。
        更正请求require_fresh直接SQL。epoch不一致时回源，防止已删除会话事实从缓存复活。
        """
        if limit <= 0:
            return []
        limit = min(limit, 100)
        eligible = bool(keys) and self.fact_cache is not None and set(keys).issubset(FACT_FIELDS) and not require_fresh
        if eligible:
            snapshot = self.fact_cache.get_or_load(self._cache_partition, user_id,
                lambda: self._fact_snapshot(user_id, FACT_FIELDS, MAX_FACT_ROWS + 1))
            if not snapshot["cacheable"]:
                # 候选超限不把前200条当完整缓存；按本次属性重新查询，保证后面的字段也能找到。
                snapshot = self._fact_snapshot(user_id, keys, limit)
        else:
            snapshot = self._fact_snapshot(user_id, keys, limit)
        # 独立调用在取得候选后读取当前遗忘策略；聊天传入同阶段策略，输出处仍核验并发变化。
        policy = policy if policy is not None else self.access_policy(user_id)
        if snapshot["forget_version"] != policy.version:
            # 更近的遗忘版本可能没有逐事实规则（例如整会话删除），必须重取正文而非只过滤旧值。
            if eligible:
                self.fact_cache.invalidate(self._cache_partition, user_id)
            snapshot = self._fact_snapshot(user_id, keys, limit)
            policy = self.access_policy(user_id)
            if snapshot["forget_version"] != policy.version:
                raise ValueError("读取期间遗忘规则持续变化，请重新发送请求")
        rows = [row for row in snapshot["rows"] if row.get("attribute", row["memory_key"]) in keys][:limit]
        rows = self._append_memory_keywords(user_id, terms, keys, rows, limit)
        return policy.facts(current_rows(rows))

    def list_memories(self, user_id, limit=50):
        """返回当前用户的有效记忆，供管理接口查看；不返回其他用户或已删除记录。"""
        self.memory_version(user_id)
        with self.engine.connect() as connection:
            return current_rows([dict(row) for row in connection.execute(self._memory_query().where(
                memories.c.user_id == user_id, memories.c.status == "active",
            ).order_by(memories.c.updated_at.desc()).limit(1000)).mappings()])[:min(limit, 100)]

    @staticmethod
    def _memory_query():
        """给旧字段补默认profile对象，新字段返回对象/证据/有效时间，兼容已有记忆行。"""
        return select(memories, func.coalesce(fact_details.c.attribute, memories.c.memory_key).label("attribute"),
                      func.coalesce(fact_details.c.entity_id, "profile").label("entity_id"),
                      fact_details.c.evidence, fact_details.c.valid_at).outerjoin(fact_details, fact_details.c.memory_id == memories.c.id)

    def active_memories(self, user_id, ids=None):
        """向量索引和召回复核读取SQL当前有效事实，强制本人范围，不信任索引中可能过期的内容。"""
        self.memory_version(user_id)
        query = self._memory_query().where(memories.c.user_id == user_id, memories.c.status == "active")
        if ids is not None:
            if not ids:
                return []
        with self.engine.connect() as connection:
            rows = current_rows([dict(row) for row in connection.execute(query.order_by(memories.c.source_message_id.desc()).limit(1000)).mappings()])
        return self.access_policy(user_id).facts([row for row in rows if ids is None or row["id"] in ids])

    def unresolved_conflicts(self, user_id, keys, entity=None):
        """召回前读取本人未解决冲突；有明确对象时只返回该对象，不把冲突当作已确认事实。"""
        query = select(conflicts).where(conflicts.c.user_id == user_id, conflicts.c.status == "unresolved",
                                         conflicts.c.memory_key.in_(keys))
        if entity:
            query = query.where(conflicts.c.entity_id.in_([entity, "profile"]))
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(query.order_by(conflicts.c.id.desc()).limit(10)).mappings()]

    def superseded_values(self, user_id):
        """返回已更正/停用且不再属于任何有效事实的旧原文值，用于遮蔽摘要中的已知旧值。"""
        active = {row["value"] for row in self.active_memories(user_id)}
        with self.engine.connect() as connection:
            old = connection.execute(select(memory_events.c.value).join(memories, memories.c.id == memory_events.c.memory_id).where(
                memories.c.user_id == user_id,
            ).order_by(memory_events.c.id.desc()).limit(1000)).scalars()
            return sorted({value for value in old if value and value not in active}, key=len, reverse=True)

    def delete_memory(self, user_id, memory_id):
        """按认证用户软删除记忆并记录事件；不存在/不属于本人均返回False，不泄露归属。"""
        with self.engine.begin() as connection:
            connection.execute(update(memory_users).where(memory_users.c.user_id == user_id).values(user_id=user_id))
            connection.execute(select(memory_users).where(
                memory_users.c.user_id == user_id,
            ).with_for_update()).first()
            row = connection.execute(select(memories).where(
                memories.c.id == memory_id, memories.c.user_id == user_id,
                memories.c.status == "active",
            ).with_for_update()).mappings().first()
            if row is None:
                return False
            from db.memory_privacy import forget
            from memory.long_term import MemoryCandidate
            details = connection.execute(self._memory_query().where(memories.c.id == memory_id)).mappings().one()
            cutoff = connection.execute(select(func.max(messages.c.id)).join(
                conversations, conversations.c.scope == messages.c.scope).where(conversations.c.user_id == user_id)).scalar_one() or 0
            forget(connection, self, user_id, MemoryCandidate(details["attribute"], "", "delete", details["entity_id"]), cutoff, self.clock())
            new_version = self._advance_memory_version(connection, user_id)
        if self.fact_cache:
            self._notify_cache_outbox(user_id)
        return True

    def history_turns(self, user_id, *, session_id=None, after=None, before=None,
                      limit=200, exclude_turn_ids=(), turn_ids=None, before_message_id=None, after_message_id=None):
        """先按认证用户/会话/轮次起始时间过滤，再取有限已完成问答；不按原文LIKE匹配。

        before是排他上界；用户消息ID决定新旧次序。返回双方消息供BM25、向量索引和
        命中后SQL复核使用；冷正文仍由MemoryArchive恢复，失败轮次不会成为检索证据。
        """
        if not user_id or not user_id.strip() or limit < 1:
            raise ValueError("历史检索用户和候选上限无效")
        if after is not None and before is not None and after >= before:
            raise ValueError("历史检索开始时间必须早于结束时间")
        if turn_ids is not None and not turn_ids:
            return []
        query = select(turns.c.id, turns.c.request_id, turns.c.created_at, messages.c.id.label("source_id"),
                       conversations.c.session_id).join(
            conversations, conversations.c.scope == turns.c.scope,
        ).join(messages, messages.c.turn_id == turns.c.id).where(
            conversations.c.user_id == user_id, turns.c.status == "completed", messages.c.role == "user",
        )
        if session_id is not None:
            query = query.where(conversations.c.session_id == session_id)
        if after is not None:
            query = query.where(turns.c.created_at >= after)
        if before is not None:
            query = query.where(turns.c.created_at < before)
        if exclude_turn_ids:
            query = query.where(turns.c.id.not_in(exclude_turn_ids))
        if turn_ids is not None:
            query = query.where(turns.c.id.in_(turn_ids))
        # 主键游标分页，不用OFFSET随数据增长反复跳过前面的行；另一个水位用于摘要失败兜底。
        if before_message_id is not None:
            query = query.where(messages.c.id < before_message_id)
        if after_message_id is not None:
            query = query.where(messages.c.id > after_message_id)
        with self.engine.connect() as connection:
            selected = [dict(row) for row in connection.execute(
                query.order_by(messages.c.id.desc()).limit(limit)
            ).mappings()]
            if not selected:
                return []
            ids = [row["id"] for row in selected]
            originals = connection.execute(select(messages).join(
                conversations, conversations.c.scope == messages.c.scope,
            ).where(conversations.c.user_id == user_id, messages.c.turn_id.in_(ids))
                .order_by(messages.c.id)).mappings()
            grouped = {identity: [] for identity in ids}
            for row in originals:
                grouped[row["turn_id"]].append(dict(row))
        return [dict(turn_id=row["id"], request_id=row["request_id"],
                     session_id=row["session_id"], created_at=row["created_at"], source_id=row["source_id"],
                     messages=grouped[row["id"]]) for row in selected
                if [message["role"] for message in grouped[row["id"]]] == ["user", "assistant"]]
