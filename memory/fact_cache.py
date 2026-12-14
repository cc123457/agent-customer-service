"""固定事实旁路缓存：每数据库/用户一个键，SQL为权威，更新后删除缓存。"""
import hashlib
import json
import math
import secrets
import time
from collections import OrderedDict
from threading import Lock

from redis.exceptions import RedisError

FACT_FIELDS = frozenset({"device_model", "floor_type", "pet_status", "reply_style"})
MAX_FACT_ROWS = 200

_FILL_LUA = """
-- KEYS[1]是本人固定事实HASH；正文与随机回填标记位于同一个键。
-- Python _fill传入ARGV：1=reserve/commit/cancel；2=随机标记；3=正文JSON；4=绝对截止Unix毫秒。
-- reserve先占空键，之后Python才查询SQL；并发失效DEL同时撤销正文和标记。
-- commit/cancel仅允许原标记操作；失效/淘汰后旧查询不能重新创建键。
-- 原子范围只有此Redis键；返回1表示成功，0表示已被占用、失效或超过截止时间。
if ARGV[1] == 'reserve' then
    if redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
    redis.call('HSET', KEYS[1], 'token', ARGV[2])
    redis.call('PEXPIREAT', KEYS[1], ARGV[4])
    return 1
end
if redis.call('HGET', KEYS[1], 'token') ~= ARGV[2] then return 0 end
if ARGV[1] == 'cancel' then return redis.call('DEL', KEYS[1]) end
local stamp = redis.call('TIME')
local now = tonumber(stamp[1]) * 1000 + math.floor(tonumber(stamp[2]) / 1000)
if now >= tonumber(ARGV[4]) then
    redis.call('DEL', KEYS[1])
    return 0
end
redis.call('HSET', KEYS[1], 'payload', ARGV[3])
redis.call('PEXPIREAT', KEYS[1], ARGV[4])
return 1
"""


class RedisFactCache:
    """仓库只调用get_or_load和invalidate；无目录、读模式切换、滑动续期或持久发布租约。"""

    def __init__(self, redis_client=None, ttl_seconds=300, ttl_jitter_seconds=30,
                 empty_ttl_seconds=60, max_payload_bytes=65536, retry_cooldown=5,
                 key_prefix="memory:facts:v3", client_provider=None,
                 clock=time.monotonic, wall_clock=time.time):
        """注入独立缓存连接与秒数配置；构造不联网，连接失败时使用SQL，SQL错误由调用者处理。"""
        values = (ttl_seconds, empty_ttl_seconds, max_payload_bytes)
        if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)
                or type(ttl_jitter_seconds) is not int or ttl_jitter_seconds < 0
                or not math.isfinite(retry_cooldown) or retry_cooldown < 0
                or not isinstance(key_prefix, str) or not key_prefix):
            raise ValueError("事实缓存配置无效")
        self._redis, self._client_provider = redis_client, client_provider
        self.ttl_seconds, self.ttl_jitter_seconds = ttl_seconds, ttl_jitter_seconds
        self.empty_ttl_seconds, self.max_payload_bytes = empty_ttl_seconds, max_payload_bytes
        self.retry_cooldown, self._key_prefix = retry_cooldown, key_prefix
        self._clock, self._wall_clock, self._retry_after = clock, wall_clock, 0
        self._lock, self._stats = Lock(), OrderedDict()
        # 只合并本进程重复冷读，锁数量固定；不按用户无限建锁，不阻塞事件循环线程。
        self._fill_locks = tuple(Lock() for _ in range(64))

    def cache_key(self, partition, user_id):
        """同库同用户只有一个稳定键；摘要隐藏原始身份，读取正文时仍核验用户归属。"""
        identity = json.dumps([partition, user_id], ensure_ascii=False, separators=(",", ":"))
        return self._key_prefix + ":" + hashlib.sha256(identity.encode()).hexdigest()

    def _record(self, user_id, **changes):
        """累计本人本进程计数，最多保留1024位最近用户；不保存事实正文或用户问题。"""
        with self._lock:
            row = self._stats.pop(user_id, {})
            for key, value in changes.items():
                row[key] = row.get(key, 0) + value
            self._stats[user_id] = row
            if len(self._stats) > 1024:
                self._stats.popitem(last=False)

    def _ready(self):
        """冷却期间不联网；恢复时按工厂验证独立连接，普通命中不查询控制Redis目录。"""
        with self._lock:
            if self._clock() < self._retry_after:
                return False
            if self._redis is not None:
                return True
        if self._client_provider is not None:
            self._redis = self._client_provider()
        if self._redis is None:
            with self._lock:
                self._retry_after = self._clock() + self.retry_cooldown
            return False
        return True

    def _failed(self, user_id):
        """Redis故障使缓存短暂旁路；保留SQL正式数据，不把网络错误当作没有记忆。"""
        self._record(user_id, errors=1)
        with self._lock:
            self._retry_after = self._clock() + self.retry_cooldown

    def _fill(self, key, action, token, payload="", deadline=0):
        """调用唯一Lua：单键、操作名、标记、正文和绝对截止毫秒，返回操作是否成功。"""
        return bool(self._redis.eval(_FILL_LUA, 1, key, action, token, payload, int(deadline * 1000)))

    def _decode(self, payload, user_id):
        """命中核验格式、用户、来源、属性和绝对期限；任一异常交回SQL重建。"""
        if len(payload) > self.max_payload_bytes:
            raise ValueError("缓存正文超限")
        entry = json.loads(payload)
        if (not isinstance(entry, dict) or entry.get("schema") != 3 or entry.get("user_id") != user_id
                or type(entry.get("forget_version")) is not int or entry["forget_version"] < 0
                or type(entry.get("expires_at")) not in (int, float)
                or not math.isfinite(entry["expires_at"]) or entry["expires_at"] <= self._wall_clock()):
            raise ValueError("缓存快照身份、版本或期限无效")
        rows = entry.get("rows")
        if not isinstance(rows, list) or len(rows) > MAX_FACT_ROWS:
            raise ValueError("缓存候选数量无效")
        for row in rows:
            if (not isinstance(row, dict) or row.get("user_id") != user_id or row.get("status") != "active"
                    or row.get("attribute", row.get("memory_key")) not in FACT_FIELDS
                    or not all(isinstance(row.get(name), str) for name in ("id", "memory_key", "value"))
                    or type(row.get("source_message_id")) is not int or row["source_message_id"] < 1):
                raise ValueError("缓存事实字段或来源无效")
            expiry = row.get("expires_at")
            if expiry is not None and (type(expiry) not in (int, float) or not math.isfinite(expiry)
                                       or expiry <= self._wall_clock()):
                raise ValueError("缓存事实已经到期")
        return dict(rows=rows, forget_version=entry["forget_version"], cacheable=True)

    def get_or_load(self, partition, user_id, loader):
        """先HGET，未命中先占回填标记再执行SQL，返回完整固定事实快照。

        loader须新开SQL短事务，返回rows/forget_version/read_at/next_due/cacheable。
        Redis失败仍返回SQL结果；SQL异常传播。命中不续期，回填失败不影响本轮查询。
        """
        key = self.cache_key(partition, user_id)
        slot = int(key.rsplit(":", 1)[1][:8], 16) % len(self._fill_locks)
        with self._fill_locks[slot]:
            ready, token = self._ready(), None
            if ready:
                try:
                    payload = self._redis.hget(key, "payload")
                    if payload:
                        try:
                            snapshot = self._decode(payload, user_id)
                        except (ValueError, TypeError, UnicodeError, RecursionError):
                            self._record(user_id, invalid_entries=1)
                            self._redis.delete(key)
                        else:
                            self._record(user_id, hits=1)
                            return snapshot
                    self._record(user_id, misses=1)
                    candidate = secrets.token_hex(16)
                    if self._fill(key, "reserve", candidate, deadline=self._wall_clock() + self.ttl_seconds):
                        token = candidate
                except RedisError:
                    self._failed(user_id)
                    ready = False
            if not ready:
                self._record(user_id, bypasses=1)
            self._record(user_id, sql_loads=1)
            try:
                snapshot = loader()
            except BaseException:
                if token:
                    try:
                        self._fill(key, "cancel", token)
                    except RedisError:
                        self._failed(user_id)
                raise
            if token:
                try:
                    self._publish(key, token, snapshot, user_id)
                except RedisError:
                    self._failed(user_id)
            return snapshot

    def _publish(self, key, token, snapshot, user_id):
        """SQL成功后条件回填；固定TTL从SQL读取开始计算，被计划生效及事实有效期提前截断。"""
        rows = snapshot["rows"]
        seconds = (self.ttl_seconds + secrets.randbelow(self.ttl_jitter_seconds + 1)) if rows else self.empty_ttl_seconds
        deadline = snapshot["read_at"] + seconds
        deadlines = [snapshot.get("next_due")] + [row.get("expires_at") for row in rows]
        deadline = min([deadline] + [value for value in deadlines if value is not None])
        payload = json.dumps(dict(schema=3, user_id=user_id, rows=rows,
                                  forget_version=snapshot["forget_version"], expires_at=deadline),
                             ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        if not snapshot.get("cacheable", True) or len(rows) > MAX_FACT_ROWS or len(payload) > self.max_payload_bytes:
            self._record(user_id, oversized=1)
            self._fill(key, "cancel", token)
            return
        if not self._fill(key, "commit", token, payload, deadline):
            self._record(user_id, publication_bypasses=1)

    def invalidate(self, partition, user_id):
        """SQL提交后删除本人正文及回填标记；不存在也成功，不可达返回False供Outbox重试。"""
        self._record(user_id, invalidations=1)
        if not self._ready():
            return False
        try:
            self._redis.delete(self.cache_key(partition, user_id))
            return True
        except RedisError:
            self._failed(user_id)
            return False

    def stats(self, user_id):
        """本人本进程计数；命中率不能代替耗时、数据库负载或线上容量。"""
        names = ("hits", "misses", "sql_loads", "bypasses", "errors", "invalid_entries",
                 "oversized", "invalidations", "publication_bypasses")
        with self._lock:
            counts = {name: self._stats.get(user_id, {}).get(name, 0) for name in names}
            available = self._redis is not None and self._clock() >= self._retry_after
        denominator = counts["hits"] + counts["misses"]
        return dict(enabled=True, available=available, scope="current_process", **counts,
                    hit_rate=counts["hits"] / denominator if denominator else None)
