"""真实SQL/Redis对照：两种方式、交替顺序、多轮冷读/暖读/混合读写，无模型调用。"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redis import Redis
from sqlalchemy import event, inspect, select
from sqlalchemy.engine import make_url
from db.memory_repository import MemoryRepository
from db.memory_schema import memories
from memory.fact_cache import RedisFactCache
from memory.long_term import MemoryCandidate

FIELDS = ("device_model", "floor_type")
COUNTERS = ("hits", "misses", "sql_loads", "bypasses", "errors")


def percentile(values, p):
    """最近秩分位，空样本返回None；单位由调用方统一为毫秒。"""
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)] if values else None


def save(repository, user, model, floor):
    """通过生产SQL事务保存合成原话、固定事实及Outbox，结束后释放会话租约，不调用Agent。"""
    session, owner = uuid4().hex, uuid4().hex
    scope = user + ":" + session
    text = f"我的型号改为{model}，地面是{floor}。"
    if not repository.claim(scope, user, session, owner, 120):
        raise ValueError("合成写入无法取得会话处理权")
    try:
        candidates = [MemoryCandidate(key, value, evidence=text) for key, value in zip(FIELDS, (model, floor))]
        turn, _ = repository.start_request(scope, user, owner, uuid4().hex, text, candidates)
        repository.finish_request(scope, owner, turn, "固定基准回答")
    finally:
        repository.release(scope, owner)


def cache_counts(cache, users):
    """聚合本次用户的进程内计数；关闭缓存时返回零，不代替真实SQL计数。"""
    return {name: sum(cache.stats(user)[name] for user in users) if cache else 0 for name in COUNTERS}


def run_phase(repository, cache, users, expected, phase, count, workers, rng):
    """按阶段测仓库读取及真实SELECT；混合阶段约10%操作先写后读，单用户锁只用于答案核对。"""
    sql, sql_lock = Counter(), Lock()
    user_locks = {user: Lock() for user in users}
    before = cache_counts(cache, users)
    # 冷读每用户一次；其余80%访问前10%热点用户，20%均匀分散，可复现同一访问序列。
    targets = list(users) if phase == "cold" else [
        rng.choice(users[:max(1, len(users) // 10)] if rng.random() < .8 else users) for _ in range(count)]

    def record(connection, cursor, statement, parameters, context, executemany):
        """真实游标事件记录SELECT数量，含混合阶段写事务中的SELECT，不保存参数或SQL正文。"""
        if statement.lstrip().upper().startswith("SELECT"):
            with sql_lock:
                sql["selects"] += 1
                if "FROM user_memories" in statement:
                    sql["fact_selects"] += 1

    def request(item):
        """读计时排除排队/校验，混合写另计；只有混合阶段串行化同用户操作以明确期望值。"""
        index, user = item
        wrote, write_ms = False, None
        with user_locks[user] if phase == "mixed" else nullcontext():
            try:
                if phase == "mixed" and index % 10 == 0:
                    model, floor = f"MIX{index:05d}", ("木地板" if index % 20 else "瓷砖")
                    started = time.perf_counter_ns()
                    save(repository, user, model, floor)
                    write_ms = (time.perf_counter_ns() - started) / 1e6
                    expected[user] = dict(device_model=model, floor_type=floor)
                    wrote = True
                started = time.perf_counter_ns()
                rows = repository.search_memories(user, keys=FIELDS)
                read_ms = (time.perf_counter_ns() - started) / 1e6
                actual = {row.get("attribute", row["memory_key"]): row["value"] for row in rows}
                correct = (len(rows) == 2 and actual == expected[user]
                           and all(row["user_id"] == user and row["status"] == "active" for row in rows))
                return dict(read_ms=read_ms, write_ms=write_ms, writes=int(wrote), correct=correct,
                            error=None if correct else "FactMismatch")
            except Exception as error:
                return dict(read_ms=None, write_ms=write_ms, writes=int(wrote), correct=False, error=type(error).__name__)

    event.listen(repository.engine, "before_cursor_execute", record)
    try:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(request, enumerate(targets)))
        elapsed = time.perf_counter() - started
    finally:
        event.remove(repository.engine, "before_cursor_execute", record)
    after = cache_counts(cache, users)
    reads = [row["read_ms"] for row in results if row["read_ms"] is not None]
    writes = [row["write_ms"] for row in results if row["write_ms"] is not None]
    return dict(operations=len(results), correct=sum(row["correct"] for row in results),
                error_types=dict(Counter(row["error"] for row in results if row["error"])),
                sql_selects=sql["selects"], fact_selects=sql["fact_selects"],
                cache={name: after[name] - before[name] for name in COUNTERS},
                read_p50_ms=percentile(reads, .5), read_p95_ms=percentile(reads, .95),
                write_p95_ms=percentile(writes, .95), writes=sum(row["writes"] for row in results),
                wall_seconds=elapsed, operations_per_second=len(results) / elapsed)


def run(args):
    """只允许全新SQLite或agent_memory_test库；每轮同数据交替测试顺序，最终保留全部结果。"""
    output = args.output.resolve()
    if output.exists():
        raise ValueError("输出目录必须全新")
    supplied = args.database_url or os.getenv("TEST_MEMORY_DATABASE_URL")
    url = make_url(supplied or "sqlite:///" + (output / "benchmark.sqlite3").as_posix())
    if url.get_backend_name() == "mysql":
        if not re.fullmatch(r"agent_memory_test[A-Za-z0-9_]*", url.database or ""):
            raise ValueError("拒绝在非专用MySQL测试库执行")
    elif url.get_backend_name() != "sqlite" or not url.database or Path(url.database).exists():
        raise ValueError("只允许全新SQLite文件或专用MySQL测试库")
    output.mkdir(parents=True)
    cache_client = Redis.from_url(args.cache_redis_url, socket_connect_timeout=1, socket_timeout=2)
    control = Redis.from_url(args.control_redis_url, socket_connect_timeout=1, socket_timeout=2)
    run_id, repository = uuid4().hex, None
    prefix = "memory:aside_benchmark:" + run_id
    report = dict(created_at=datetime.now(timezone.utc).isoformat(), status="running", run_id=run_id,
                  workload=dict(users=args.users, workers=args.workers, operations=args.operations, rounds=args.rounds,
                                hot_access_fraction=.8, hot_user_fraction=.1, mixed_write_fraction=.1),
                  source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
                      "memory/fact_cache.py", "db/memory_repository.py", "db/fact_cache_outbox.py",
                      "scripts/benchmark_fact_cache.py")}, results=[],
                  limitations=["本机合成仓库读取，非聊天端到端耗时、线上命中率或最大容量。",
                               "冷读指结果缓存为空；数据库连接池及系统缓冲可能已暖。",
                               "读取计时不含线程排队、结果校验；混合写另计，阶段吞吐含全部操作。",
                               "暖读和混合阶段按80%请求访问10%用户生成热点，顺序轮间交替。",
                               "混合阶段同用户操作串行以核对答案，不能据此推断同用户并发容量。",
                               "SQL计数来自游标事件；混合阶段包含写事务SELECT，不测CPU、磁盘或账单。",
                               "不请求模型或Embedding；保留合成SQL记录，仅清理本次Redis随机前缀。"])
    try:
        assert cache_client.ping() and control.ping()
        if cache_client.info("server")["run_id"] == control.info("server")["run_id"]:
            raise ValueError("测试缓存必须与控制实例分离")
        repository = MemoryRepository(url)
        if inspect(repository.engine).has_table(memories.name):
            with repository.engine.connect() as connection:
                if connection.execute(select(memories.c.id).where(memories.c.status == "deleted").limit(1)).first():
                    raise ValueError("测试库存在旧软删除，拒绝由基准触发迁移")
        repository.initialize()
        report["database"] = dict(backend=repository.engine.dialect.name,
                                  server_version=repository.engine.dialect.server_version_info)
        users = [f"aside_bench_{run_id}_{index}" for index in range(args.users)]
        for round_index in range(args.rounds):
            order = ("sql_only", "cache_aside") if round_index % 2 == 0 else ("cache_aside", "sql_only")
            for mode in order:
                repository.fact_cache = None
                expected = {}
                for index, user in enumerate(users):
                    model, floor = f"BASE{index:04d}", "木地板"
                    save(repository, user, model, floor)
                    expected[user] = dict(device_model=model, floor_type=floor)
                cache = RedisFactCache(cache_client, key_prefix=f"{prefix}:r{round_index}:{mode}") if mode == "cache_aside" else None
                repository.fact_cache = cache
                phases = {}
                for phase, count in (("cold", args.users), ("warm", args.operations - args.users), ("mixed", args.operations)):
                    phases[phase] = run_phase(repository, cache, users, expected, phase, count, args.workers, random.Random(round_index))
                row = dict(round=round_index + 1, mode=mode, phases=phases)
                report["results"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        report["status"] = "completed" if all(
            phase["correct"] == phase["operations"] for row in report["results"] for phase in row["phases"].values()) else "failed"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__)
    finally:
        if repository is not None:
            repository.engine.dispose()
        try:
            for key in cache_client.scan_iter(match=prefix + ":*", count=128):
                cache_client.delete(key)
            report["own_redis_keys_cleaned"] = True
        except Exception as error:
            report.update(status="failed", cleanup_error_type=type(error).__name__)
        cache_client.close()
        control.close()
        (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    """解析有界负载参数，帮助不连接服务；报告失败以非零退出，不输出驱动异常正文中的口令。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--database-url")
    parser.add_argument("--users", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--operations", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cache-redis-url", default="redis://127.0.0.1:6392/15")
    parser.add_argument("--control-redis-url", default="redis://127.0.0.1:6391/15")
    args = parser.parse_args()
    if not 1 <= args.users <= 1024 or args.workers < 1 or args.operations < args.users * 2 or not 2 <= args.rounds <= 10:
        parser.error("用户1..1024，线程正数，操作数至少用户数两倍，轮数2..10")
    try:
        report = run(args)
        print(json.dumps(dict(status=report["status"], runs=len(report["results"]))))
        return 0 if report["status"] == "completed" else 1
    except Exception as error:
        print(type(error).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
